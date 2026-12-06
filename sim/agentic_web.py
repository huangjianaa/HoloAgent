"""Local simulation UI, task supervision and the existing control-center API."""
from contextlib import asynccontextmanager
from datetime import datetime, timezone
import base64
import hashlib
import json
import asyncio
from io import BytesIO
import math
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import threading
import time
import uuid

from fastapi import HTTPException, Request, WebSocket, WebSocketDisconnect
from scene import PLY_PATH, SCENE
from hmsg_scene_graph import HMSGSceneGraph, SEMANTIC_TARGET_PREFIX
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
import requests
import numpy as np
from PIL import Image
from image_codec import encode_rgb_png
from agent_memory import append_episode
from active_explorer import PLYPerceptualExplorer
from observed_map import online_frontiers

HERE = Path(__file__).resolve().parent


def _default_root() -> Path:
    """Locate the repo checkout; the container mounts only sim/ at /opt/holoagent."""
    configured = os.environ.get('HOLOAGENT_ROOT')
    if configured:
        return Path(configured)
    checkout = HERE.parent
    if (checkout / 'agentic_robot').is_dir():
        return checkout
    # Fallback for the prepared holoagent-sim image, which installs the repo here.
    return Path('/home/hj/hj/HoloAgent')


ROOT = _default_root()
sys.path.insert(0, str(ROOT / 'agentic_robot/services/src/multi_robot_ctl'))
from fastapi_control import app
SIM_SCENE_DIR = Path(os.environ.get('SIM_SCENE_DIR', str(Path.home() / 'flyfield-scene')))
RUNTIME = Path(os.environ.get('AGENTIC_RUNTIME_DIR', str(Path.home() / 'agentic-web')))
RUNTIME.mkdir(parents=True, exist_ok=True)
TELEMETRY = Path(os.environ.get('SIM_TELEMETRY_DIR', str(Path.home() / 'sim-telemetry')))
SCENE_GRAPH = HMSGSceneGraph(SCENE, memory_path=RUNTIME / 'memory' / 'hmsg.json')
BRIDGE = os.environ.get('ROBOT_11_URL', 'http://127.0.0.1:8000').rstrip('/')
CONTROL = os.environ.get('MULTI_ROBOT_CONTROL_CENTER_URL', 'http://127.0.0.1:8080').rstrip('/')
CLIP_RETRIEVER_URL = os.environ.get('CLIP_RETRIEVER_URL', '').rstrip('/')
QWEN_FLASH_NEXT = 'qwen3.8-flash-next'
PYTHON = os.environ.get(
    'AGENTIC_PYTHON', str(ROOT.parent / 'HoloAgent-venv' / 'bin' / 'python'))
EXPLORER = None
EXPLORER_LOCK = threading.RLock()
EXPLORATION_GOALS = {}


def read_json(path, default):
    try:
        return json.loads(path.read_text(encoding='utf-8'))
    except (OSError, ValueError):
        return default


def save_json(path, value):
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(value, ensure_ascii=False), encoding='utf-8')
    temp.replace(path)


def embed_clip_inputs(*, texts=None, images=None):
    """Ask the optional local OpenCLIP service for normalized feature vectors."""
    if not CLIP_RETRIEVER_URL:
        return None
    try:
        response = requests.post(
            CLIP_RETRIEVER_URL + '/embed',
            json={'texts': texts or [], 'images': images or []},
            timeout=(2, 25))
        response.raise_for_status()
        payload = response.json()
        if payload.get('model_id') != SCENE_GRAPH.embedding_model_id:
            return None
        return payload
    except (requests.RequestException, ValueError, AttributeError):
        return None


class ModelSettings(BaseModel):
    provider: str = 'openai'
    model: str = Field(default='gpt-4o', min_length=1, max_length=200)
    base_url: str = Field(default='', max_length=1000)
    api_key: str = Field(default='', max_length=4096)
    api_version: str = Field(default='2024-02-15-preview', max_length=100)


class Instruction(BaseModel):
    instruction: str = Field(min_length=1, max_length=2000)


class SceneGraphQuery(BaseModel):
    query: str = Field(min_length=1, max_length=500)


class SceneFastRetrieveRequest(BaseModel):
    query: str = Field(min_length=1, max_length=2000)
    top_k: int = Field(default=5, ge=1, le=20)


class SceneGroundingRequest(BaseModel):
    query: str = Field(min_length=1, max_length=2000)
    exploration_goal_id: str | None = Field(default=None, max_length=120)
    task_id: str | None = Field(default=None, max_length=32)
    min_frame_timestamp: float | None = Field(default=None, ge=0)


class HistoricalReview(BaseModel):
    query: str = Field(min_length=1, max_length=2000)
    object_id: str = Field(min_length=1, max_length=120)


class SceneExplorationRequest(BaseModel):
    preferred_waypoints: list[str] = Field(default_factory=list, max_length=4)
    excluded_goal_ids: list[str] = Field(default_factory=list, max_length=64)
    max_candidates: int = Field(default=5, ge=1, le=10)
    goal_id: str | None = Field(default=None, max_length=120)


class SceneVerificationRequest(BaseModel):
    object_id: str = Field(min_length=1, max_length=120)
    verified: bool
    view_ids: list[str] = Field(default_factory=list, max_length=4)
    query: str = Field(min_length=1, max_length=500)
    reason: str = Field(default='', max_length=500)


class SceneCorrectionRequest(BaseModel):
    object_id: str = Field(min_length=1, max_length=120)
    waypoint_id: str | None = Field(default=None, max_length=120)
    note: str = Field(min_length=1, max_length=500)


class ClarificationResponse(BaseModel):
    request_id: str = Field(min_length=1, max_length=100)
    answer: str = Field(min_length=1, max_length=1000)


class SemanticNavigation(BaseModel):
    object_id: str = Field(min_length=1, max_length=120)
    target_id: str = Field(min_length=1, max_length=180)


class TaskManager:
    def __init__(self):
        self.lock = threading.RLock()
        self.process = None
        self.active = None
        provider = os.getenv('GPT_PROVIDER', 'azure' if os.getenv('AZURE_OPENAI_API_KEY') else 'openai')
        azure = provider == 'azure'
        self.settings = ModelSettings(
            provider=provider,
            model=os.getenv('AZURE_OPENAI_DEPLOYMENT' if azure else 'OPENAI_MODEL', 'gpt-4o'),
            base_url=os.getenv('AZURE_OPENAI_ENDPOINT' if azure else 'OPENAI_BASE_URL', ''),
            api_key=os.getenv('AZURE_OPENAI_API_KEY' if azure else 'OPENAI_API_KEY', ''),
            api_version=os.getenv('AZURE_OPENAI_API_VERSION', '2024-02-15-preview'))
        # A service restart cannot resume a killed executor.
        for path in RUNTIME.glob('*/task.json'):
            task = read_json(path, {})
            if task.get('state') in {'active', 'stopping'}:
                progress = read_json(path.parent / 'snapshot.json', {})
                if progress.get('status') == 'completed':
                    task.update(state='completed')
                else:
                    task.update(state='interrupted', error='服务重启，任务已中断，请重新发送指令。')
                save_json(path, task)
                self._record_episode(path, task, progress)

    def _record_episode(self, task_path, task, snapshot=None):
        snapshot = snapshot if isinstance(snapshot, dict) else read_json(task_path.parent / 'snapshot.json', {})
        useful_events = {
            'scene_graph_query_completed', 'visual_grounding_completed',
            'visual_grounding_failed', 'active_view_search_target_found',
            'active_view_search_finished', 'active_exploration_started',
            'active_exploration_waypoint_started', 'active_exploration_waypoint_failed',
            'active_exploration_view_recorded', 'active_exploration_target_found',
            'active_exploration_coverage_exhausted', 'active_exploration_finished',
            'active_exploration_failed', 'active_exploration_goal_cancelled',
            'active_exploration_grounding_retry', 'user_clarification_requested',
            'user_clarification_received', 'navigation_failed',
            'clip_fast_retrieval_completed', 'clip_fast_retrieval_unavailable',
            'semantic_arrival_verified', 'semantic_arrival_verification_failed',
            'semantic_target_confirmed_before_navigation', 'semantic_arrival_position_confirmed',
            'scene_memory_object_verified', 'scene_memory_object_not_found',
            'scene_memory_verification_update_failed',
            'scene_memory_user_correction_recorded', 'scene_memory_user_correction_failed',
            'agent_replanning_started', 'agent_replanning_finished',
        }
        events = [event for event in snapshot.get('events', [])
                  if event.get('event_type') in useful_events][-20:]
        nodes = [{key: node.get(key) for key in ('id', 'skill', 'target', 'status', 'result') if key in node}
                 for node in snapshot.get('nodes', []) if isinstance(node, dict)]
        episode = {
            'task_id': task.get('id') or task_path.parent.name,
            'scene_id': task.get('scene_id', SCENE['id']),
            'instruction': str(task.get('instruction', ''))[:2000],
            'status': task.get('state', 'unknown'),
            'created_at': task.get('created_at'),
            'finished_at': datetime.now(timezone.utc).isoformat(),
            'conclusion': str(snapshot.get('execution_conclusion')
                              or snapshot.get('validation_conclusion')
                              or task.get('error', ''))[:1000],
            'nodes': nodes,
            'events': events,
        }
        try:
            append_episode(RUNTIME, episode)
        except OSError as exc:
            task['memory_error'] = f'任务结束记录无法写入持久记忆：{type(exc).__name__}'
            save_json(task_path, task)

    def config(self):
        result = self.settings.model_dump(exclude={'api_key'})
        result['configured'] = bool(self.settings.api_key and (self.settings.provider != 'azure' or self.settings.base_url))
        return result

    def refresh(self):
        if self.process is not None and self.process.poll() is not None:
            path = RUNTIME / self.active / 'task.json'
            task = read_json(path, {})
            snapshot = read_json(path.parent / 'snapshot.json', {})
            task['state'] = 'completed' if self.process.returncode == 0 and snapshot.get('status') == 'completed' else 'failed'
            if task['state'] == 'failed':
                reasons = [e.get('payload', {}).get('reason') for e in snapshot.get('events', []) if e.get('event_type') == 'dag_generation_failed']
                fallback = ('无法生成有效任务，请检查视觉和规划记录。'
                            if snapshot.get('status') == 'planning_failed'
                            else snapshot.get('execution_conclusion') or snapshot.get('validation_conclusion'))
                task['error'] = snapshot.get('error') or next((r for r in reversed(reasons) if r), None) or fallback or '任务执行失败，请检查模型设置和执行记录。'
            save_json(path, task)
            self._record_episode(path, task, snapshot)
            self.active = None
            self.process = None

    def start(self, instruction):
        with self.lock:
            self.refresh()
            if SCENE.get('gaussians') and not SCENE.get('waypoints') and re.fullmatch(
                    r'(?:请|請)?(?:导航到|導航到|前往|去|navigate to|go to)?\s*(?:区域|區域|点位|點位|one_point_|zone|region|point)\s*[1-4][。！.!]?',
                    instruction.strip(), re.IGNORECASE):
                raise HTTPException(422, '旧扫描区域指令已停用。请描述可见物体。')
            if self.active:
                raise HTTPException(409, '机器人正在执行任务，请等待完成或先停止。')
            if not self.config()['configured']:
                raise HTTPException(409, '请先在模型设置中填写 API Key、模型及服务地址。')
            telemetry = read_json(TELEMETRY / 'state.json', {})
            if time.time() - telemetry.get('timestamp', 0) > 5 or not telemetry.get('nav_ready'):
                raise HTTPException(503, '导航尚未就绪，请等待仿真和定位初始化。')
            if telemetry.get('target'):
                raise HTTPException(409, '机器人仍在导航或停止中，请稍后再发送指令。')
            try:
                response = requests.get(BRIDGE + '/health', timeout=2)
                response.raise_for_status()
            except requests.RequestException:
                raise HTTPException(503, '机器人连接不可用。')
            task_id = uuid.uuid4().hex
            directory = RUNTIME / task_id
            directory.mkdir()
            task = {'id': task_id, 'scene_id': SCENE['id'], 'instruction': instruction, 'state': 'active', 'created_at': datetime.now(timezone.utc).isoformat()}
            save_json(directory / 'task.json', task)
            env = os.environ.copy()
            settings = self.settings
            env.update(GPT_PROVIDER=settings.provider, ROBOT_11_URL=BRIDGE, MULTI_ROBOT_CONTROL_CENTER_URL=CONTROL, PYTHONUNBUFFERED='1')
            if settings.provider == 'azure':
                env.update(AZURE_OPENAI_API_KEY=settings.api_key, AZURE_OPENAI_ENDPOINT=settings.base_url, AZURE_OPENAI_DEPLOYMENT=settings.model, AZURE_OPENAI_API_VERSION=settings.api_version)
            else:
                env.update(OPENAI_API_KEY=settings.api_key, OPENAI_MODEL=settings.model, OPENAI_BASE_URL=settings.base_url)
            try:
                self.process = subprocess.Popen([PYTHON, str(HERE / 'agentic_worker.py'), '--instruction', instruction, '--output', str(directory)], env=env, start_new_session=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            except OSError:
                task.update(state='failed', error='AgentOS 执行环境不可用。')
                save_json(directory / 'task.json', task)
                self._record_episode(directory / 'task.json', task)
                raise HTTPException(503, task['error'])
            self.active = task_id
            return task

    def tasks(self):
        with self.lock:
            self.refresh()
            tasks = []
            for path in RUNTIME.glob('*/task.json'):
                task = read_json(path, {})
                if not task:
                    continue
                snapshot = read_json(path.parent / 'snapshot.json', {})
                task['progress'] = snapshot
                task['status'] = snapshot.get('status', 'planning') if task['state'] == 'active' else task['state']
                tasks.append(task)
            return sorted(tasks, key=lambda t: t['created_at'], reverse=True)[:30]

    def reply_to_clarification(self, task_id, response):
        with self.lock:
            self.refresh()
            if task_id != self.active or self.process is None or self.process.poll() is not None:
                raise HTTPException(409, '当前任务已不在等待补充说明。')
            directory = RUNTIME / task_id
            snapshot = read_json(directory / 'snapshot.json', {})
            clarification = snapshot.get('clarification') or {}
            if (snapshot.get('status') != 'waiting_for_clarification'
                    or clarification.get('request_id') != response.request_id):
                raise HTTPException(409, '这条补充说明已过期，请查看当前任务状态。')
            answer = response.answer.strip()
            if not answer:
                raise HTTPException(422, '补充说明不能为空。')
            save_json(directory / 'clarification.json', {
                'request_id': response.request_id, 'answer': answer,
            })
            return {'accepted': True, 'message': '已发送补充说明。'}

    def stop(self):
        with self.lock:
            self.refresh()
            task_id = self.active
            if self.process is not None:
                try:
                    os.killpg(self.process.pid, signal.SIGTERM)
                except ProcessLookupError:
                    pass
                try:
                    self.process.wait(timeout=3)
                except subprocess.TimeoutExpired:
                    os.killpg(self.process.pid, signal.SIGKILL)
                    self.process.wait(timeout=3)
            # Kill the planner/executor first so it cannot enqueue the next step.
            self.process = None
            self.active = None
            try:
                response = requests.post(BRIDGE + '/api/navigation/stop', timeout=4)
                response.raise_for_status()
                data = response.json()
                if data.get('error') or data.get('success') is False:
                    raise ValueError('bridge rejected stop')
                stopped = True
            except (requests.RequestException, ValueError):
                stopped = False
            if task_id:
                path = RUNTIME / task_id / 'task.json'
                task = read_json(path, {})
                task.update(state='cancelled' if stopped else 'stop_failed')
                if not stopped:
                    task['error'] = '任务已中止，但导航停止请求失败，请检查机器人连接并再次停止。'
                save_json(path, task)
                self._record_episode(path, task)
            if not stopped:
                raise HTTPException(502, '任务已中止，但导航停止请求失败，请重试。')
            return {'status': 'cancelled', 'message': '任务已中止，已发送导航停止请求。'}


manager = TaskManager()


@asynccontextmanager
async def lifespan(app):
    yield
    if manager.active:
        try:
            manager.stop()
        except HTTPException:
            pass


app.router.lifespan_context = lifespan
app.mount('/assets', StaticFiles(directory=HERE / 'web'), name='assets')


@app.middleware('http')
async def retired_simulation_targets(request: Request, call_next):
    if (SCENE.get('gaussians') and not SCENE.get('waypoints')
            and re.fullmatch(r'/trigger/(?:one|multi)_point_[1-4]', request.url.path)):
        return JSONResponse({'detail': '旧扫描点位已停用。'}, status_code=410)
    return await call_next(request)


@app.get('/', include_in_schema=False)
def index():
    return FileResponse(HERE / 'web/index.html')


@app.get('/api/agent/config')
def get_config():
    with manager.lock:
        return manager.config()


@app.put('/api/agent/config')
def set_config(settings: ModelSettings):
    if settings.provider not in {'openai', 'azure'}:
        raise HTTPException(422, '请选择 OpenAI 兼容接口或 Azure。')
    settings.base_url = settings.base_url.strip().rstrip('/')
    settings.model = settings.model.strip()
    if not settings.model:
        raise HTTPException(422, '模型名称不能为空。')
    if settings.base_url and not settings.base_url.startswith(('http://', 'https://')):
        raise HTTPException(422, '服务地址需要以 http:// 或 https:// 开头。')
    if settings.provider == 'azure' and not settings.base_url:
        raise HTTPException(422, '请填写 Azure Endpoint。')
    with manager.lock:
        manager.refresh()
        if manager.active:
            raise HTTPException(409, '请在当前任务结束后修改模型设置。')
        if not settings.api_key:
            if settings.provider != manager.settings.provider or settings.base_url != manager.settings.base_url:
                raise HTTPException(422, '切换服务地址或提供方时请重新填写 API Key。')
            settings.api_key = manager.settings.api_key
        manager.settings = settings
        return manager.config()


@app.get('/api/agent/tasks')
def tasks():
    return manager.tasks()


@app.post('/api/agent/tasks', status_code=202)
def start_task(request: Instruction):
    text = request.instruction.strip()
    if not text:
        raise HTTPException(422, '请输入导航指令。')
    return manager.start(text)


@app.post('/api/agent/tasks/{task_id}/clarification')
def reply_to_task_clarification(task_id: str, response: ClarificationResponse):
    return manager.reply_to_clarification(task_id, response)


@app.post('/api/agent/stop')
def stop_task():
    return manager.stop()


@app.get('/api/sim/state')
def sim_state():
    state = read_json(TELEMETRY / 'state.json', {})
    state['connected'] = time.time() - state.get('timestamp', 0) < 5
    if not state['connected']:
        state['nav_ready'] = False
    camera = read_json(TELEMETRY / 'camera-state.json', {})
    camera['connected'] = time.time() - camera.get('timestamp', 0) < 2.0
    if not camera['connected']:
        camera['visible_points'] = 0
    state['camera'] = camera
    return state


@app.get('/api/sim/map')
def sim_map():
    data = read_json(TELEMETRY / 'map.json', {})
    if not data:
        raise HTTPException(503, '等待地图数据。')
    return data


@app.get('/api/sim/scene')
def sim_scene():
    return SCENE


@app.get('/api/sim/scene-points')
def sim_scene_points():
    path = SIM_SCENE_DIR / 'flyfield-preview.bin'
    if not path.is_file():
        raise HTTPException(503, 'PLY 场景预览尚未生成。')
    return FileResponse(path, media_type='application/octet-stream', filename=path.name)


@app.get('/api/sim/scene.ply')
def sim_scene_ply():
    if not SCENE.get('gaussians') or not PLY_PATH.is_file():
        raise HTTPException(503, '3DGS 扫描尚不可用。')
    return FileResponse(PLY_PATH, media_type='application/octet-stream',
                        headers={'Cache-Control': 'private, must-revalidate'})


@app.get('/api/sim/gaussians')
def sim_gaussians():
    path = SIM_SCENE_DIR / 'flyfield-browser-gaussians.bin'
    if not path.is_file():
        raise HTTPException(503, '扫描高斯资产尚未生成。')
    return FileResponse(path, media_type='application/octet-stream')


def _camera_image(frame_id, channel):
    camera = sim_state()['camera']
    if not camera['connected']:
        raise HTTPException(503, '扫描相机帧暂不可用。')
    frame_id = frame_id or camera.get('frame_id', '')
    if not re.fullmatch(r'[A-Za-z0-9_-]{1,64}:\d{1,12}', frame_id):
        path = TELEMETRY / 'camera-rgb.png' if channel == 'rgb' else None
        if path is None or not path.is_file():
            raise HTTPException(404, '相机帧不存在。')
    else:
        episode, _ = frame_id.split(':')
        path = TELEMETRY / 'frames' / f'{frame_id}-{channel}.png'
        if episode != camera.get('episode_id') or not path.is_file():
            raise HTTPException(404, '相机帧已过期或不存在。')
    try:
        return Response(path.read_bytes(), media_type='image/png',
                        headers={'Cache-Control': 'no-store', 'X-Frame-Id': frame_id})
    except FileNotFoundError as exc:
        raise HTTPException(404, '相机帧已过期。') from exc


@app.get('/api/sim/camera/depth')
def sim_depth(t: str | None = None):
    return _camera_image(t, 'depth')


@app.get('/api/sim/camera')
def sim_camera(t: str | None = None):
    return _camera_image(t, 'rgb')


@app.websocket('/api/sim/live')
async def sim_live(socket: WebSocket):
    await socket.accept()
    try:
        while True:
            await socket.send_json(sim_state())
            await asyncio.sleep(0.1)
    except (WebSocketDisconnect, RuntimeError, OSError):
        pass


@app.post('/api/scene-graph/search')
def search_scene_graph(request: SceneGraphQuery):
    """Search the simulation's HMSG hierarchy without moving the robot."""
    return SCENE_GRAPH.search(request.query)


@app.post('/api/scene-graph/fast-retrieve')
def fast_retrieve_scene_graph(request: SceneFastRetrieveRequest):
    """Retrieve HMSG object/view candidates by CLIP before VLM refinement."""
    if not CLIP_RETRIEVER_URL:
        raise HTTPException(503, '本地 CLIP 检索器尚未安装或启动。')
    encoded = embed_clip_inputs(texts=[request.query])
    if not encoded or not encoded.get('text_embeddings'):
        raise HTTPException(503, '本地 CLIP 检索器暂不可用。')
    try:
        matches = SCENE_GRAPH.fast_retrieve(
            encoded['text_embeddings'][0], top_k=request.top_k)
    except (TypeError, ValueError) as exc:
        raise HTTPException(503, 'CLIP 特征与当前 HMSG 索引不兼容。') from exc
    return {'query': request.query, **matches}


@app.post('/api/scene-graph/verification')
def update_scene_graph_verification(request: SceneVerificationRequest):
    """Attach fresh post-navigation visual verification to a remembered object."""
    if not request.view_ids:
        raise HTTPException(422, '目标复核必须关联至少一个已保存的相机视角。')
    try:
        with SCENE_GRAPH._lock:
            result = SCENE_GRAPH.record_object_verification(
                object_id=request.object_id, verified=request.verified,
                view_ids=request.view_ids, query=request.query,
                reason=request.reason)
    except KeyError as exc:
        raise HTTPException(404, str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    except OSError as exc:
        raise HTTPException(503, '无法持久保存目标复核记录。') from exc
    return {'object': result, 'memory_persisted': True}


@app.post('/api/scene-graph/correction')
def correct_scene_graph_object(request: SceneCorrectionRequest):
    """Persist a user region hint without changing visual verification state."""
    try:
        with SCENE_GRAPH._lock:
            result = SCENE_GRAPH.record_user_correction(
                object_id=request.object_id, waypoint_id=request.waypoint_id,
                note=request.note)
    except KeyError as exc:
        raise HTTPException(404, str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(422, str(exc)) from exc
    except OSError as exc:
        raise HTTPException(503, '无法持久保存用户纠正记录。') from exc
    return {'object': result, 'memory_persisted': True, 'visual_confirmation': False}


@app.get('/api/scene-graph/views')
def list_scene_graph_views(limit: int = 50):
    """Inspect recent persisted HMSG viewpoints, including views with no detection."""
    limit = max(1, min(int(limit), 200))
    with SCENE_GRAPH._lock:
        views = [SCENE_GRAPH._public_view(view)
                 for view in reversed(list(SCENE_GRAPH.views.values())[-limit:])]
        for view in views:
            view['visible_objects'] = [
                edge['target'][len('object__'):]
                for edge in SCENE_GRAPH.edges
                if edge['source'] == 'view__' + view['id']
                and edge['target'].startswith('object__')
            ]
    return {'scene_id': SCENE['id'], 'count': len(views), 'views': views}


@app.get('/api/scene-graph/views/{view_id}/image')
def scene_graph_view_image(view_id: str):
    """Serve an image-backed HMSG view without accepting a filesystem path."""
    with SCENE_GRAPH._lock:
        view = SCENE_GRAPH.views.get(view_id)
        if not view:
            raise HTTPException(404, 'HMSG 中不存在这个视角。')
        filename = Path(str(view.get('frame_image') or '')).name
    if not re.fullmatch(r'[0-9a-f]{20}\.png', filename):
        raise HTTPException(404, '这个 HMSG 视角没有保存图像证据。')
    image_path = RUNTIME / 'memory' / 'views' / filename
    if not image_path.is_file():
        raise HTTPException(404, 'HMSG 视角图像文件已不可用。')
    return FileResponse(image_path, media_type='image/png', headers={'Cache-Control': 'no-store'})


def _exploration_plan(request: SceneExplorationRequest):
    state = read_json(TELEMETRY / 'state.json', {})
    if time.time() - state.get('timestamp', 0) > 5 or not state.get('nav_ready'):
        raise HTTPException(503, '仿真导航尚未就绪，不能规划主动探索。')
    pose = state.get('world_pose') or state.get('pose')
    if not pose:
        raise HTTPException(503, '等待机器人定位后再规划主动探索。')
    map_data = read_json(TELEMETRY / 'map.json', {})
    if not map_data:
        raise HTTPException(503, '等待 Nav2 占据地图后再规划主动探索。')
    if map_data.get('geometry_mode') == 'online_unknown':
        try:
            return online_frontiers(map_data, pose, set(request.excluded_goal_ids), request.max_candidates)
        except ValueError as exc:
            raise HTTPException(503, str(exc)) from exc
    preferred = list(dict.fromkeys(request.preferred_waypoints))
    unknown = set(preferred) - set(SCENE.get('waypoints', {}))
    if unknown:
        raise HTTPException(422, '探索偏好包含不存在的扫描区域：' + '、'.join(sorted(unknown)))
    with SCENE_GRAPH._lock:
        views = [dict(view) for view in SCENE_GRAPH.views.values()]
    global EXPLORER
    try:
        with EXPLORER_LOCK:
            if EXPLORER is None:
                EXPLORER = PLYPerceptualExplorer(
                    SCENE, SIM_SCENE_DIR / 'flyfield-preview.bin')
            return EXPLORER.plan(
                map_data=map_data, robot_pose=pose, views=views,
                preferred_waypoints=preferred,
                excluded_goal_ids=request.excluded_goal_ids,
                max_candidates=request.max_candidates)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        raise HTTPException(503, '探索依赖的 PLY、地图或定位数据无效：' + str(exc)) from exc


@app.post('/api/scene-graph/exploration-plan')
def plan_scene_exploration(request: SceneExplorationRequest):
    """Rank perceptual-frontier goals without moving the robot."""
    return _exploration_plan(request)


@app.post('/api/scene-graph/explore')
def explore_scene(request: SceneExplorationRequest):
    """Dispatch one reachable information-gain pose to the Nav2 adapter."""
    state = read_json(TELEMETRY / 'state.json', {})
    if state.get('target'):
        raise HTTPException(409, '机器人正在执行其他导航目标。')
    plan = _exploration_plan(request)
    candidates = plan.get('candidates', [])
    if not candidates:
        return {'accepted': False, 'reason': plan.get('reason', '没有新增信息增益目标。'),
                'coverage': plan.get('coverage'), 'goal': None}
    goal = next((item for item in candidates if item['goal_id'] == request.goal_id), None)
    if request.goal_id and goal is None:
        raise HTTPException(409, '所选探索目标已因新视角或排除列表失效，请重新规划。')
    goal = goal or candidates[0]
    TELEMETRY.mkdir(parents=True, exist_ok=True)
    nonce = uuid.uuid4().hex
    submitted_at = time.time()
    ack_path = TELEMETRY / 'exploration_goal_ack.json'
    try:
        ack_path.unlink(missing_ok=True)
        save_json(TELEMETRY / 'exploration_goal_command.json', {
            'request_id': nonce, 'target_id': goal['goal_id'],
            'navigation_goal_map': goal['navigation_goal_map'],
        })
    except OSError as exc:
        raise HTTPException(503, '无法向仿真导航适配器提交探索目标。') from exc
    deadline = time.monotonic() + 8.0
    while time.monotonic() < deadline:
        ack = read_json(ack_path, {})
        if ack.get('request_id') == nonce:
            if ack.get('status') != 'accepted':
                raise HTTPException(503, ack.get('reason') or 'Nav2 拒绝了探索目标。')
            with EXPLORER_LOCK:
                EXPLORATION_GOALS[goal['goal_id']] = dict(goal)
                while len(EXPLORATION_GOALS) > 64:
                    EXPLORATION_GOALS.pop(next(iter(EXPLORATION_GOALS)))
            return {
                'accepted': True, 'submitted_at': submitted_at, 'goal': goal,
                'coverage': plan.get('coverage'),
                'alternatives': [item['goal_id'] for item in candidates if item['goal_id'] != goal['goal_id']],
            }
        time.sleep(.1)
    raise HTTPException(503, '仿真导航适配器未确认探索目标。')


def _vision_response(settings, prompt, image_data=None, *, max_tokens, disable_thinking=False):
    if image_data is None:
        content = prompt
    else:
        content = [
            {'type': 'image_url', 'image_url': {
                'url': 'data:image/png;base64,' + image_data, 'detail': 'high',
            }},
            {'type': 'text', 'text': prompt},
        ]
    messages = [{'role': 'user', 'content': content}]
    headers = {'Content-Type': 'application/json'}
    qwen_flash = settings.provider == 'openai' and settings.model.casefold() == QWEN_FLASH_NEXT
    if settings.provider == 'azure':
        endpoint = settings.base_url.rstrip('/')
        url = (f'{endpoint}/openai/deployments/{settings.model}/chat/completions'
               f'?api-version={settings.api_version}')
        headers['api-key'] = settings.api_key
        payload = {'messages': messages, 'temperature': 0}
    else:
        endpoint = (settings.base_url or 'https://api.openai.com/v1').rstrip('/')
        url = endpoint if endpoint.endswith('/chat/completions') else endpoint + '/chat/completions'
        headers['Authorization'] = 'Bearer ' + settings.api_key
        payload = {'model': settings.model, 'messages': messages, 'temperature': 0}
        if qwen_flash and disable_thinking:
            # The gateway counts reasoning against max_tokens, including short MATCH verdicts.
            payload['chat_template_kwargs'] = {'enable_thinking': False}
    payload['max_tokens'] = max_tokens
    vlm_started = time.monotonic()
    try:
        response = requests.post(url, headers=headers, json=payload, timeout=(5, 45))
        response.raise_for_status()
        response_data = response.json()
        choice = response_data['choices'][0]
        content = choice['message'].get('content')
    except (requests.RequestException, ValueError, KeyError, IndexError, TypeError, AttributeError) as exc:
        status = getattr(getattr(exc, 'response', None), 'status_code', None)
        suffix = f'（HTTP {status}）' if status else ''
        raise HTTPException(502, '视觉模型请求失败或不支持图像输入' + suffix + '。') from exc
    if isinstance(content, list):
        content = ''.join(part.get('text', '') for part in content if isinstance(part, dict))
    if choice.get('finish_reason') == 'length':
        if qwen_flash and not disable_thinking:
            content, request_id, _ = _vision_response(
                settings, prompt, image_data, max_tokens=max_tokens, disable_thinking=True)
            return content, request_id, round((time.monotonic()-vlm_started)*1000)
        raise HTTPException(502, '视觉模型达到生成长度上限，未返回完整结果。')
    if not isinstance(content, str) or not content.strip():
        raise HTTPException(502, '视觉模型没有返回最终答案。')
    return content.strip(), response_data.get('id'), round((time.monotonic()-vlm_started)*1000)


def _visual_detections(settings, query, image_data):
    qwen_grounding = (settings.model.casefold() == QWEN_FLASH_NEXT
                     or re.search(r'qwen[\w.-]*(?:vl|vision)', settings.model, re.I))
    coordinate_max = 1000 if qwen_grounding else 1
    prompt = (
        '只在图中寻找用户描述的目标，必须匹配可见的颜色、形状和位置限定。'
        '找不到、太模糊或无法判断时输出 {"detections":[]}。'
        '看见时输出 {"detections":[{"label":"物体名","bbox":[x1,y1,x2,y2],"confidence":0.9}]}。'
        f'bbox 为左上至右下、相对整张图宽高归一化到 0 到 {coordinate_max}。'
        '置信度从 0 到 1。只输出 JSON，最多五个实例。'
    )
    content, request_id, vlm_ms = _vision_response(
        settings, prompt + '\n用户指令：' + query, image_data, max_tokens=350)
    fenced = re.fullmatch(r'```(?:json)?\s*(.*?)\s*```', content, flags=re.DOTALL | re.IGNORECASE)
    if fenced:
        content = fenced.group(1)
    start = re.search(r'[\[{]', content)
    try:
        end = content.rfind(']' if start and start.group() == '[' else '}')
        result = json.loads(content[start.start():end + 1]) if start and end >= 0 else None
    except ValueError as exc:
        raise HTTPException(502, '视觉模型返回了无效 JSON，未登记任何场景目标。') from exc
    detections = result.get('detections') if isinstance(result, dict) else result
    if not isinstance(detections, list):
        raise HTTPException(502, '视觉模型未返回检测列表，请确认模型支持图像定位。')
    projected = []
    for raw in detections[:5]:
        if not isinstance(raw, dict):
            continue
        box_key, scale = ('bbox_2d', 1000) if 'bbox_2d' in raw else ('bbox', coordinate_max)
        coords = raw.get(box_key)
        if not isinstance(coords, list) or len(coords) != 4:
            continue
        try:
            label = str(raw.get('label') or '').strip()[:80]
            bbox = [float(value)/scale for value in coords]
            confidence = float(raw['confidence'])
        except (KeyError, TypeError, ValueError):
            continue
        if (label and label not in {'物体名', '目标名称', '物品名称', 'object'} and all(math.isfinite(v) and 0 <= v <= 1 for v in bbox)
                and bbox[0] < bbox[2] and bbox[1] < bbox[3] and .55 <= confidence <= 1):
            projected.append({'label': label, 'bbox': bbox, 'confidence': confidence})
    return projected, request_id, vlm_ms


def _review_visual_crop(settings, query, rgb, box):
    left, top, right, bottom = box
    height, width = rgb.shape[:2]
    caption_prompt = ('客观描述图像中央主体在现实中的物品类别、颜色和形状，最多30个汉字。'
                      '若是多个独立物品，说出它们。不要猜测完全看不出的物品。')
    if (settings.model.casefold() == QWEN_FLASH_NEXT
            and (left == 0 or top == 0 or right == width or bottom == height)):
        # A clipped close-up needs surrounding context to distinguish texture from shape.
        pad_x, pad_y = round(.65 * (right-left)), round(.65 * (bottom-top))
        left, right = max(0, left-pad_x), min(width, right+pad_x)
        top, bottom = max(0, top-pad_y), min(height, bottom+pad_y)
        caption_prompt = ('观察图中前景主体，结合可见的整体轮廓、表面纹理和周围环境，描述它可能是什么物品、颜色和形状。'
                          '即使主体被画面边缘裁切，也描述能辨认的部分。最多50个汉字。')
    image = encode_rgb_png(np.ascontiguousarray(rgb[top:bottom, left:right]))
    caption, caption_id, caption_ms = _vision_response(
        settings, caption_prompt,
        base64.b64encode(image).decode('ascii'), max_tokens=90, disable_thinking=True)
    target = re.sub(r'^(?:请\s*)?(?:导航到|前往|寻找|找到|找|去|navigate to|find)\s*',
                    '', query, flags=re.I)
    if not target:
        target = query
    prompt = (
        f'请求目标是“{target}”。独立视觉观察记录为“{caption}”。'
        '如果记录明确支持同一物品类别和主要属性，输出 MATCH。'
        '必须比较主体的类别。形状或颜色相似但类别不同，或只有别的物品的一个局部符合形状时，输出 REJECT。'
        '例如目标是圆形框，独立的中空圆环或由支架固定的环形结构输出 MATCH；'
        '钟表、风扇圆形网罩或照片上的圆形输出 REJECT。'
        '描述不清楚时输出 REJECT。'
        '只允许输出 REJECT 或 MATCH 这一个单词。')
    verdict, verdict_id, verdict_ms = _vision_response(
        settings, prompt, max_tokens=12, disable_thinking=True)
    return {'confirmed': verdict.strip().upper() == 'MATCH', 'caption': caption[:180],
            'request_ids': [caption_id, verdict_id], 'vlm_ms': caption_ms+verdict_ms}


@app.get('/api/scene-graph/evidence/{frame_sha256}')
def visual_evidence(frame_sha256: str):
    if not re.fullmatch(r'[0-9a-f]{20}', frame_sha256):
        raise HTTPException(404, '视觉证据不存在。')
    path = RUNTIME / 'memory' / 'views' / f'{frame_sha256}.png'
    if not path.is_file():
        raise HTTPException(404, '视觉证据已不可用。')
    return FileResponse(path, media_type='image/png')


@app.post('/api/scene-graph/review')
def review_history(request: HistoricalReview):
    match = SCENE_GRAPH.get_object(request.object_id)
    if not match or match.get('source') != 'virtual_rgbd_vlm':
        raise HTTPException(404, '历史视觉候选不存在。')
    observations = (match.get('evidence') or {}).get('observations') or []
    frame_hash = (observations[-1].get('frame_sha256') or '') if observations else ''
    if not re.fullmatch(r'[0-9a-f]{20}', frame_hash):
        raise HTTPException(404, '历史候选缺少视觉证据。')
    path = RUNTIME / 'memory' / 'views' / f'{frame_hash}.png'
    if not path.is_file():
        raise HTTPException(404, '历史候选图像已不可用。')
    with manager.lock:
        settings = manager.settings.model_copy(deep=True)
    if not settings.api_key:
        raise HTTPException(409, '视觉模型尚未配置。')
    image = path.read_bytes()
    data = base64.b64encode(image).decode('ascii')
    detections, request_id, latency = _visual_detections(settings, request.query, data)
    # Tie the model response to the previously observed instance in this image.
    original = observations[-1].get('bbox')
    confirmed = False
    if isinstance(original, list) and len(original) == 4:
        for item in detections:
            x1, y1, x2, y2 = (value*size for value, size in zip(item['bbox'], (640,480,640,480)))
            intersection = (max(0,min(x2,original[2])-max(x1,original[0]))
                            * max(0,min(y2,original[3])-max(y1,original[1])))
            union = ((x2-x1)*(y2-y1)+(original[2]-original[0])*(original[3]-original[1])
                     - intersection)
            if union > 0 and intersection/union >= .25:
                if SCENE.get('gaussians') and not SCENE.get('waypoints'):
                    with Image.open(BytesIO(image)) as frame:
                        rgb = np.asarray(frame.convert('RGB'))
                    review = _review_visual_crop(settings, request.query, rgb, (
                        int(x1), int(y1), math.ceil(x2), math.ceil(y2)))
                    latency += review['vlm_ms']
                    confirmed = review['confirmed']
                else:
                    confirmed = True
                break
    return {'confirmed': confirmed, 'frame_sha256': frame_hash, 'detections': detections,
            'model': settings.model, 'request_id': request_id, 'vlm_ms': latency}


@app.post('/api/scene-graph/ground')
def ground_scene_graph_target(request: SceneGroundingRequest):
    """Detect a requested object in one scan-derived RGB-D frame and add it to HMSG."""
    query = request.query.strip()
    with manager.lock:
        settings = manager.settings.model_copy(deep=True)
    if not settings.api_key or (settings.provider == 'azure' and not settings.base_url):
        raise HTTPException(409, '请先配置支持图像输入的模型，才能检索 PLY 场景物体。')

    frame_path = TELEMETRY / 'camera-frame.npz'
    if not frame_path.is_file():
        raise HTTPException(503, '等待 PLY 虚拟相机的 RGB-D 帧。')
    try:
        with np.load(frame_path, allow_pickle=False) as packet:
            rgb = np.asarray(packet['rgb'], dtype=np.uint8)
            depth = np.asarray(packet['depth'], dtype=np.float32)
            robot_pose = np.asarray(packet['robot_pose'], dtype=np.float64).tolist()
            camera_offset = np.asarray(packet['camera_offset'], dtype=np.float64).tolist()
            intrinsics = np.asarray(packet['intrinsics'], dtype=np.float64).tolist()
            frame_timestamp = float(packet['timestamp'])
            frame_id = str(packet['frame_id']) if 'frame_id' in packet else str(frame_timestamp)
            optical = packet['T_world_camera'] if 'T_world_camera' in packet else None
    except (OSError, ValueError, KeyError) as exc:
        raise HTTPException(503, 'PLY 虚拟相机帧文件无效，请重启仿真。') from exc
    if (request.min_frame_timestamp is not None and frame_timestamp <= request.min_frame_timestamp):
        raise HTTPException(409, '尚未收到到点之后的新相机帧。')
    if time.time() - frame_timestamp >= 2.0:
        raise HTTPException(503, 'PLY 虚拟相机帧已过期，请等待新帧。')
    if (rgb.shape != (480, 640, 3) or depth.shape != (480, 640)
            or len(robot_pose) != 4 or len(camera_offset) != 3 or len(intrinsics) != 4):
        raise HTTPException(503, 'PLY 虚拟相机帧的尺寸或位姿无效。')
    exploration = None
    if request.exploration_goal_id:
        with EXPLORER_LOCK:
            planned = EXPLORATION_GOALS.get(request.exploration_goal_id)
        if planned is None:
            raise HTTPException(409, '这个探索目标没有有效的派发记录。')
        goal_pose = planned['navigation_goal_map']
        position_error = math.dist(robot_pose[:2], goal_pose[:2])
        yaw_error = abs(math.atan2(math.sin(robot_pose[3] - goal_pose[2]),
                                   math.cos(robot_pose[3] - goal_pose[2])))
        if position_error > .60 or yaw_error > .60:
            raise HTTPException(
                409, f'当前相机位姿与探索目标不一致（位置 {position_error:.2f} m，朝向 {yaw_error:.2f} rad）。')
        exploration = {
            key: planned[key] for key in (
                'goal_id', 'navigation_goal_map', 'estimated_new_points',
                'estimated_visible_points', 'coverage_gain', 'travel_distance_m',
                'nearest_region', 'score')
        }

    png_bytes = encode_rgb_png(rgb)
    image_data = base64.b64encode(png_bytes).decode('ascii')
    frame_sha256 = hashlib.sha256(rgb.tobytes()).hexdigest()[:20]
    view_id = SCENE_GRAPH.view_identifier(SCENE.get('id', ''), robot_pose)
    detections, model_request_id, vlm_ms = _visual_detections(settings, query, image_data)

    fx, fy, cx, cy = intrinsics
    robot_x, robot_y, robot_z, yaw = robot_pose
    offset_forward, offset_left, offset_up = camera_offset
    camera_x = robot_x + offset_forward * math.cos(yaw) - offset_left * math.sin(yaw)
    camera_y = robot_y + offset_forward * math.sin(yaw) + offset_left * math.cos(yaw)
    camera_z = robot_z + offset_up
    accepted = []
    rejected = []
    for detection in detections:
        label, confidence, bbox = detection['label'], detection['confidence'], detection['bbox']
        x1, y1, x2, y2 = bbox
        left, right = max(0, int(x1 * 640)), min(640, math.ceil(x2 * 640))
        top, bottom = max(0, int(y1 * 480)), min(480, math.ceil(y2 * 480))
        if right - left < 4 or bottom - top < 4:
            continue
        review = None
        if optical is not None and SCENE.get('gaussians') and not SCENE.get('waypoints'):
            review = _review_visual_crop(settings, query, rgb, (left, top, right, bottom))
            if not review['confirmed']:
                rejected.append({'label': label, 'bbox': [left, top, right, bottom], **review})
                continue
        hollow = review and re.search(r'圆环|环形|中空|空心|镂空|\bhollow\b|\bring\b', review['caption'], re.I)
        if optical is not None and not hollow:
            # Filled objects benefit from trimming the box. For hollow objects the rim carries the depth.
            trim_x, trim_y = (right-left)//5, (bottom-top)//5
            crop_left, crop_top = left+trim_x, top+trim_y
            crop = depth[crop_top:bottom-trim_y, crop_left:right-trim_x]
        else:
            crop_left, crop_top = left, top
            crop = depth[top:bottom, left:right]
        valid_depth = np.isfinite(crop) & (crop >= .15) & (crop <= 18.0)
        values = crop[valid_depth]
        if values.size < 12:
            continue
        near_limit = float(np.quantile(values, .2)) + .12
        rows, columns = np.where(valid_depth & (crop <= near_limit))
        if len(rows) < 6:
            continue
        pixel_x = float(np.median(columns + crop_left))
        pixel_y = float(np.median(rows + crop_top))
        distance = float(np.median(crop[rows, columns]))
        optical_right = (pixel_x - cx) * distance / fx
        optical_down = (pixel_y - cy) * distance / fy
        robot_left = -optical_right
        map_x = camera_x + math.cos(yaw) * distance - math.sin(yaw) * robot_left
        map_y = camera_y + math.sin(yaw) * distance + math.cos(yaw) * robot_left
        map_z = camera_z - optical_down
        if optical is not None:
            map_x, map_y, map_z, _ = optical @ [optical_right, optical_down, distance, 1]
        if not all(math.isfinite(value) for value in (map_x, map_y, map_z)):
            continue
        accepted.append({
            'label': label, 'confidence': confidence, 'crop_review': review,
            'position': [map_x, map_y, map_z],
            'bbox': [left, top, right, bottom],
            'pixel': [pixel_x, pixel_y], 'depth_m': distance,
        })

    clip_image_embedding = None
    clip_indexed = False
    try:
        encoded_images = [image_data]
        for item in accepted:
            left, top, right, bottom = item['bbox']
            crop_stream = BytesIO()
            Image.fromarray(np.ascontiguousarray(rgb[top:bottom, left:right])).save(
                crop_stream, format='PNG')
            encoded_images.append(base64.b64encode(crop_stream.getvalue()).decode('ascii'))
        image_embeddings = []
        for offset in range(0, len(encoded_images), 8):
            clip_payload = embed_clip_inputs(images=encoded_images[offset:offset + 8])
            batch_embeddings = (clip_payload or {}).get('image_embeddings', [])
            batch_size = min(8, len(encoded_images) - offset)
            if len(batch_embeddings) != batch_size:
                image_embeddings = []
                break
            image_embeddings.extend(batch_embeddings)
        if len(image_embeddings) == len(encoded_images):
            clip_image_embedding = image_embeddings[0]
            clip_indexed = True
            for item, embedding in zip(accepted, image_embeddings[1:]):
                item['clip_embedding'] = embedding
                item['embedding_model_id'] = SCENE_GRAPH.embedding_model_id
    except (OSError, ValueError, TypeError):
        clip_image_embedding = None
        clip_indexed = False

    if request.task_id:
        with manager.lock:
            if request.task_id != manager.active:
                raise HTTPException(409, '任务已取消或被替换，丢弃迟到的视觉结果。')
    counts = {}
    for item in accepted:
        counts[item['label']] = counts.get(item['label'], 0) + 1
    label_indices = {}
    registered = []
    registered_ids = set()
    view_dir = RUNTIME / 'memory' / 'views'
    try:
        view_dir.mkdir(parents=True, exist_ok=True)
        image_path = view_dir / f'{frame_sha256}.png'
        if not image_path.exists():
            temporary_image = image_path.with_suffix('.tmp')
            temporary_image.write_bytes(png_bytes)
            temporary_image.replace(image_path)
    except OSError as exc:
        raise HTTPException(503, '无法持久保存 HMSG 视角图像。') from exc
    frame_image = f'memory/views/{image_path.name}'
    with SCENE_GRAPH._lock:
        SCENE_GRAPH.add_view_observation(
            robot_pose_map=robot_pose, timestamp=frame_timestamp,
            frame_sha256=frame_sha256, frame_image=frame_image,
            query=query, view_id=view_id, clip_embedding=clip_image_embedding,
            exploration=exploration, persist=False)
        for item in accepted:
            label_indices[item['label']] = label_indices.get(item['label'], 0) + 1
            name = (f"{item['label']} {label_indices[item['label']]}"
                    if counts[item['label']] > 1 else item['label'])
            association = SCENE_GRAPH.find_object_association(
                category=item['label'], position=item['position'],
                clip_embedding=item.get('clip_embedding'))
            identity = association['object']['id'] if association else hashlib.sha1(
                (item['label'] + ':' + ','.join(f'{value:.1f}' for value in item['position'])).encode()
            ).hexdigest()[:12]
            try:
                SCENE_GRAPH.add_detected_object(
                    object_id=identity, name=name, category=item['label'],
                    position=item['position'], aliases=[query], confidence=item['confidence'],
                    evidence={
                        'query': query,
                        'frame_timestamp': frame_timestamp,
                        'frame_id': frame_id,
                        'model': settings.model,
                        'request_id': model_request_id,
                        'bbox': item['bbox'],
                        'pixel': item['pixel'],
                        'depth_m': item['depth_m'],
                        'robot_pose_map': robot_pose,
                        'viewpoint_map': [robot_x, robot_y, robot_z],
                        'frame_sha256': frame_sha256,
                        'frame_image': frame_image,
                        'view_id': view_id,
                        'source': 'flyfield-scanner.ply virtual RGB-D',
                        'association_method': (association or {}).get('method'),
                        'association_score': (association or {}).get('score'),
                        'association_distance_m': (association or {}).get('distance_m'),
                        'clip_embedding': item.get('clip_embedding'),
                        'embedding_model_id': item.get('embedding_model_id'),
                    }, persist=False)
                registered.append(item['label'])
                registered_ids.add(identity)
            except ValueError:
                continue
            except OSError as exc:
                raise HTTPException(503, '无法持久保存 HMSG 目标记忆。') from exc
        try:
            SCENE_GRAPH._persist_dynamic_objects()
        except OSError as exc:
            raise HTTPException(503, '无法持久保存 HMSG 视角与目标记忆。') from exc
        searched = SCENE_GRAPH.search(query)
    # A grounding call reports only objects observed in this frame. Historical
    # HMSG entries are returned separately so they cannot masquerade as detections.
    fresh_matches = [match for match in searched['matches']
                     if match.get('object_id') in registered_ids]
    remembered_matches = [match for match in searched['matches']
                          if match.get('object_id') not in registered_ids]
    searched['matches'] = fresh_matches
    searched['ambiguous'] = len(fresh_matches) > 1
    searched['remembered_matches'] = remembered_matches
    searched['grounding'] = {
        'frame_timestamp': frame_timestamp, 'frame_id': frame_id,
        'frame_sha256': frame_sha256, 'frame_image': frame_image,
        'robot_pose_map': robot_pose, 'model': settings.model,
        'request_id': model_request_id,
        'vlm_ms': vlm_ms, 'rejected_detections': rejected,
        'detections': [{k: v for k, v in item.items() if k != 'clip_embedding'} for item in accepted],
        'detections_projected': len(registered),
        'registered_objects': registered,
        'memory_persisted': bool(SCENE_GRAPH.memory_path),
        'view_id': view_id,
        'clip_indexed': clip_indexed,
        'embedding_model_id': SCENE_GRAPH.embedding_model_id if clip_indexed else None,
        'source': 'flyfield-scanner.ply virtual RGB-D + configured VLM',
        'exploration': exploration,
    }
    return searched


@app.post('/api/semantic-nav')
def semantic_navigation(request: SemanticNavigation):
    """Resolve a graph object to a reachable map pose and hand it to Nav2."""
    if request.target_id != SEMANTIC_TARGET_PREFIX + request.object_id:
        raise HTTPException(422, '场景图目标 ID 与物体 ID 不匹配。')
    target = SCENE_GRAPH.get_object(request.object_id)
    if target is None:
        raise HTTPException(404, '场景图中不存在这个物体。')
    state = read_json(TELEMETRY / 'state.json', {})
    if time.time() - state.get('timestamp', 0) > 5 or not state.get('nav_ready'):
        raise HTTPException(503, '仿真导航尚未就绪。')
    if state.get('target'):
        raise HTTPException(409, '机器人正在执行其他导航目标。')
    pose = state.get('world_pose') or state.get('pose') or {}
    try:
        observed = read_json(TELEMETRY / 'map.json', {}) if state.get('geometry_mode') == 'online_unknown' else None
        resolved = SCENE_GRAPH.resolve_nav_goal(request.object_id, [pose['x'], pose['y']], observed_map=observed)
    except (KeyError, TypeError, ValueError) as exc:
        raise HTTPException(422, str(exc))
    TELEMETRY.mkdir(parents=True, exist_ok=True)
    command_path = TELEMETRY / 'semantic_goal_command.json'
    ack_path = TELEMETRY / 'semantic_goal_ack.json'
    nonce = uuid.uuid4().hex
    try:
        ack_path.unlink(missing_ok=True)
        save_json(command_path, {
            'request_id': nonce,
            'target_id': request.target_id,
            'semantic_target': resolved,
            'navigation_goal_map': resolved['navigation_goal_map'],
        })
    except OSError as exc:
        raise HTTPException(503, '无法向仿真导航适配器提交场景目标。') from exc
    deadline = time.monotonic() + 8.0
    while time.monotonic() < deadline:
        ack = read_json(ack_path, {})
        if ack.get('request_id') == nonce:
            if ack.get('status') != 'accepted':
                raise HTTPException(503, ack.get('reason') or 'Nav2 拒绝了场景目标。')
            return {'accepted': True, 'target_id': request.target_id, **resolved}
        time.sleep(.1)
    raise HTTPException(503, '仿真导航适配器未确认场景目标。')
