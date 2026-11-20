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

from fastapi import HTTPException, WebSocket, WebSocketDisconnect
from scene import SCENE
from hmsg_scene_graph import HMSGSceneGraph, SEMANTIC_TARGET_PREFIX
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
import requests
import numpy as np
from PIL import Image
from image_codec import encode_rgb_png
from agent_memory import append_episode
from active_explorer import PLYPerceptualExplorer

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
                fallback = ('无法生成有效任务，请使用机器人11和点位1–4，或检查模型返回的计划。'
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


@app.get('/api/sim/camera')
def sim_camera():
    path = TELEMETRY / 'camera-rgb.png'
    camera = read_json(TELEMETRY / 'camera-state.json', {})
    if not path.is_file() or time.time() - camera.get('timestamp', 0) >= 2.0:
        raise HTTPException(503, 'PLY 虚拟相机画面尚不可用。')
    return FileResponse(path, media_type='image/png', headers={'Cache-Control': 'no-store'})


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
    except (OSError, ValueError, KeyError) as exc:
        raise HTTPException(503, 'PLY 虚拟相机帧文件无效，请重启仿真。') from exc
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
    prompt = (
        '你是机器人视觉目标定位模块。只检查图像中实际可见、与用户目标匹配的物体。'
        '图像由稀疏扫描点云投影而来；看不清、被遮挡或无法确认时必须返回空 detections，不能猜测。'
        '必须同时满足用户描述中的位置和关系限定；画面无法证明“前台”等限定时不要忽略限定去返回其他同类物体。'
        '最多返回 5 个实例。只输出 JSON，不要 Markdown，格式为：'
        '{"detections":[{"label":"简短物体名","bbox":[x1,y1,x2,y2],"confidence":0.0}]}'
        'bbox 是相对于图像宽高归一化到 0 到 1 的左上角和右下角坐标；confidence 必须在 0 到 1。'
    )
    messages = [
        {'role': 'system', 'content': prompt},
        {'role': 'user', 'content': [
            {'type': 'text', 'text': '要找的目标：' + query},
            {'type': 'image_url', 'image_url': {
                'url': 'data:image/png;base64,' + image_data, 'detail': 'high',
            }},
        ]},
    ]
    headers = {'Content-Type': 'application/json'}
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
    try:
        response = requests.post(url, headers=headers, json=payload, timeout=(5, 45))
        response.raise_for_status()
        response_data = response.json()
        content = response_data['choices'][0]['message']['content']
    except (requests.RequestException, ValueError, KeyError, IndexError, TypeError) as exc:
        status = getattr(getattr(exc, 'response', None), 'status_code', None)
        suffix = f'（HTTP {status}）' if status else ''
        raise HTTPException(502, '视觉模型请求失败或不支持图像输入' + suffix + '。') from exc
    if isinstance(content, list):
        content = ''.join(part.get('text', '') for part in content if isinstance(part, dict))
    if not isinstance(content, str):
        raise HTTPException(502, '视觉模型没有返回可解析的目标结果。')
    content = content.strip()
    fenced = re.fullmatch(r'```(?:json)?\s*(.*?)\s*```', content, flags=re.DOTALL | re.IGNORECASE)
    if fenced:
        content = fenced.group(1)
    start, end = content.find('{'), content.rfind('}')
    try:
        result = json.loads(content[start:end + 1]) if start >= 0 and end > start else {}
    except ValueError as exc:
        raise HTTPException(502, '视觉模型返回了无效 JSON，未登记任何场景目标。') from exc
    detections = result.get('detections') if isinstance(result, dict) else None
    if not isinstance(detections, list):
        raise HTTPException(502, '视觉模型结果缺少 detections 列表，未登记任何场景目标。')

    fx, fy, cx, cy = intrinsics
    robot_x, robot_y, robot_z, yaw = robot_pose
    offset_forward, offset_left, offset_up = camera_offset
    camera_x = robot_x + offset_forward * math.cos(yaw) - offset_left * math.sin(yaw)
    camera_y = robot_y + offset_forward * math.sin(yaw) + offset_left * math.cos(yaw)
    camera_z = robot_z + offset_up
    accepted = []
    for detection in detections[:5]:
        if not isinstance(detection, dict):
            continue
        try:
            label = str(detection.get('label', '')).strip()[:80]
            bbox = [float(value) for value in detection['bbox']]
            confidence = float(detection['confidence'])
        except (KeyError, TypeError, ValueError):
            continue
        if (not label or len(bbox) != 4 or not all(math.isfinite(v) and 0 <= v <= 1 for v in bbox)
                or not math.isfinite(confidence) or confidence < .55 or confidence > 1):
            continue
        x1, y1, x2, y2 = bbox
        left, right = max(0, int(x1 * 640)), min(640, math.ceil(x2 * 640))
        top, bottom = max(0, int(y1 * 480)), min(480, math.ceil(y2 * 480))
        if right - left < 4 or bottom - top < 4:
            continue
        crop = depth[top:bottom, left:right]
        valid_depth = np.isfinite(crop) & (crop >= .15) & (crop <= 18.0)
        values = crop[valid_depth]
        if values.size < 12:
            continue
        near_limit = float(np.quantile(values, .2)) + .12
        rows, columns = np.where(valid_depth & (crop <= near_limit))
        if len(rows) < 6:
            continue
        pixel_x = float(np.median(columns + left))
        pixel_y = float(np.median(rows + top))
        distance = float(np.median(crop[rows, columns]))
        optical_right = (pixel_x - cx) * distance / fx
        optical_down = (pixel_y - cy) * distance / fy
        robot_left = -optical_right
        map_x = camera_x + math.cos(yaw) * distance - math.sin(yaw) * robot_left
        map_y = camera_y + math.sin(yaw) * distance + math.cos(yaw) * robot_left
        map_z = camera_z - optical_down
        if not all(math.isfinite(value) for value in (map_x, map_y, map_z)):
            continue
        accepted.append({
            'label': label, 'confidence': confidence,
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
        'frame_timestamp': frame_timestamp,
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
        resolved = SCENE_GRAPH.resolve_nav_goal(request.object_id, [pose['x'], pose['y']])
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
