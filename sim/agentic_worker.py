#!/usr/bin/env python3
"""Run the existing AgentOS planner/executor and publish atomic UI snapshots."""
import argparse
import json
import math
import os
from pathlib import Path
import sys
import time
import uuid

import requests

from planner_client import PlannerClient
from scene import SCENE
from hmsg_scene_graph import HMSGSceneGraph, SEMANTIC_TARGET_PREFIX
from agent_memory import recent_episodes

OBJECT_POSITION_TOLERANCE_M = .45
MAX_ARRIVAL_TARGET_DISTANCE_M = 2.35

try:
    CLIP_FAST_MATCH_MIN_SCORE = float(os.getenv('CLIP_FAST_MATCH_MIN_SCORE', '0.20'))
except ValueError:
    CLIP_FAST_MATCH_MIN_SCORE = 0.20
try:
    ACTIVE_EXPLORATION_MAX_GOALS = max(1, min(8, int(os.getenv('ACTIVE_EXPLORATION_MAX_GOALS', '4'))))
except ValueError:
    ACTIVE_EXPLORATION_MAX_GOALS = 4


def _repo_root() -> Path:
    """Resolve the repo checkout without assuming a fixed home directory."""
    configured = os.environ.get('HOLOAGENT_ROOT')
    if configured:
        return Path(configured)
    checkout = Path(__file__).resolve().parent.parent
    if (checkout / 'agentic_robot').is_dir():
        return checkout
    return Path('/home/hj/hj/HoloAgent')


def atomic_json(path, data):
    temp = path.with_suffix('.tmp')
    temp.write_text(json.dumps(data, ensure_ascii=False), encoding='utf-8')
    temp.replace(path)


def redact(text):
    for name in ('OPENAI_API_KEY', 'AZURE_OPENAI_API_KEY'):
        secret = os.getenv(name)
        if secret:
            text = text.replace(secret, '<REDACTED>')
    return text


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--instruction', required=True)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    snapshot = args.output / 'snapshot.json'
    atomic_json(snapshot, {'status': 'planning', 'nodes': [], 'events': []})
    try:
        root = _repo_root()
        sys.path.insert(0, str(root / 'agentic_robot/agentOS/sandbox_test'))
        from long_horizon_text_runner import LongHorizonTextRunner

        class WebRunner(LongHorizonTextRunner):
            def __init__(self, *args, **kwargs):
                super().__init__(*args, **kwargs)
                runtime_root = Path(os.environ.get(
                    'AGENTIC_RUNTIME_DIR', str(Path(self.output_root).parent)))
                self.scene_graph = HMSGSceneGraph(
                    SCENE, memory_path=runtime_root / 'memory' / 'hmsg.json')
                self.recent_task_memory = recent_episodes(runtime_root, limit=4)
                self.object_goals = bool(SCENE.get('gaussians')) and not SCENE.get('waypoints')
                if self.object_goals:
                    self.supported_navigation_targets.clear()
                self.semantic_result = None
                self.semantic_by_target = {}
                self.semantic_intent = False
                self.semantic_query = ''
                self.semantic_verification = None
                self.semantic_recovery_attempts = 0
                self.requested_exploration_waypoint = None
                self.clip_suggested_waypoint = None
                self.scene_waypoint = None
                self.clarification_path = Path(self.output_root) / 'clarification.json'
                self.recovery_context = None
                self.approach_observations = []
                self.semantic_nav_goal = None

            @staticmethod
            def _is_semantic_intent(instruction):
                lowered = instruction.casefold()
                return any(verb in lowered for verb in ('找', '寻找', '搜寻', '定位', '在哪', '在哪里', 'find', 'locate', 'look for', 'search for'))

            def _request_clarification(self, prompt):
                request_id = uuid.uuid4().hex
                self.clarification_path.unlink(missing_ok=True)
                self.monitor['clarification'] = {
                    'request_id': request_id,
                    'prompt': prompt,
                }
                self._append_event('user_clarification_requested', {
                    'request_id': request_id, 'prompt': prompt,
                })
                self._update_monitor(status='waiting_for_clarification')
                deadline = time.monotonic() + 600
                while time.monotonic() < deadline:
                    try:
                        response = json.loads(self.clarification_path.read_text(encoding='utf-8'))
                    except (OSError, ValueError):
                        response = {}
                    if response.get('request_id') == request_id:
                        self.clarification_path.unlink(missing_ok=True)
                        answer = str(response.get('answer', '')).strip()
                        if answer:
                            regions = self.scene_graph.find_waypoints(answer)
                            self.requested_exploration_waypoint = (
                                regions[0]['target_id'] if len(regions) == 1 else None)
                            self.monitor.pop('clarification', None)
                            self._append_event('user_clarification_received', {
                                'request_id': request_id, 'answer': answer,
                                'search_region': self.requested_exploration_waypoint,
                            })
                            self._update_monitor(status='planning')
                            return answer
                    time.sleep(.2)
                raise RuntimeError('等待用户补充说明超时，任务已停止。')

            def _request_visual_grounding(self, query, exploration_goal_id=None, min_frame_timestamp=None):
                try:
                    payload = {'query': query}
                    if self.object_goals:
                        payload['task_id'] = str(Path(self.output_root).name)
                    if min_frame_timestamp is not None:
                        payload['min_frame_timestamp'] = min_frame_timestamp
                    if exploration_goal_id:
                        payload['exploration_goal_id'] = exploration_goal_id
                    response = requests.post(
                        f'{self.control_center_url}/api/scene-graph/ground',
                        json=payload, timeout=50)
                    if not response.ok:
                        try:
                            detail = response.json().get('detail', '视觉检索服务暂不可用。')
                        except (ValueError, AttributeError):
                            detail = '视觉检索服务暂不可用。'
                        self._append_event('visual_grounding_failed', {
                            'query': query, 'reason': str(detail),
                        })
                        return None, str(detail)
                    result = response.json()
                    grounding = result.get('grounding') or {}
                    matches = [m for m in result.get('matches', []) if m.get('kind') != 'waypoint']
                    self._append_event('visual_grounding_completed', {
                        'query': query,
                        'detections_projected': grounding.get('detections_projected', 0),
                        'matches': [m.get('name') for m in matches],
                        'remembered_candidates': [m.get('name') for m in result.get('remembered_matches', [])],
                        'source': grounding.get('source'),
                        'frame_id': grounding.get('frame_id'),
                        'frame_sha256': grounding.get('frame_sha256'),
                        'frame_image': grounding.get('frame_image'),
                        'frame_timestamp': grounding.get('frame_timestamp'),
                        'robot_pose_map': grounding.get('robot_pose_map'),
                        'detections': grounding.get('detections'),
                        'rejected_detections': grounding.get('rejected_detections'),
                        'model': grounding.get('model'),
                        'request_id': grounding.get('request_id'),
                        'vlm_ms': grounding.get('vlm_ms'),
                        'exploration_goal_id': exploration_goal_id,
                    })
                    return result, None
                except (requests.RequestException, ValueError) as exc:
                    reason = f'视觉检索服务连接失败：{type(exc).__name__}'
                    self._append_event('visual_grounding_failed', {'query': query, 'reason': reason})
                    return None, reason

            def _request_fast_retrieval(self, query):
                """Run CLIP over durable HMSG features before slower visual search."""
                try:
                    response = requests.post(
                        f'{self.control_center_url}/api/scene-graph/fast-retrieve',
                        json={'query': query, 'top_k': 5}, timeout=12)
                    if not response.ok:
                        reason = f'HTTP {response.status_code}'
                        try:
                            error = response.json()
                            if isinstance(error, dict) and isinstance(error.get('detail'), str):
                                reason = error['detail']
                        except ValueError:
                            pass
                        self._append_event('clip_fast_retrieval_unavailable', {
                            'query': query, 'reason': reason,
                        })
                        return None
                    result = response.json()
                    views = result.get('view_matches') or []
                    if (views and views[0].get('nearest_region')
                            and float(views[0].get('clip_similarity', -1))
                            >= CLIP_FAST_MATCH_MIN_SCORE):
                        self.clip_suggested_waypoint = views[0]['nearest_region']
                    self._append_event('clip_fast_retrieval_completed', {
                        'query': query,
                        'object_candidates': [
                            {'object_id': item.get('object_id'), 'score': item.get('clip_similarity')}
                            for item in result.get('object_matches', [])],
                        'view_candidates': [
                            {'view_id': item.get('id'), 'region': item.get('nearest_region'),
                             'score': item.get('clip_similarity')}
                            for item in views],
                    })
                    return result
                except (requests.RequestException, ValueError) as exc:
                    self._append_event('clip_fast_retrieval_unavailable', {
                        'query': query, 'reason': f'CLIP 快速检索不可用：{type(exc).__name__}',
                    })
                    return None

            @staticmethod
            def _read_camera_state():
                path = Path(os.environ.get('SIM_TELEMETRY_DIR', str(Path.home() / 'sim-telemetry'))) / 'camera-state.json'
                try:
                    return json.loads(path.read_text(encoding='utf-8'))
                except (OSError, ValueError):
                    return {}

            @staticmethod
            def _same_semantic_object(candidate, expected):
                if candidate.get('object_id') and candidate['object_id'] == expected.get('object_id'):
                    return True
                observed = str(candidate.get('category', '')).casefold()
                remembered = str(expected.get('category', '')).casefold()
                if not (observed and remembered
                        and (observed == remembered or observed in remembered or remembered in observed)):
                    return False
                try:
                    return math.dist(candidate['center_map'][:2], expected['center_map'][:2]) <= .35
                except (KeyError, TypeError, ValueError):
                    return False

            @staticmethod
            def _same_located_object(candidate, expected):
                if not WebRunner._same_semantic_object(candidate, expected):
                    return False
                try:
                    actual = candidate.get('latest_center_map') or candidate['center_map']
                    reference = expected.get('latest_center_map') or expected['center_map']
                    return (len(actual) >= 2 and len(reference) >= 2
                            and math.dist(actual[:2], reference[:2]) <= OBJECT_POSITION_TOLERANCE_M)
                except (KeyError, TypeError, ValueError):
                    return False

            def _scan_additional_views(self, query, result, expected=None, max_turns=3):
                """Rotate in place through the remaining headings and re-ground each fresh frame."""
                grounding = result.get('grounding') or {}
                view_ids = ([str(grounding['view_id'])] if grounding.get('view_id') else [])
                grounding['view_ids_checked'] = view_ids[:]
                same_object = self._same_located_object if self.object_goals else self._same_semantic_object
                current_matches = [m for m in result.get('matches', []) if m.get('kind') != 'waypoint']
                current_target_seen = (expected is None or any(
                    same_object(match, expected) for match in current_matches))
                if grounding.get('detections_projected', 0) > 0 and current_target_seen:
                    grounding['views_checked'] = 1
                    return result
                self._append_event('active_view_search_started', {
                    'query': query, 'initial_yaw': (self._read_camera_state().get('robot_pose') or {}).get('yaw'),
                    'strategy': f'up to {max_turns} 90-degree in-place Nav2 turns',
                })
                checked = 1
                for turn_index in range(1, max_turns + 1):
                    before = self._read_camera_state()
                    robot_pose = before.get('robot_pose') or {}
                    current_yaw = robot_pose.get('yaw')
                    before_timestamp = before.get('timestamp', 0)
                    if current_yaw is None:
                        result['grounding_error'] = '无法读取当前相机位姿，已停止环视。'
                        return result
                    target_yaw = math.atan2(math.sin(float(current_yaw) + math.pi / 2),
                                            math.cos(float(current_yaw) + math.pi / 2))
                    try:
                        reset = requests.post(f'{self.control_center_url}/reset_reached',
                                              json={'robot_ids': [11]}, timeout=4)
                        reset.raise_for_status()
                        turn = requests.post(f'{self.robot_urls[11]}/api/relative_nav',
                                             json={'cmd': '0,0,90'}, timeout=5)
                        turn.raise_for_status()
                        if turn.json().get('success') is False:
                            raise RuntimeError('机器人桥接拒绝了原地转向。')
                    except (requests.RequestException, ValueError, RuntimeError) as exc:
                        result['grounding_error'] = f'环视转向请求失败：{type(exc).__name__}'
                        self._append_event('active_view_search_failed', {
                            'query': query, 'turn': turn_index, 'reason': result['grounding_error'],
                        })
                        return result

                    reached = False
                    deadline = time.monotonic() + 60
                    while time.monotonic() < deadline:
                        try:
                            response = requests.get(
                                f'{self.control_center_url}/robot_reached/11',
                                params={'target': 'relative_nav'}, timeout=3)
                            if response.ok and response.json().get('reached'):
                                reached = True
                                break
                        except (requests.RequestException, ValueError):
                            pass
                        time.sleep(.5)
                    if not reached:
                        try:
                            requests.post(f'{self.robot_urls[11]}/api/navigation/stop', timeout=4)
                        except requests.RequestException:
                            pass
                        result['grounding_error'] = '等待环视转向完成超时。'
                        self._append_event('active_view_search_failed', {
                            'query': query, 'turn': turn_index, 'reason': result['grounding_error'],
                        })
                        return result

                    frame_ready = False
                    frame_deadline = time.monotonic() + 5
                    while time.monotonic() < frame_deadline:
                        after = self._read_camera_state()
                        pose = after.get('robot_pose') or {}
                        yaw = pose.get('yaw')
                        if (after.get('timestamp', 0) > before_timestamp and yaw is not None
                                and abs(math.atan2(math.sin(float(yaw) - target_yaw),
                                                   math.cos(float(yaw) - target_yaw))) < .35):
                            frame_ready = True
                            break
                        time.sleep(.1)
                    if not frame_ready:
                        result['grounding_error'] = '转向后没有收到匹配的新相机帧。'
                        self._append_event('active_view_search_failed', {
                            'query': query, 'turn': turn_index, 'reason': result['grounding_error'],
                        })
                        return result

                    next_result, error = self._request_visual_grounding(query)
                    if error:
                        result['grounding_error'] = error
                        return result
                    result = next_result
                    checked += 1
                    next_grounding = result.setdefault('grounding', {})
                    next_view_id = next_grounding.get('view_id')
                    if next_view_id and str(next_view_id) not in view_ids:
                        view_ids.append(str(next_view_id))
                    next_grounding['view_ids_checked'] = view_ids[-4:]
                    next_grounding['views_checked'] = checked
                    object_matches = [m for m in result.get('matches', []) if m.get('kind') != 'waypoint']
                    found = (object_matches if expected is None else
                             [m for m in object_matches if same_object(m, expected)])
                    if found:
                        self._append_event('active_view_search_target_found', {
                            'query': query, 'view': checked,
                            'matches': [m.get('name') for m in found],
                        })
                        if expected is not None:
                            result['matches'] = found
                        return result
                self._append_event('active_view_search_finished', {
                    'query': query, 'views_checked': checked, 'target_found': False,
                })
                return result

            def _record_semantic_verification(self, expected, verified, result, reason=''):
                """Persist a post-navigation visual check against the HMSG target node."""
                if expected.get('source') not in {'virtual_rgbd_vlm', 'persistent_hmsg_memory'}:
                    return False
                grounding = result.get('grounding') or {}
                view_ids = grounding.get('view_ids_checked') or [grounding.get('view_id')]
                view_ids = [str(view_id) for view_id in view_ids if view_id]
                if not view_ids:
                    self._append_event('scene_memory_verification_update_failed', {
                        'object_id': expected.get('object_id'),
                        'reason': '复核结果没有可关联的相机视角。',
                    })
                    return False
                try:
                    response = requests.post(
                        f'{self.control_center_url}/api/scene-graph/verification',
                        json={
                            'object_id': expected.get('object_id'),
                            'verified': bool(verified), 'view_ids': view_ids[-4:],
                            'query': str(self.semantic_query or expected.get('category')
                                         or expected.get('name', '')).strip()[:500],
                            'reason': reason,
                        }, timeout=5)
                    if not response.ok:
                        raise RuntimeError(f'HTTP {response.status_code}')
                    self._append_event(
                        'scene_memory_object_verified' if verified else 'scene_memory_object_not_found',
                        {'object_id': expected.get('object_id'), 'view_ids': view_ids[-4:],
                         'query': self.semantic_query, 'reason': reason})
                    return True
                except (requests.RequestException, RuntimeError, ValueError) as exc:
                    self._append_event('scene_memory_verification_update_failed', {
                        'object_id': expected.get('object_id'),
                        'reason': f'复核状态写入失败：{type(exc).__name__}',
                    })
                    return False

            def _record_user_correction(self, answer):
                verification = self.semantic_verification or {}
                object_id = verification.get('object_id')
                if not object_id:
                    return False
                try:
                    response = requests.post(
                        f'{self.control_center_url}/api/scene-graph/correction',
                        json={
                            'object_id': object_id,
                            'waypoint_id': self.requested_exploration_waypoint,
                            'note': answer,
                        }, timeout=5)
                    if not response.ok:
                        raise RuntimeError(f'HTTP {response.status_code}')
                    payload = response.json()
                    if payload.get('visual_confirmation') is not False:
                        raise RuntimeError('纠正接口未明确区分文本证据与视觉确认')
                    self._append_event('scene_memory_user_correction_recorded', {
                        'object_id': object_id,
                        'waypoint_id': self.requested_exploration_waypoint,
                        'visual_confirmation': False,
                    })
                    return True
                except (requests.RequestException, RuntimeError, ValueError) as exc:
                    self._append_event('scene_memory_user_correction_failed', {
                        'object_id': object_id, 'reason': f'用户纠正写入失败：{type(exc).__name__}',
                    })
                    return False

            def _active_explore(self, query, result):
                """Select reachable observation poses and resume the current query."""
                if not result.get('grounding'):
                    return result
                excluded = []
                checked = []
                preferred = [waypoint for waypoint in (
                    self.requested_exploration_waypoint, self.clip_suggested_waypoint)
                    if waypoint]
                self._append_event('active_exploration_started', {
                    'query': query, 'requested_region': self.requested_exploration_waypoint,
                    'clip_suggested_region': self.clip_suggested_waypoint,
                    'geometry_mode': os.getenv('SIM_GEOMETRY_MODE', 'prebuilt_geometry'),
                    'strategy': ('observed lidar frontier'
                                 if os.getenv('SIM_GEOMETRY_MODE') == 'online_unknown'
                                 else 'prebuilt geometry and PLY coverage gain'),
                    'max_goals': ACTIVE_EXPLORATION_MAX_GOALS,
                })
                for attempt in range(ACTIVE_EXPLORATION_MAX_GOALS):
                    try:
                        response = requests.post(
                            f'{self.control_center_url}/api/scene-graph/explore',
                            json={
                                'preferred_waypoints': preferred,
                                'excluded_goal_ids': excluded,
                                'max_candidates': 5,
                            }, timeout=40)
                        if not response.ok:
                            detail = response.json().get('detail', '信息增益探索规划失败。')
                            raise RuntimeError(str(detail))
                        exploration = response.json()
                    except (requests.RequestException, ValueError, RuntimeError) as exc:
                        reason = f'信息增益探索请求失败：{exc}'
                        result['grounding_error'] = reason[:800]
                        self._append_event('active_exploration_failed', {
                            'query': query, 'reason': result['grounding_error'],
                        })
                        break
                    if not exploration.get('accepted'):
                        self._append_event('active_exploration_coverage_exhausted', {
                            'query': query, 'reason': exploration.get('reason'),
                            'coverage': exploration.get('coverage'),
                        })
                        break
                    goal = exploration['goal']
                    goal_id = goal['goal_id']
                    self._append_event('active_exploration_waypoint_started', {
                        'query': query, 'target': goal_id,
                        'center_map': goal['navigation_goal_map'],
                        'estimated_new_points': goal['estimated_new_points'],
                        'estimated_visible_points': goal['estimated_visible_points'],
                        'coverage_gain': goal['coverage_gain'],
                        'travel_distance_m': goal['travel_distance_m'],
                        'nearest_region': goal.get('nearest_region'),
                        'coverage': exploration.get('coverage'),
                    })
                    started_at = float(exploration.get('submitted_at', time.time())) - .05
                    reached = False
                    failure_reason = None
                    deadline = time.monotonic() + self._NAV_WAIT_TIMEOUT_SEC
                    while time.monotonic() < deadline:
                        try:
                            state_path = Path(os.environ.get(
                                'SIM_TELEMETRY_DIR', str(Path.home() / 'sim-telemetry'))) / 'state.json'
                            state = json.loads(state_path.read_text(encoding='utf-8'))
                            nav_result = state.get('last_result') or {}
                            if (nav_result.get('target') == goal_id
                                    and nav_result.get('timestamp', 0) >= started_at):
                                if nav_result.get('status') == 4:
                                    reached = True
                                else:
                                    failure_reason = f"Nav2 探索导航终止，状态 {nav_result.get('status')}。"
                                break
                        except (OSError, ValueError, TypeError):
                            pass
                        time.sleep(.5)
                    if not reached:
                        excluded.append(goal_id)
                        reason = failure_reason or '等待探索导航到达超时。'
                        self._append_event('active_exploration_waypoint_failed', {
                            'query': query, 'target': goal_id,
                            'reason': reason, 'excluded_from_replanning': True,
                        })
                        if failure_reason is None:
                            stopped = self._post_json(
                                f'{self.robot_urls[11]}/api/navigation/stop')
                            cancel_deadline = time.monotonic() + 8.0
                            while stopped and time.monotonic() < cancel_deadline:
                                try:
                                    state_path = Path(os.environ.get(
                                        'SIM_TELEMETRY_DIR', str(Path.home() / 'sim-telemetry'))) / 'state.json'
                                    state = json.loads(state_path.read_text(encoding='utf-8'))
                                    if state.get('target') != goal_id:
                                        break
                                except (OSError, ValueError):
                                    pass
                                time.sleep(.1)
                            else:
                                if stopped:
                                    stopped = False
                            if not stopped:
                                result['grounding_error'] = '探索导航超时，且无法确认旧目标已取消；已停止后续探索。'
                                self._append_event('active_exploration_failed', {
                                    'query': query, 'target': goal_id,
                                    'reason': result['grounding_error'],
                                })
                                return result
                            self._append_event('active_exploration_goal_cancelled', {
                                'query': query, 'target': goal_id,
                            })
                        continue

                    arrival_timestamp = self._read_camera_state().get('timestamp', 0)
                    frame_deadline = time.monotonic() + 5.0
                    while time.monotonic() < frame_deadline:
                        after = self._read_camera_state()
                        if after.get('timestamp', 0) > arrival_timestamp:
                            break
                        time.sleep(.1)
                    else:
                        excluded.append(goal_id)
                        self._append_event('active_exploration_waypoint_failed', {
                            'query': query, 'target': goal_id,
                            'reason': '到达探索位姿后没有收到新相机帧。',
                        })
                        continue

                    grounded, error = self._request_visual_grounding(
                        query, exploration_goal_id=goal_id)
                    if error:
                        self._append_event('active_exploration_grounding_retry', {
                            'query': query, 'target': goal_id, 'reason': error,
                        })
                        time.sleep(.4)
                        if self.object_goals and '当前相机位姿与探索目标不一致' in error:
                            self._append_event('exploration_actual_pose_observed', {
                                'query': query, 'target': goal_id,
                                'camera_pose': self._read_camera_state().get('robot_pose'),
                            })
                            grounded, error = self._request_visual_grounding(query)
                        else:
                            grounded, error = self._request_visual_grounding(
                                query, exploration_goal_id=goal_id)
                    if error:
                        result['grounding_error'] = error
                        return result
                    checked.append(goal_id)
                    grounded.setdefault('grounding', {})['exploration_goals_checked'] = checked[:]
                    object_matches = [m for m in grounded.get('matches', [])
                                      if m.get('kind') != 'waypoint']
                    if object_matches:
                        self._append_event('active_exploration_target_found', {
                            'query': query, 'target': goal_id,
                            'name': object_matches[0].get('name'),
                            'goals_checked': checked,
                            'observed_view_id': (grounded.get('grounding') or {}).get('view_id'),
                        })
                        return grounded
                    result = grounded
                    self._append_event('active_exploration_view_recorded', {
                        'query': query, 'target': goal_id,
                        'view_id': (grounded.get('grounding') or {}).get('view_id'),
                        'target_found': False,
                    })
                self._append_event('active_exploration_finished', {
                    'query': query, 'goals_checked': checked,
                    'excluded_goals': excluded, 'target_found': False,
                })
                return result

            def _resolve_semantic_instruction(self, instruction):
                self.semantic_intent = False
                self.scene_waypoint = None
                self.clip_suggested_waypoint = None
                for attempt in range(3):
                    grounding_attempted = False
                    result = self.scene_graph.search(instruction)
                    matches = result['matches']
                    remembered_matches = [match for match in matches
                                          if match.get('source') == 'virtual_rgbd_vlm']
                    for match in remembered_matches:
                        match['source'] = 'persistent_hmsg_memory'
                        match['requires_visual_verification'] = True
                    stale_search_matches = [match for match in remembered_matches
                                            if (match.get('verification') or {}).get('status')
                                            == 'not_found_at_last_known_pose']
                    if stale_search_matches:
                        stale_ids = {match['object_id'] for match in stale_search_matches}
                        matches = [match for match in matches
                                   if match.get('object_id') not in stale_ids]
                        result['matches'] = matches
                        result['stale_memory_candidates'] = stale_search_matches
                    object_matches = [match for match in matches if match.get('kind') != 'waypoint']
                    waypoint_matches = [match for match in matches if match.get('kind') == 'waypoint']
                    self.semantic_intent = self._is_semantic_intent(instruction) or bool(object_matches)
                    if self.semantic_intent and not object_matches and not grounding_attempted:
                        grounding_attempted = True
                        fast = self._request_fast_retrieval(instruction)
                        fast_candidates = []
                        stale_fast_candidates = []
                        if fast:
                            for candidate in fast.get('object_matches', []):
                                score = float(candidate.get('clip_similarity', -1))
                                verification = candidate.get('verification') or {}
                                if verification.get('status') == 'not_found_at_last_known_pose':
                                    stale_fast_candidates.append(candidate)
                                elif score >= CLIP_FAST_MATCH_MIN_SCORE:
                                    fast_candidates.append(candidate)
                        grounded, error = self._request_visual_grounding(instruction)
                        if error:
                            result['grounding_error'] = error
                        else:
                            result = grounded
                            if stale_search_matches:
                                result.setdefault('stale_memory_candidates', []).extend(
                                    stale_search_matches)
                            object_matches = [m for m in result.get('matches', []) if m.get('kind') != 'waypoint']
                            waypoint_matches = [m for m in result.get('matches', []) if m.get('kind') == 'waypoint']
                            if not object_matches and result.get('grounding'):
                                result = self._scan_additional_views(instruction, result)
                                object_matches = [m for m in result.get('matches', []) if m.get('kind') != 'waypoint']
                                waypoint_matches = [m for m in result.get('matches', []) if m.get('kind') == 'waypoint']
                            if not object_matches and fast_candidates and result.get('grounding'):
                                candidate = fast_candidates[0]
                                candidate['source'] = 'persistent_hmsg_memory'
                                candidate['retrieval_method'] = 'clip_fast_match'
                                candidate['requires_visual_verification'] = True
                                result['matches'] = [candidate]
                                result['matches_source'] = 'clip_fast_match'
                                object_matches = [candidate]
                            if not object_matches and result.get('grounding'):
                                result = self._active_explore(instruction, result)
                                object_matches = [m for m in result.get('matches', []) if m.get('kind') != 'waypoint']
                                waypoint_matches = [m for m in result.get('matches', []) if m.get('kind') == 'waypoint']
                            if stale_fast_candidates:
                                result.setdefault('stale_memory_candidates', []).extend(stale_fast_candidates)
                            if not object_matches:
                                # Reuse the durable HMSG as a last-known candidate only
                                # after all current-view sweeps failed. Arrival still
                                # requires a fresh visual re-identification.
                                remembered = [m for m in result.get('remembered_matches', [])
                                              if m.get('source') == 'virtual_rgbd_vlm']
                                stale = [m for m in remembered
                                         if (m.get('verification') or {}).get('status')
                                         == 'not_found_at_last_known_pose']
                                stale.extend(result.get('stale_memory_candidates', []))
                                stale = list({m.get('object_id'): m for m in stale}.values())
                                stale_ids = {m.get('object_id') for m in stale}
                                usable = [m for m in remembered if m.get('object_id') not in stale_ids]
                                if usable:
                                    result['matches'] = usable
                                    result['matches_source'] = 'persistent_hmsg_memory'
                                    for match in usable:
                                        match['source'] = 'persistent_hmsg_memory'
                                        match['requires_visual_verification'] = True
                                    object_matches = usable
                                elif stale:
                                    result['stale_memory_candidates'] = stale
                    if len(waypoint_matches) == 1 and not object_matches:
                        self.scene_waypoint = waypoint_matches[0]
                        self.semantic_intent = False
                        return instruction, result
                    if len(object_matches) > 1:
                        selection = self._select_grounded_match(instruction, object_matches)
                        if selection is not None:
                            result['matches'] = [selection]
                            object_matches = [selection]
                    if not self.semantic_intent or len(object_matches) == 1:
                        return instruction, result
                    if object_matches:
                        choices = '；'.join(
                            f"第{index}个：{m['name']}（map {m['center_map'][0]:.1f}, {m['center_map'][1]:.1f}）"
                            for index, m in enumerate(object_matches, start=1))
                        prompt = '检索到多个可能目标，请补充房间或序号：' + choices
                    else:
                        choices = '、'.join(item['name'] for item in self.scene_graph.waypoints.values())
                        stale = result.get('stale_memory_candidates') or []
                        if stale:
                            old_positions = '；'.join(
                                f"{item['name']}（上次坐标 {item['center_map'][0]:.1f}, {item['center_map'][1]:.1f}）"
                                for item in stale)
                            prompt = ('历史目标位置已在新视角复核未找到：' + old_positions
                                      + '。我不会按这个旧坐标自动导航。请指定新的扫描区域（'
                                      + choices + '）或补充目标相对位置。')
                        elif result.get('grounding_error'):
                            reason = result['grounding_error']
                            prompt = ('视觉检索暂不可用（' + reason + '）。请配置支持图像输入的模型后重试；'
                                      '也可以补充扫描区域点位（' + choices + '），Agent 只会导航到该区域。')
                        elif result.get('grounding'):
                            views_checked = int((result.get('grounding') or {}).get('views_checked', 1))
                            view_message = ('已在当前位置环视 ' + str(views_checked) + ' 个方向，仍未可靠检出“'
                                            if views_checked > 1 else '当前扫描派生相机视野没有可靠检出“')
                            prompt = (view_message + instruction + '”。可选择导航到区域（' + choices
                                      + '）后再观察，或补充目标所在的可见位置。')
                        else:
                            prompt = ('当前 PLY 场景图没有“' + instruction
                                      + '”的语义记录。可选择导航到扫描区域（' + choices
                                      + '），或补充目标所在的可见位置。')
                    if attempt == 2:
                        raise RuntimeError('多轮澄清后仍无法唯一确定场景目标。')
                    answer = self._request_clarification(prompt)
                    instruction += '\n用户补充说明：' + answer
                raise RuntimeError('无法解析场景图目标。')

            @staticmethod
            def _latest_evidence(match):
                evidence = match.get('evidence') or {}
                observations = evidence.get('observations') if isinstance(evidence, dict) else None
                return observations[-1] if isinstance(observations, list) and observations else evidence

            @staticmethod
            def _select_grounded_match(instruction, matches):
                import re
                ordinal = re.search(r'(?:第\s*)([1-5一二三四五])\s*(?:个|项|处|个目标)?', instruction)
                if ordinal:
                    chinese = {'一': 1, '二': 2, '三': 3, '四': 4, '五': 5}
                    index = int(ordinal.group(1)) if ordinal.group(1).isdigit() else chinese[ordinal.group(1)]
                    return matches[index - 1] if 1 <= index <= len(matches) else None
                if any(word in instruction for word in ('左边', '最左', '左侧', 'left')):
                    if all(WebRunner._latest_evidence(item).get('bbox') for item in matches):
                        return min(matches, key=lambda item: WebRunner._latest_evidence(item)['bbox'][0])
                if any(word in instruction for word in ('右边', '最右', '右侧', 'right')):
                    if all(WebRunner._latest_evidence(item).get('bbox') for item in matches):
                        return max(matches, key=lambda item: WebRunner._latest_evidence(item)['bbox'][0])
                return None

            def _build_system_prompt(self):
                prompt = super()._build_system_prompt()
                if self.recent_task_memory:
                    prompt += (
                        '\n近期任务记忆（只作历史经验；任务是否成功以当前执行反馈为准，'
                        '历史视觉位置不等于当前视野确认）：' + json.dumps(
                            self.recent_task_memory, ensure_ascii=False, separators=(',', ':'))
                    )
                if self.recovery_context:
                    prompt += (
                        '\n这是一次受限的运行时恢复规划。只规划仍未完成的用户目标；'
                        '不要重复以下已完成节点：' + json.dumps(
                            self.recovery_context['completed_nodes'], ensure_ascii=False) + '。'
                        '上次失败节点和当前机器人状态：' + json.dumps(
                            self.recovery_context, ensure_ascii=False) + '。'
                        '根据失败证据调整剩余步骤，不能声称未验证的技能成功；如果没有安全、可执行的替代计划，输出空节点 DAG。'
                    )
                if self.scene_waypoint:
                    waypoint = self.scene_waypoint
                    prompt += (f"\n场景图中命中的是可导航扫描区域 {waypoint['name']}，target 必须严格使用 {waypoint['target_id']}。"
                               '该 PLY 没有物体类别标签；将用户选定的区域理解为导航目的地，不要声称找到了或识别了某个物体。')
                elif self.semantic_result and self.semantic_result['matches']:
                    match = next((m for m in self.semantic_result['matches'] if m.get('kind') != 'waypoint'), None)
                    if match is None:
                        return prompt
                    if match.get('source') == 'virtual_rgbd_vlm':
                        prompt += (f"\n虚拟 RGB-D/VLM 在当前扫描派生视野中检索到唯一目标：{match['name']}，"
                                   f"估计 map 坐标为 {match['center_map']}，置信度 {match.get('confidence')}，"
                                   f"物体 ID 为 {match['object_id']}。导航 target 必须严格使用 {match['target_id']}。"
                                   '这是基于静态扫描点云的视觉估计，不代表真实传感器确认；只导航到估计物体附近的可达地面位置，'
                                   '不要把到达导航点说成已触碰或操作了物体，也不要用其他点位代替。')
                    elif match.get('source') == 'persistent_hmsg_memory':
                        verification = match.get('verification') or {}
                        retrieval_note = (
                            f"CLIP 图文相似度为 {float(match.get('clip_similarity', 0.0)):.3f}，"
                            if match.get('retrieval_method') == 'clip_fast_match' else '')
                        verification_note = (
                            '该物体上次在历史位置复核未找到；把坐标视作低可信的最后已知位置，'
                            '结合用户提供的区域重新搜索，未取得新证据前不得当作当前位置。'
                            if verification.get('status') == 'not_found_at_last_known_pose' else '')
                        corrections = match.get('user_corrections') or []
                        correction_note = ''
                        if corrections:
                            latest = corrections[-1]
                            correction_note = (
                                f"用户文本补充：{latest.get('note', '')}。"
                                '这只是用户提供的空间线索，不是视觉确认，也不能替代新帧复核。')
                        prompt += (f"\n持久 HMSG 中有一个历史目标记录：{match['name']}，上次 map 坐标 {match['center_map']}，"
                                   f"最近观测时间 {match.get('last_seen_at')}，累计 {match.get('observation_count', 0)} 次观测。"
                                   f"物体 ID 为 {match['object_id']}，target 必须严格使用 {match['target_id']}。"
                                   + retrieval_note
                                   + verification_note
                                   + correction_note
                                   + '该位置只是历史候选，必须在到达后用新相机帧复核同一实例；未复核不能报告找到。')
                    else:
                        prompt += (f"\nHMSG场景图已检索出唯一目标：{match['name']}，位于{match['room_name']}，物体 ID 为 {match['object_id']}，导航 target 必须严格使用 {match['target_id']}。"
                                   'scene_object target 表示导航到图中物体附近的可达地面位置，不代表去固定房间点位。不要用其他点位代替。')
                elif self.semantic_intent:
                    prompt += '\n当前 PLY 场景只有几何，没有对象语义标签；若用户未选择可导航区域，不要编造物体位置或导航目标。'
                return prompt

            def _build_llm_client(self):
                client, model = super()._build_llm_client()
                client = client.with_options(timeout=60, max_retries=1)
                return PlannerClient(client, self._append_event), model

            def _validate_and_normalize_dag(self, dag):
                result = super()._validate_and_normalize_dag(dag)
                if not result or len(result['nodes']) > 20:
                    return None
                if any(n['robot_id'] != 11 or n['target'] == 'stop' for n in result['nodes']):
                    return None
                if self.scene_waypoint:
                    navigation_nodes = [n for n in result['nodes'] if n['skill'] == 'navigation']
                    target_id = self.scene_waypoint['target_id']
                    if len(navigation_nodes) == 1:
                        navigation_nodes[0]['target'] = target_id
                    elif not any(n['target'] == target_id for n in navigation_nodes):
                        return None
                elif self.semantic_result and any(m.get('kind') != 'waypoint' for m in self.semantic_result['matches']):
                    navigation_nodes = [n for n in result['nodes'] if n['skill'] == 'navigation']
                    match = next(m for m in self.semantic_result['matches'] if m.get('kind') != 'waypoint')
                    semantic_id = match['target_id']
                    # For a direct find request, turn its one navigation step into the
                    # retrieved scene object target even if the model falls back to a room waypoint.
                    if len(navigation_nodes) == 1:
                        navigation_nodes[0]['target'] = semantic_id
                    elif not any(n['target'] == semantic_id for n in navigation_nodes):
                        return None
                if self.semantic_intent and not self.semantic_result:
                    return None
                if self.recovery_context:
                    completed_ids = {n['id'] for n in self.recovery_context['completed_nodes']}
                    remaining = [n for n in result['nodes'] if n['id'] not in completed_ids]
                    if not remaining:
                        return None
                    for node in remaining:
                        node['depends_on'] = [dep for dep in node['depends_on'] if dep not in completed_ids]
                    result['nodes'] = remaining
                return result

            def _recover_after_navigation_abort(self, instruction, result_code):
                if result_code != 3 or self.monitor.get('status') != 'execution_failed':
                    return result_code
                failed = [n for n in self.monitor.get('subtasks', [])
                          if n.get('status') == 'failed' and n.get('skill') == 'navigation']
                if not failed:
                    return result_code
                telemetry = Path(os.environ.get('SIM_TELEMETRY_DIR', str(Path.home() / 'sim-telemetry'))) / 'state.json'
                try:
                    state = json.loads(telemetry.read_text(encoding='utf-8'))
                except (OSError, ValueError):
                    return result_code
                nav_result = state.get('last_result') or {}
                failed_node = failed[-1]
                if (nav_result.get('target') != failed_node.get('target')
                        or nav_result.get('status') != 6
                        or nav_result.get('timestamp', 0) < getattr(self, 'navigation_started', 0)):
                    return result_code
                completed = [
                    {'id': n.get('node_id'), 'skill': n.get('skill'), 'target': n.get('target')}
                    for n in self.monitor.get('subtasks', []) if n.get('status') == 'passed'
                ]
                self.recovery_context = {
                    'attempt': 1,
                    'completed_nodes': completed,
                    'failed_node': {
                        'id': failed_node.get('node_id'), 'skill': failed_node.get('skill'),
                        'target': failed_node.get('target'), 'nav2_status': nav_result.get('status'),
                    },
                    'robot_pose_map': state.get('world_pose') or state.get('pose'),
                }
                self._append_event('agent_replanning_started', self.recovery_context)
                recovery_instruction = (
                    instruction + '\n\n运行时反馈：导航节点 ' + str(failed_node.get('node_id'))
                    + ' 到目标 ' + str(failed_node.get('target'))
                    + ' 被 Nav2 中止。已完成节点不得重复；请从当前机器人位姿重新规划剩余步骤。'
                )
                recovery_code = super().run(recovery_instruction)
                self._append_event('agent_replanning_finished', {
                    'attempt': 1, 'result_code': recovery_code,
                })
                return recovery_code

            def _recover_after_visual_verification_failure(self, instruction):
                if self.semantic_recovery_attempts >= 1:
                    return 1
                self.semantic_recovery_attempts += 1
                failed = [n for n in self.monitor.get('subtasks', [])
                          if n.get('status') == 'failed' and n.get('skill') == 'navigation']
                failed_node = failed[-1] if failed else {}
                verification = self.semantic_verification or {}
                answer = self._request_clarification(
                    '机器人已到达场景图估计位置，但新视角没有复核到同一目标。'
                    '请补充目标所在区域/相对位置，或指定一个扫描区域让我重新搜索。')
                self._record_user_correction(answer)
                completed = [
                    {'id': n.get('node_id'), 'skill': n.get('skill'), 'target': n.get('target')}
                    for n in self.monitor.get('subtasks', []) if n.get('status') == 'passed'
                ]
                state_path = Path(os.environ.get(
                    'SIM_TELEMETRY_DIR', str(Path.home() / 'sim-telemetry'))) / 'state.json'
                state = {}
                try:
                    state = json.loads(state_path.read_text(encoding='utf-8'))
                except (OSError, ValueError):
                    pass
                self.recovery_context = {
                    'attempt': 1,
                    'reason': 'semantic target could not be visually verified after navigation',
                    'verification': verification,
                    'completed_nodes': completed,
                    'failed_node': {
                        'id': failed_node.get('node_id'), 'skill': failed_node.get('skill'),
                        'target': failed_node.get('target'),
                    },
                    'robot_pose_map': state.get('world_pose') or state.get('pose'),
                    'user_clarification': answer,
                }
                self._append_event('agent_replanning_started', self.recovery_context)
                revised_instruction = instruction + '\n用户补充说明：' + answer
                revised_instruction, self.semantic_result = self._resolve_semantic_instruction(revised_instruction)
                self.semantic_query = revised_instruction
                self.semantic_verification = None
                self.semantic_by_target = {}
                object_matches = [m for m in self.semantic_result.get('matches', [])
                                  if m.get('kind') != 'waypoint']
                if self.semantic_intent and len(object_matches) == 1:
                    match = object_matches[0]
                    self.semantic_by_target[match['target_id']] = match
                    self.supported_navigation_targets.add(match['target_id'])
                    self._append_event('scene_graph_query_completed', {
                        'query': revised_instruction, 'object_id': match['object_id'],
                        'name': match['name'], 'room': match['room_name'],
                        'center_map': match['center_map'], 'source': match.get('source'),
                        'requires_visual_verification': match.get('requires_visual_verification', False),
                    })
                result_code = super().run(revised_instruction)
                self._append_event('agent_replanning_finished', {
                    'attempt': 1, 'result_code': result_code,
                })
                return result_code

            def _review_fast_candidates(self, query, fast):
                for item in (fast or {}).get('object_matches', [])[:3]:
                    if (float(item.get('clip_similarity', -1)) < CLIP_FAST_MATCH_MIN_SCORE
                            or (item.get('verification') or {}).get('status') == 'not_found_at_last_known_pose'):
                        continue
                    review = {}
                    try:
                        response = requests.post(
                            f'{self.control_center_url}/api/scene-graph/review',
                            json={'query': query, 'object_id': item['object_id']}, timeout=50)
                        response.raise_for_status()
                        review = response.json()
                    except (requests.RequestException, ValueError):
                        pass
                    self._append_event('historical_visual_review', {
                        'object_id': item['object_id'], 'score': item.get('clip_similarity'), **review,
                    })
                    if review.get('confirmed') is True:
                        return {**item, 'source': 'persistent_hmsg_memory',
                                'retrieval_method': 'clip_fast_match', 'requires_visual_verification': True}
                return None

            def _observe_approach_target(self, instruction, match, result):
                """Corroborate the selected instance with distinct RGB-D frames from this task."""
                observations = []
                since = 0.0
                for attempt in range(3):
                    if attempt:
                        result, error = self._request_visual_grounding(instruction, min_frame_timestamp=since)
                        if error:
                            break
                    frame = result.get('grounding') or {}
                    timestamp = frame.get('frame_timestamp', 0)
                    frame_id, frame_hash = frame.get('frame_id'), frame.get('frame_sha256')
                    if timestamp <= since or not (frame_id and frame_hash):
                        continue
                    since = timestamp
                    if any(frame_id == item['frame_id'] or frame_hash == item['frame_sha256']
                           for item in observations):
                        continue
                    observed = next((item for item in result.get('matches', [])
                                     if item.get('source') == 'virtual_rgbd_vlm'
                                     and item.get('object_id') == match['object_id']
                                     and self._same_located_object(item, match)), None)
                    if observed is None:
                        continue
                    center = observed.get('latest_center_map') or observed['center_map']
                    if (observations and math.dist(center[:2], observations[0]['center_map'][:2])
                            > OBJECT_POSITION_TOLERANCE_M):
                        continue
                    observations.append({'frame_id': frame_id, 'frame_sha256': frame_hash,
                                         'frame_timestamp': timestamp, 'center_map': center})
                    if len(observations) == 2:
                        self._append_event('semantic_target_confirmed_before_navigation', {
                            'name': match['name'], 'object_id': match['object_id'],
                            'observations': observations,
                        })
                        break
                return observations

            def _run_object_goal(self, instruction):
                self.semantic_query = instruction
                self._append_event('instruction_received', {'instruction': instruction})
                locked_match = None
                for attempt in range(3):
                    self._update_monitor(status='planning')
                    self.semantic_verification = None
                    fast = self._request_fast_retrieval(instruction) if attempt == 0 else None
                    result, error = self._request_visual_grounding(instruction)
                    if error and locked_match is None:
                        raise RuntimeError(error)
                    result = result or {'matches': []}
                    if locked_match is None:
                        if not result.get('matches'):
                            candidate = self._review_fast_candidates(instruction, fast)
                            if candidate:
                                result['matches'] = [candidate]
                            else:
                                result = self._scan_additional_views(instruction, result, max_turns=3)
                        if not result.get('matches'):
                            result = self._active_explore(instruction, result)
                        candidates = result.get('matches') or []
                        if not candidates:
                            raise RuntimeError(result.get('grounding_error') or
                                               '在本次观察和探索预算内未可靠找到目标。')
                        locked_match = max(candidates, key=lambda item: float(item.get('confidence') or 0))
                    match = locked_match
                    self.approach_observations = self._observe_approach_target(instruction, match, result)
                    target = match['target_id']
                    self.semantic_result = {**result, 'matches': [match]}
                    self.semantic_by_target = {target: match}
                    self.supported_navigation_targets = {target}
                    self._append_event('scene_graph_query_completed', {
                        'query': instruction, 'target': target, 'object_id': match['object_id'],
                        'name': match['name'], 'center_map': match['center_map'], 'source': match.get('source'),
                    })
                    dag = self._validate_and_normalize_dag({
                        'description': '接近视觉目标并用新帧复核',
                        'nodes': [{'id': f'approach_{attempt+1}', 'robot_id': 11,
                                   'skill': 'navigation', 'target': target, 'depends_on': []}],
                    })
                    self._write_yaml(self.plan_path, {'instruction': instruction, 'dag': dag})
                    if not self.virtual_validate(dag):
                        return 2
                    if self.execute(dag):
                        return 0
                    if self.semantic_verification and not self.semantic_verification.get('verified'):
                        raise RuntimeError(self.semantic_verification['reason'])
                    if attempt < 2:
                        self._append_event('agent_replanning_started', {
                            'attempt': attempt+1, 'reason': '从当前位姿重新规划到同一目标的路线。',
                        })
                return 3

            def run(self, instruction):
                if self.object_goals:
                    return self._run_object_goal(instruction)
                instruction, self.semantic_result = self._resolve_semantic_instruction(instruction)
                self.semantic_query = instruction
                self.semantic_verification = None
                matches = self.semantic_result['matches']
                object_matches = [match for match in matches if match.get('kind') != 'waypoint']
                self.semantic_intent = bool(self.semantic_intent or object_matches)
                if self.scene_waypoint:
                    match = self.scene_waypoint
                    self._append_event('scene_graph_query_completed', {
                        'query': instruction, 'kind': 'waypoint',
                        'name': match['name'], 'target': match['target_id'],
                        'center_map': match['center_map'],
                    })
                elif self.semantic_intent and len(object_matches) == 1:
                    match = object_matches[0]
                    target_id = match['target_id']
                    self.semantic_by_target[target_id] = match
                    self.supported_navigation_targets.add(target_id)
                    self._append_event('scene_graph_query_completed', {
                        'query': instruction, 'object_id': match['object_id'],
                        'name': match['name'], 'room': match['room_name'],
                        'center_map': match['center_map'], 'relations': match['relations'],
                        'source': match.get('source'),
                        'requires_visual_verification': match.get('requires_visual_verification', False),
                    })
                result_code = super().run(instruction)
                if result_code != 0 and self.semantic_verification and not self.semantic_verification.get('verified'):
                    return self._recover_after_visual_verification_failure(instruction)
                return self._recover_after_navigation_abort(instruction, result_code)

            def _write_yaml(self, path, data):
                data = json.loads(redact(json.dumps(data, ensure_ascii=False)))
                super()._write_yaml(path, data)
                if hasattr(self, 'monitor'):
                    nodes = []
                    if self.plan_path.exists():
                        import yaml
                        plan = yaml.safe_load(self.plan_path.read_text()) or {}
                        nodes = (plan.get('dag') or {}).get('nodes', [])
                    statuses = {s['node_id']: s for s in self.monitor.get('subtasks', [])}
                    for node in nodes:
                        node.update(statuses.get(node['id'], {'status': 'pending'}))
                        semantic = self.semantic_by_target.get(node.get('target'))
                        if semantic:
                            node['retrieved_object'] = {
                                'object_id': semantic['object_id'], 'name': semantic['name'],
                                'room_name': semantic['room_name'],
                                'center_map': semantic['center_map'],
                                'confidence': semantic.get('confidence'),
                                'observation_count': semantic.get('observation_count', 0),
                                'last_seen_at': semantic.get('last_seen_at'),
                                'requires_visual_verification': semantic.get('requires_visual_verification', False),
                                'source': semantic.get('source'),
                            }
                    status = self.monitor['status']
                    if any(n.get('status') == 'running' for n in nodes):
                        status = 'running'
                    payload = {**self.monitor, 'status': status, 'nodes': nodes}
                    payload.pop('artifacts', None)
                    payload.pop('session_dir', None)
                    atomic_json(snapshot, json.loads(redact(json.dumps(payload, ensure_ascii=False))))

            def _post_json(self, url, payload=None):
                # The control center can return HTTP 200 with a bridge error body.
                import requests
                try:
                    response = requests.post(url, json=payload, timeout=self._HTTP_TIMEOUT_SEC)
                    response.raise_for_status()
                    data = response.json()
                    def accepted(value):
                        if not isinstance(value, dict):
                            return True
                        return not value.get('error') and value.get('success') is not False and all(
                            accepted(v) for v in value.values() if isinstance(v, dict))
                    return accepted(data)
                except (requests.RequestException, ValueError):
                    return False

            def _call_robot_navigation(self, robot_id, target):
                if target in self.semantic_by_target:
                    import requests
                    self.semantic_nav_goal = None
                    self.navigation_started = time.time()
                    self._append_event('semantic_navigation_trigger_requested', {
                        'robot_id': robot_id, 'target': target,
                        'object_id': self.semantic_by_target[target]['object_id'],
                    })
                    self._reset_control_center_reached_state([robot_id])
                    try:
                        response = requests.post(
                            f'{self.control_center_url}/api/semantic-nav',
                            json={'object_id': self.semantic_by_target[target]['object_id'], 'target_id': target},
                            timeout=12)
                        if not response.ok:
                            detail = response.json().get('detail', '场景目标导航请求失败。')
                            self._append_event('semantic_navigation_trigger_failed', {
                                'target': target, 'reason': str(detail)[:500]})
                            return False
                        resolved = response.json()
                    except (requests.RequestException, ValueError) as exc:
                        self._append_event('semantic_navigation_trigger_failed', {
                            'target': target, 'reason': str(exc)[:500]})
                        return False
                    self.approach_staging = resolved.get('staging', False)
                    self.semantic_nav_goal = resolved
                    self._append_event('semantic_goal_resolved', {
                        'target': target, 'object_center_map': resolved['object_center_map'],
                        'navigation_goal_map': resolved['navigation_goal_map'],
                        'approach_distance': resolved['approach_distance'], 'staging': self.approach_staging,
                        'frame_id': resolved['frame_id'],
                    })
                    return self._wait_for_robot_navigation_completion(robot_id, target)
                self.navigation_started = time.time()
                ok = super()._call_robot_navigation(robot_id, target)
                if not ok:
                    self._post_json(f'{self.robot_urls[robot_id]}/api/navigation/stop')
                return ok

            def _wait_for_robot_navigation_completion(self, robot_id, target):
                import requests
                telemetry = Path(os.environ.get('SIM_TELEMETRY_DIR', str(Path.home() / 'sim-telemetry'))) / 'state.json'
                self._append_event('navigation_wait_started', {'robot_id': robot_id, 'target': target})
                deadline = time.monotonic() + self._NAV_WAIT_TIMEOUT_SEC
                while time.monotonic() < deadline:
                    try:
                        state = json.loads(telemetry.read_text())
                        result = state.get('last_result') or {}
                        current_result = (result.get('target') == target
                                          and result.get('timestamp', 0) >= self.navigation_started)
                        if current_result and result.get('status') != 4:
                            self._append_event('navigation_failed', {'target': target, 'reason': 'Nav2 未完成导航', 'status': result.get('status')})
                            return False
                        response = requests.get(f'{self.control_center_url}/robot_reached/{robot_id}', params={'target': target}, timeout=5)
                        if response.ok and response.json().get('reached') and (current_result or not self.object_goals):
                            semantic = self.semantic_by_target.get(target)
                            if semantic and getattr(self, 'approach_staging', False):
                                self._append_event('approach_staging_reached', {'target': target})
                                return False
                            if semantic and not self._verify_semantic_arrival(target, semantic, state):
                                self._append_event('navigation_failed', {
                                    'target': target,
                                    'reason': self.semantic_verification['reason'],
                                    'verification': self.semantic_verification,
                                })
                                return False
                            self._append_event('navigation_wait_completed', {'robot_id': robot_id, 'target': target, 'completion_source': 'nav_finish'})
                            return True
                    except (OSError, ValueError, requests.RequestException):
                        pass
                    time.sleep(0.5)
                self._append_event('navigation_wait_timeout', {'target': target, 'timeout_sec': self._NAV_WAIT_TIMEOUT_SEC})
                return False

            def _approach_position_evidence(self, target, state):
                """Check the reported Nav2 arrival against the dispatched goal and visual observations."""
                observations = self.approach_observations
                goal = self.semantic_nav_goal or {}
                result = state.get('last_result') or {}
                if (not self.object_goals or len(observations) < 2 or goal.get('staging')
                        or goal.get('target_id') != target or result.get('target') != target
                        or result.get('status') != 4 or result.get('timestamp', 0) < self.navigation_started):
                    return None
                pose = state.get('world_pose') or {}
                pose_at = state.get('world_pose_updated_at', 0)
                if pose_at < result['timestamp'] - .5 or not 0 <= time.time() - pose_at <= 2:
                    return None
                xy = [pose.get('x'), pose.get('y')]
                try:
                    goal_error = math.dist(xy, goal['navigation_goal_map'][:2])
                    if not goal_error <= .40 or not all(
                        math.dist(item['center_map'][:2], goal['object_center_map'][:2]) <= OBJECT_POSITION_TOLERANCE_M
                        and math.dist(item['center_map'][:2], xy) <= MAX_ARRIVAL_TARGET_DISTANCE_M
                        for item in observations
                    ):
                        return None
                except (KeyError, TypeError, ValueError):
                    return None
                return {'target': target, 'observations': observations, 'robot_pose_map': xy,
                        'navigation_goal_map': goal['navigation_goal_map'], 'goal_error_m': goal_error}

            def _verify_semantic_arrival(self, target, expected, state):
                """Prefer a fresh detection, allowing a corroborated arrival in the static scan."""
                query = self.semantic_query or expected.get('category') or expected.get('name', '')
                position_evidence = self._approach_position_evidence(target, state)
                arrival_time = time.time()
                deadline = time.monotonic() + 4.0
                while time.monotonic() < deadline:
                    camera = self._read_camera_state()
                    if camera.get('timestamp', 0) > arrival_time:
                        break
                    time.sleep(.1)
                else:
                    if position_evidence:
                        return self._record_position_arrival(expected, position_evidence)
                    self.semantic_verification = {
                        'verified': False, 'reason': '导航到达后没有收到新相机帧。',
                        'object_id': expected.get('object_id'),
                    }
                    self._append_event('semantic_arrival_verification_failed', self.semantic_verification)
                    return False

                if self.object_goals:
                    result, error = self._request_visual_grounding(query, min_frame_timestamp=arrival_time)
                else:
                    result, error = self._request_visual_grounding(query)
                if error:
                    if position_evidence:
                        return self._record_position_arrival(expected, position_evidence)
                    self.semantic_verification = {
                        'verified': False, 'reason': error,
                        'object_id': expected.get('object_id'),
                    }
                    self._append_event('semantic_arrival_verification_failed', self.semantic_verification)
                    return False
                def nearby_matches(result):
                    ground = result.get('grounding') or {}
                    pose = ground.get('robot_pose_map') or []
                    def nearby(item):
                        coordinate = item.get('latest_center_map', item.get('center_map', []))
                        return (not self.object_goals or (len(pose) >= 2 and len(coordinate) >= 2
                                and math.dist(pose[:2], coordinate[:2]) <= MAX_ARRIVAL_TARGET_DISTANCE_M))
                    same_object = self._same_located_object if self.object_goals else self._same_semantic_object
                    return [item for item in result.get('matches', []) if same_object(item, expected) and nearby(item)]
                matches = nearby_matches(result)
                if not matches and position_evidence:
                    return self._record_position_arrival(expected, position_evidence)
                if not matches:
                    result = self._scan_additional_views(query, result, expected=expected)
                    matches = nearby_matches(result)
                if not matches:
                    reason = ('已到达原目标的接近点，现有视觉证据不足以确认同一目标。'
                              if self.object_goals else '已到达估计接近点，但当前及环视相机帧均未复核同一目标。')
                    memory_updated = not self.object_goals and self._record_semantic_verification(
                        expected, False, result, reason)
                    self.semantic_verification = {
                        'verified': False,
                        'reason': reason,
                        'object_id': expected.get('object_id'),
                        'views_checked': (result.get('grounding') or {}).get('views_checked', 1),
                        'memory_updated': memory_updated,
                    }
                    self._append_event('semantic_arrival_verification_failed', self.semantic_verification)
                    return False

                verified = matches[0]
                memory_updated = self._record_semantic_verification(
                    expected, True, result, '到达后新视角检出同一目标。')
                self.semantic_by_target[target] = verified
                self.semantic_verification = {
                    'verified': True, 'object_id': verified.get('object_id'),
                    'name': verified.get('name'), 'center_map': verified.get('center_map'),
                    'frame_id': (result.get('grounding') or {}).get('frame_id'),
                    'frame_sha256': (result.get('grounding') or {}).get('frame_sha256'),
                    'robot_pose_map': (result.get('grounding') or {}).get('robot_pose_map'),
                    'confidence': verified.get('confidence'),
                    'observation_count': verified.get('observation_count'),
                    'memory_updated': memory_updated,
                }
                self._append_event('semantic_arrival_verified', self.semantic_verification)
                return True

            def _record_position_arrival(self, expected, evidence):
                self.semantic_verification = {
                    'verified': True, 'object_id': expected['object_id'], 'name': expected['name'],
                    'reason': '出发前多帧定位一致，Nav2 已到达该目标的接近点。',
                    **evidence,
                }
                self._append_event('semantic_arrival_position_confirmed', self.semantic_verification)
                return True

        runner = WebRunner(mode='single_robot', output_root=args.output)
        return runner.run(args.instruction)
    except Exception as exc:
        try:
            payload = json.loads(snapshot.read_text(encoding='utf-8'))
        except (OSError, ValueError):
            payload = {'nodes': [], 'events': []}
        payload.update(status='failed', error=redact(str(exc)))
        payload.setdefault('nodes', [])
        payload.setdefault('events', [])
        atomic_json(snapshot, payload)
        return 1


if __name__ == '__main__':
    raise SystemExit(main())
