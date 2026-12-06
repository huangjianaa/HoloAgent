"""Run with: python3 -m unittest discover -s sim/tests -v."""
import base64
import importlib
from io import BytesIO
import json
import os
from pathlib import Path
import sys
import tempfile
import time
import unittest
from unittest.mock import Mock, patch
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[2]
TEMP = tempfile.TemporaryDirectory()
os.environ.update(HOLOAGENT_ROOT=str(ROOT), AGENTIC_RUNTIME_DIR=TEMP.name + '/tasks', SIM_TELEMETRY_DIR=TEMP.name + '/telemetry')
sys.path.insert(0, str(ROOT / 'sim'))
web = importlib.import_module('agentic_web')
from fastapi.testclient import TestClient


class AgenticWebTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.runtime = Path(self.temp.name) / 'tasks'
        self.telemetry = Path(self.temp.name) / 'telemetry'
        self.runtime.mkdir()
        self.telemetry.mkdir()
        self.patch = patch.multiple(web, RUNTIME=self.runtime, TELEMETRY=self.telemetry)
        self.patch.start()
        self.addCleanup(self.patch.stop)
        web.manager = web.TaskManager()
        web.EXPLORATION_GOALS.clear()
        web.manager.settings = web.ModelSettings(provider='openai', api_key='test-secret-key')
        self.client = TestClient(web.app)
        web.save_json(self.telemetry / 'state.json', {'timestamp': time.time(), 'nav_ready': True})
        self.process = Mock(pid=12345, returncode=None)
        self.process.poll.return_value = None
        self.spawn = patch.object(web.subprocess, 'Popen', return_value=self.process)
        self.spawn_mock = self.spawn.start()
        self.addCleanup(self.spawn.stop)
        self.http = patch.object(web.requests, 'get')
        self.http.start()
        self.addCleanup(self.http.stop)

    def start(self, text='去点位1'):
        return self.client.post('/api/agent/tasks', json={'instruction': text})

    def test_root_and_assets(self):
        self.assertEqual(self.client.get('/').status_code, 200)
        self.assertEqual(self.client.get('/assets/app.js').status_code, 200)
        self.assertEqual(self.client.get('/robot_reached/11').status_code, 200)

    def test_scene_and_live_stream_preserve_real_telemetry_and_staleness(self):
        scene = self.client.get('/api/sim/scene').json()
        self.assertEqual(scene['id'], 'flyfield-scanner-v1')
        self.assertEqual(scene['name'], 'Flyfield Scanner')
        self.assertEqual(scene['coordinate_transform']['to'], 'map')
        source = {'timestamp': time.time(), 'nav_ready': True, 'scene_id': scene['id'],
                  'world_pose': {'x': 1.25, 'y': 2.5, 'yaw': .4}, 'path': [[1,2],[2,3]]}
        web.save_json(self.telemetry / 'state.json', source)
        with self.client.websocket_connect('/api/sim/live') as socket:
            received = socket.receive_json()
            self.assertTrue(received['connected'])
            self.assertEqual(received['world_pose'], source['world_pose'])
            self.assertEqual(received['path'], source['path'])
            web.save_json(self.telemetry / 'state.json', {**source, 'timestamp': 0})
            for _ in range(5):
                received = socket.receive_json()
                if not received['connected']:
                    break
            self.assertFalse(received['connected'])
            self.assertFalse(received['nav_ready'])

    def test_config_never_exposes_key_and_rejects_key_reuse_on_new_host(self):
        self.assertNotIn('test-secret-key', self.client.get('/api/agent/config').text)
        response = self.client.put('/api/agent/config', json={'provider': 'openai', 'model': 'x', 'base_url': 'https://another.example/v1'})
        self.assertEqual(response.status_code, 422)
        self.assertEqual(web.manager.settings.api_key, 'test-secret-key')

    def test_planner_and_vision_use_the_same_model_settings(self):
        web.manager.settings = web.ModelSettings(
            provider='openai', model='shared-planning-vision-model',
            base_url='http://127.0.0.1:19999/v1', api_key='shared-secret')
        self.assertEqual(self.start().status_code, 202)
        environment = self.spawn_mock.call_args.kwargs['env']
        self.assertEqual(environment['OPENAI_MODEL'], 'shared-planning-vision-model')
        self.assertEqual(environment['OPENAI_BASE_URL'], 'http://127.0.0.1:19999/v1')
        self.assertEqual(environment['OPENAI_API_KEY'], 'shared-secret')

        self.write_camera_frame()
        model_response = Mock()
        model_response.raise_for_status.return_value = None
        model_response.json.return_value = {
            'choices': [{'message': {'content': '{"detections":[]}'}}],
        }
        graph = web.HMSGSceneGraph(web.SCENE, memory_path=self.runtime / 'memory' / 'hmsg.json')
        with patch.object(web, 'SCENE_GRAPH', graph), patch.object(
                web.requests, 'post', return_value=model_response) as post:
            response = self.client.post('/api/scene-graph/ground', json={'query': '找盆栽'})
        self.assertEqual(response.status_code, 200, response.text)
        request = post.call_args
        self.assertEqual(request.args[0], 'http://127.0.0.1:19999/v1/chat/completions')
        self.assertEqual(request.kwargs['json']['model'], 'shared-planning-vision-model')
        self.assertEqual(request.kwargs['headers']['Authorization'], 'Bearer shared-secret')

    def test_qwen_flash_grounding_accepts_native_and_wrapped_boxes(self):
        settings = web.ModelSettings(model='Qwen3.8-Flash-Next', api_key='test-key')
        box = [635, 595, 696, 703]
        expected = [{'label': '黑色假山', 'bbox': [.635, .595, .696, .703], 'confidence': .9}]
        for result in (
            [{'label': '黑色假山', 'bbox_2d': box, 'confidence': .9}],
            {'detections': [{'label': '黑色假山', 'bbox': box, 'confidence': .9}]},
            [],
        ):
            with self.subTest(result=result), patch.object(web.requests, 'post') as post:
                post.return_value.json.return_value = {
                    'id': 'test-request',
                    'choices': [{'finish_reason': 'stop', 'message': {
                        'content': '\n\n```json\n' + json.dumps(result) + '\n```',
                    }}],
                }
                boxes, request_id, _ = web._visual_detections(settings, '导航到黑色假山', 'test-image')
                self.assertEqual(boxes, expected if result else [])
                self.assertEqual(request_id, 'test-request')
                payload = post.call_args.kwargs['json']
                self.assertNotIn('chat_template_kwargs', payload)
                self.assertIn('到 1000', payload['messages'][0]['content'][1]['text'])

    def test_qwen_flash_crop_review_adds_context_for_clipped_box(self):
        settings = web.ModelSettings(model='Qwen3.8-Flash-Next', api_key='test-key')
        with patch.object(web.requests, 'post') as post:
            post.return_value.json.side_effect = [
                {'choices': [{'message': {'content': content}}]}
                for content in ['深灰色岩石假山', 'MATCH']
            ]
            review = web._review_visual_crop(settings, '导航到黑色假山',
                                             np.zeros((30, 30, 3), dtype=np.uint8), (0, 10, 10, 20))
        self.assertTrue(review['confirmed'])
        for call in post.call_args_list:
            self.assertEqual(call.kwargs['json']['chat_template_kwargs'], {'enable_thinking': False})
        image_url = post.call_args_list[0].kwargs['json']['messages'][0]['content'][0]['image_url']['url']
        with Image.open(BytesIO(base64.b64decode(image_url.split(',', 1)[1]))) as crop:
            self.assertEqual(crop.size, (16, 22))

    def test_qwen_flash_grounding_retries_exhausted_reasoning_budget(self):
        settings = web.ModelSettings(model='Qwen3.8-Flash-Next', api_key='test-key')
        with patch.object(web.requests, 'post') as post:
            post.return_value.json.side_effect = [
                {'choices': [{'finish_reason': 'length', 'message': {'content': None}}]},
                {'choices': [{'finish_reason': 'stop', 'message': {'content': '[]'}}]},
            ]
            boxes, _, _ = web._visual_detections(settings, '找盆栽', 'test-image')
        self.assertEqual(boxes, [])
        first, retry = post.call_args_list
        self.assertNotIn('chat_template_kwargs', first.kwargs['json'])
        self.assertEqual(retry.kwargs['json']['chat_template_kwargs'], {'enable_thinking': False})

    def test_visual_grounding_reports_truncated_model_output(self):
        with patch.object(web.requests, 'post') as post:
            post.return_value.json.return_value = {
                'choices': [{'finish_reason': 'length', 'message': {'content': None}}],
            }
            with self.assertRaises(web.HTTPException) as raised:
                web._visual_detections(web.manager.settings, '找盆栽', 'test-image')
        self.assertEqual(raised.exception.status_code, 502)
        self.assertIn('长度上限', raised.exception.detail)

    def test_missing_model_and_stale_nav_do_not_launch(self):
        web.manager.settings.api_key = ''
        self.assertEqual(self.start().status_code, 409)
        web.manager.settings.api_key = 'test-secret-key'
        web.save_json(self.telemetry / 'state.json', {'timestamp': 0, 'nav_ready': True})
        self.assertEqual(self.start().status_code, 503)
        self.spawn_mock.assert_not_called()

    def test_one_active_task_and_instruction_is_not_a_shell_command(self):
        response = self.start('去点位1; $(echo unsafe)')
        self.assertEqual(response.status_code, 202)
        self.assertEqual(self.start().status_code, 409)
        args, kwargs = self.spawn_mock.call_args
        self.assertIsInstance(args[0], list)
        self.assertIn('去点位1; $(echo unsafe)', args[0])
        self.assertFalse(kwargs.get('shell', False))
        self.assertNotIn('test-secret-key', self.client.get('/api/agent/tasks').text)
        self.assertNotIn('test-secret-key', ''.join(p.read_text() for p in self.runtime.glob('*/task.json')))

    def test_nonzero_worker_exit_is_failure(self):
        task = self.start().json()
        web.save_json(self.runtime / task['id'] / 'snapshot.json', {'status':'planning_failed','error':'model unavailable'})
        self.process.poll.return_value = 1
        self.process.returncode = 1
        result = self.client.get('/api/agent/tasks').json()[0]
        self.assertEqual(result['state'], 'failed')
        self.assertEqual(result['error'], 'model unavailable')

    def test_success_requires_completed_snapshot(self):
        task = self.start().json()
        web.save_json(self.runtime / task['id'] / 'snapshot.json', {'status':'completed','nodes':[]})
        self.process.poll.return_value = 0
        self.process.returncode = 0
        self.assertEqual(self.client.get('/api/agent/tasks').json()[0]['state'], 'completed')

    def test_cancel_terminates_executor_before_stop_and_preserves_cancelled_state(self):
        self.start()
        calls = []
        with patch.object(web.os, 'killpg', side_effect=lambda *a:calls.append('kill')), patch.object(web.requests, 'post', side_effect=lambda *a,**k:(calls.append('stop') or Mock(json=lambda:{}))):
            self.assertEqual(self.client.post('/api/agent/stop').status_code, 200)
        self.assertEqual(calls, ['kill', 'stop'])
        self.assertEqual(self.client.get('/api/agent/tasks').json()[0]['state'], 'cancelled')
        self.assertIsNone(web.manager.process)

    def test_failed_stop_is_not_reported_as_success(self):
        self.start()
        with patch.object(web.os, 'killpg'), patch.object(web.requests, 'post', side_effect=web.requests.ConnectionError):
            self.assertEqual(self.client.post('/api/agent/stop').status_code, 502)
        self.assertEqual(self.client.get('/api/agent/tasks').json()[0]['state'], 'stop_failed')

    def test_restart_marks_unfinished_task_interrupted(self):
        self.start()
        web.manager = web.TaskManager()
        self.assertEqual(self.client.get('/api/agent/tasks').json()[0]['state'], 'interrupted')

    def test_restart_preserves_completed_worker_before_poll(self):
        task = self.start().json()
        web.save_json(self.runtime / task['id'] / 'snapshot.json', {'status':'completed'})
        web.manager = web.TaskManager()
        self.assertEqual(self.client.get('/api/agent/tasks').json()[0]['state'], 'completed')

    def test_planning_failure_reason_reaches_ui(self):
        task = self.start().json()
        web.save_json(self.runtime / task['id'] / 'snapshot.json', {'status':'planning_failed','execution_conclusion':'未执行','events':[{'event_type':'dag_generation_failed','payload':{'reason':'API authentication failed'}}]})
        self.process.poll.return_value = 1
        self.process.returncode = 1
        result = self.client.get('/api/agent/tasks').json()[0]
        self.assertEqual(result['error'], 'API authentication failed')

    def test_live_navigation_blocks_new_task_and_whitespace_is_rejected(self):
        web.save_json(self.telemetry / 'state.json', {'timestamp':time.time(),'nav_ready':True,'target':'one_point_1'})
        self.assertEqual(self.start().status_code, 409)
        self.assertEqual(self.start('   ').status_code, 422)
        self.spawn_mock.assert_not_called()

    @staticmethod
    def exploration_candidate():
        return {
            'goal_id': 'explore__testgoal', 'target_id': 'explore__testgoal',
            'navigation_goal_map': [0.0, 0.0, 0.0],
            'estimated_new_points': 120, 'estimated_visible_points': 200,
            'coverage_gain': .2, 'travel_distance_m': 1.5,
            'turn_distance_rad': .5, 'nearest_region': None,
            'nearest_region_name': None, 'preferences': [], 'score': 3.2,
        }

    def ready_exploration_state(self):
        web.save_json(self.telemetry / 'state.json', {
            'timestamp': time.time(), 'nav_ready': True, 'target': None,
            'world_pose': {'x': 0.0, 'y': 0.0, 'z': 0.0, 'yaw': 0.0},
        })
        web.save_json(self.telemetry / 'map.json', {
            'width': 3, 'height': 3, 'resolution': 1.0,
            'origin': {'x': -1.0, 'y': -1.0}, 'data': [0] * 9,
        })

    def test_exploration_plan_is_read_only_and_uses_saved_views(self):
        self.ready_exploration_state()
        explorer = Mock()
        explorer.plan.return_value = {'candidates': [self.exploration_candidate()]}
        with patch.object(web, 'EXPLORER', explorer):
            response = self.client.post('/api/scene-graph/exploration-plan', json={
                'preferred_waypoints': [], 'excluded_goal_ids': ['explore__failed'],
            })
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(response.json()['candidates'][0]['goal_id'], 'explore__testgoal')
        self.assertEqual(explorer.plan.call_args.kwargs['excluded_goal_ids'], ['explore__failed'])
        self.assertFalse((self.telemetry / 'exploration_goal_command.json').exists())

    def test_exploration_dispatch_waits_for_adapter_ack_and_persists_goal(self):
        self.ready_exploration_state()
        explorer = Mock()
        explorer.plan.return_value = {
            'candidates': [self.exploration_candidate()],
            'coverage': {'ratio': .1},
        }
        original_save = web.save_json

        def acknowledge(path, value):
            original_save(path, value)
            if Path(path).name == 'exploration_goal_command.json':
                original_save(self.telemetry / 'exploration_goal_ack.json', {
                    'request_id': value['request_id'], 'status': 'accepted',
                })

        with patch.object(web, 'EXPLORER', explorer), patch.object(
                web, 'save_json', side_effect=acknowledge):
            response = self.client.post('/api/scene-graph/explore', json={})
        self.assertEqual(response.status_code, 200, response.text)
        payload = response.json()
        self.assertTrue(payload['accepted'])
        self.assertEqual(payload['goal']['estimated_new_points'], 120)
        self.assertIn('explore__testgoal', web.EXPLORATION_GOALS)
        command = json.loads((self.telemetry / 'exploration_goal_command.json').read_text())
        self.assertEqual(command['navigation_goal_map'], [0.0, 0.0, 0.0])

    def test_missing_exploration_preview_is_a_service_error(self):
        self.ready_exploration_state()
        with patch.object(web, 'EXPLORER', None), patch.object(
                web, 'SIM_SCENE_DIR', Path(self.temp.name) / 'missing-scene'):
            response = self.client.post('/api/scene-graph/exploration-plan', json={})
        self.assertEqual(response.status_code, 503)
        self.assertIn('PLY', response.json()['detail'])

    def write_camera_frame(self, timestamp=None):
        np.savez(self.telemetry / 'camera-frame.npz',
                 rgb=np.full((480, 640, 3), 80, dtype=np.uint8),
                 depth=np.full((480, 640), 2.0, dtype=np.float32),
                 robot_pose=np.asarray([0.0, 0.0, 0.0, 0.0]),
                 camera_offset=np.asarray([.069, -.047, .117]),
                 intrinsics=np.asarray([554.26, 554.26, 319.5, 239.5]),
                 timestamp=np.asarray(timestamp or time.time()))

    def test_hollow_frame_uses_rim_depth(self):
        scene = {**web.SCENE, 'gaussians': {'source_count': 1}, 'waypoints': {}}
        graph = web.HMSGSceneGraph(scene, memory_path=self.runtime / 'memory' / 'hmsg.json')
        depth = np.full((480, 640), 6.0, dtype=np.float32)
        depth[100:300, 200:225] = 2.0
        depth[100:300, 375:400] = 2.0
        np.savez(self.telemetry / 'camera-frame.npz',
                 rgb=np.zeros((480, 640, 3), dtype=np.uint8), depth=depth,
                 robot_pose=np.zeros(4), camera_offset=np.zeros(3),
                 intrinsics=np.asarray([554., 554., 319.5, 239.5]),
                 timestamp=np.asarray(time.time()), T_world_camera=np.eye(4))
        box = [{'label': '圆形框', 'bbox': [200/640, 100/480, 400/640, 300/480], 'confidence': .9}]
        review = {'confirmed': True, 'caption': '白色、独立的中空圆环'}
        with patch.multiple(web, SCENE=scene, SCENE_GRAPH=graph), patch.object(
                web, '_visual_detections', return_value=(box, 'test', 1)), patch.object(
                web, '_review_visual_crop', return_value=review):
            response = self.client.post('/api/scene-graph/ground', json={'query': '导航到圆形框'})
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(response.json()['grounding']['detections'][0]['depth_m'], 2.0)

    def test_grounding_records_exploration_view_and_survives_restart(self):
        self.write_camera_frame()
        web.EXPLORATION_GOALS['explore__testgoal'] = self.exploration_candidate()
        graph = web.HMSGSceneGraph(web.SCENE, memory_path=self.runtime / 'memory' / 'hmsg.json')
        model_response = Mock()
        model_response.raise_for_status.return_value = None
        model_response.json.return_value = {
            'choices': [{'message': {'content':
                '{"detections":[{"label":"盆栽","bbox":[0.4,0.4,0.6,0.6],"confidence":0.9}]}'}}],
        }
        with patch.object(web, 'SCENE_GRAPH', graph), patch.object(
                web.requests, 'post', return_value=model_response):
            response = self.client.post('/api/scene-graph/ground', json={
                'query': '找盆栽', 'exploration_goal_id': 'explore__testgoal',
            })
        self.assertEqual(response.status_code, 200, response.text)
        payload = response.json()
        self.assertEqual(payload['grounding']['detections_projected'], 1)
        self.assertEqual(payload['grounding']['exploration']['goal_id'], 'explore__testgoal')
        view_id = payload['grounding']['view_id']
        self.assertEqual(graph.views[view_id]['exploration']['estimated_new_points'], 120)
        restored = web.HMSGSceneGraph(web.SCENE, memory_path=self.runtime / 'memory' / 'hmsg.json')
        self.assertEqual(restored.views[view_id]['exploration']['goal_id'], 'explore__testgoal')
        self.assertEqual(len(restored.objects), 1)
        with patch.object(web, 'SCENE_GRAPH', restored):
            image = self.client.get(f'/api/scene-graph/views/{view_id}/image')
        self.assertEqual(image.status_code, 200)
        self.assertTrue(image.content.startswith(b'\x89PNG'))

    def test_grounding_records_clip_appearance_association(self):
        self.write_camera_frame()
        graph = web.HMSGSceneGraph(web.SCENE, memory_path=self.runtime / 'memory' / 'hmsg.json')
        graph.add_detected_object(
            object_id='remembered-plant', name='盆栽', category='盆栽',
            position=[2.8, -.047, .117], aliases=[], confidence=.9,
            evidence={'query': '盆栽', 'clip_embedding': [1.0, 0.0],
                      'embedding_model_id': graph.embedding_model_id})
        model_response = Mock()
        model_response.raise_for_status.return_value = None
        model_response.json.return_value = {
            'choices': [{'message': {'content':
                '{"detections":[{"label":"盆栽","bbox":[0.4,0.4,0.6,0.6],"confidence":0.9}]}'}}],
        }
        embeddings = {'model_id': graph.embedding_model_id,
                      'image_embeddings': [[1.0, 0.0], [1.0, 0.0]]}
        with patch.object(web, 'SCENE_GRAPH', graph), patch.object(
                web, 'embed_clip_inputs', return_value=embeddings), patch.object(
                web.requests, 'post', return_value=model_response):
            response = self.client.post('/api/scene-graph/ground', json={'query': '找盆栽'})
        self.assertEqual(response.status_code, 200, response.text)
        match = response.json()['matches'][0]
        self.assertEqual(match['object_id'], 'remembered-plant')
        self.assertEqual(match['observation_count'], 2)
        latest = match['evidence']['observations'][-1]
        self.assertEqual(latest['association_method'], 'category_spatial_and_clip_appearance')
        self.assertGreater(latest['association_score'], .99)

    def test_empty_grounding_still_persists_negative_view(self):
        self.write_camera_frame()
        graph = web.HMSGSceneGraph(web.SCENE, memory_path=self.runtime / 'memory' / 'hmsg.json')
        model_response = Mock()
        model_response.raise_for_status.return_value = None
        model_response.json.return_value = {
            'choices': [{'message': {'content': '{"detections":[]}'}}],
        }
        with patch.object(web, 'SCENE_GRAPH', graph), patch.object(
                web.requests, 'post', return_value=model_response):
            response = self.client.post('/api/scene-graph/ground', json={'query': '找不存在的物体'})
        self.assertEqual(response.status_code, 200, response.text)
        self.assertEqual(response.json()['matches'], [])
        self.assertEqual(len(graph.views), 1)
        self.assertEqual(len(graph.objects), 0)
        self.assertTrue((self.runtime / 'memory' / 'hmsg.json').is_file())

    def test_user_correction_api_preserves_visual_verification_state(self):
        graph = web.HMSGSceneGraph(web.SCENE, memory_path=self.runtime / 'memory' / 'hmsg.json')
        graph.waypoints = {'one_point_1': {'name': '区域 1', 'position': [0.0, 0.0, 0.0]}}
        graph.add_detected_object(
            object_id='plant', name='盆栽', category='盆栽', position=[0.0, 0.0, .4],
            aliases=[], confidence=.9, evidence={'query': '盆栽'})
        with patch.object(web, 'SCENE_GRAPH', graph):
            response = self.client.post('/api/scene-graph/correction', json={
                'object_id': 'plant', 'waypoint_id': 'one_point_1', 'note': '用户说在区域 1',
            })
            invalid = self.client.post('/api/scene-graph/correction', json={
                'object_id': 'plant', 'waypoint_id': 'missing', 'note': '无效区域',
            })
        self.assertEqual(response.status_code, 200, response.text)
        self.assertFalse(response.json()['visual_confirmation'])
        self.assertIsNone(response.json()['object']['verification'])
        self.assertEqual(response.json()['object']['user_corrections'][-1]['waypoint_id'], 'one_point_1')
        self.assertEqual(invalid.status_code, 422)

    def test_grounding_rejects_mismatched_exploration_pose_before_vlm_call(self):
        self.write_camera_frame()
        web.EXPLORATION_GOALS['explore__testgoal'] = self.exploration_candidate()
        frame_path = self.telemetry / 'camera-frame.npz'
        with np.load(frame_path) as frame:
            values = {key: frame[key] for key in frame.files}
        values['robot_pose'] = np.asarray([2.0, 0.0, 0.0, 0.0])
        np.savez(frame_path, **values)
        with patch.object(web.requests, 'post') as model_call:
            response = self.client.post('/api/scene-graph/ground', json={
                'query': '找盆栽', 'exploration_goal_id': 'explore__testgoal',
            })
        self.assertEqual(response.status_code, 409)
        model_call.assert_not_called()


if __name__ == '__main__':
    unittest.main()
