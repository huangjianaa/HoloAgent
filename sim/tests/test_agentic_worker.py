"""Worker-level recovery tests with a deterministic AgentOS/Nav2 fixture."""
import json
import os
from pathlib import Path
import sys
import tempfile
import time
import types
import unittest
from unittest.mock import Mock, patch

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'sim'))
import agentic_worker


class ExplorationWorkerTests(unittest.TestCase):
    def make_runner(self, root):
        created = []

        class FakeRunner:
            def __init__(self, *args, **kwargs):
                self.output_root = kwargs['output_root']
                self.control_center_url = 'http://control'
                self.robot_urls = {11: 'http://robot'}
                self.supported_navigation_targets = set()
                self.monitor = {'status': 'running', 'subtasks': [], 'events': []}
                self._NAV_WAIT_TIMEOUT_SEC = 1.0
                self._HTTP_TIMEOUT_SEC = 1.0
                created.append(self)

            def _append_event(self, event_type, payload):
                self.monitor['events'].append({'event_type': event_type, 'payload': payload})

            def _update_monitor(self, **updates):
                self.monitor.update(updates)

            def run(self, instruction):
                return 0

        module = types.SimpleNamespace(LongHorizonTextRunner=FakeRunner)
        output = root / 'task'
        with patch.dict(sys.modules, {'long_horizon_text_runner': module}), patch.object(
                sys, 'argv', ['agentic_worker.py', '--instruction', '去点位1',
                              '--output', str(output)]), patch.dict(
                os.environ, {'AGENTIC_RUNTIME_DIR': str(root)}):
            self.assertEqual(agentic_worker.main(), 0)
        self.assertEqual(len(created), 1)
        return created[0]

    def test_aborted_goal_is_excluded_and_fresh_view_resumes_search(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            telemetry = root / 'telemetry'
            telemetry.mkdir()
            os.environ['SIM_TELEMETRY_DIR'] = str(telemetry)
            self.addCleanup(os.environ.pop, 'SIM_TELEMETRY_DIR', None)
            runner = self.make_runner(root)
            clock = [time.time()]
            goals = [
                {'goal_id': 'explore__aborted', 'navigation_goal_map': [1.0, 0.0, 0.0],
                 'estimated_new_points': 100, 'estimated_visible_points': 120,
                 'coverage_gain': .1, 'travel_distance_m': 1.0, 'nearest_region': None},
                {'goal_id': 'explore__observed', 'navigation_goal_map': [2.0, 0.0, 1.57],
                 'estimated_new_points': 80, 'estimated_visible_points': 100,
                 'coverage_gain': .08, 'travel_distance_m': 2.0, 'nearest_region': None},
            ]
            requests = []

            def post(url, payload=None, timeout=None, **kwargs):
                payload = kwargs.get('json', payload)
                requests.append({'url': url, 'json': payload})
                index = len(requests) - 1
                response = Mock(ok=True)
                if index < 2:
                    goal = goals[index]
                    (telemetry / 'state.json').write_text(json.dumps({
                        'last_result': {
                            'target': goal['goal_id'], 'status': 6 if index == 0 else 4,
                            'timestamp': time.time(),
                        },
                    }))
                    response.json.return_value = {
                        'accepted': True, 'submitted_at': time.time() - .1,
                        'goal': goal, 'coverage': {'ratio': .2},
                    }
                else:
                    response.json.return_value = {
                        'accepted': False, 'reason': 'preview_coverage_exhausted',
                        'coverage': {'ratio': .8},
                    }
                return response

            initial = {'grounding': {'view_id': 'initial'}, 'matches': []}
            grounded = {'grounding': {'view_id': 'explored'}, 'matches': []}

            def fresh_camera():
                clock[0] += 1.0
                return {'timestamp': clock[0]}

            with patch.object(agentic_worker.requests, 'post', side_effect=post), patch.object(
                    runner, '_read_camera_state', side_effect=fresh_camera), patch.object(
                    runner, '_request_visual_grounding', return_value=(grounded, None)) as ground:
                result = runner._active_explore('找盆栽', initial)

            self.assertEqual(requests[1]['json']['excluded_goal_ids'], ['explore__aborted'])
            ground.assert_called_once_with('找盆栽', exploration_goal_id='explore__observed')
            self.assertNotIn('grounding_error', result)
            events = runner.monitor['events']
            failed = next(event for event in events
                          if event['event_type'] == 'active_exploration_waypoint_failed')
            self.assertEqual(failed['payload']['target'], 'explore__aborted')
            self.assertTrue(failed['payload']['excluded_from_replanning'])
            self.assertTrue(any(event['event_type'] == 'active_exploration_view_recorded'
                                for event in events))
            self.assertEqual(events[-1]['event_type'], 'active_exploration_finished')

    def test_user_correction_is_recorded_as_text_evidence(self):
        with tempfile.TemporaryDirectory() as tmp:
            runner = self.make_runner(Path(tmp))
            runner.semantic_verification = {'object_id': 'plant', 'verified': False}
            runner.requested_exploration_waypoint = 'one_point_1'
            response = Mock(ok=True)
            response.json.return_value = {'visual_confirmation': False}
            with patch.object(agentic_worker.requests, 'post', return_value=response) as post:
                self.assertTrue(runner._record_user_correction('目标在区域 1'))
            payload = post.call_args.kwargs['json']
            self.assertEqual(payload['object_id'], 'plant')
            self.assertEqual(payload['waypoint_id'], 'one_point_1')
            self.assertNotIn('verified', payload)
            self.assertNotIn('position', payload)
            self.assertEqual(runner.monitor['events'][-1]['event_type'],
                             'scene_memory_user_correction_recorded')

    def test_approach_observations_require_new_pixels_of_the_same_instance(self):
        with tempfile.TemporaryDirectory() as tmp:
            runner = self.make_runner(Path(tmp))
            original = {'object_id': 'frame', 'name': '圆形框', 'category': '圆形框',
                        'source': 'virtual_rgbd_vlm', 'center_map': [4., -2., 1.]}
            other = {**original, 'object_id': 'clock', 'center_map': [0., 4., 1.]}

            def result(timestamp, image_hash, match):
                return {'grounding': {'frame_timestamp': timestamp, 'frame_id': f'episode:{timestamp}',
                                      'frame_sha256': image_hash}, 'matches': [match]}

            first = result(10, 'original', original)
            duplicate = result(11, 'original', original)
            substitute = result(12, 'other', other)
            fresh = result(12, 'new', {**original, 'latest_center_map': [4.2, -2.1, 1.]})
            with patch.object(runner, '_request_visual_grounding', side_effect=[
                    (duplicate, None), (substitute, None)]) as ground:
                self.assertEqual(len(runner._observe_approach_target('导航到圆形框', original, first)), 1)
            self.assertEqual([call.kwargs['min_frame_timestamp'] for call in ground.call_args_list], [10, 11])
            with patch.object(runner, '_request_visual_grounding', side_effect=[
                    (duplicate, None), (fresh, None)]):
                observations = runner._observe_approach_target('导航到圆形框', original, first)
            self.assertEqual([item['frame_sha256'] for item in observations], ['original', 'new'])

    def test_unseen_at_arrival_can_use_pre_navigation_frames_and_measured_pose(self):
        with tempfile.TemporaryDirectory() as tmp:
            runner = self.make_runner(Path(tmp))
            runner.object_goals = True
            now = time.time()
            target = 'scene_object__frame'
            expected = {'object_id': 'frame', 'name': '圆形框', 'category': '圆形框',
                        'center_map': [4., -2., 1.]}
            substitute = {**expected, 'object_id': 'clock', 'center_map': [0., 4., 1.]}
            runner.navigation_started = now - 2
            runner.semantic_nav_goal = {'target_id': target, 'object_center_map': [4., -2., 1.],
                                        'navigation_goal_map': [5.8, -2., 3.14], 'staging': False}
            runner.approach_observations = [{'center_map': [4., -2., 1.]}, {'center_map': [4.1, -2., 1.]}]
            state = {'world_pose': {'x': 5.9, 'y': -2.}, 'world_pose_updated_at': now,
                     'last_result': {'target': target, 'status': 4, 'timestamp': now}}
            result = {'matches': [substitute], 'grounding': {'robot_pose_map': [5.9, -2., 0., 3.14]}}
            with patch.object(runner, '_read_camera_state', return_value={'timestamp': now + 1}), patch.object(
                    runner, '_request_visual_grounding', return_value=(result, None)), patch.object(
                    runner, '_scan_additional_views') as scan, patch.object(runner, '_record_semantic_verification') as memory:
                self.assertTrue(runner._verify_semantic_arrival(target, expected, state))
                scan.assert_not_called()
                memory.assert_not_called()
            self.assertEqual(runner.semantic_verification['object_id'], 'frame')
            self.assertEqual(runner.monitor['events'][-1]['event_type'], 'semantic_arrival_position_confirmed')
            self.assertIsNone(runner._approach_position_evidence(target, {**state, 'world_pose': {'x': 8., 'y': -2.}}))
            self.assertIsNone(runner._approach_position_evidence(target, {**state, 'last_result': {**state['last_result'], 'status': 6}}))
            self.assertIsNone(runner._approach_position_evidence(target, {**state, 'world_pose_updated_at': now - 4}))

    def test_inconclusive_arrival_stops_without_selecting_another_object(self):
        with tempfile.TemporaryDirectory() as tmp:
            runner = self.make_runner(Path(tmp))
            runner.plan_path = Path(tmp) / 'plan.yaml'
            original = {'object_id': 'frame', 'name': '圆形框', 'target_id': 'scene_object__frame',
                        'center_map': [4., -2., 1.]}
            other = {**original, 'object_id': 'clock', 'target_id': 'scene_object__clock'}

            def execute(_):
                runner.semantic_verification = {'verified': False, 'reason': '到点但缺少复核证据'}
                return False

            with patch.object(runner, '_request_visual_grounding', side_effect=[
                    ({'matches': [original]}, None), ({'matches': [other]}, None)]) as ground, patch.object(
                    runner, '_request_fast_retrieval'), patch.object(runner, '_observe_approach_target', return_value=[]), patch.object(
                    runner, '_validate_and_normalize_dag', side_effect=lambda dag: dag), patch.object(
                    runner, '_write_yaml'), patch.object(runner, 'virtual_validate', create=True, return_value=True), patch.object(
                    runner, 'execute', create=True, side_effect=execute):
                with self.assertRaisesRegex(RuntimeError, '到点但缺少复核证据'):
                    runner._run_object_goal('导航到圆形框')
            ground.assert_called_once()
            self.assertEqual(set(runner.semantic_by_target), {'scene_object__frame'})

    def test_worker_loads_persistent_hmsg_before_planning(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            graph = agentic_worker.HMSGSceneGraph(
                agentic_worker.SCENE, memory_path=root / 'memory' / 'hmsg.json')
            graph.add_detected_object(
                object_id='remembered-plant', name='记忆盆栽', category='盆栽',
                position=[0.0, 0.0, .4], aliases=['前台绿植'], confidence=.9,
                evidence={'observed_at': '2026-11-20T00:00:00+00:00'})
            runner = self.make_runner(root)
            remembered = runner.scene_graph.get_object('remembered-plant')
            self.assertIsNotNone(remembered)
            self.assertEqual(remembered['name'], '记忆盆栽')
            matches = runner.scene_graph.search('找前台绿植')['matches']
            self.assertEqual([match['object_id'] for match in matches], ['remembered-plant'])

    def test_navigation_timeout_cancels_goal_before_replanning(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            telemetry = root / 'telemetry'
            telemetry.mkdir()
            os.environ['SIM_TELEMETRY_DIR'] = str(telemetry)
            self.addCleanup(os.environ.pop, 'SIM_TELEMETRY_DIR', None)
            runner = self.make_runner(root)
            runner._NAV_WAIT_TIMEOUT_SEC = .05
            goal = {'goal_id': 'explore__timeout', 'navigation_goal_map': [1.0, 0.0, 0.0],
                    'estimated_new_points': 100, 'estimated_visible_points': 120,
                    'coverage_gain': .1, 'travel_distance_m': 1.0, 'nearest_region': None}
            (telemetry / 'state.json').write_text(json.dumps({
                'target': goal['goal_id'], 'last_result': {},
            }))
            accepted = Mock(ok=True)
            accepted.json.return_value = {
                'accepted': True, 'submitted_at': time.time() - .1,
                'goal': goal, 'coverage': {'ratio': .2},
            }
            exhausted = Mock(ok=True)
            exhausted.json.return_value = {
                'accepted': False, 'reason': 'no_safe_candidate', 'coverage': {},
            }

            def confirm_stop(url):
                (telemetry / 'state.json').write_text(json.dumps({
                    'target': None, 'last_result': {},
                }))
                return True

            with patch.object(agentic_worker.requests, 'post',
                              side_effect=[accepted, exhausted]) as post, patch.object(
                    runner, '_post_json', side_effect=confirm_stop) as stop:
                result = runner._active_explore('找盆栽', {
                    'grounding': {'view_id': 'initial'}, 'matches': []})
            stop.assert_called_once_with('http://robot/api/navigation/stop')
            self.assertEqual(post.call_count, 2)
            self.assertEqual(post.call_args_list[1].kwargs['json']['excluded_goal_ids'],
                             ['explore__timeout'])
            self.assertNotIn('grounding_error', result)
            self.assertTrue(any(event['event_type'] == 'active_exploration_goal_cancelled'
                                for event in runner.monitor['events']))

    def test_target_found_stops_additional_navigation(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            telemetry = root / 'telemetry'
            telemetry.mkdir()
            os.environ['SIM_TELEMETRY_DIR'] = str(telemetry)
            self.addCleanup(os.environ.pop, 'SIM_TELEMETRY_DIR', None)
            runner = self.make_runner(root)
            goal = {'goal_id': 'explore__found', 'navigation_goal_map': [1.0, 0.0, 0.0],
                    'estimated_new_points': 100, 'estimated_visible_points': 120,
                    'coverage_gain': .1, 'travel_distance_m': 1.0, 'nearest_region': None}
            (telemetry / 'camera-state.json').write_text(json.dumps({'timestamp': 1.0}))
            (telemetry / 'state.json').write_text(json.dumps({
                'last_result': {'target': goal['goal_id'], 'status': 4, 'timestamp': time.time()},
            }))
            response = Mock(ok=True)
            response.json.return_value = {
                'accepted': True, 'submitted_at': time.time() - .1,
                'goal': goal, 'coverage': {'ratio': .2},
            }

            camera_clock = [time.time()]

            def fresh_camera():
                camera_clock[0] += 1.0
                return {'timestamp': camera_clock[0]}

            found = {'grounding': {'view_id': 'found'}, 'matches': [
                {'kind': 'object', 'name': '盆栽', 'object_id': 'plant'}],
            }
            with patch.object(agentic_worker.requests, 'post', return_value=response) as post, patch.object(
                    runner, '_read_camera_state', side_effect=fresh_camera), patch.object(
                    runner, '_request_visual_grounding',
                    side_effect=[(None, '相机帧暂时过期'), (found, None)]) as ground:
                result = runner._active_explore('找盆栽', {
                    'grounding': {'view_id': 'initial'}, 'matches': []})
            self.assertEqual(post.call_count, 1)
            self.assertEqual(ground.call_count, 2)
            self.assertEqual(result['matches'][0]['object_id'], 'plant')
            self.assertEqual(runner.monitor['events'][-1]['event_type'],
                             'active_exploration_target_found')


if __name__ == '__main__':
    unittest.main()
