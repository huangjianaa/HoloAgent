"""Deterministic tests for PLY perceptual-frontier exploration."""
import math
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from active_explorer import PLYPerceptualExplorer


def make_map(width=20, height=20, resolution=.5):
    cells = np.zeros((height, width), dtype=np.int8)
    cells[[0, -1], :] = 100
    cells[:, [0, -1]] = 100
    return {
        'width': width, 'height': height, 'resolution': resolution,
        'origin': {'x': 0.0, 'y': 0.0}, 'data': cells.ravel().tolist(),
    }


def make_preview(points):
    data = np.zeros((len(points), 8), dtype='<f4')
    data[:, :3] = points
    data[:, 3:6] = .5
    data[:, 6] = .05
    data[:, 7] = 1.0
    temporary = tempfile.NamedTemporaryFile(suffix='.bin', delete=False)
    temporary.write(data.tobytes())
    temporary.close()
    return Path(temporary.name)


def scene_fixture():
    return {
        'id': 'exploration-test', 'bounds': [0.0, 0.0, 10.0, 10.0],
        'waypoints': {
            'one_point_1': {'name': '东北', 'position': [7.5, 7.5, 0.0]},
            'one_point_2': {'name': '东南', 'position': [7.5, 2.5, 0.0]},
        },
    }


class PerceptualExplorerTests(unittest.TestCase):
    def setUp(self):
        rng = np.random.default_rng(42)
        northeast = np.column_stack((
            rng.uniform(7.7, 8.1, 100), rng.uniform(7.7, 8.1, 100),
            rng.uniform(.6, 1.0, 100)))
        southeast = np.column_stack((
            rng.uniform(7.7, 8.1, 100), rng.uniform(1.9, 2.3, 100),
            rng.uniform(.6, 1.0, 100)))
        self.path = make_preview(np.vstack((northeast, southeast)))
        self.addCleanup(self.path.unlink)
        self.explorer = PLYPerceptualExplorer(scene_fixture(), self.path)
        self.robot = [2.5, 5.0, 0.0, math.pi / 4]
        self.initial_view = {'id': 'initial', 'robot_pose_map': self.robot}

    def plan(self, views, **kwargs):
        return self.explorer.plan(
            map_data=make_map(), robot_pose=self.robot, views=views, **kwargs)

    def test_next_pose_observes_uncovered_cluster(self):
        result = self.plan([self.initial_view])
        self.assertTrue(result['candidates'], result)
        best = result['candidates'][0]
        self.assertGreater(best['estimated_new_points'], 10)
        self.assertLess(abs(math.atan2(
            math.sin(best['navigation_goal_map'][2] + math.pi / 4),
            math.cos(best['navigation_goal_map'][2] + math.pi / 4))), .9)
        self.assertLess(result['coverage']['ratio'], 1.0)
        self.assertEqual(best['nearest_region'], 'one_point_2')

    def test_new_view_is_accumulated_and_failed_goal_can_be_excluded(self):
        first = self.plan([self.initial_view])['candidates'][0]
        excluded = self.plan(
            [self.initial_view], excluded_goal_ids=[first['goal_id']])
        self.assertTrue(excluded['candidates'])
        self.assertNotEqual(excluded['candidates'][0]['goal_id'], first['goal_id'])

        explored_view = {
            'id': 'explored', 'robot_pose_map': [
                *first['navigation_goal_map'][:2], 0.0,
                first['navigation_goal_map'][2]],
        }
        covered = self.plan([self.initial_view, explored_view])
        self.assertEqual(covered['candidates'], [])
        self.assertEqual(covered['reason'], 'preview_coverage_exhausted')
        self.assertEqual(covered['coverage']['ratio'], 1.0)

    def test_unreachable_space_never_supplies_a_goal(self):
        scene = scene_fixture()
        path = make_preview(np.asarray([[8.0, 5.0, .8]] * 30))
        self.addCleanup(path.unlink)
        explorer = PLYPerceptualExplorer(scene, path)
        map_data = make_map()
        cells = np.asarray(map_data['data']).reshape((20, 20))
        cells[:, 10] = 100
        map_data['data'] = cells.ravel().tolist()
        result = explorer.plan(
            map_data=map_data, robot_pose=[2.5, 5.0, 0.0, 0.0], views=[])
        for candidate in result['candidates']:
            self.assertLess(candidate['navigation_goal_map'][0], 5.0)
            self.assertGreater(candidate['estimated_new_points'], 0)

    def test_wall_occludes_scan_points_and_negative_view_coverage(self):
        scene = scene_fixture()
        path = make_preview(np.asarray([[8.0, 5.0, .8]] * 30))
        self.addCleanup(path.unlink)
        explorer = PLYPerceptualExplorer(scene, path)
        map_data = make_map()
        cells = np.asarray(map_data['data']).reshape((20, 20))
        cells[:, 10] = 100
        map_data['data'] = cells.ravel().tolist()
        robot = [2.5, 5.0, 0.0, 0.0]
        result = explorer.plan(
            map_data=map_data, robot_pose=robot,
            views=[{'id': 'blocked-view', 'robot_pose_map': robot}])
        self.assertEqual(result['coverage']['observed_points'], 0)
        self.assertEqual(result['candidates'], [])

    def test_first_obstacle_surface_is_visible_with_tolerance(self):
        scene = scene_fixture()
        rng = np.random.default_rng(7)
        points = np.column_stack((rng.uniform(4.9, 5.2, 30),
                                  rng.uniform(4.8, 5.2, 30),
                                  rng.uniform(.7, .9, 30)))
        path = make_preview(points)
        self.addCleanup(path.unlink)
        explorer = PLYPerceptualExplorer(scene, path)
        map_data = make_map()
        cells = np.asarray(map_data['data']).reshape((20, 20))
        cells[:, 10] = 100
        map_data['data'] = cells.ravel().tolist()
        result = explorer.plan(
            map_data=map_data, robot_pose=[2.5, 5.0, 0.0, 0.0], views=[])
        self.assertTrue(result['candidates'], result)
        self.assertGreater(result['candidates'][0]['estimated_new_points'], 0)

    def test_unknown_cells_and_invalid_robot_pose_are_rejected(self):
        map_data = make_map()
        map_data['data'] = [-1] * 400
        with self.assertRaisesRegex(ValueError, '不在可通行'):
            self.explorer.plan(
                map_data=map_data, robot_pose=self.robot, views=[])
        with self.assertRaisesRegex(ValueError, '非有限'):
            self.explorer.plan(
                map_data=make_map(), robot_pose=[math.nan, 0, 0, 0], views=[])

    def test_frustum_uses_camera_pose_and_range(self):
        points = np.asarray([
            [3.0, 0.0, .117], [-1.0, 0.0, .117],
            [3.0, 3.0, .117], [20.0, 0.0, .117],
        ])
        visible = self.explorer.visible_mask(points, [0.0, 0.0, 0.0, 0.0])
        self.assertEqual(visible.tolist(), [True, False, False, False])


if __name__ == '__main__':
    unittest.main()
