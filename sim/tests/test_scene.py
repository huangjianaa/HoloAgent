"""The PLY-derived map, collision world and waypoints must stay aligned."""
from collections import deque
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch
import xml.etree.ElementTree as ET

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import scene as scene_module
from scene import generate


class SceneTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.temp = tempfile.TemporaryDirectory()
        cls.directory = Path(cls.temp.name)
        cls.scene = generate(cls.directory)
        cls.scene_patch = patch.object(scene_module, 'SCENE', cls.scene)
        cls.scene_patch.start()
        cls.waypoints = {
            key: tuple(value['position'][:2])
            for key, value in cls.scene['waypoints'].items()
        }

    @classmethod
    def tearDownClass(cls):
        cls.scene_patch.stop()
        cls.temp.cleanup()

    def test_landmarks_connected_with_robot_clearance(self):
        # Search free centres for a radius 0.3 m robot (Nav2 uses radius 0.22 m).
        step = .1
        xmin, ymin, xmax, ymax = self.scene['bounds']
        width, height = round((xmax - xmin) / step), round((ymax - ymin) / step)

        def cell(xy):
            return (round((xy[0] - xmin) / step), round((xy[1] - ymin) / step))

        free = {
            (i, j) for i in range(1, width) for j in range(1, height)
            if not scene_module.occupied(xmin + i * step, ymin + j * step, .3)
        }
        start = cell(self.scene['spawn'])
        seen = {start}
        queue = deque([start])
        self.assertIn(start, free)
        while queue:
            x, y = queue.popleft()
            for point in ((x + 1, y), (x - 1, y), (x, y + 1), (x, y - 1)):
                if point in free and point not in seen:
                    seen.add(point)
                    queue.append(point)
        self.assertEqual(len(self.waypoints), 4)
        for key, xy in self.waypoints.items():
            self.assertIn(cell(xy), seen, key + ' is blocked or disconnected')

    def test_export_geometry_and_map_alignment(self):
        world = ET.parse(self.directory / 'flyfield.world').getroot().find('world')
        obstacle_model = next(
            model for model in world.findall('model')
            if model.attrib['name'] == 'ply_scan_obstacles')
        collisions = obstacle_model.findall('link/collision')
        self.assertEqual(len(collisions), len(self.scene['objects']))
        for collision, obj in zip(collisions, self.scene['objects']):
            pose = [float(value) for value in collision.findtext('pose').split()[:3]]
            size = [float(value) for value in collision.findtext('geometry/box/size').split()]
            np.testing.assert_allclose(pose, obj['position'])
            np.testing.assert_allclose(size, obj['size'])
        self.assertEqual(world.find('plugin').attrib['filename'], 'libgazebo_ros_state.so')

        header, dimensions, _, pixels = (
            self.directory / 'flyfield.pgm').read_bytes().split(b'\n', 3)
        width, height = map(int, dimensions.split())
        self.assertEqual(header, b'P5')
        self.assertEqual(len(pixels), width * height)
        metadata = yaml.safe_load((self.directory / 'flyfield.yaml').read_text())
        xmin, ymin, _, _ = self.scene['bounds']
        resolution = self.scene['resolution']
        self.assertEqual(metadata['origin'], [xmin, ymin, 0.0])
        self.assertEqual(metadata['resolution'], resolution)
        self.assertEqual((width, height), (
            round((self.scene['bounds'][2] - xmin) / resolution),
            round((self.scene['bounds'][3] - ymin) / resolution),
        ))

        def pixel(x, y):
            column = int((x - xmin) / resolution)
            row = height - 1 - int((y - ymin) / resolution)
            return pixels[row * width + column]

        # Every merged collision centre must be occupied in the unflipped PGM;
        # every generated navigation pose must remain free.
        for obj in self.scene['objects']:
            self.assertEqual(pixel(*obj['position'][:2]), 0, obj['id'])
        for xy in self.waypoints.values():
            self.assertEqual(pixel(*xy), 254)

    def test_scene_metadata_describes_the_actual_ply(self):
        scene = json.loads((self.directory / 'scene.json').read_text())
        self.assertEqual(scene['id'], 'flyfield-scanner-v1')
        self.assertEqual(scene['point_cloud']['source'], 'flyfield-scanner.ply')
        self.assertEqual(scene['point_cloud']['vertex_count'], 3_451_651)
        self.assertLessEqual(scene['point_cloud']['preview_count'], 500_000)
        self.assertEqual(scene['coordinate_transform']['matrix'], [
            [1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1],
        ])
        preview = np.fromfile(self.directory / 'flyfield-preview.bin', dtype='<f4')
        self.assertEqual(preview.size, scene['point_cloud']['preview_count'] * 8)
        self.assertTrue(np.isfinite(preview).all())


if __name__ == '__main__':
    unittest.main()
