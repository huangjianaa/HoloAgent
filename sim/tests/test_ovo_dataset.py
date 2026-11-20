"""Tests for synthetic PLY-to-OVO RGB-D dataset export."""
import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from export_ovo_dataset import camera_to_world, export_dataset
from ply_projection import CAMERA_OFFSET


class OvoDatasetExportTests(unittest.TestCase):
    def test_camera_convention_matches_projection(self):
        transform = camera_to_world([0.0, 0.0, 0.0, 0.0])
        np.testing.assert_allclose(transform[:3, 3], CAMERA_OFFSET)
        np.testing.assert_allclose((transform @ np.asarray([1.0, 0, 0, 1]))[:3],
                                   np.asarray(CAMERA_OFFSET) + [0.0, -1.0, 0.0])
        np.testing.assert_allclose((transform @ np.asarray([0, 0, 1.0, 1]))[:3],
                                   np.asarray(CAMERA_OFFSET) + [1.0, 0.0, 0.0])

    def test_g1_files_and_pose_roundtrip(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            scene_dir = root / 'scene'
            scene_dir.mkdir()
            rng = np.random.default_rng(12)
            points = np.zeros((100, 8), dtype='<f4')
            points[:50, 0] = rng.uniform(2.0, 4.0, 50)
            points[50:, 0] = rng.uniform(-4.0, -2.0, 50)
            points[:, 1] = rng.uniform(-1.0, 1.0, 100)
            points[:, 2] = rng.uniform(.2, 1.2, 100)
            points[:, 3:6] = .5
            points[:, 6] = .1
            points[:, 7] = 1.0
            points.tofile(scene_dir / 'flyfield-preview.bin')
            (scene_dir / 'scene.json').write_text(json.dumps({
                'id': 'test-scene', 'spawn': [0.0, 0.0, .01], 'waypoints': {},
            }))
            output = root / 'dataset'
            metadata = export_dataset(scene_dir, output, headings=2)
            self.assertEqual(metadata['frame_count'], 2)
            self.assertFalse(metadata['physical_sensor_capture'])
            self.assertEqual(metadata['modality'], 'synthetic_scan_derived_virtual_rgbd')
            colors = sorted((output / 'color').glob('*.png'))
            depths = sorted((output / 'depth').glob('*.png'))
            self.assertEqual(len(colors), len(depths))
            self.assertEqual(len(colors), 2)
            with Image.open(depths[0]) as depth:
                self.assertEqual(depth.mode, 'I;16')
                self.assertEqual(depth.size, (640, 480))
            poses = np.loadtxt(output / 'poses.txt')
            self.assertEqual(poses.shape, (2, 8))
            with self.assertRaises(FileExistsError):
                export_dataset(scene_dir, output, headings=2)


if __name__ == '__main__':
    unittest.main()
