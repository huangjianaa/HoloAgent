"""Exercise the same native rasterizer used by the live ROS RGB-D source."""
from io import BytesIO
from pathlib import Path
import shutil
import socket
import subprocess
import sys
import tempfile
import threading
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from gaussian_render import GaussianRenderer, camera_transforms, pack_gaussians
from image_codec import encode_rgb_png
from gsplat_camera import COUNT, PIXELS, VIEW, GsplatCamera
from observed_map import ObservedMap, online_frontiers


class GaussianRGBDTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if not shutil.which('c++'):
            raise unittest.SkipTest('The C++ compiler used by the simulation is absent.')
        cls.directory = tempfile.TemporaryDirectory()
        cls.directory_path = Path(cls.directory.name)
        cls.library_path = cls.directory_path / 'raster.so'
        subprocess.run(
            ['c++', '-O2', '-fopenmp', '-std=c++17', '-shared', '-fPIC',
             str(Path(__file__).resolve().parents[1] / 'gaussian_raster.cpp'),
             '-o', str(cls.library_path)], check=True)

    @classmethod
    def tearDownClass(cls):
        cls.directory.cleanup()

    def test_optical_depth_front_occlusion_and_invalid_background(self):
        _, matrix = camera_transforms((2, -3, .01, 1.1))
        positions = [(matrix @ [0., 0., distance, 1.])[:3] for distance in (3., 2.)]
        packed = np.zeros((2, 13), dtype='<f4')
        packed[:, :3] = positions
        packed[:, 3:6] = [[0., 0., 1.], [1., 0., 0.]]
        packed[:, 6] = .98
        packed[:, (7, 10, 12)] = .015
        data = self.directory_path / 'scene.bin'
        packed.tofile(data)
        camera = GaussianRenderer(data, self.library_path)
        rgb, depth, count, _, optical = camera.render((2, -3, .01, 1.1), 65, 49, (60., 60., 32., 24.))
        self.assertEqual(count, 2)
        self.assertAlmostEqual(float(depth[24, 32]), 2., places=5)
        self.assertGreater(int(rgb[24, 32, 0]), 235)
        self.assertLess(int(rgb[24, 32, 2]), 10)
        self.assertTrue(np.isnan(depth[0, 0]))
        np.testing.assert_allclose((optical @ [0, 0, depth[24, 32], 1])[:3],
                                   positions[1], atol=1e-5)

    def test_covariance_uses_wxyz_and_log_scales(self):
        fields = ['x', 'y', 'z', 'opacity', *(f'rot_{i}' for i in range(4)),
                  *(f'scale_{i}' for i in range(3)), *(f'f_dc_{i}' for i in range(3))]
        vertices = np.zeros(1, dtype=[(field, '<f4') for field in fields])
        vertices['rot_0'] = vertices['rot_3'] = np.sqrt(.5)
        vertices['scale_0'] = np.log(2)
        output = self.directory_path / 'rotated.bin'
        self.assertEqual(pack_gaussians(vertices, [0], output), 1)
        result = np.fromfile(output, dtype='<f4')
        np.testing.assert_allclose(result[3:7], [.5]*4)
        np.testing.assert_allclose(result[7:], [1, 0, 0, 4, 0, 1], atol=1e-6)


class OnlineMappingTests(unittest.TestCase):
    def test_rays_update_only_observed_cells_and_keep_hit(self):
        mapping = ObservedMap(80, 80, .1, (-4., -4.))
        self.assertTrue(all(cell == -1 for cell in mapping.snapshot()['data']))
        mapping.observe({'x':0., 'y':0., 'yaw':0.}, [2., np.nan], 0., np.pi/2, .1, 3.)
        grid = np.asarray(mapping.snapshot()['data']).reshape(80, 80)
        self.assertEqual(grid[40, 53], 0)
        self.assertEqual(grid[40, 59], 100)
        self.assertEqual(grid[40, 67], -1)
        self.assertEqual(grid[60, 40], -1)

    def test_frontier_goals_stay_in_observed_free_cells(self):
        mapping = ObservedMap(80, 80, .1, (-4., -4.))
        pose = {'x':0., 'y':0., 'yaw':0.}
        mapping.observe(pose, [float('inf')]*360, 0., np.pi/180, .1, 2.)
        snapshot = mapping.snapshot()
        result = online_frontiers(snapshot, pose, set(), 4)
        self.assertGreater(len(result['candidates']), 0)
        for candidate in result['candidates']:
            x, y, _ = candidate['navigation_goal_map']
            row, col = round((y+4)/.1-.5), round((x+4)/.1-.5)
            self.assertEqual(snapshot['data'][row*80+col], 0)
        blocked = {result['candidates'][0]['goal_id']}
        self.assertTrue(all(candidate['goal_id'] not in blocked for candidate in
                            online_frontiers(snapshot, pose, blocked, 4)['candidates']))

class ImageCodecTests(unittest.TestCase):
    def test_crop_png_uses_actual_dimensions(self):
        from PIL import Image
        crop = np.arange(11*17*3, dtype=np.uint8).reshape(11, 17, 3)
        decoded = Image.open(BytesIO(encode_rgb_png(crop)))
        self.assertEqual(decoded.size, (17, 11))
        np.testing.assert_array_equal(np.asarray(decoded), crop)

class GsplatCameraClientTests(unittest.TestCase):
    def exchange(self, payload):
        with tempfile.TemporaryDirectory() as root:
            path = str(Path(root) / 'camera.sock')
            with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as server:
                server.bind(path)
                server.listen(1)

                def send():
                    connection, _ = server.accept()
                    with connection, connection.makefile('rb') as request:
                        self.view = VIEW.unpack(request.read(VIEW.size))
                        connection.sendall(payload)

                thread = threading.Thread(target=send)
                thread.start()
                try:
                    return GsplatCamera(path, 21).render((1., -2., .1, .3))
                finally:
                    thread.join(5)
                    self.assertFalse(thread.is_alive())

    def test_reply_preserves_the_camera_pose_and_paired_pixels(self):
        rgb = np.full(PIXELS*3, 84, dtype=np.uint8)
        depth = np.full(PIXELS, 2.7, dtype='<f4')
        frame = COUNT.pack(19) + rgb.tobytes() + depth.tobytes()
        image, z, count, _, extrinsics = self.exchange(frame)
        self.assertEqual(count, 19)
        self.assertEqual(image[12, 34].tolist(), [84, 84, 84])
        self.assertAlmostEqual(z[12, 34], 2.7, places=5)
        np.testing.assert_allclose(np.asarray(self.view).reshape(4, 4) @ extrinsics,
                                   np.eye(4), atol=1e-6)

    def test_incomplete_pair_is_rejected(self):
        with self.assertRaisesRegex(OSError, 'Incomplete'):
            self.exchange(COUNT.pack(19))
