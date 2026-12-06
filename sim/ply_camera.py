#!/usr/bin/env python3
"""Publish a lightweight RGB-D camera view rendered from the active 3DGS scan."""
from __future__ import annotations

from array import array
import json
import math
import os
from pathlib import Path
import time
import re

import numpy as np
import rclpy
from gazebo_msgs.msg import ModelStates
from geometry_msgs.msg import TransformStamped
from rclpy.node import Node
from sensor_msgs.msg import CameraInfo, Image
from PIL import Image as PILImage
from scipy.spatial.transform import Rotation
from tf2_ros import StaticTransformBroadcaster

from image_codec import encode_rgb_png
from gaussian_render import FAR, NEAR, GaussianRenderer, camera_transforms
from gsplat_camera import GsplatCamera
from ply_projection import CAMERA_OFFSET, CX, CY, FX, FY, HEIGHT, WIDTH

FRAME_RGB = 'sim_rgbd_optical_frame'
# Depth is registered to the RGB optical frame so both images share the same
# pixels, intrinsics, and projected scan origin.
FRAME_DEPTH = FRAME_RGB


class PlyVirtualCamera(Node):
    def __init__(self):
        super().__init__('ply_virtual_camera')
        scene_dir = Path(os.environ.get('SIM_SCENE_DIR', str(Path.home() / 'flyfield-scene')))
        self.scene = json.loads((scene_dir / 'scene.json').read_text())
        if os.environ.get('SIM_RENDER_BACKEND') == 'gsplat':
            runtime = Path(os.environ.get('AGENTIC_RUNTIME_DIR', '/var/lib/holoagent'))
            self.renderer = GsplatCamera(runtime / '.gsplat-camera.sock',
                                         self.scene['gaussians']['source_count'])
        else:
            self.renderer = GaussianRenderer(scene_dir / 'flyfield-gaussians.bin',
                                             scene_dir / 'gaussian_raster.so')
        self.frame_number = 0
        self.episode_id = os.environ.get('SIM_EPISODE_ID') or str(time.time_ns())
        if not re.fullmatch(r'[a-zA-Z0-9_-]{1,64}', self.episode_id):
            raise ValueError('Invalid simulation episode ID')
        self.pose = None
        self.last_render = 0.0
        self.telemetry_dir = Path(os.environ.get('SIM_TELEMETRY_DIR', str(Path.home() / 'sim-telemetry')))
        self.telemetry_dir.mkdir(parents=True, exist_ok=True)
        self.frames_dir = self.telemetry_dir / 'frames'
        self.frames_dir.mkdir(exist_ok=True)

        self.static_tf = StaticTransformBroadcaster(self)
        _, mount = camera_transforms((0, 0, 0, 0))
        transform = TransformStamped()
        transform.header.stamp = self.get_clock().now().to_msg()
        transform.header.frame_id = 'base_footprint'
        transform.child_frame_id = FRAME_RGB
        qx, qy, qz, qw = Rotation.from_matrix(mount[:3, :3]).as_quat()
        transform.transform.translation.x, transform.transform.translation.y, transform.transform.translation.z = CAMERA_OFFSET
        transform.transform.rotation.x, transform.transform.rotation.y = float(qx), float(qy)
        transform.transform.rotation.z, transform.transform.rotation.w = float(qz), float(qw)
        self.static_tf.sendTransform(transform)

        self.rgb_pub = self.create_publisher(Image, '/camera/color/image_raw', 5)
        self.depth_pub = self.create_publisher(Image, '/camera/depth/image_raw', 5)
        self.rgb_info_pub = self.create_publisher(CameraInfo, '/camera/color/camera_info', 5)
        self.depth_info_pub = self.create_publisher(CameraInfo, '/camera/depth/camera_info', 5)
        self.create_subscription(ModelStates, '/gazebo/model_states', self.pose_callback, 10)
        self.create_timer(.10 if self.renderer.backend == 'gsplat_cuda' else .20, self.render)
        self.get_logger().info(
            f'3DGS RGB-D camera: {self.renderer.backend}, {self.renderer.count} Gaussians, {WIDTH}x{HEIGHT}')

    def pose_callback(self, msg: ModelStates):
        if 'turtlebot3_waffle' not in msg.name:
            return
        index = msg.name.index('turtlebot3_waffle')
        pose = msg.pose[index]
        p, q = pose.position, pose.orientation
        yaw = math.atan2(2 * (q.w * q.z + q.x * q.y),
                         1 - 2 * (q.y * q.y + q.z * q.z))
        self.pose = (p.x, p.y, p.z, yaw)

    @staticmethod
    def _camera_info(stamp, frame_id):
        info = CameraInfo()
        info.header.stamp = stamp
        info.header.frame_id = frame_id
        info.width = WIDTH
        info.height = HEIGHT
        info.distortion_model = 'plumb_bob'
        info.d = [0.0, 0.0, 0.0, 0.0, 0.0]
        info.k = [FX, 0.0, CX, 0.0, FY, CY, 0.0, 0.0, 1.0]
        info.r = [1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0]
        info.p = [FX, 0.0, CX, 0.0, 0.0, FY, CY, 0.0, 0.0, 0.0, 1.0, 0.0]
        return info

    def render(self):
        if self.pose is None:
            return
        self.last_render = time.monotonic()
        pose = self.pose
        robot_x, robot_y, robot_z, yaw = pose
        timestamp = time.time()
        stamp = self.get_clock().now().to_msg()
        try:
            rgb, depth_image, splat_count, base, optical = self.renderer.render(pose)
        except OSError as exc:
            self.get_logger().error(f'3DGS renderer: {exc}', throttle_duration_sec=3.)
            return
        raster_ms = (time.monotonic()-self.last_render)*1000
        self.frame_number += 1
        frame_id = f'{self.episode_id}:{self.frame_number}'
        valid = np.isfinite(depth_image)

        rgb_msg = Image()
        rgb_msg.header.stamp = stamp
        rgb_msg.header.frame_id = FRAME_RGB
        rgb_msg.height, rgb_msg.width = HEIGHT, WIDTH
        rgb_msg.encoding = 'rgb8'
        rgb_msg.is_bigendian = False
        rgb_msg.step = WIDTH * 3
        rgb_msg.data = array('B', rgb.tobytes())
        depth_msg = Image()
        depth_msg.header.stamp = stamp
        depth_msg.header.frame_id = FRAME_DEPTH
        depth_msg.height, depth_msg.width = HEIGHT, WIDTH
        depth_msg.encoding = '32FC1'
        depth_msg.is_bigendian = False
        depth_msg.step = WIDTH * 4
        depth_msg.data = array('B', depth_image.astype('<f4', copy=False).tobytes())
        self.rgb_pub.publish(rgb_msg)
        self.depth_pub.publish(depth_msg)
        self.rgb_info_pub.publish(self._camera_info(stamp, FRAME_RGB))
        self.depth_info_pub.publish(self._camera_info(stamp, FRAME_DEPTH))

        png_path = self.frames_dir / f'{frame_id}-rgb.png'
        png_tmp = png_path.with_suffix('.tmp')
        png_tmp.write_bytes(encode_rgb_png(rgb))
        png_tmp.replace(png_path)
        # PNG16 is a visualization of the same registered depth; zero is invalid.
        depth_png = self.frames_dir / f'{frame_id}-depth.png'
        depth_tmp = depth_png.with_suffix('.tmp')
        depth_mm = np.where(valid, depth_image, 0) * 1000
        PILImage.fromarray(depth_mm.astype(np.uint16)).save(depth_tmp, format='PNG')
        depth_tmp.replace(depth_png)
        # Keep the latest conventional filename for ROS startup probes and old clients.
        current_png = self.telemetry_dir / 'camera-rgb.png'
        latest_link = current_png.with_suffix('.lnk')
        latest_link.unlink(missing_ok=True)
        os.link(png_path, latest_link)
        latest_link.replace(current_png)
        frame_path = self.telemetry_dir / 'camera-frame.npz'
        frame_tmp = frame_path.with_suffix('.npz.tmp')
        with frame_tmp.open('wb') as stream:
            np.savez(stream, rgb=rgb, depth=depth_image.astype('<f4', copy=False),
                     robot_pose=np.asarray([robot_x, robot_y, robot_z, yaw], dtype='<f8'),
                     camera_offset=np.asarray(CAMERA_OFFSET, dtype='<f8'),
                     valid=valid, frame_id=frame_id, episode_id=self.episode_id,
                     T_world_base=base, T_world_camera=optical,
                     intrinsics=np.asarray([FX, FY, CX, CY], dtype='<f8'),
                     timestamp=np.asarray(timestamp, dtype='<f8'))
        frame_tmp.replace(frame_path)
        metadata_path = self.telemetry_dir / 'camera-state.json'
        metadata_tmp = metadata_path.with_suffix('.tmp')
        metadata_tmp.write_text(json.dumps({
            'timestamp': timestamp, 'frame_id': frame_id, 'episode_id': self.episode_id,
            'pose_version': self.frame_number, 'optical_frame': FRAME_RGB,
            'scene_version': self.scene['gaussians']['source_sha256'],
            'transform_version': self.scene['gaussians']['transform_version'],
            'intrinsics': [[FX, 0, CX], [0, FY, CY], [0, 0, 1]],
            'T_world_camera': optical.tolist(), 'T_world_base': base.tolist(),
            'near_m': NEAR, 'far_m': FAR, 'depth_units': 'm',
            'depth_mode': self.renderer.depth_mode, 'renderer': self.renderer.backend,
            'raster_ms': round(raster_ms, 1), 'valid_depth_fraction': float(valid.mean()),
            'render_ms': round((time.monotonic()-self.last_render)*1000, 1),
            'robot_pose': {'x': robot_x, 'y': robot_y, 'z': robot_z, 'yaw': yaw},
            'image_size': [WIDTH, HEIGHT], 'visible_points': splat_count,
        }), encoding='utf-8')
        metadata_tmp.replace(metadata_path)
        retired = self.frame_number - 16
        if retired > 0:
            for channel in ('rgb', 'depth'):
                (self.frames_dir / f'{self.episode_id}:{retired}-{channel}.png').unlink(missing_ok=True)


def main():
    rclpy.init()
    node = PlyVirtualCamera()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
