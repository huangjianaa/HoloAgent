#!/usr/bin/env python3
"""Publish a lightweight RGB-D camera view rendered from the active 3DGS scan."""
from __future__ import annotations

import json
import math
import os
from pathlib import Path
import time

import numpy as np
import rclpy
from gazebo_msgs.msg import ModelStates
from rclpy.node import Node
from sensor_msgs.msg import CameraInfo, Image

from image_codec import encode_rgb_png
from ply_projection import (
    CAMERA_OFFSET, CX, CY, FX, FY, HEIGHT, WIDTH,
    load_preview, project_splats,
)

FRAME_RGB = 'camera_rgb_optical_frame'
# Depth is registered to the RGB optical frame so both images share the same
# pixels, intrinsics, and projected scan origin.
FRAME_DEPTH = FRAME_RGB


class PlyVirtualCamera(Node):
    def __init__(self):
        super().__init__('ply_virtual_camera')
        scene_dir = Path(os.environ.get('SIM_SCENE_DIR', str(Path.home() / 'flyfield-scene')))
        preview = scene_dir / 'flyfield-preview.bin'
        if not preview.is_file():
            raise FileNotFoundError(f'PLY camera preview is missing: {preview}')
        self.xyz, self.rgb, self.size = load_preview(preview)
        self.pose = None
        self.last_render = 0.0
        self.telemetry_dir = Path(os.environ.get('SIM_TELEMETRY_DIR', str(Path.home() / 'sim-telemetry')))
        self.telemetry_dir.mkdir(parents=True, exist_ok=True)

        self.rgb_pub = self.create_publisher(Image, '/camera/color/image_raw', 5)
        self.depth_pub = self.create_publisher(Image, '/camera/depth/image_raw', 5)
        self.rgb_info_pub = self.create_publisher(CameraInfo, '/camera/color/camera_info', 5)
        self.depth_info_pub = self.create_publisher(CameraInfo, '/camera/depth/camera_info', 5)
        self.create_subscription(ModelStates, '/gazebo/model_states', self.pose_callback, 10)
        self.create_timer(.2, self.render)
        self.get_logger().info(
            f'PLY virtual RGB-D camera ready: {len(self.xyz)} scan splats, {WIDTH}x{HEIGHT}, 5 Hz')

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
        if self.pose is None or time.monotonic() - self.last_render < .18:
            return
        self.last_render = time.monotonic()
        robot_x, robot_y, robot_z, yaw = self.pose
        rgb, depth_image, point_indices = project_splats(
            self.xyz, self.rgb, self.size, self.pose)
        if not len(point_indices):
            return
        camera_offset = CAMERA_OFFSET
        stamp = self.get_clock().now().to_msg()

        rgb_msg = Image()
        rgb_msg.header.stamp = stamp
        rgb_msg.header.frame_id = FRAME_RGB
        rgb_msg.height, rgb_msg.width = HEIGHT, WIDTH
        rgb_msg.encoding = 'rgb8'
        rgb_msg.is_bigendian = False
        rgb_msg.step = WIDTH * 3
        rgb_msg.data = rgb.tobytes()
        depth_msg = Image()
        depth_msg.header.stamp = stamp
        depth_msg.header.frame_id = FRAME_DEPTH
        depth_msg.height, depth_msg.width = HEIGHT, WIDTH
        depth_msg.encoding = '32FC1'
        depth_msg.is_bigendian = False
        depth_msg.step = WIDTH * 4
        depth_msg.data = depth_image.astype('<f4', copy=False).tobytes()
        self.rgb_pub.publish(rgb_msg)
        self.depth_pub.publish(depth_msg)
        self.rgb_info_pub.publish(self._camera_info(stamp, FRAME_RGB))
        self.depth_info_pub.publish(self._camera_info(stamp, FRAME_DEPTH))

        timestamp = time.time()
        png_path = self.telemetry_dir / 'camera-rgb.png'
        png_tmp = png_path.with_suffix('.tmp')
        png_tmp.write_bytes(encode_rgb_png(rgb))
        png_tmp.replace(png_path)
        frame_path = self.telemetry_dir / 'camera-frame.npz'
        frame_tmp = frame_path.with_suffix('.npz.tmp')
        with frame_tmp.open('wb') as stream:
            np.savez(stream, rgb=rgb, depth=depth_image.astype('<f4', copy=False),
                     robot_pose=np.asarray([robot_x, robot_y, robot_z, yaw], dtype='<f8'),
                     camera_offset=np.asarray(camera_offset, dtype='<f8'),
                     intrinsics=np.asarray([FX, FY, CX, CY], dtype='<f8'),
                     timestamp=np.asarray(timestamp, dtype='<f8'))
        frame_tmp.replace(frame_path)
        metadata_path = self.telemetry_dir / 'camera-state.json'
        metadata_tmp = metadata_path.with_suffix('.tmp')
        metadata_tmp.write_text(json.dumps({
            'timestamp': timestamp, 'frame_id': FRAME_RGB,
            'robot_pose': {'x': robot_x, 'y': robot_y, 'z': robot_z, 'yaw': yaw},
            'image_size': [WIDTH, HEIGHT], 'visible_points': int(len(point_indices)),
        }), encoding='utf-8')
        metadata_tmp.replace(metadata_path)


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
