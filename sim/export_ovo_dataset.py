#!/usr/bin/env python3
"""Export a G1-compatible, explicitly synthetic RGB-D sequence from the PLY scan."""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.spatial.transform import Rotation

from ply_projection import CAMERA_OFFSET, CX, CY, FX, FY, load_preview, project_splats


def camera_to_world(pose):
    robot_x, robot_y, robot_z, yaw = map(float, pose)
    camera_x = robot_x + CAMERA_OFFSET[0] * math.cos(yaw) - CAMERA_OFFSET[1] * math.sin(yaw)
    camera_y = robot_y + CAMERA_OFFSET[0] * math.sin(yaw) + CAMERA_OFFSET[1] * math.cos(yaw)
    camera_z = robot_z + CAMERA_OFFSET[2]
    optical_to_base = np.asarray([[0, 0, 1], [-1, 0, 0], [0, -1, 0]], dtype=np.float64)
    rz = np.asarray([[math.cos(yaw), -math.sin(yaw), 0],
                     [math.sin(yaw), math.cos(yaw), 0], [0, 0, 1]], dtype=np.float64)
    transform = np.eye(4)
    transform[:3, :3] = rz @ optical_to_base
    transform[:3, 3] = [camera_x, camera_y, camera_z]
    return transform


def export_dataset(scene_dir: str | Path, output: str | Path, headings: int = 8):
    scene_dir, output = Path(scene_dir), Path(output)
    if headings < 1 or headings > 32:
        raise ValueError('headings must be between 1 and 32')
    scene = json.loads((scene_dir / 'scene.json').read_text(encoding='utf-8'))
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f'Output directory is not empty: {output}')
    (output / 'color').mkdir(parents=True, exist_ok=True)
    (output / 'depth').mkdir(parents=True, exist_ok=True)
    xyz, colors, sizes = load_preview(scene_dir / 'flyfield-preview.bin')

    positions = [scene['spawn']]
    positions.extend(item['position'] for item in scene.get('waypoints', {}).values())
    unique_positions = []
    for position in positions:
        xy = tuple(round(float(value), 3) for value in position[:2])
        if xy not in {tuple(item[:2]) for item in unique_positions}:
            unique_positions.append([xy[0], xy[1], float(position[2]) if len(position) > 2 else 0.0])
    if not unique_positions:
        raise ValueError('The scene has no observation positions')

    poses = []
    for position in unique_positions:
        for heading in range(headings):
            poses.append([*position[:2], float(position[2]), -math.pi + heading * 2 * math.pi / headings])
    pose_lines = []
    frame_records = []
    for index, pose in enumerate(poses):
        timestamp = 1000.0 + index
        name = f'{timestamp:.4f}'
        rgb, depth, visible = project_splats(xyz, colors, sizes, pose)
        if not len(visible):
            raise ValueError(f'No PLY points are visible from pose {pose}')
        depth_mm = np.zeros(depth.shape, dtype=np.uint16)
        valid = np.isfinite(depth) & (depth >= .15) & (depth <= 18.0)
        depth_mm[valid] = np.rint(depth[valid] * 1000.0).astype(np.uint16)
        Image.fromarray(rgb).save(output / 'color' / f'{name}.png')
        Image.fromarray(depth_mm).save(output / 'depth' / f'{name}.png')

        world_to_camera = np.linalg.inv(camera_to_world(pose))
        quaternion = Rotation.from_matrix(world_to_camera[:3, :3]).as_quat()
        translation = world_to_camera[:3, 3]
        pose_lines.append(' '.join([name, *(f'{value:.10f}' for value in translation),
                                    *(f'{value:.10f}' for value in quaternion)]))
        frame_records.append({'timestamp': timestamp, 'robot_pose_map': pose,
                              'visible_preview_points': int(len(visible))})

    (output / 'poses.txt').write_text('\n'.join(pose_lines) + '\n', encoding='utf-8')
    (output / 'd435i.yaml').write_text(
        f'Camera1.fx: {FX}\nCamera1.fy: {FY}\nCamera1.cx: {CX}\nCamera1.cy: {CY}\n'
        'Camera.width: 640\nCamera.height: 480\n', encoding='utf-8')
    metadata = {
        'schema_version': 1, 'scene_id': 'flyfield_virtual',
        'source_scene_id': scene['id'], 'source': 'sim/flyfield-scanner.ply',
        'modality': 'synthetic_scan_derived_virtual_rgbd',
        'physical_sensor_capture': False,
        'coordinate_frame': 'map', 'pose_file_convention': 'TUM timestamp tx ty tz qx qy qz qw, world-to-camera',
        'camera_optical_convention': '+x right, +y down, +z forward',
        'depth_units': 'millimetres', 'depth_scale': 1000.0,
        'intrinsics': [FX, FY, CX, CY], 'camera_offset': list(CAMERA_OFFSET),
        'headings_per_position': headings, 'frame_count': len(frame_records),
        'frames': frame_records,
    }
    (output / 'metadata.json').write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2), encoding='utf-8')
    return metadata


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('scene_dir', type=Path)
    parser.add_argument('output', type=Path)
    parser.add_argument('--headings', type=int, default=8)
    args = parser.parse_args()
    result = export_dataset(args.scene_dir, args.output, args.headings)
    print(json.dumps({'output': str(args.output), 'frame_count': result['frame_count'],
                      'modality': result['modality']}, ensure_ascii=False))


if __name__ == '__main__':
    main()
