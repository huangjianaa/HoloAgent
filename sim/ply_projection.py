"""Dependency-free RGB-D projection of the bounded 3DGS center preview."""
from __future__ import annotations

import math
from pathlib import Path

import numpy as np


WIDTH = 640
HEIGHT = 480
HORIZONTAL_FOV = math.radians(60.0)
FX = WIDTH / (2.0 * math.tan(HORIZONTAL_FOV / 2.0))
FY = FX
CX = (WIDTH - 1) / 2.0
CY = (HEIGHT - 1) / 2.0
CAMERA_OFFSET = (.069, -.047, .117)


def load_preview(path: str | Path):
    data = np.fromfile(path, dtype='<f4')
    if data.size == 0 or data.size % 8:
        raise ValueError(f'PLY camera preview has an invalid size: {path}')
    data = data.reshape((-1, 8))
    finite = np.isfinite(data[:, :3]).all(axis=1) & (data[:, 7] >= .04)
    xyz = np.ascontiguousarray(data[finite, :3])
    linear_rgb = np.clip(data[finite, 3:6], 0.0, 1.0)
    srgb = np.where(linear_rgb <= .0031308, linear_rgb * 12.92,
                    1.055 * np.power(linear_rgb, 1.0 / 2.4) - .055)
    rgb = np.clip(srgb * 255.0, 0, 255).astype(np.uint8)
    size = np.ascontiguousarray(data[finite, 6])
    return xyz, rgb, size


def project_splats(xyz: np.ndarray, colors: np.ndarray, sizes: np.ndarray, pose):
    """Project one robot pose into registered RGB and z-buffer depth images."""
    robot_x, robot_y, robot_z, yaw = map(float, pose)
    camera_x = robot_x + CAMERA_OFFSET[0] * math.cos(yaw) - CAMERA_OFFSET[1] * math.sin(yaw)
    camera_y = robot_y + CAMERA_OFFSET[0] * math.sin(yaw) + CAMERA_OFFSET[1] * math.cos(yaw)
    camera_z = robot_z + CAMERA_OFFSET[2]
    dx = xyz[:, 0] - camera_x
    dy = xyz[:, 1] - camera_y
    dz = xyz[:, 2] - camera_z
    depth = math.cos(yaw) * dx + math.sin(yaw) * dy
    left = -math.sin(yaw) * dx + math.cos(yaw) * dy
    optical_x = -left
    optical_y = -dz
    visible = (depth >= .15) & (depth <= 18.0)
    u = np.zeros(len(depth), dtype=np.int32)
    v = np.zeros(len(depth), dtype=np.int32)
    u[visible] = np.rint(FX * optical_x[visible] / depth[visible] + CX).astype(np.int32)
    v[visible] = np.rint(FY * optical_y[visible] / depth[visible] + CY).astype(np.int32)
    visible &= (u >= 0) & (u < WIDTH) & (v >= 0) & (v < HEIGHT)
    point_indices = np.flatnonzero(visible)
    if not len(point_indices):
        return (np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8),
                np.full((HEIGHT, WIDTH), np.nan, dtype=np.float32), point_indices)

    visible_depth = depth[point_indices].astype(np.float32)
    visible_u, visible_v = u[point_indices], v[point_indices]
    radii = np.clip(np.rint(sizes[point_indices] * FX / visible_depth * .5), 0, 2).astype(np.int8)
    zbuffer = np.full(WIDTH * HEIGHT, np.inf, dtype=np.float32)
    offsets = [(ox, oy) for oy in range(-2, 3) for ox in range(-2, 3)
               if ox * ox + oy * oy <= 4]
    for ox, oy in offsets:
        radius = ox * ox + oy * oy
        in_radius = radii * radii >= radius
        px, py = visible_u[in_radius] + ox, visible_v[in_radius] + oy
        in_bounds = (px >= 0) & (px < WIDTH) & (py >= 0) & (py < HEIGHT)
        pixels = py[in_bounds] * WIDTH + px[in_bounds]
        np.minimum.at(zbuffer, pixels, visible_depth[in_radius][in_bounds])

    rgb_flat = np.zeros((WIDTH * HEIGHT, 3), dtype=np.uint8)
    for ox, oy in offsets:
        radius = ox * ox + oy * oy
        in_radius = radii * radii >= radius
        src = point_indices[in_radius]
        px, py = visible_u[in_radius] + ox, visible_v[in_radius] + oy
        in_bounds = (px >= 0) & (px < WIDTH) & (py >= 0) & (py < HEIGHT)
        src = src[in_bounds]
        pixels = py[in_bounds] * WIDTH + px[in_bounds]
        nearest = visible_depth[in_radius][in_bounds] <= zbuffer[pixels] + 1e-4
        rgb_flat[pixels[nearest]] = colors[src[nearest]]

    depth_image = zbuffer.reshape((HEIGHT, WIDTH))
    depth_image[~np.isfinite(depth_image)] = np.nan
    return rgb_flat.reshape((HEIGHT, WIDTH, 3)), depth_image, point_indices
