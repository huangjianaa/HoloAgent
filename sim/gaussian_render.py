"""Decode the scan's degree-zero SH, log scales and wxyz rotations."""
import ctypes
import math
from pathlib import Path

import numpy as np

from ply_projection import CAMERA_OFFSET, CX, CY, FX, FY, HEIGHT, WIDTH

SH_C0 = 0.28209479177387814
NEAR, FAR = .15, 18.0
CAMERA_PITCH = .14
STRIDE = 13


def decode_gaussians(vertices):
    """Decode finite 3DGS records consistently for CPU and CUDA renderers."""
    def columns(names):
        return np.column_stack([vertices[name] for name in names]).astype(np.float32)

    xyz = columns('xyz')
    quats = columns([f'rot_{i}' for i in range(4)])
    log_scale = columns([f'scale_{i}' for i in range(3)])
    sh = columns([f'f_dc_{i}' for i in range(3)])
    logits = vertices['opacity']
    norms = np.linalg.norm(quats, axis=1)
    valid = (np.isfinite(xyz).all(axis=1) & np.isfinite(quats).all(axis=1)
             & np.isfinite(log_scale).all(axis=1) & np.isfinite(sh).all(axis=1)
             & np.isfinite(logits) & (norms > 1e-6))
    return (
        xyz[valid], quats[valid]/norms[valid, None],
        np.exp(np.clip(log_scale[valid], -15, 3)),
        np.clip(.5+SH_C0*sh[valid], 0, 1),
        1/(1+np.exp(-np.clip(logits[valid], -20, 20))),
    )


def pack_gaussians(records, indices, output):
    """Write mean, sRGB, opacity, and the six entries of R diag(scale²) Rᵀ."""
    count = 0
    with Path(output).open('wb') as stream:
        for start in range(0, len(indices), 100_000):
            xyz, quats, diagonal, colors, opacity = decode_gaussians(
                records[indices[start:start + 100_000]])
            w, x, y, z = quats.T
            rotation = np.stack([
                1-2*(y*y+z*z), 2*(x*y-w*z), 2*(x*z+w*y),
                2*(x*y+w*z), 1-2*(x*x+z*z), 2*(y*z-w*x),
                2*(x*z-w*y), 2*(y*z+w*x), 1-2*(x*x+y*y),
            ], axis=1).reshape(-1, 3, 3)
            basis = rotation * diagonal[:, None, :]
            covariance = basis @ basis.transpose(0, 2, 1)
            result = np.empty((len(w), STRIDE), dtype='<f4')
            result[:, :3] = xyz
            result[:, 3:6] = colors
            result[:, 6] = opacity
            result[:, 7:] = covariance[:, (0, 0, 0, 1, 1, 2), (0, 1, 2, 1, 2, 2)]
            result.tofile(stream)
            count += len(result)
    if not count:
        raise ValueError('扫描没有可渲染的有限高斯参数。')
    return count


def camera_transforms(pose):
    x, y, z, yaw = map(float, pose)
    c, s = math.cos(yaw), math.sin(yaw)
    base = np.array([[c, -s, 0, x], [s, c, 0, y], [0, 0, 1, z], [0, 0, 0, 1]])
    cp, sp = math.cos(CAMERA_PITCH), math.sin(CAMERA_PITCH)
    optical = np.array([[0, sp, cp, CAMERA_OFFSET[0]], [-1, 0, 0, CAMERA_OFFSET[1]],
                        [0, -cp, sp, CAMERA_OFFSET[2]], [0, 0, 0, 1]])
    return base, base @ optical


class GaussianRenderer:
    backend = 'cpu'
    depth_mode = 'optical_z_alpha_median'

    def __init__(self, data_path, library_path):
        self.splats = np.memmap(data_path, dtype='<f4', mode='r').reshape(-1, STRIDE)
        self.count = len(self.splats)
        self.library = ctypes.CDLL(str(library_path))
        self.render_native = self.library.render_gaussians
        float_array = np.ctypeslib.ndpointer(dtype=np.float32, flags='C_CONTIGUOUS')
        byte_array = np.ctypeslib.ndpointer(dtype=np.uint8, flags='C_CONTIGUOUS')
        self.render_native.argtypes = [
            float_array, ctypes.c_size_t, float_array, ctypes.c_int, ctypes.c_int,
            float_array, byte_array, float_array,
        ]
        self.render_native.restype = ctypes.c_int

    def render(self, pose, width=WIDTH, height=HEIGHT, intrinsics=(FX, FY, CX, CY)):
        base, optical = camera_transforms(pose)
        rgb = np.empty((height, width, 3), dtype=np.uint8)
        depth = np.empty((height, width), dtype=np.float32)
        count = self.render_native(
            self.splats, len(self.splats), optical.astype(np.float32), width, height,
            np.array((*intrinsics, NEAR, FAR), dtype=np.float32), rgb, depth,
        )
        if count < 0:
            raise RuntimeError('3DGS rasterization failed')
        return rgb, depth, count, base, optical
