"""Dependency-free PNG encoding shared by the ROS camera and web API."""
import struct
import zlib

import numpy as np


def _png_chunk(tag: bytes, data: bytes) -> bytes:
    return (struct.pack('>I', len(data)) + tag + data
            + struct.pack('>I', zlib.crc32(tag + data) & 0xffffffff))


def encode_rgb_png(rgb: np.ndarray) -> bytes:
    """Encode a uint8 H×W×3 image without importing ROS or Pillow."""
    if rgb.ndim != 3 or rgb.shape[2] != 3 or rgb.dtype != np.uint8 or not rgb.size:
        raise ValueError('Expected a non-empty RGB uint8 image')
    height, width, _ = rgb.shape
    rows = b''.join(b'\0' + row.tobytes() for row in rgb)
    header = struct.pack('>IIBBBBB', width, height, 8, 2, 0, 0, 0)
    return (b'\x89PNG\r\n\x1a\n' + _png_chunk(b'IHDR', header)
            + _png_chunk(b'IDAT', zlib.compress(rows, level=2))
            + _png_chunk(b'IEND', b''))
