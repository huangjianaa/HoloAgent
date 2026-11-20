"""Dependency-free PNG encoding shared by the ROS camera and web API."""
import struct
import zlib

import numpy as np


WIDTH = 640
HEIGHT = 480


def _png_chunk(tag: bytes, data: bytes) -> bytes:
    return (struct.pack('>I', len(data)) + tag + data
            + struct.pack('>I', zlib.crc32(tag + data) & 0xffffffff))


def encode_rgb_png(rgb: np.ndarray) -> bytes:
    """Encode a 640x480 RGB image without importing ROS or Pillow."""
    rows = b''.join(b'\0' + row.tobytes() for row in rgb)
    header = struct.pack('>IIBBBBB', WIDTH, HEIGHT, 8, 2, 0, 0, 0)
    return (b'\x89PNG\r\n\x1a\n' + _png_chunk(b'IHDR', header)
            + _png_chunk(b'IDAT', zlib.compress(rows, level=2))
            + _png_chunk(b'IEND', b''))
