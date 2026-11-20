"""Minimal binary PLY vertex reader for official HMSG object bounds."""
from pathlib import Path

import numpy as np


_TYPES = {
    'char': 'i1', 'int8': 'i1', 'uchar': 'u1', 'uint8': 'u1',
    'short': 'i2', 'int16': 'i2', 'ushort': 'u2', 'uint16': 'u2',
    'int': 'i4', 'int32': 'i4', 'uint': 'u4', 'uint32': 'u4',
    'float': 'f4', 'float32': 'f4', 'double': 'f8', 'float64': 'f8',
}


def read_xyz_bounds(path: str | Path):
    """Return finite x/y/z minima and maxima from a binary little-endian PLY."""
    path = Path(path)
    properties = []
    vertex_count = None
    in_vertex = False
    little_endian = False
    with path.open('rb') as stream:
        while True:
            line = stream.readline()
            if not line:
                raise ValueError(f'PLY header is incomplete: {path}')
            parts = line.decode('ascii').strip().split()
            if parts == ['end_header']:
                offset = stream.tell()
                break
            if parts[:2] == ['format', 'binary_little_endian']:
                little_endian = True
            elif len(parts) == 3 and parts[:2] == ['element', 'vertex']:
                vertex_count = int(parts[2])
                in_vertex = True
            elif parts and parts[0] == 'element':
                in_vertex = False
            elif in_vertex and len(parts) == 3 and parts[0] == 'property':
                properties.append((parts[1], parts[2]))
    if not little_endian or not vertex_count:
        raise ValueError(f'Official HMSG PLY must be binary little-endian: {path}')
    names = [name for _, name in properties]
    if not {'x', 'y', 'z'} <= set(names):
        raise ValueError(f'PLY is missing x/y/z fields: {path}')
    dtype = np.dtype([(name, '<' + _TYPES[kind]) for kind, name in properties])
    if path.stat().st_size - offset < vertex_count * dtype.itemsize:
        raise ValueError(f'PLY vertex data is truncated: {path}')
    vertices = np.memmap(path, dtype=dtype, mode='r', offset=offset, shape=(vertex_count,))
    xyz = np.column_stack((vertices['x'], vertices['y'], vertices['z']))
    finite = np.isfinite(xyz).all(axis=1)
    if not np.any(finite):
        raise ValueError(f'PLY has no finite x/y/z vertices: {path}')
    xyz = xyz[finite]
    return xyz.min(axis=0), xyz.max(axis=0)
