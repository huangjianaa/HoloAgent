"""Build the Gazebo world, Nav2 map and web preview from a 3DGS PLY scan."""
from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
import sys
import xml.etree.ElementTree as ET

import numpy as np

from gaussian_render import SH_C0, STRIDE, pack_gaussians

HERE = Path(__file__).resolve().parent
PLY_PATH = Path(os.environ.get('SIM_SCENE_PLY', str(HERE / 'flyfield-scanner.ply')))
RUNTIME_SCENE_DIR = Path(os.environ.get('SIM_SCENE_DIR', str(Path.home() / 'flyfield-scene')))
MAP_RESOLUTION = 0.10
FLOOR_Z = 0.0
MIN_OBSTACLE_Z = FLOOR_Z + 0.20
MAX_OBSTACLE_Z = FLOOR_Z + 2.10
OBSTACLE_CELL_MIN_POINTS = 3
ROBOT_CLEARANCE = 0.32
MAX_PREVIEW_POINTS = 500_000
MAX_BROWSER_GAUSSIANS = 500_000

_PLY_PROPERTIES = (
    'x', 'y', 'z', 'rot_0', 'rot_1', 'rot_2', 'rot_3',
    'scale_0', 'scale_1', 'scale_2', 'opacity', 'f_dc_0', 'f_dc_1', 'f_dc_2',
)


def _scene_from_runtime() -> dict:
    path = RUNTIME_SCENE_DIR / 'scene.json'
    try:
        return json.loads(path.read_text(encoding='utf-8'))
    except (OSError, ValueError):
        # The simulation launcher generates this file before it starts ROS nodes.
        # This placeholder only keeps utility modules importable outside a launch.
        return {
            'id': 'flyfield-scanner-v1', 'name': 'Flyfield Scanner',
            'subtitle': '由 3D Gaussian Splatting 扫描构建',
            'bounds': [-20.0, -12.0, 20.0, 12.0], 'resolution': MAP_RESOLUTION,
            'spawn': [0.0, 0.0, FLOOR_Z], 'floor_z': FLOOR_Z, 'objects': [], 'rooms': [],
            'semantic_objects': [], 'waypoints': {},
            'coordinate_transform': {'from': 'flyfield-scanner.ply', 'to': 'map',
                                     'matrix': [[1, 0, 0, 0], [0, 1, 0, 0],
                                                [0, 0, 1, 0], [0, 0, 0, 1]]},
        }


SCENE = _scene_from_runtime()
WAYPOINTS = {
    key: tuple(value['position'][:2])
    for key, value in SCENE.get('waypoints', {}).items()
}


def occupied(x: float, y: float, margin: float = 0.0) -> bool:
    """Return whether a map pose intersects a PLY-derived collision rectangle."""
    for obj in SCENE.get('objects', []):
        if not obj.get('collision') or obj.get('kind') != 'obstacle':
            continue
        ox, oy, _ = obj['position']
        sx, sy, _ = obj['size']
        if abs(x - ox) <= sx / 2 + margin and abs(y - oy) <= sy / 2 + margin:
            return True
    return False


def _read_3dgs_ply(path: Path):
    """Read the binary little-endian Gaussian PLY fields needed by this simulator."""
    header_lines = []
    with path.open('rb') as stream:
        while True:
            line = stream.readline(65536)
            if not line or stream.tell() > 1_048_576 or not line.endswith(b'\n'):
                raise ValueError(f'{path} 的 PLY 文件头不完整。')
            header_lines.append(line.decode('ascii', errors='strict').strip())
            if header_lines[-1] == 'end_header':
                offset = stream.tell()
                break

    if not header_lines or header_lines[0] != 'ply':
        raise ValueError('文件没有 PLY 签名。')
    if 'format binary_little_endian 1.0' not in header_lines:
        raise ValueError('仿真场景要求 binary_little_endian 3DGS PLY。')
    vertex_count = None
    properties = []
    in_vertex = False
    for line in header_lines:
        parts = line.split()
        if len(parts) == 3 and parts[:2] == ['element', 'vertex']:
            vertex_count = int(parts[2])
            in_vertex = True
        elif parts and parts[0] == 'element':
            in_vertex = False
        elif in_vertex and len(parts) == 3 and parts[0] == 'property':
            properties.append((parts[1], parts[2]))

    if not vertex_count:
        raise ValueError('PLY 文件没有 vertex 数据。')
    names = [name for _, name in properties]
    missing = set(_PLY_PROPERTIES) - set(names)
    if missing:
        raise ValueError('PLY 不是兼容的 3D Gaussian Splatting 格式，缺少字段: '
                         + ', '.join(sorted(missing)))
    type_map = {'float': '<f4', 'float32': '<f4', 'double': '<f8', 'float64': '<f8'}
    try:
        dtype = np.dtype([(name, type_map[prop_type]) for prop_type, name in properties])
    except KeyError as exc:
        raise ValueError(f'不支持 PLY 属性类型: {exc.args[0]}') from exc
    expected_bytes = vertex_count * dtype.itemsize
    if path.stat().st_size - offset < expected_bytes:
        raise ValueError('PLY vertex 数据长度小于文件头声明。')
    return np.memmap(path, dtype=dtype, mode='r', offset=offset, shape=(vertex_count,)), vertex_count


def _largest_free_component(free: np.ndarray) -> np.ndarray:
    from scipy import ndimage
    labels, count = ndimage.label(free, structure=np.ones((3, 3), dtype=np.uint8))
    if not count:
        raise ValueError('PLY 投影没有生成可供机器人通行的连通区域。')
    sizes = np.bincount(labels.ravel())
    sizes[0] = 0
    return labels == int(np.argmax(sizes))


def _select_waypoints(blocked: np.ndarray, xmin: float, ymin: float, legacy_waypoints=True) -> tuple[list[float], dict]:
    from scipy import ndimage
    distance = ndimage.distance_transform_edt(~blocked)
    safe = (~blocked) & (distance >= ROBOT_CLEARANCE / MAP_RESOLUTION)
    component = _largest_free_component(safe)
    candidates = np.argwhere(component)
    point_count = 4 if legacy_waypoints else 1
    if len(candidates) < point_count:
        raise ValueError('PLY 场景中可供机器人安全通行的区域不足，无法生成合法起点。')

    # Place one point at the safest cell, then spread the other points over the
    # same reachable component. Cell coordinates are (row=y, column=x).
    score = distance.copy()
    chosen = []
    for _ in range(point_count):
        flat_index = int(np.argmax(np.where(component, score, -1.0)))
        row, column = np.unravel_index(flat_index, score.shape)
        chosen.append((int(row), int(column)))
        rows, columns = np.ogrid[:blocked.shape[0], :blocked.shape[1]]
        separation = np.hypot(rows - row, columns - column)
        score = np.minimum(distance, np.minimum(score, separation))

    def pose(cell):
        row, column = cell
        return [round(xmin + (column + .5) * MAP_RESOLUTION, 3),
                round(ymin + (row + .5) * MAP_RESOLUTION, 3), FLOOR_Z]

    waypoints = {}
    for index, cell in enumerate(chosen if legacy_waypoints else [], start=1):
        key = f'one_point_{index}'
        waypoints[key] = {
            'name': f'区域 {index}', 'position': pose(cell),
            'aliases': [f'点位{index}', f'区域{index}', f'point {index}'],
        }
    return pose(chosen[0]), waypoints


def _rectangles(blocked: np.ndarray):
    """Greedily merge each scan occupancy row into static collision boxes."""
    active = {}
    rectangles = []
    for row_index, row in enumerate(blocked):
        occupied_columns = np.flatnonzero(row)
        runs = []
        if len(occupied_columns):
            starts = occupied_columns[np.r_[True, np.diff(occupied_columns) > 1]]
            ends = occupied_columns[np.r_[np.diff(occupied_columns) > 1, True]] + 1
            runs = list(zip(starts.tolist(), ends.tolist()))
        current = {}
        for run in runs:
            current[run] = active.get(run, row_index)
        for run, start_row in active.items():
            if run not in current:
                rectangles.append((run[0], start_row, run[1], row_index))
        active = current
    for run, start_row in active.items():
        rectangles.append((run[0], start_row, run[1], blocked.shape[0]))
    return rectangles


def _write_sdf(path: Path, scene: dict):
    sdf = ET.Element('sdf', version='1.6')
    world = ET.SubElement(sdf, 'world', name='flyfield_scanner')

    def child(parent, tag, value, **attrs):
        elem = ET.SubElement(parent, tag, **attrs)
        elem.text = str(value)
        return elem

    child(world, 'gravity', '0 0 -9.8')
    physics = ET.SubElement(world, 'physics', name='default', type='ode')
    child(physics, 'max_step_size', .001)
    child(physics, 'real_time_update_rate', 1000)
    light = ET.SubElement(world, 'light', name='sun', type='directional')
    child(light, 'pose', '0 0 20 0 0 0')
    child(light, 'diffuse', '.9 .9 .85 1')
    child(light, 'direction', '-.5 .2 -1')
    plugin = ET.SubElement(world, 'plugin', name='gazebo_ros_state', filename='libgazebo_ros_state.so')
    ros = ET.SubElement(plugin, 'ros')
    child(ros, 'namespace', '/gazebo')
    child(plugin, 'update_rate', 20)

    xmin, ymin, xmax, ymax = scene['bounds']
    floor_model = ET.SubElement(world, 'model', name='ply_scan_ground')
    child(floor_model, 'static', 'true')
    child(floor_model, 'pose', f'{(xmin+xmax)/2} {(ymin+ymax)/2} {FLOOR_Z-.10} 0 0 0')
    floor_link = ET.SubElement(floor_model, 'link', name='ground')
    floor_collision = ET.SubElement(floor_link, 'collision', name='ground_collision')
    floor_geometry = ET.SubElement(floor_collision, 'geometry')
    floor_box = ET.SubElement(floor_geometry, 'box')
    child(floor_box, 'size', f'{xmax-xmin+2} {ymax-ymin+2} .2')
    floor_visual = ET.SubElement(floor_link, 'visual', name='ground_visual')
    floor_visual_geometry = ET.SubElement(floor_visual, 'geometry')
    floor_plane = ET.SubElement(floor_visual_geometry, 'plane')
    child(floor_plane, 'normal', '0 0 1')
    child(floor_plane, 'size', f'{xmax-xmin+2} {ymax-ymin+2}')

    obstacle_model = ET.SubElement(world, 'model', name='ply_scan_obstacles')
    child(obstacle_model, 'static', 'true')
    child(obstacle_model, 'pose', '0 0 0 0 0 0')
    link = ET.SubElement(obstacle_model, 'link', name='obstacles')
    for index, obj in enumerate(scene['objects']):
        collision = ET.SubElement(link, 'collision', name=f'ply_obstacle_{index}')
        child(collision, 'pose', ' '.join(map(str, obj['position'])) + ' 0 0 0')
        geometry = ET.SubElement(collision, 'geometry')
        box = ET.SubElement(geometry, 'box')
        child(box, 'size', ' '.join(map(str, obj['size'])))
    ET.indent(sdf)
    ET.ElementTree(sdf).write(path, encoding='utf-8', xml_declaration=True)


def generate(directory: str | Path, ply_path: str | Path | None = None, *, legacy_waypoints=True):
    directory = Path(directory)
    source = Path(ply_path or PLY_PATH)
    directory.mkdir(parents=True, exist_ok=True)
    records, vertex_count = _read_3dgs_ply(source)
    x, y, z, opacity = (records[name] for name in ('x', 'y', 'z', 'opacity'))
    valid = (np.isfinite(x) & np.isfinite(y) & np.isfinite(z)
             & np.isfinite(opacity) & (opacity > -2.5))
    obstacle_points = valid & (z >= MIN_OBSTACLE_Z) & (z <= MAX_OBSTACLE_Z)
    if int(obstacle_points.sum()) < 100:
        raise ValueError('PLY 中没有足够的可信地面障碍点，无法建立 Nav2 地图。')

    # Trim only sparse scan outliers when defining the navigation map extent.
    xlo, xhi = np.quantile(x[obstacle_points], [.003, .997])
    ylo, yhi = np.quantile(y[obstacle_points], [.003, .997])
    xmin = math.floor((float(xlo) - .4) / MAP_RESOLUTION) * MAP_RESOLUTION
    ymin = math.floor((float(ylo) - .4) / MAP_RESOLUTION) * MAP_RESOLUTION
    xmax = math.ceil((float(xhi) + .4) / MAP_RESOLUTION) * MAP_RESOLUTION
    ymax = math.ceil((float(yhi) + .4) / MAP_RESOLUTION) * MAP_RESOLUTION
    width = round((xmax - xmin) / MAP_RESOLUTION)
    height = round((ymax - ymin) / MAP_RESOLUTION)

    x_cells = np.floor((x[obstacle_points] - xmin) / MAP_RESOLUTION).astype(np.int32)
    y_cells = np.floor((y[obstacle_points] - ymin) / MAP_RESOLUTION).astype(np.int32)
    in_bounds = ((x_cells >= 0) & (x_cells < width)
                 & (y_cells >= 0) & (y_cells < height))
    counts = np.zeros((height, width), dtype=np.uint16)
    np.add.at(counts, (y_cells[in_bounds], x_cells[in_bounds]), 1)
    blocked = counts >= OBSTACLE_CELL_MIN_POINTS
    spawn, waypoints = _select_waypoints(blocked, xmin, ymin, legacy_waypoints)
    spawn[2] = FLOOR_Z + .01
    initial_yaw = float(os.environ.get('SIM_START_YAW', '0'))
    if not math.isfinite(initial_yaw):
        raise ValueError('SIM_START_YAW 必须是有限弧度。')
    start_xy = os.environ.get('SIM_START_XY')
    if start_xy:
        from scipy import ndimage
        xy = [float(value) for value in start_xy.split(',')]
        if len(xy) != 2 or not all(math.isfinite(value) for value in xy):
            raise ValueError('SIM_START_XY 需要两个有限的逗号分隔坐标。')
        col, row = (int(math.floor((value-origin)/MAP_RESOLUTION))
                    for value, origin in zip(xy, (xmin, ymin)))
        distance = ndimage.distance_transform_edt(~blocked)
        if not (0 <= row < height and 0 <= col < width
                and distance[row, col]*MAP_RESOLUTION >= ROBOT_CLEARANCE+MAP_RESOLUTION):
            raise ValueError('仿真起点不可通行或缺少机器人净空。')
        spawn[:2] = xy

    obstacle_height = 2.0
    collision_objects = []
    for index, (x0, y0, x1, y1) in enumerate(_rectangles(blocked)):
        sx, sy = (x1 - x0) * MAP_RESOLUTION, (y1 - y0) * MAP_RESOLUTION
        collision_objects.append({
            'id': f'ply_obstacle_{index}', 'shape': 'box',
            'position': [round(xmin + (x0 + x1) * MAP_RESOLUTION / 2, 4),
                         round(ymin + (y0 + y1) * MAP_RESOLUTION / 2, 4),
                         FLOOR_Z + obstacle_height / 2],
            'size': [round(sx, 4), round(sy, 4), obstacle_height],
            'color': '#68776d', 'collision': True, 'kind': 'obstacle',
        })

    scene = {
        'id': 'flyfield-scanner-v1', 'name': 'Flyfield Scanner',
        'subtitle': '3D Gaussian Splatting 扫描场景',
        'bounds': [xmin, ymin, xmax, ymax], 'resolution': MAP_RESOLUTION,
        'view_center': [round((xmin+xmax)/2, 3), round((ymin+ymax)/2, 3), 1.3],
        'spawn': spawn, 'spawn_yaw': initial_yaw, 'floor_z': FLOOR_Z, 'objects': collision_objects, 'rooms': [],
        'semantic_objects': [], 'waypoints': waypoints,
        'coordinate_transform': {
            'from': source.name, 'to': 'map',
            'matrix': [[1, 0, 0, 0], [0, 1, 0, 0],
                       [0, 0, 1, 0], [0, 0, 0, 1]],
        },
        'point_cloud': {
            'source': source.name, 'vertex_count': int(vertex_count),
            'preview_url': '/api/sim/scene-points',
            'render_style': '3dgs-center-splat-preview',
        },
    }

    _write_sdf(directory / 'flyfield.world', scene)
    # ROS map images are stored top-to-bottom; map coordinates increase upward.
    pixels = np.where(blocked[::-1, :], 0, 254).astype(np.uint8)
    header = f'P5\n{width} {height}\n255\n'.encode('ascii')
    (directory / 'flyfield.pgm').write_bytes(header + pixels.tobytes())
    (directory / 'flyfield.yaml').write_text(
        f'image: flyfield.pgm\nresolution: {MAP_RESOLUTION}\n'
        f'origin: [{xmin}, {ymin}, 0.0]\nnegate: 0\n'
        'occupied_thresh: 0.65\nfree_thresh: 0.196\n', encoding='utf-8')

    # The web renderer draws a bounded point preview; Gazebo collision and Nav2
    # occupancy are built from every high-confidence PLY Gaussian center above.
    preview_mask = (valid & (x >= xmin) & (x <= xmax) & (y >= ymin) & (y <= ymax)
                    & (z >= FLOOR_Z - .5) & (z <= 5.5))
    indices = np.flatnonzero(preview_mask)
    if len(indices) > MAX_PREVIEW_POINTS:
        indices = indices[np.linspace(0, len(indices) - 1, MAX_PREVIEW_POINTS, dtype=np.int64)]
    preview = records[indices]
    preview_data = np.empty((len(indices), 8), dtype='<f4')
    preview_data[:, 0] = preview['x']
    preview_data[:, 1] = preview['y']
    preview_data[:, 2] = preview['z']
    for column, property_name in enumerate(('f_dc_0', 'f_dc_1', 'f_dc_2'), start=3):
        preview_data[:, column] = np.clip(.5 + SH_C0 * preview[property_name], 0, 1)
    scales = np.maximum.reduce([preview[f'scale_{index}'] for index in range(3)])
    preview_data[:, 6] = np.clip(2 * np.exp(np.clip(scales, -10, 1)), .012, .18)
    preview_data[:, 7] = 1 / (1 + np.exp(-np.clip(preview['opacity'], -20, 20)))
    preview_data.tofile(directory / 'flyfield-preview.bin')
    scene['point_cloud']['preview_count'] = int(len(indices))
    with source.open('rb') as stream:
        digest = hashlib.sha256()
        for chunk in iter(lambda: stream.read(1 << 20), b''):
            digest.update(chunk)
    all_splats = directory / 'flyfield-gaussians.bin'
    splat_count = pack_gaussians(records, np.flatnonzero(np.isfinite(opacity)), all_splats)
    browser_count = min(splat_count, MAX_BROWSER_GAUSSIANS)
    browser_splats = directory / 'flyfield-browser-gaussians.bin'
    packed = np.memmap(all_splats, dtype='<f4', mode='r', shape=(splat_count, STRIDE))
    sample = np.linspace(0, splat_count-1, browser_count, dtype=np.int64)
    packed[sample].tofile(browser_splats)
    scene['gaussians'] = {
        'url': '/api/sim/gaussians', 'count': browser_count, 'source_count': splat_count,
        'ply_url': f'/api/sim/scene.ply?v={digest.hexdigest()}',
        'stride_f32': STRIDE, 'source_sha256': digest.hexdigest(),
        'transform_version': 'ply-map-identity-v1', 'encoding': 'mean-srgb-alpha-covariance-v1',
    }
    (directory / 'scene.json').write_text(
        json.dumps(scene, ensure_ascii=False, indent=2), encoding='utf-8')
    return scene


if __name__ == '__main__':
    output = Path(sys.argv[1]) if len(sys.argv) > 1 else RUNTIME_SCENE_DIR
    source = Path(sys.argv[2]) if len(sys.argv) > 2 else PLY_PATH
    result = generate(output, source, legacy_waypoints='--object-goals' not in sys.argv[3:])
    print(json.dumps({
        'scene': result['name'], 'source_vertices': result['point_cloud']['vertex_count'],
        'preview_points': result['point_cloud']['preview_count'],
        'map_bounds': result['bounds'], 'spawn': result['spawn'],
        'waypoints': result['waypoints'], 'collision_rectangles': len(result['objects']),
    }, ensure_ascii=False))
