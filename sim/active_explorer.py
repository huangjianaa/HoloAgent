"""Rank reachable camera poses by previously unobserved PLY scan coverage.

This is a perceptual frontier planner, not a semantic detector.  The input map
is already known; information gain means additional scan centres entering the
virtual camera frustum, weighted against navigation distance.  It deliberately
remains an approximation: the preview is bounded and occlusion uses 0.5-degree
rays over the 2D occupancy grid rather than ray-traced Gaussian splats.
"""
from __future__ import annotations

from collections import deque
import hashlib
import math
from pathlib import Path
from typing import Any

import numpy as np
from scipy import ndimage


CAMERA_OFFSET = np.asarray([.069, -.047, .117], dtype=np.float64)
HORIZONTAL_FOV = math.radians(60.0)
VERTICAL_FOV = 2.0 * math.atan((480 / 640) * math.tan(HORIZONTAL_FOV / 2.0))
MAX_RANGE_M = 8.0
ROBOT_MARGIN_M = .28
OCCLUSION_BINS = 720
OCCLUSION_SURFACE_TOLERANCE_CELLS = 1.5


def _wrap(angle):
    return np.arctan2(np.sin(angle), np.cos(angle))


def _pose_values(pose: Any) -> list[float]:
    if isinstance(pose, dict):
        values = [pose['x'], pose['y'], pose.get('z', 0.0), pose['yaw']]
    else:
        values = list(pose)
    if len(values) == 3:
        values.append(0.0)
    if len(values) != 4:
        raise ValueError('机器人位姿必须包含 x、y、z、yaw。')
    values = [float(value) for value in values]
    if not all(math.isfinite(value) for value in values):
        raise ValueError('机器人位姿包含非有限数值。')
    return values


class PLYPerceptualExplorer:
    """Cache PLY frustum coverage and select safe, reachable observation goals."""

    def __init__(self, scene: dict[str, Any], preview_path: str | Path):
        self.scene = scene
        data = np.fromfile(preview_path, dtype='<f4')
        if data.size == 0 or data.size % 8:
            raise ValueError('PLY 预览点云为空或格式无效。')
        data = data.reshape((-1, 8))
        valid = np.isfinite(data[:, :3]).all(axis=1) & (data[:, 7] >= .04)
        self.points = np.ascontiguousarray(data[valid, :3], dtype=np.float64)
        if len(self.points) < 10:
            raise ValueError('PLY 预览中没有足够的有效点用于主动探索。')

        # A deterministic, coarse spatial index keeps the all-pose ranking cheap.
        # Exact preview-point counts are recomputed for the best coarse poses.
        voxel = np.floor(self.points / np.asarray([.45, .45, .40])).astype(np.int64)
        _, representative_indices = np.unique(voxel, axis=0, return_index=True)
        representative_indices.sort()
        if len(representative_indices) > 12_000:
            representative_indices = representative_indices[np.linspace(
                0, len(representative_indices) - 1, 12_000, dtype=np.int64)]
        self.representative_indices = representative_indices
        self.representatives = self.points[representative_indices]
        self._coverage = np.zeros(len(self.points), dtype=bool)
        self._coverage_views: dict[str, np.ndarray] = {}
        self._coverage_map_signature = None

    @staticmethod
    def visible_mask(points: np.ndarray, pose: Any) -> np.ndarray:
        """Match the virtual RGB-D camera's pinhole frustum and camera offset."""
        robot_x, robot_y, robot_z, yaw = _pose_values(pose)
        camera_x = (robot_x + CAMERA_OFFSET[0] * math.cos(yaw)
                    - CAMERA_OFFSET[1] * math.sin(yaw))
        camera_y = (robot_y + CAMERA_OFFSET[0] * math.sin(yaw)
                    + CAMERA_OFFSET[1] * math.cos(yaw))
        camera_z = robot_z + CAMERA_OFFSET[2]
        delta = points - np.asarray([camera_x, camera_y, camera_z])
        forward = math.cos(yaw) * delta[:, 0] + math.sin(yaw) * delta[:, 1]
        left = -math.sin(yaw) * delta[:, 0] + math.cos(yaw) * delta[:, 1]
        horizontal = np.arctan2(-left, forward)
        vertical = np.arctan2(delta[:, 2], forward)
        return ((forward >= .15) & (forward <= MAX_RANGE_M)
                & (np.abs(horizontal) <= HORIZONTAL_FOV / 2)
                & (np.abs(vertical) <= VERTICAL_FOV / 2))

    @staticmethod
    def _bearing_bins(bearing: np.ndarray) -> np.ndarray:
        return np.floor((_wrap(bearing) + math.pi) * OCCLUSION_BINS / (2 * math.pi)).astype(
            np.int32) % OCCLUSION_BINS

    @staticmethod
    def _ray_distances(origin_xy, blocked: np.ndarray, resolution: float,
                       xmin: float, ymin: float) -> np.ndarray:
        """Distance to the first occupied/unknown cell along 0.5-degree rays."""
        bearings = (np.arange(OCCLUSION_BINS) + .5) * 2 * math.pi / OCCLUSION_BINS - math.pi
        cosines, sines = np.cos(bearings), np.sin(bearings)
        distances = np.full(OCCLUSION_BINS, MAX_RANGE_M, dtype=np.float64)
        step = max(.02, resolution * .5)
        unset = np.ones(OCCLUSION_BINS, dtype=bool)
        for ray_distance in np.arange(step, MAX_RANGE_M + step, step):
            x = origin_xy[0] + ray_distance * cosines
            y = origin_xy[1] + ray_distance * sines
            columns = np.floor((x - xmin) / resolution).astype(np.int32)
            rows = np.floor((y - ymin) / resolution).astype(np.int32)
            inside = ((rows >= 0) & (rows < blocked.shape[0])
                      & (columns >= 0) & (columns < blocked.shape[1]))
            hit = unset & ~inside
            distances[hit] = ray_distance
            unset[hit] = False
            if np.any(unset & inside):
                valid_rows = rows[unset & inside]
                valid_columns = columns[unset & inside]
                hit_indices = np.flatnonzero(unset & inside)
                hit = hit_indices[blocked[valid_rows, valid_columns]]
                distances[hit] = ray_distance
                unset[hit] = False
            if not np.any(unset):
                break
        return distances

    def _occluded_visibility(self, points: np.ndarray, origin_xy, visible: np.ndarray,
                             rays: np.ndarray, resolution: float) -> np.ndarray:
        delta = points[:, :2] - np.asarray(origin_xy)
        distance = np.linalg.norm(delta, axis=1)
        bins = self._bearing_bins(np.arctan2(delta[:, 1], delta[:, 0]))
        tolerance = resolution * OCCLUSION_SURFACE_TOLERANCE_CELLS
        return visible & (distance <= rays[bins] + tolerance)

    def _update_coverage(self, views: list[dict[str, Any]], occlusion) -> None:
        blocked, resolution, xmin, ymin = occlusion
        signature = (blocked.shape, resolution, xmin, ymin,
                     hashlib.sha1(blocked.tobytes()).hexdigest())
        if signature != self._coverage_map_signature:
            self._coverage_map_signature = signature
            self._coverage_views.clear()
            self._coverage = np.zeros(len(self.points), dtype=bool)
        active_ids = set()
        for view in views[-200:]:
            try:
                view_id = str(view['id'])
                pose = _pose_values(view['robot_pose_map'])
            except (KeyError, TypeError, ValueError):
                continue
            active_ids.add(view_id)
            if view_id in self._coverage_views:
                continue
            mask = self.visible_mask(self.points, pose)
            camera_x = pose[0] + CAMERA_OFFSET[0] * math.cos(pose[3]) - CAMERA_OFFSET[1] * math.sin(pose[3])
            camera_y = pose[1] + CAMERA_OFFSET[0] * math.sin(pose[3]) + CAMERA_OFFSET[1] * math.cos(pose[3])
            rays = self._ray_distances((camera_x, camera_y), blocked, resolution, xmin, ymin)
            mask = self._occluded_visibility(
                self.points, (camera_x, camera_y), mask, rays, resolution)
            self._coverage_views[view_id] = mask
            self._coverage |= mask
        for view_id in list(self._coverage_views):
            if view_id not in active_ids:
                self._coverage_views.pop(view_id)
                self._coverage = np.zeros(len(self.points), dtype=bool)
                for mask in self._coverage_views.values():
                    self._coverage |= mask

    @staticmethod
    def _navigation_grid(map_data: dict[str, Any]):
        width, height = int(map_data['width']), int(map_data['height'])
        resolution = float(map_data['resolution'])
        origin = map_data['origin']
        xmin, ymin = float(origin['x']), float(origin['y'])
        values = np.asarray(map_data['data'], dtype=np.int16)
        if (width < 3 or height < 3 or values.size != width * height
                or not math.isfinite(resolution) or resolution <= 0
                or not all(math.isfinite(value) for value in (xmin, ymin))):
            raise ValueError('Nav2 地图尺寸、原点或分辨率无效。')
        cells = values.reshape((height, width))
        # OccupancyGrid is row-major from its lower-left origin. Unknown space is
        # never converted into a navigation target.
        blocked = (cells < 0) | (cells >= 50)
        blocked[[0, -1], :] = True
        blocked[:, [0, -1]] = True
        safe = (~blocked) & (
            ndimage.distance_transform_edt(~blocked) * resolution >= ROBOT_MARGIN_M)
        return blocked, safe, resolution, xmin, ymin

    @staticmethod
    def _reachable(safe: np.ndarray, start: tuple[int, int]):
        """Four-connected flood fill and geodesic cost from the robot's cell."""
        distances = np.full(safe.shape, np.inf, dtype=np.float64)
        if not safe[start]:
            raise ValueError('机器人当前位置附近没有安全导航单元。')
        distances[start] = 0.0
        queue = deque([start])
        while queue:
            row, column = queue.popleft()
            next_distance = distances[row, column] + 1.0
            for neighbour in ((row - 1, column), (row + 1, column),
                              (row, column - 1), (row, column + 1)):
                nr, nc = neighbour
                if (0 <= nr < safe.shape[0] and 0 <= nc < safe.shape[1]
                        and safe[nr, nc] and not np.isfinite(distances[nr, nc])):
                    distances[nr, nc] = next_distance
                    queue.append(neighbour)
        return distances

    @staticmethod
    def _nearest_safe(safe: np.ndarray, cell: tuple[int, int], radius: int = 8):
        row, column = cell
        best = None
        for distance in range(radius + 1):
            for dr in range(-distance, distance + 1):
                for dc in range(-distance, distance + 1):
                    if max(abs(dr), abs(dc)) != distance:
                        continue
                    candidate = (row + dr, column + dc)
                    if (0 <= candidate[0] < safe.shape[0]
                            and 0 <= candidate[1] < safe.shape[1]
                            and safe[candidate]):
                        best = candidate
                        break
                if best is not None:
                    break
            if best is not None:
                return best
        raise ValueError('机器人定位不在可通行的 Nav2 地图内。')

    def _goal_id(self, x: float, y: float, yaw: float) -> str:
        key = f"{self.scene.get('id', '')}:{x:.2f}:{y:.2f}:{yaw:.3f}"
        return 'explore__' + hashlib.sha1(key.encode()).hexdigest()[:12]

    def _nearest_region(self, x: float, y: float):
        return min(self.scene.get('waypoints', {}).items(),
                   key=lambda pair: math.hypot(
                       x - float(pair[1]['position'][0]),
                       y - float(pair[1]['position'][1])),
                   default=(None, None))

    def plan(self, *, map_data: dict[str, Any], robot_pose: Any,
             views: list[dict[str, Any]], preferred_waypoints: list[str] | None = None,
             excluded_goal_ids: list[str] | None = None,
             max_candidates: int = 5) -> dict[str, Any]:
        blocked, safe, resolution, xmin, ymin = self._navigation_grid(map_data)
        self._update_coverage(views, (blocked, resolution, xmin, ymin))
        robot = _pose_values(robot_pose)
        start_cell = (int(math.floor((robot[1] - ymin) / resolution)),
                      int(math.floor((robot[0] - xmin) / resolution)))
        start = self._nearest_safe(safe, start_cell)
        distances = self._reachable(safe, start)

        stride = max(1, int(round(.5 / resolution)))
        rows = np.arange(start[0] % stride, safe.shape[0], stride)
        columns = np.arange(start[1] % stride, safe.shape[1], stride)
        mesh_rows, mesh_columns = np.meshgrid(rows, columns, indexing='ij')
        reachable = np.isfinite(distances[mesh_rows, mesh_columns]) & safe[mesh_rows, mesh_columns]
        candidate_rows = mesh_rows[reachable]
        candidate_columns = mesh_columns[reachable]
        candidate_x = xmin + (candidate_columns + .5) * resolution
        candidate_y = ymin + (candidate_rows + .5) * resolution
        travel = distances[candidate_rows, candidate_columns] * resolution
        candidate_xy = np.column_stack((candidate_x, candidate_y))
        if not len(candidate_xy):
            return self._empty_result('reachable_space_has_no_observation_poses')

        headings = np.arange(8) * (math.pi / 4) - math.pi
        representative_unseen = ~self._coverage[self.representative_indices]
        if not np.any(representative_unseen):
            return self._empty_result('preview_coverage_exhausted')
        coarse = []
        # Chunking bounds temporary arrays for large scans and dense maps.
        for offset in range(0, len(candidate_xy), 64):
            xy = candidate_xy[offset:offset + 64]
            delta = self.representatives[None, :, :2] - xy[:, None, :]
            distance = np.linalg.norm(delta, axis=2)
            bearing = np.arctan2(delta[:, :, 1], delta[:, :, 0])
            dz = self.representatives[None, :, 2] - (robot[2] + CAMERA_OFFSET[2])
            rays = np.stack([
                self._ray_distances((x, y), blocked, resolution, xmin, ymin)
                for x, y in xy
            ])
            point_bins = self._bearing_bins(bearing)
            ray_for_points = rays[np.arange(len(xy))[:, None], point_bins]
            occluded = distance > ray_for_points + resolution * OCCLUSION_SURFACE_TOLERANCE_CELLS
            for heading_index, yaw in enumerate(headings):
                angle = _wrap(bearing - yaw)
                forward = distance * np.cos(angle)
                visible = ((forward >= .15) & (forward <= MAX_RANGE_M)
                           & (np.abs(angle) <= HORIZONTAL_FOV / 2)
                           & (np.abs(np.arctan2(dz, forward)) <= VERTICAL_FOV / 2)
                           & representative_unseen[None, :] & ~occluded)
                gains = visible.sum(axis=1)
                for local_index, gain in enumerate(gains):
                    if gain < 3:
                        continue
                    absolute_index = offset + local_index
                    x, y = candidate_xy[absolute_index]
                    goal_id = self._goal_id(x, y, yaw)
                    turn = abs(float(_wrap(yaw - robot[3])))
                    score = math.log1p(int(gain)) - .12 * travel[absolute_index] - .08 * turn
                    for rank, waypoint_id in enumerate(preferred_waypoints or []):
                        waypoint = self.scene.get('waypoints', {}).get(waypoint_id)
                        if waypoint is not None:
                            waypoint_distance = math.hypot(
                                x - float(waypoint['position'][0]),
                                y - float(waypoint['position'][1]))
                            score += (2.5 if rank == 0 else 1.25) / (1.0 + waypoint_distance)
                    coarse.append((float(score), int(gain), goal_id, absolute_index, heading_index))

        excluded = set(excluded_goal_ids or [])
        coarse = [item for item in coarse if item[2] not in excluded]
        coarse.sort(key=lambda item: (-item[0], -item[1], item[2]))
        # Keep distinct poses for refinement; alternate headings of one pose do
        # not need to consume the entire exact-scoring budget.
        refined_poses = set()
        exact = []
        for _, _, _, index, _ in coarse:
            if index in refined_poses:
                continue
            refined_poses.add(index)
            x, y = candidate_xy[index]
            for heading_index, yaw in enumerate(headings):
                goal_id = self._goal_id(x, y, yaw)
                if goal_id in excluded:
                    continue
                camera_x = x + CAMERA_OFFSET[0] * math.cos(yaw) - CAMERA_OFFSET[1] * math.sin(yaw)
                camera_y = y + CAMERA_OFFSET[0] * math.sin(yaw) + CAMERA_OFFSET[1] * math.cos(yaw)
                delta = self.points - np.asarray([camera_x, camera_y, robot[2] + CAMERA_OFFSET[2]])
                distance_xy = np.linalg.norm(delta[:, :2], axis=1)
                bearing = np.arctan2(delta[:, 1], delta[:, 0])
                forward = distance_xy * np.cos(_wrap(bearing - yaw))
                angle = _wrap(bearing - yaw)
                visible = ((forward >= .15) & (forward <= MAX_RANGE_M)
                           & (np.abs(angle) <= HORIZONTAL_FOV / 2)
                           & (np.abs(np.arctan2(delta[:, 2], forward)) <= VERTICAL_FOV / 2))
                rays = self._ray_distances(
                    (camera_x, camera_y), blocked, resolution, xmin, ymin)
                visible = self._occluded_visibility(
                    self.points, (camera_x, camera_y), visible, rays, resolution)
                visible_count = int(visible.sum())
                new_count = int((visible & ~self._coverage).sum())
                if new_count < 10:
                    continue
                turn = abs(float(_wrap(yaw - robot[3])))
                score = math.log1p(new_count) - .12 * travel[index] - .08 * turn
                nearest_id, nearest = self._nearest_region(x, y)
                preferences = []
                for rank, waypoint_id in enumerate(preferred_waypoints or []):
                    waypoint = self.scene.get('waypoints', {}).get(waypoint_id)
                    if waypoint is None:
                        continue
                    waypoint_distance = math.hypot(
                        x - float(waypoint['position'][0]),
                        y - float(waypoint['position'][1]))
                    # Explicit user regions and CLIP suggestions affect ranking,
                    # but cannot make an unreachable or unsafe pose eligible.
                    bonus = (2.5 if rank == 0 else 1.25) / (1.0 + waypoint_distance)
                    score += bonus
                    preferences.append({'waypoint_id': waypoint_id, 'bonus': bonus})
                exact.append({
                    'goal_id': goal_id,
                    'target_id': goal_id,
                    'navigation_goal_map': [float(x), float(y), float(yaw)],
                    'estimated_new_points': new_count,
                    'estimated_visible_points': visible_count,
                    'coverage_gain': new_count / max(1, len(self.points) - int(self._coverage.sum())),
                    'travel_distance_m': float(travel[index]),
                    'turn_distance_rad': turn,
                    'nearest_region': nearest_id,
                    'nearest_region_name': (nearest or {}).get('name'),
                    'preferences': preferences,
                    'score': float(score),
                })
            if len(refined_poses) >= 24:
                break

        exact.sort(key=lambda item: (-item['score'], item['travel_distance_m'], item['goal_id']))
        return {
            'method': 'ply-preview-frustum-coverage-v2',
            'information_gain_definition': 'estimated previously unobserved PLY preview centres in the virtual camera frustum',
            'limitations': ['bounded PLY preview', 'pinhole frustum with approximate 0.5-degree occupancy-grid ray occlusion'],
            'coverage': {
                'observed_points': int(self._coverage.sum()),
                'total_preview_points': int(len(self.points)),
                'ratio': float(self._coverage.mean()),
                'history_views': len(self._coverage_views),
            },
            'evaluated_reachable_poses': len(candidate_xy),
            'candidates': exact[:max(1, min(int(max_candidates), 10))],
        }

    def _empty_result(self, reason: str):
        return {
            'method': 'ply-preview-frustum-coverage-v2',
            'coverage': {
                'observed_points': int(self._coverage.sum()),
                'total_preview_points': int(len(self.points)),
                'ratio': float(self._coverage.mean()),
                'history_views': len(self._coverage_views),
            },
            'candidates': [],
            'reason': reason,
        }
