"""Lidar evidence and frontier ranking for the unknown-map simulation mode."""
import math

import numpy as np
from scipy import ndimage

from active_explorer import PLYPerceptualExplorer


class ObservedMap:
    def __init__(self, width, height, resolution, origin):
        self.resolution = resolution
        self.origin = origin
        self.evidence = np.zeros((height, width), dtype=np.int8)
        self.version = 0

    def observe(self, pose, ranges, angle_min, angle_step, range_min, range_max):
        yaw = pose['yaw']
        start_x = pose['x'] - .064*math.cos(yaw)
        start_y = pose['y'] - .064*math.sin(yaw)
        ranges = np.asarray(ranges, dtype=float)
        hits = np.isfinite(ranges) & (ranges >= range_min) & (ranges < range_max)
        # In the simulated LaserScan, positive infinity means no return
        # anywhere before range_max. NaN and negative infinity are invalid.
        use = hits | np.isposinf(ranges) | (ranges == range_max)
        angles = yaw + angle_min + angle_step*np.flatnonzero(use)
        lengths = np.where(hits, ranges, range_max)[use]
        samples = np.arange(0, range_max, self.resolution*.4)
        free = samples[None, :] < (lengths - hits[use]*self.resolution)[:, None]
        x = start_x + np.cos(angles[:, None])*samples
        y = start_y + np.sin(angles[:, None])*samples

        def cells(x, y):
            col = np.floor((x - self.origin[0])/self.resolution).astype(int)
            row = np.floor((y - self.origin[1])/self.resolution).astype(int)
            inside = ((row >= 0) & (row < self.evidence.shape[0])
                      & (col >= 0) & (col < self.evidence.shape[1]))
            return row[inside], col[inside]

        free_cells = cells(x[free], y[free])
        self.evidence[free_cells] = np.maximum(-8, self.evidence[free_cells]-1)
        hit_cells = cells(start_x+np.cos(angles[hits[use]])*ranges[hits],
                          start_y+np.sin(angles[hits[use]])*ranges[hits])
        self.evidence[hit_cells] = np.minimum(8, self.evidence[hit_cells]+4)
        # The swept robot footprint is observed free at its measured pose.
        row, col = np.ogrid[:self.evidence.shape[0], :self.evidence.shape[1]]
        dx = self.origin[0]+(col+.5)*self.resolution-pose['x']
        dy = self.origin[1]+(row+.5)*self.resolution-pose['y']
        self.evidence[dx*dx+dy*dy <= .25**2] = -8
        self.version += 1

    def snapshot(self):
        values = np.where(self.evidence > 0, 100, np.where(self.evidence < 0, 0, -1))
        height, width = values.shape
        return {'data': values.ravel().tolist(), 'resolution': self.resolution,
                'origin': dict(zip(('x', 'y'), self.origin)), 'width': width, 'height': height,
                'version': self.version, 'geometry_mode': 'online_unknown'}


def online_frontiers(map_data, pose, excluded, limit):
    _, safe, resolution, xmin, ymin = PLYPerceptualExplorer._navigation_grid(map_data)
    unknown = np.asarray(map_data['data']).reshape(safe.shape) < 0
    free = np.asarray(map_data['data']).reshape(safe.shape) == 0
    cell = (int((pose['y']-ymin)//resolution), int((pose['x']-xmin)//resolution))
    start = PLYPerceptualExplorer._nearest_safe(safe, cell)
    distances = PLYPerceptualExplorer._reachable(safe, start)*resolution
    frontier = free & ndimage.binary_dilation(unknown)
    labels, count = ndimage.label(frontier, structure=np.ones((3, 3)))
    candidates = []
    unknown_gain = ndimage.uniform_filter(unknown.astype(float), size=21)
    for group, slices in enumerate(ndimage.find_objects(labels), 1):
        if slices is None:
            continue
        edge = np.argwhere(labels[slices] == group) + [s.start for s in slices]
        if len(edge) < 4:
            continue
        for i in range(0, len(edge), 5):
            row, col = edge[i]
            y0, y1 = max(0,row-10), min(safe.shape[0],row+11)
            x0, x1 = max(0,col-10), min(safe.shape[1],col+11)
            rr, cc = np.ogrid[y0:y1, x0:x1]
            local_distances = distances[y0:y1,x0:x1]
            gap = np.hypot(rr-row, cc-col)*resolution
            valid = np.isfinite(local_distances) & (local_distances >= .45) & (gap <= 1.0)
            score = np.where(valid, unknown_gain[y0:y1,x0:x1]*5-.2*local_distances-gap, -np.inf)
            if not valid.any():
                continue
            r, c = np.unravel_index(np.argmax(score), score.shape)
            r, c = r+y0, c+x0
            goal_id = f'explore__frontier_{r}_{c}'
            if goal_id in excluded:
                continue
            x, y = xmin+(c+.5)*resolution, ymin+(r+.5)*resolution
            yaw = math.atan2(row-r,col-c)
            candidates.append({'goal_id': goal_id, 'navigation_goal_map': [x,y,yaw],
                               'travel_distance_m': float(distances[r,c]),
                               'estimated_new_points': int(unknown_gain[r,c]*441),
                               'estimated_visible_points': int(unknown_gain[r,c]*441),
                               'coverage_gain': float(unknown_gain[r,c]), 'nearest_region': None,
                               'score': float(score[r-y0,c-x0])})
    unique = {item['goal_id']: item for item in sorted(candidates, key=lambda item: item['score'])}
    result = sorted(unique.values(), key=lambda item: (-item['score'],item['goal_id']))[:limit]
    return {'method': 'lidar-observed-frontier-v1', 'geometry_mode': 'online_unknown',
            'coverage': {'ratio': float((~unknown).mean()), 'observed_cells': int((~unknown).sum()),
                         'map_version': map_data['version'], 'frontier_clusters': count},
            'candidates': result, 'reason': None if result else 'no_reachable_observed_frontier'}
