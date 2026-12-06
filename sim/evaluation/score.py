#!/usr/bin/env python3
"""Score recorded episodes against an evaluator-only viewpoint manifest."""
import argparse
import heapq
import json
import math
from pathlib import Path

import numpy as np
from scipy import ndimage


def shortest_path(grid, start, goals, resolution):
    distances = {start: 0.}
    queue = [(0., start)]
    height, width = grid.shape
    while queue:
        cost, cell = heapq.heappop(queue)
        if cost != distances[cell]:
            continue
        if cell in goals:
            return cost
        r, c = cell
        for dr, dc in ((1,0), (-1,0), (0,1), (0,-1), (1,1), (-1,-1), (1,-1), (-1,1)):
            nr, nc = r+dr, c+dc
            if not (0 <= nr < height and 0 <= nc < width and grid[nr, nc]):
                continue
            if dr and dc and not (grid[nr, c] and grid[r, nc]):
                continue
            next_cost = cost+math.hypot(dr, dc)*resolution
            if next_cost < distances.get((nr, nc), math.inf):
                distances[nr, nc] = next_cost
                heapq.heappush(queue, (next_cost, (nr, nc)))
    return None


def score_episode(case, directory):
    task = json.loads((directory / 'task.json').read_text())
    scene = json.loads((directory / 'scene.json').read_text())
    if scene['gaussians']['source_sha256'] != case['scene_sha256']:
        raise ValueError('Scene hash differs from the independent annotation')
    trajectory = [json.loads(line) for line in (directory / 'trajectory.jsonl').read_text().splitlines()]
    poses = [item['world_pose'] for item in trajectory if item['world_pose']]
    xy = [(pose['x'], pose['y']) for pose in poses]
    travelled = sum(math.dist(a, b) for a, b in zip(xy, xy[1:]))
    events = task.get('progress', {}).get('events', [])
    visual = [event['payload'] for event in events if event['event_type'] == 'visual_grounding_completed']
    historical = [e['payload'] for e in events
                  if e['event_type'] == 'historical_visual_review' and e['payload'].get('request_id')]
    crop_calls = sum(len((d.get('crop_review') or {}).get('request_ids') or d.get('request_ids') or [])
                     for event in visual for d in
                     ((event.get('detections') or []) + (event.get('rejected_detections') or [])))
    final_camera = json.loads((directory / 'finish-camera.json').read_text())
    result = {
        'task_id': task['id'], 'query': task['instruction'], 'agent_state': task['state'],
        'target_exists': case['target_exists'], 'length_m': travelled, 'grounding_calls': len(visual),
        'recorded_vlm_calls': len(visual)+len(historical)+crop_calls,
        'vision_ms': [event['vlm_ms'] for event in visual if event.get('vlm_ms') is not None],
        'final_frame': final_camera['frame_id'],
    }
    if not case['target_exists']:
        return {**result, 'false_success': task['state'] == 'completed'}
    # Use a private reference grid copied by the evaluator, including for
    # episodes where the policy only received a partial observed grid.
    map_data = json.loads((directory / case.get('reference_map', 'map.json')).read_text())
    if map_data.get('geometry_mode') == 'online_unknown':
        raise ValueError('SPL requires the evaluator’s complete reference geometry')
    res = map_data['resolution']
    origin = map_data['origin']
    occupied = np.asarray(map_data['data']).reshape(map_data['height'], map_data['width']) != 0
    occupied[[0, -1], :] = True
    occupied[:, [0, -1]] = True
    clearance = ndimage.distance_transform_edt(~occupied)*res
    radius = case.get('robot_radius_m', .22)
    safe = clearance >= radius+res/2

    def cell(point):
        return (math.floor((point[1]-origin['y'])/res), math.floor((point[0]-origin['x'])/res))

    goals = {cell(view) for view in case['valid_viewpoints_xy']}
    start = cell(xy[0])
    if not (0 <= start[0] < safe.shape[0] and 0 <= start[1] < safe.shape[1] and safe[start]):
        raise ValueError('Recorded start is outside the evaluator’s footprint-clear grid')
    goals = {goal for goal in goals
             if 0 <= goal[0] < safe.shape[0] and 0 <= goal[1] < safe.shape[1] and safe[goal]}
    shortest = shortest_path(safe, start, goals, res)
    reference_distance = math.dist(xy[-1], case['target_xy'])
    surface = case.get('target_surface_xy') or [case['target_xy']]
    distance = min(math.dist(xy[-1], point) for point in surface)
    if case.get('confirmed_frame_id') != final_camera['frame_id']:
        raise ValueError('Independent observation must name the final frame that was reviewed')
    def footprint_overlaps(point):
        row, col = cell(point)
        rows, cols = occupied.shape
        if not (0 <= row < rows and 0 <= col < cols):
            return True
        reach = math.ceil(radius/res)+1
        for y in range(max(0,row-reach), min(rows,row+reach+1)):
            for x in range(max(0,col-reach), min(cols,col+reach+1)):
                if not occupied[y,x]:
                    continue
                center_x = origin['x']+(x+.5)*res
                center_y = origin['y']+(y+.5)*res
                dx = max(0., abs(point[0]-center_x)-res/2)
                dy = max(0., abs(point[1]-center_y)-res/2)
                if math.hypot(dx,dy) < radius:
                    return True
        return False

    poses_in_obstacles = 0
    for start_xy, end_xy in zip(xy, xy[1:]):
        samples = max(1, math.ceil(math.dist(start_xy,end_xy)/(res/3)))
        for step in range(1,samples+1):
            point = tuple(a+(b-a)*step/samples for a,b in zip(start_xy,end_xy))
            poses_in_obstacles += int(footprint_overlaps(point))
    success = bool(case['final_frame_visible'] and distance <= case['max_distance_m']
                   and not poses_in_obstacles)
    return {**result, 'success': success, 'final_distance_m': distance,
            'final_reference_point_distance_m': reference_distance,
            'sampled_footprint_overlaps': poses_in_obstacles,
            'shortest_m': shortest,
            'spl': (float(success)*(shortest/max(travelled, shortest) if max(travelled, shortest) else 1.)
                    if shortest is not None else None)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('manifest', type=Path)
    parser.add_argument('output', type=Path)
    args = parser.parse_args()
    manifest = json.loads(args.manifest.read_text())
    scores = [score_episode(case, args.manifest.parent / case['episode_dir']) for case in manifest['cases']]
    positives = [case for case in scores if case['target_exists']]
    negatives = [case for case in scores if not case['target_exists']]
    payload = {
        'N': len(positives), 'N_negative': len(negatives),
        'SR': sum(case['success'] for case in positives)/len(positives) if positives else None,
        'SPL': sum(case['spl'] for case in positives)/len(positives)
        if positives and all(case['spl'] is not None for case in positives) else None,
        'false_success': sum(case['false_success'] for case in negatives),
        'episodes': scores,
    }
    args.output.write_text(json.dumps(payload, ensure_ascii=False, indent=2)+'\n')


if __name__ == '__main__':
    main()
