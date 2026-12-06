#!/usr/bin/env python3
"""Run one real Flyfield task and capture model events and Gazebo poses."""

import argparse
from datetime import datetime
import json
from pathlib import Path
import time
from urllib.request import build_opener, ProxyHandler, Request
from urllib.parse import urlencode

OPENER = build_opener(ProxyHandler({}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('base_url')
    parser.add_argument('instruction')
    parser.add_argument('output', type=Path)
    parser.add_argument('--timeout', type=float, default=540)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)

    def request(path, payload=None):
        data = json.dumps(payload).encode() if payload is not None else None
        req = Request(args.base_url.rstrip('/') + path, data=data,
                      headers={'Content-Type': 'application/json'})
        with OPENER.open(req, timeout=15) as response:
            return response.read(), response.headers

    def get(path):
        return json.loads(request(path)[0])

    def save_frame(camera, label):
        params = urlencode({'t': camera['frame_id']})
        for channel, endpoint in [('rgb', ''), ('depth', '/depth')]:
            png, headers = request(f'/api/sim/camera{endpoint}?{params}')
            if headers.get('X-Frame-Id') != camera['frame_id']:
                raise ValueError('Camera endpoints did not return the requested paired frame')
            (args.output / f'{label}-{channel}.png').write_bytes(png)
        (args.output / f'{label}-camera.json').write_text(json.dumps(camera, indent=2))

    state = get('/api/sim/state')
    scene = get('/api/sim/scene')
    if not state['nav_ready'] or not state['camera']['connected']:
        raise RuntimeError('Wait until navigation and virtual camera are ready')
    save_frame(state['camera'], 'start')
    (args.output / 'scene.json').write_text(json.dumps(scene, indent=2))
    (args.output / 'map.json').write_text(json.dumps(get('/api/sim/map')))
    task = json.loads(request('/api/agent/tasks', {'instruction': args.instruction})[0])
    print(json.dumps({'task_id': task['id'], 'instruction': args.instruction,
                      'initial_pose': state['world_pose']}, ensure_ascii=False), flush=True)
    deadline = time.monotonic() + args.timeout
    events_logged = 0
    next_task_poll = 0
    with (args.output / 'trajectory.jsonl').open('w') as trace:
        while time.monotonic() < deadline:
            state = get('/api/sim/state')
            trace.write(json.dumps({key: state.get(key) for key in (
                'world_pose_updated_at', 'world_pose', 'speed', 'target', 'path', 'last_result',
            )}) + '\n')
            trace.flush()
            if time.monotonic() >= next_task_poll:
                next_task_poll = time.monotonic() + 1
                task = next(item for item in get('/api/agent/tasks') if item['id'] == task['id'])
                events = task.get('progress', {}).get('events', [])
                for event in events[events_logged:]:
                    print(json.dumps(event, ensure_ascii=False), flush=True)
                events_logged = len(events)
                if task['state'] != 'active':
                    (args.output / 'task.json').write_text(json.dumps(task, indent=2, ensure_ascii=False))
                    save_frame(state['camera'], 'finish')
                    (args.output / 'finish-map.json').write_text(json.dumps(get('/api/sim/map')))
                    print(task['state'], task.get('error', ''), flush=True)
                    return 0 if task['state'] == 'completed' else 1
            time.sleep(.2)
    request('/api/agent/stop', {})
    print(f'{datetime.now().isoformat()} Budget reached; stop requested', flush=True)
    return 2


if __name__ == '__main__':
    raise SystemExit(main())
