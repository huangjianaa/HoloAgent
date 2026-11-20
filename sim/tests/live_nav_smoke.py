"""Opt-in: move the real simulated robot through all four PLY scan destinations.
Run only against an idle workbench. No LLM or mock navigation is used.
"""
import json
import math
import time
import urllib.request

BASE = 'http://127.0.0.1:8080'
http = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def get(path):
    with http.open(BASE + path, timeout=10) as response:
        return json.load(response)


def post(path, data=None):
    request = urllib.request.Request(BASE + path, data=json.dumps(data).encode() if data is not None else b'',
                                     headers={'Content-Type': 'application/json'})
    with http.open(request, timeout=10) as response:
        return json.load(response)


def main():
    assert not any(t['state'] == 'active' for t in get('/api/agent/tasks')), 'A user task is running'
    initial = get('/api/sim/state')
    assert initial['nav_ready'] and not initial['target'], 'Navigation must be ready and idle'
    assert initial['scene_id'] == 'flyfield-scanner-v1'
    try:
        for target in ['one_point_1', 'one_point_2', 'one_point_3', 'one_point_4']:
            post('/reset_reached', {'robot_ids': [11]})
            before = get('/api/sim/state')
            xy = before['waypoints'][target]
            pose = before['world_pose']
            requires_motion = math.hypot(pose['x']-xy[0], pose['y']-xy[1]) >= .65
            started = time.time()
            print('START', target, post('/trigger/' + target + '?robot_id=11'), flush=True)
            seen_path = moving = False
            while time.time() - started < 120:
                state = get('/api/sim/state')
                assert state['connected'], 'Telemetry stopped'
                result = state.get('last_result') or {}
                seen_path = seen_path or bool(state.get('path'))
                moving = moving or state.get('speed', 0) > .02
                if result.get('target') == target and result.get('timestamp', 0) > started:
                    assert result['status'] == 4, result
                    xy, pose = state['waypoints'][target], state['world_pose']
                    error = math.hypot(pose['x']-xy[0], pose['y']-xy[1])
                    assert error < .65, f'{target}: physical position error {error:.2f} m'
                    if requires_motion:
                        assert seen_path and moving, 'A distant goal must produce a path and physical motion'
                    print(f'PASS {target}: Nav2 succeeded, physical error {error:.2f} m, {time.time()-started:.1f} s', flush=True)
                    break
                time.sleep(.5)
            else:
                raise AssertionError('Navigation timed out: ' + target)
    except BaseException:
        post('/api/agent/stop')
        raise


if __name__ == '__main__':
    main()
