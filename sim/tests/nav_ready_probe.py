"""Fail fast when the live workbench cannot become navigation-ready."""
import json
import os
import time
import urllib.request


BASE = os.getenv('CONTROL_CENTER_URL', 'http://127.0.0.1:8080')
opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def main():
    with opener.open(BASE + '/api/sim/state', timeout=3) as response:
        state = json.load(response)
    now = time.time()
    report = {
        'connected': state.get('connected'),
        'nav_ready': state.get('nav_ready'),
        'target': state.get('target'),
        'telemetry_age_sec': round(now - state.get('timestamp', 0), 3),
        'amcl_pose_age_sec': round(now - state.get('pose_updated_at', 0), 3),
        'world_pose_age_sec': round(now - state.get('world_pose_updated_at', 0), 3),
        'amcl_pose': state.get('pose'),
        'world_pose': state.get('world_pose'),
    }
    print(json.dumps(report, ensure_ascii=False))
    assert state.get('connected'), 'Simulation telemetry is disconnected'
    assert state.get('nav_ready'), 'Navigation is not ready'


if __name__ == '__main__':
    main()
