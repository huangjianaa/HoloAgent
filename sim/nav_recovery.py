#!/usr/bin/env python3
"""Supervise Nav2 and the lightweight adapter without restarting Gazebo."""
from __future__ import annotations

import json
import os
from pathlib import Path
import signal
import subprocess
import time
import urllib.request

import yaml


CONTROL = os.environ.get('MULTI_ROBOT_CONTROL_CENTER_URL', 'http://127.0.0.1:8080').rstrip('/')
HOME = Path(os.environ.get('HOME', '/tmp/holoagent-home'))
SCENE_DIR = Path(os.environ.get('SIM_SCENE_DIR', str(HOME / 'flyfield-scene')))
ADAPTER_SCRIPT = '/opt/holoagent/sim_nav_adapter.py'
RECOVERY_COOLDOWN_SEC = 60.0


def can_recover(state: dict, tasks: list[dict], now: float | None = None) -> bool:
    """Recovery is allowed only for a live, idle workbench."""
    now = time.time() if now is None else now
    if not state.get('connected') or state.get('target'):
        return False
    if now - state.get('timestamp', 0) > 5 or now - state.get('world_pose_updated_at', 0) > 5:
        return False
    return not any(task.get('state') == 'active' for task in tasks)


def recovery_command(scene_dir: Path, params_path: Path) -> list[str]:
    return [
        'ros2', 'launch', 'nav2_bringup', 'bringup_launch.py',
        f'map:={scene_dir / "flyfield.yaml"}', f'params_file:={params_path}',
        'autostart:=True', 'use_composition:=True',
    ]


class NavRecovery:
    def __init__(self):
        self.opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
        self.stopping = False
        self.failures = 0
        self.last_recovery = 0.0
        self.adapter_pid = int(os.environ.get('SIM_NAV_ADAPTER_PID', '0')) or None
        self.adapter_process = None
        self.nav_process = None
        self.params_path = HOME / 'nav2-recover-params.yaml'
        self._write_params()

    def log(self, message):
        print(f'[nav-recovery] {message}', flush=True)

    def _write_params(self):
        source = Path('/opt/ros/humble/share/nav2_bringup/params/nav2_params.yaml')
        data = yaml.safe_load(source.read_text(encoding='utf-8'))

        def update(node):
            if isinstance(node, dict):
                for key, value in node.items():
                    if key == 'use_sim_time':
                        node[key] = True
                    else:
                        update(value)
            elif isinstance(node, list):
                for value in node:
                    update(value)

        update(data)
        self.params_path.write_text(yaml.safe_dump(data), encoding='utf-8')

    def get_json(self, path):
        try:
            with self.opener.open(CONTROL + path, timeout=3) as response:
                return json.load(response)
        except (OSError, ValueError):
            return None

    def state(self):
        return self.get_json('/api/sim/state') or {}

    def ready(self):
        return bool(self.state().get('nav_ready'))

    def bt_active(self):
        env = dict(os.environ)
        try:
            result = subprocess.run(
                ['ros2', 'lifecycle', 'get', '/bt_navigator'],
                env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                text=True, timeout=8, check=False)
            return 'active [3]' in result.stdout
        except (OSError, subprocess.TimeoutExpired):
            return False

    @staticmethod
    def terminate_group(process):
        if process is None or process.poll() is not None:
            return
        try:
            os.killpg(process.pid, signal.SIGINT)
            process.wait(timeout=8)
        except (ProcessLookupError, subprocess.TimeoutExpired):
            try:
                os.killpg(process.pid, signal.SIGKILL)
            except ProcessLookupError:
                pass

    def start_nav(self):
        if self.nav_process is not None and self.nav_process.poll() is None:
            return
        self.log('starting standalone Nav2 bringup')
        log_path = HOME / 'nav2-recover.log'
        with log_path.open('ab') as log:
            self.nav_process = subprocess.Popen(
                recovery_command(SCENE_DIR, self.params_path),
                stdout=log, stderr=subprocess.STDOUT, start_new_session=True)

    def publish_initial_pose(self):
        try:
            result = subprocess.run(
                [str(Path(__file__).with_name('publish_initial_pose.sh'))],
                stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                text=True, timeout=30, check=False)
            if result.returncode:
                self.log(f'initial pose publication failed with exit code {result.returncode}')
                return False
            return True
        except (OSError, subprocess.TimeoutExpired):
            self.log('initial pose publication timed out')
            return False

    def restart_adapter(self):
        if self.adapter_process is not None:
            self.terminate_group(self.adapter_process)
            self.adapter_process = None
        elif self.adapter_pid:
            try:
                command = Path(f'/proc/{self.adapter_pid}/cmdline').read_bytes().replace(b'\0', b' ')
                if b'sim_nav_adapter.py' in command:
                    os.kill(self.adapter_pid, signal.SIGINT)
            except (OSError, ProcessLookupError):
                pass
        self.log('restarting sim_nav_adapter for action-server reconnection')
        with (HOME / 'sim-nav-adapter-recover.log').open('ab') as log:
            self.adapter_process = subprocess.Popen(
                ['python3', ADAPTER_SCRIPT], stdout=log, stderr=subprocess.STDOUT,
                start_new_session=True)
        self.adapter_pid = self.adapter_process.pid

    def recover(self):
        self.log('navigation is unavailable; starting guarded recovery')
        if not self.bt_active():
            self.start_nav()
            deadline = time.monotonic() + 45
            while time.monotonic() < deadline and not self.bt_active():
                time.sleep(2)
        if not self.bt_active():
            self.log('Nav2 did not become active; recovery will back off')
            return False
        if not self.publish_initial_pose():
            return False
        self.restart_adapter()
        deadline = time.monotonic() + 30
        while time.monotonic() < deadline:
            if self.ready():
                self.log('navigation recovered successfully')
                return True
            time.sleep(1)
        self.log('adapter did not reconnect to Nav2; recovery will back off')
        return False

    def stop(self, *_):
        self.stopping = True

    def cleanup(self):
        self.terminate_group(self.nav_process)
        self.terminate_group(self.adapter_process)

    def run(self):
        signal.signal(signal.SIGTERM, self.stop)
        signal.signal(signal.SIGINT, self.stop)
        self.log('navigation supervisor started')
        try:
            while not self.stopping:
                state = self.state()
                tasks = self.get_json('/api/agent/tasks')
                if state.get('nav_ready'):
                    self.failures = 0
                elif (time.monotonic() - self.last_recovery >= RECOVERY_COOLDOWN_SEC
                      and tasks is not None and can_recover(state, tasks)):
                    self.failures += 1
                    if self.failures >= 3:
                        self.recover()
                        self.failures = 0
                        self.last_recovery = time.monotonic()
                else:
                    self.failures = 0
                time.sleep(5)
        finally:
            self.cleanup()
            self.log('navigation supervisor stopped')


def main():
    NavRecovery().run()


if __name__ == '__main__':
    main()
