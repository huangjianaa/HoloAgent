"""Unit tests for guarded Nav2 recovery behavior."""
from pathlib import Path
import sys
import time
import unittest
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from nav_recovery import NavRecovery, can_recover, recovery_command


class NavRecoveryTests(unittest.TestCase):
    def healthy_state(self):
        now = time.time()
        return {
            'connected': True, 'timestamp': now, 'world_pose_updated_at': now,
            'target': None,
        }

    def test_recovery_requires_live_idle_workbench(self):
        state = self.healthy_state()
        self.assertTrue(can_recover(state, []))
        self.assertFalse(can_recover(state, [{'state': 'active'}]))
        self.assertFalse(can_recover({**state, 'target': 'one_point_1'}, []))
        self.assertFalse(can_recover({**state, 'connected': False}, []))
        self.assertFalse(can_recover({**state, 'world_pose_updated_at': 0}, []))

    def test_recovery_uses_standalone_bringup_not_gazebo_launch(self):
        command = recovery_command(Path('/tmp/scene'), Path('/tmp/params.yaml'))
        self.assertEqual(command[:3], ['ros2', 'launch', 'nav2_bringup'])
        self.assertIn('bringup_launch.py', command)
        self.assertIn('map:=/tmp/scene/flyfield.yaml', command)
        self.assertNotIn('tb3_simulation_launch.py', command)

    def test_missing_nav2_is_restarted_before_pose_and_adapter(self):
        recovery = NavRecovery.__new__(NavRecovery)
        recovery.log = Mock()
        recovery.bt_active = Mock(side_effect=[False, True, True])
        recovery.start_nav = Mock()
        recovery.publish_initial_pose = Mock(return_value=True)
        recovery.restart_adapter = Mock()
        recovery.ready = Mock(side_effect=[False, True])
        self.assertTrue(recovery.recover())
        recovery.start_nav.assert_called_once()
        recovery.publish_initial_pose.assert_called_once()
        recovery.restart_adapter.assert_called_once()

    def test_inactive_nav2_does_not_restart_adapter_or_publish_pose(self):
        recovery = NavRecovery.__new__(NavRecovery)
        recovery.log = Mock()
        recovery.bt_active = Mock(return_value=False)
        recovery.start_nav = Mock()
        recovery.publish_initial_pose = Mock()
        recovery.restart_adapter = Mock()
        with patch('nav_recovery.time.monotonic', side_effect=[0, 100]):
            self.assertFalse(recovery.recover())
        recovery.start_nav.assert_called_once()
        recovery.publish_initial_pose.assert_not_called()
        recovery.restart_adapter.assert_not_called()

if __name__ == '__main__':
    unittest.main()
