"""Run inside the simulation container with /usr/bin/python3 (ROS sourced).
Checks the real adapter callback against ROS's generated, type-checked messages.
"""
from unittest.mock import Mock
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from std_msgs.msg import String
from sim_nav_adapter import SimNavAdapter

for target in SimNavAdapter.WAYPOINTS:
    adapter=Mock()
    adapter.WAYPOINTS=SimNavAdapter.WAYPOINTS
    adapter.goal_handle=None
    adapter.sending_goal=False
    adapter.get_clock().now().to_msg.return_value=__import__('builtin_interfaces.msg',fromlist=['Time']).Time()
    SimNavAdapter.navigation_callback(adapter,String(data=target))
    goal=adapter.action_client.send_goal_async.call_args.args[0]
    assert goal.pose.header.frame_id=='map'
    assert (goal.pose.pose.position.x,goal.pose.pose.position.y)==SimNavAdapter.WAYPOINTS[target]
    print('PASS real ROS goal encoding:',target)
