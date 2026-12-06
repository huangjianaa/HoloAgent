#!/usr/bin/env python3
"""Map HoloAgent navigation signals to the TurtleBot3 Nav2 action API."""
import json
import math
import os
from pathlib import Path
import time

import rclpy
from action_msgs.msg import GoalStatus
from geometry_msgs.msg import PoseWithCovarianceStamped
from lifecycle_msgs.srv import GetState
from nav_msgs.msg import OccupancyGrid, Path as NavPath
from gazebo_msgs.msg import ModelStates
from sensor_msgs.msg import LaserScan
from rclpy.qos import qos_profile_sensor_data
from scene import SCENE, WAYPOINTS, occupied
from observed_map import ObservedMap
from hmsg_scene_graph import HMSGSceneGraph, SEMANTIC_TARGET_PREFIX
from nav2_msgs.action import NavigateToPose
from rclpy.action import ActionClient
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile
from std_msgs.msg import String


class SimNavAdapter(Node):
    WAYPOINTS = WAYPOINTS

    def __init__(self):
        super().__init__("sim_nav_adapter")
        self.action_client = ActionClient(self, NavigateToPose, "navigate_to_pose")
        self.scene_graph = HMSGSceneGraph(SCENE)
        self.reached_pub = self.create_publisher(String, "waypoint_reached", 10)
        self.arm_pub = self.create_publisher(String, "sim_arm_completed", 10)
        self.create_subscription(String, "chat_signal_pub", self.navigation_callback, 10)
        self.create_subscription(String, '/relative_nav', self.relative_navigation_callback, 10)
        self.create_subscription(String, "arm_signal_pub", self.arm_callback, 10)
        self.create_subscription(String, '/chat_loc_pub', self.semantic_query_callback, 10)
        self.goal_handle = None
        self.current_target = None
        self.sending_goal = False
        self.cancel_requested = False
        self.world_pose = None
        self.world_pose_time = 0
        self.path = []
        self.path_time = 0
        self.scan = []
        self.scan_time = 0
        self.geometry_mode = os.environ.get('SIM_GEOMETRY_MODE') or 'prebuilt_geometry'
        self.observed = None
        self.last_map_update = 0
        self.speed = 0.0
        self.pose = None
        self.pose_time = None
        self.last_result = None
        self.semantic_target = None
        self.pending_semantic_request = None
        self.pending_exploration_request = None
        self.navigator_active = False
        self.lifecycle_client = self.create_client(GetState, '/bt_navigator/get_state')
        self.lifecycle_future = None
        self.telemetry = Path(os.environ.get('SIM_TELEMETRY_DIR', str(Path.home() / 'sim-telemetry')))
        self.telemetry.mkdir(parents=True, exist_ok=True)
        old_command = self.read_json('semantic_goal_command.json', {})
        self.last_semantic_request_id = old_command.get('request_id')
        old_exploration = self.read_json('exploration_goal_command.json', {})
        self.last_exploration_request_id = old_exploration.get('request_id')
        qos = QoSProfile(depth=1, durability=DurabilityPolicy.TRANSIENT_LOCAL)
        self.observed_pub = self.create_publisher(OccupancyGrid, '/observed_map', qos)
        self.create_subscription(OccupancyGrid, 'map', self.map_callback, qos)
        self.create_subscription(PoseWithCovarianceStamped, 'amcl_pose', self.pose_callback, qos)
        self.create_subscription(ModelStates, '/gazebo/model_states', self.world_callback, qos_profile_sensor_data)
        self.create_subscription(NavPath, '/plan', self.path_callback, 10)
        self.create_subscription(LaserScan, '/scan', self.scan_callback, qos_profile_sensor_data)
        self.create_timer(0.1, self.publish_state)
        self.create_timer(0.2, self.consume_semantic_goal)
        self.create_timer(0.2, self.consume_exploration_goal)
        self.create_timer(1.0, self.check_navigation_state)
        self.get_logger().info("SimNavAdapter ready")

    def read_json(self, name, default=None):
        try:
            return json.loads((self.telemetry / name).read_text(encoding='utf-8'))
        except (OSError, ValueError):
            return default if default is not None else {}

    def write_json(self, name, data):
        target = self.telemetry / name
        temporary = target.with_suffix('.tmp')
        temporary.write_text(json.dumps(data), encoding='utf-8')
        temporary.replace(target)

    def map_callback(self, msg):
        if self.geometry_mode == 'online_unknown':
            info = msg.info
            self.map_info = info
            self.observed = ObservedMap(info.width, info.height, info.resolution,
                                        (info.origin.position.x, info.origin.position.y))
            self.publish_observed_map()
            return
        self.write_json('map.json', {
            'geometry_mode': self.geometry_mode,
            'width': msg.info.width, 'height': msg.info.height,
            'resolution': msg.info.resolution,
            'origin': {'x': msg.info.origin.position.x, 'y': msg.info.origin.position.y},
            'data': list(msg.data),
        })

    def publish_observed_map(self):
        snapshot = self.observed.snapshot()
        grid = OccupancyGrid()
        grid.header.frame_id = 'map'
        grid.header.stamp = self.get_clock().now().to_msg()
        grid.info = self.map_info
        grid.data = snapshot['data']
        self.observed_pub.publish(grid)
        self.write_json('map.json', snapshot)

    def pose_callback(self, msg):
        p = msg.pose.pose
        q = p.orientation
        self.pose = {'x': p.position.x, 'y': p.position.y,
                     'yaw': math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))}
        self.pose_time = time.time()

    def world_callback(self, msg):
        if 'turtlebot3_waffle' not in msg.name:
            return
        i = msg.name.index('turtlebot3_waffle')
        p, q = msg.pose[i].position, msg.pose[i].orientation
        self.world_pose = {'x': p.x, 'y': p.y, 'z': p.z,
                           'yaw': math.atan2(2*(q.w*q.z+q.x*q.y), 1-2*(q.y*q.y+q.z*q.z))}
        self.speed = math.hypot(msg.twist[i].linear.x, msg.twist[i].linear.y)
        self.world_pose_time = time.time()

    def path_callback(self, msg):
        if msg.header.frame_id == 'map':
            self.path = [[p.pose.position.x, p.pose.position.y] for p in msg.poses][::2]
            self.path_time = time.time()

    def scan_callback(self, msg):
        # Browser renders scan points in the base_scan frame (waffle x offset -0.064 m).
        if msg.header.frame_id != 'base_scan':
            return
        self.scan = [[r*math.cos(msg.angle_min+i*msg.angle_increment)-.064,
                      r*math.sin(msg.angle_min+i*msg.angle_increment)]
                     for i,r in enumerate(msg.ranges) if i%3==0 and math.isfinite(r) and msg.range_min<=r<=msg.range_max]
        self.scan_time = time.time()
        if self.observed is not None and self.world_pose and self.scan_time-self.last_map_update > .5:
            self.observed.observe(self.world_pose, msg.ranges, msg.angle_min, msg.angle_increment,
                                  msg.range_min, msg.range_max)
            self.publish_observed_map()
            self.last_map_update = self.scan_time

    def publish_state(self):
        self.write_json('state.json', {
            'geometry_mode': self.geometry_mode, 'timestamp': time.time(), 'pose': self.pose, 'pose_updated_at': self.pose_time,
            'nav_ready': (self.navigator_active and self.action_client.server_is_ready() and self.pose is not None
                          and self.world_pose is not None and time.time()-self.world_pose_time < 3),
            'target': self.current_target, 'last_result': self.last_result,
            'waypoints': self.WAYPOINTS, 'scene_id': SCENE['id'],
            'world_pose': self.world_pose, 'world_pose_updated_at': self.world_pose_time,
            'speed': self.speed, 'semantic_target': self.semantic_target,
            'path': self.path if self.current_target else [],
            'path_updated_at': self.path_time, 'scan': self.scan, 'scan_updated_at': self.scan_time,
        })

    def check_navigation_state(self):
        if self.lifecycle_future is not None:
            if not self.lifecycle_future.done():
                self.navigator_active = False
                return
            try:
                self.navigator_active = self.lifecycle_future.result().current_state.id == 3
            except Exception:
                self.navigator_active = False
            self.lifecycle_future = None
        if self.lifecycle_client.service_is_ready():
            self.lifecycle_future = self.lifecycle_client.call_async(GetState.Request())
        else:
            self.navigator_active = False

    def consume_semantic_goal(self):
        command = self.read_json('semantic_goal_command.json')
        request_id = command.get('request_id')
        if not request_id or request_id == self.last_semantic_request_id:
            return
        self.last_semantic_request_id = request_id
        target_id = command.get('target_id')
        semantic = command.get('semantic_target') or {}
        goal = command.get('navigation_goal_map')
        if self.goal_handle is not None or self.sending_goal or self.current_target:
            self.write_json('semantic_goal_ack.json', {
                'request_id': request_id, 'status': 'rejected',
                'reason': '机器人正在执行其他导航目标。'})
            return
        if (not isinstance(target_id, str) or not target_id.startswith('scene_object__')
                or semantic.get('object_id') != target_id[len('scene_object__'):]
                or not isinstance(goal, list) or len(goal) != 3
                or not all(math.isfinite(float(v)) for v in goal)
                or not self.navigator_active or not self.action_client.server_is_ready()):
            self.write_json('semantic_goal_ack.json', {
                'request_id': request_id, 'status': 'rejected',
                'reason': '场景目标无效或 Nav2 尚未就绪。'})
            return
        x, y, yaw = map(float, goal)
        xmin, ymin, xmax, ymax = SCENE['bounds']
        if not (xmin < x < xmax and ymin < y < ymax) or occupied(x, y, .22):
            self.write_json('semantic_goal_ack.json', {
                'request_id': request_id, 'status': 'rejected',
                'reason': '场景图转换结果不在可通行地图内。'})
            return
        self.semantic_target = semantic
        self.pending_semantic_request = request_id
        self.send_goal(target_id, x, y, yaw)

    def consume_exploration_goal(self):
        command = self.read_json('exploration_goal_command.json')
        request_id = command.get('request_id')
        if not request_id or request_id == self.last_exploration_request_id:
            return
        self.last_exploration_request_id = request_id
        target_id = command.get('target_id')
        goal = command.get('navigation_goal_map')
        if self.goal_handle is not None or self.sending_goal or self.current_target:
            self.write_json('exploration_goal_ack.json', {
                'request_id': request_id, 'status': 'rejected',
                'reason': '机器人正在执行其他导航目标。'})
            return
        if (not isinstance(target_id, str) or not target_id.startswith('explore__')
                or not isinstance(goal, list) or len(goal) != 3
                or not all(isinstance(value, (int, float)) and math.isfinite(value) for value in goal)
                or not self.navigator_active or not self.action_client.server_is_ready()):
            self.write_json('exploration_goal_ack.json', {
                'request_id': request_id, 'status': 'rejected',
                'reason': '探索目标无效或 Nav2 尚未就绪。'})
            return
        x, y, yaw = map(float, goal)
        xmin, ymin, xmax, ymax = SCENE['bounds']
        if not (xmin < x < xmax and ymin < y < ymax) or occupied(x, y, .22):
            self.write_json('exploration_goal_ack.json', {
                'request_id': request_id, 'status': 'rejected',
                'reason': '探索目标不在 PLY 地图的安全可通行区域内。'})
            return
        self.semantic_target = None
        self.pending_exploration_request = request_id
        self.send_goal(target_id, x, y, yaw)

    def acknowledge_exploration_request(self, status, reason=None):
        request_id = self.pending_exploration_request
        if request_id is None:
            return
        payload = {'request_id': request_id, 'status': status, 'timestamp': time.time()}
        if reason:
            payload['reason'] = reason
        self.write_json('exploration_goal_ack.json', payload)
        self.pending_exploration_request = None

    def navigation_callback(self, msg):
        target = msg.data.strip()
        if target == 'stop':
            self.cancel_navigation()
            return
        if target not in self.WAYPOINTS:
            self.get_logger().error(f'Unsupported navigation target: {target}')
            return
        self.semantic_target = None
        x, y = self.WAYPOINTS[target]
        self.send_goal(target, float(x), float(y), 0.0)

    def relative_navigation_callback(self, msg):
        """Resolve the existing forward,left,degrees command against the current map pose."""
        parts = [part.strip() for part in msg.data.split(',')]
        if len(parts) != 3 or self.world_pose is None:
            self.get_logger().error('Relative navigation needs forward,left,degrees and a current pose')
            return
        try:
            forward, left, degrees = map(float, parts)
        except ValueError:
            self.get_logger().error('Relative navigation values must be numeric')
            return
        if not all(math.isfinite(value) for value in (forward, left, degrees)):
            self.get_logger().error('Relative navigation values must be finite')
            return
        pose = self.world_pose
        yaw = pose['yaw']
        goal_x = pose['x'] + forward * math.cos(yaw) - left * math.sin(yaw)
        goal_y = pose['y'] + forward * math.sin(yaw) + left * math.cos(yaw)
        goal_yaw = math.atan2(math.sin(yaw + math.radians(degrees)),
                              math.cos(yaw + math.radians(degrees)))
        xmin, ymin, xmax, ymax = SCENE['bounds']
        if not (xmin < goal_x < xmax and ymin < goal_y < ymax):
            self.get_logger().error('Relative navigation goal falls outside the PLY map bounds')
            return
        if math.hypot(forward, left) > .03 and occupied(goal_x, goal_y, .22):
            self.get_logger().error('Relative navigation goal intersects a PLY-derived obstacle')
            return
        self.semantic_target = None
        self.send_goal('relative_nav', goal_x, goal_y, goal_yaw)


    def semantic_query_callback(self, msg):
        """Serve the existing /api/semantic_nav -> /chat_loc_pub skill interface."""
        parts = [part.strip() for part in msg.data.split(',', maxsplit=2)]
        if len(parts) != 3:
            self.get_logger().error('Semantic query must be floor,room,object')
            return
        floor, room, target_object = parts
        if floor and floor.casefold() not in {'0', '1', '1f', 'floor_0', 'first floor', '一层', '一楼', 'unknown'}:
            self.get_logger().error(f'Floor is not present in the simulated scene: {floor}')
            return
        query = ' '.join(value for value in (room, target_object) if value)
        result = self.scene_graph.search(query)
        if len(result['matches']) != 1:
            options = '、'.join(f"{item['room_name']}的{item['name']}" for item in result['matches'])
            self.get_logger().error('Scene graph query did not return one target: ' + (options or query))
            return
        obj = result['matches'][0]
        if self.world_pose is None:
            self.get_logger().error('Cannot resolve a semantic target before localization is ready')
            return
        try:
            resolved = self.scene_graph.resolve_nav_goal(obj['object_id'],
                                                         [self.world_pose['x'], self.world_pose['y']])
        except (KeyError, TypeError, ValueError) as exc:
            self.get_logger().error(f'Semantic object has no reachable approach pose: {exc}')
            return
        if self.goal_handle is not None or self.sending_goal or self.current_target:
            self.get_logger().error('Cannot start semantic navigation while another goal is active')
            return
        self.semantic_target = resolved
        self.send_goal(SEMANTIC_TARGET_PREFIX + obj['object_id'],
                       *resolved['navigation_goal_map'])

    def send_goal(self, target, x, y, yaw):
        if self.goal_handle is not None or self.sending_goal:
            self.get_logger().warning('A navigation goal is already active')
            return
        if not self.action_client.wait_for_server(timeout_sec=5.0):
            self.get_logger().error('Nav2 navigate_to_pose action is unavailable')
            self.last_result = {'target': target, 'status': GoalStatus.STATUS_ABORTED, 'timestamp': time.time()}
            self.acknowledge_semantic_request('rejected', 'Nav2 NavigateToPose 不可用。')
            self.acknowledge_exploration_request('rejected', 'Nav2 NavigateToPose 不可用。')
            return
        goal = NavigateToPose.Goal()
        goal.pose.header.frame_id = 'map'
        goal.pose.header.stamp = self.get_clock().now().to_msg()
        goal.pose.pose.position.x = float(x)
        goal.pose.pose.position.y = float(y)
        goal.pose.pose.orientation.z = math.sin(yaw / 2.0)
        goal.pose.pose.orientation.w = math.cos(yaw / 2.0)
        self.path = []
        self.current_target = target
        self.last_result = None
        self.sending_goal = True
        self.cancel_requested = False
        self.get_logger().info(f'Sending {target} to Nav2 map pose: ({x:.2f}, {y:.2f}, yaw={yaw:.2f})')
        future = self.action_client.send_goal_async(goal)
        future.add_done_callback(self.goal_response_callback)

    def acknowledge_semantic_request(self, status, reason=None):
        request_id = self.pending_semantic_request
        if request_id is None:
            return
        payload = {'request_id': request_id, 'status': status, 'timestamp': time.time()}
        if reason:
            payload['reason'] = reason
        self.write_json('semantic_goal_ack.json', payload)
        self.pending_semantic_request = None

    def goal_response_callback(self, future):
        self.sending_goal = False
        self.goal_handle = future.result()
        if not self.goal_handle.accepted:
            self.get_logger().error(f"Nav2 rejected {self.current_target}")
            self.last_result = {'target': self.current_target, 'status': GoalStatus.STATUS_ABORTED, 'timestamp': time.time()}
            self.acknowledge_semantic_request('rejected', 'Nav2 拒绝了导航目标。')
            self.acknowledge_exploration_request('rejected', 'Nav2 拒绝了导航目标。')
            self.goal_handle = None
            self.current_target = None
            return
        self.acknowledge_semantic_request('accepted')
        self.acknowledge_exploration_request('accepted')
        self.get_logger().info(f"Nav2 accepted {self.current_target}")
        if self.cancel_requested:
            self.goal_handle.cancel_goal_async()
        result_future = self.goal_handle.get_result_async()
        result_future.add_done_callback(self.result_callback)

    def result_callback(self, future):
        status = future.result().status
        target = self.current_target
        self.last_result = {'target': target, 'status': status, 'timestamp': time.time()}
        if status == GoalStatus.STATUS_SUCCEEDED and target:
            self.get_logger().info(f"Reached {target}")
            self.reached_pub.publish(String(data=target))
        else:
            self.get_logger().error(f"Navigation {target} finished with status {status}")
        self.goal_handle = None
        self.current_target = None

    def cancel_navigation(self):
        self.cancel_requested = True
        if self.goal_handle is not None:
            self.get_logger().info("Cancelling the active Nav2 goal")
            self.goal_handle.cancel_goal_async()
        else:
            self.get_logger().info("No active Nav2 goal")

    def arm_callback(self, msg):
        # TurtleBot3 has no arm. Acknowledge the skill so the workflow can be tested.
        self.get_logger().info(f"Simulated arm skill completed: {msg.data}")
        self.arm_pub.publish(String(data=msg.data))


def main():
    rclpy.init()
    node = SimNavAdapter()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
