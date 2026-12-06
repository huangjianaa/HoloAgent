#!/usr/bin/env bash
set -eo pipefail
source /opt/ros/humble/setup.bash
export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
export ROS_DOMAIN_ID="${ROS_DOMAIN_ID:-42}"
export ROS_LOCALHOST_ONLY=1
export CYCLONEDDS_URI="${CYCLONEDDS_URI:-<CycloneDDS><Domain><Discovery><MaxAutoParticipantIndex>256</MaxAutoParticipantIndex></Discovery></Domain>}"

read -r ORIENTATION_Z ORIENTATION_W < <(python3 -c 'import math, sys; yaw=float(sys.argv[1]); print(math.sin(yaw/2), math.cos(yaw/2))' "${SIM_SPAWN_YAW:-0}")

ros2 topic pub --once /initialpose geometry_msgs/msg/PoseWithCovarianceStamped \
  "{header: {frame_id: map}, pose: {pose: {position: {x: ${SIM_SPAWN_X:--2.0}, y: ${SIM_SPAWN_Y:--0.5}, z: 0.0}, orientation: {z: ${ORIENTATION_Z}, w: ${ORIENTATION_W}}}, covariance: [0.25, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.25, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0685]}}"
