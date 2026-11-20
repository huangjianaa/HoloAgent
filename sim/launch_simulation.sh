#!/usr/bin/env bash
set -eo pipefail
source /opt/ros/humble/setup.bash

export HOME="${HOME:-/tmp/holoagent-home}"
mkdir -p "${HOME}"
export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
export ROS_DOMAIN_ID=42
export ROS_LOCALHOST_ONLY=1
export CYCLONEDDS_URI="${CYCLONEDDS_URI:-<CycloneDDS><Domain><Discovery><MaxAutoParticipantIndex>256</MaxAutoParticipantIndex></Discovery></Domain>}"
export TURTLEBOT3_MODEL=waffle
export LIBGL_ALWAYS_SOFTWARE=1
export GAZEBO_MODEL_PATH="/opt/ros/humble/share/turtlebot3_gazebo/models:/usr/share/gazebo-11/models"
export GAZEBO_MODEL_DATABASE_URI=http://127.0.0.1:9

SIM_TIMEOUT="${SIM_TIMEOUT:-240}"
timeout --signal=SIGINT "${SIM_TIMEOUT}s" \
  ros2 launch nav2_bringup tb3_simulation_launch.py \
  headless:=True use_rviz:=False &
LAUNCH_PID=$!
trap 'kill -INT "${LAUNCH_PID}" 2>/dev/null || true' EXIT INT TERM

sleep 15
/opt/holoagent/publish_initial_pose.sh

set +e
wait "${LAUNCH_PID}"
STATUS=$?
set -e
if [[ "${STATUS}" -ne 0 && "${STATUS}" -ne 124 ]]; then
  exit "${STATUS}"
fi
