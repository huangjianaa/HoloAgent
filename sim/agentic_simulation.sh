#!/usr/bin/env bash
set -eo pipefail
source /opt/ros/humble/setup.bash

export HOME="${HOME:-/tmp/holoagent-home}"
mkdir -p "${HOME}"
export SIM_TELEMETRY_DIR="${SIM_TELEMETRY_DIR:-${HOME}/sim-telemetry}"
mkdir -p "${SIM_TELEMETRY_DIR}"
rm -f "${SIM_TELEMETRY_DIR}/camera-rgb.png" "${SIM_TELEMETRY_DIR}/camera-frame.npz" \
  "${SIM_TELEMETRY_DIR}/camera-state.json"
export RMW_IMPLEMENTATION=rmw_cyclonedds_cpp
export ROS_DOMAIN_ID="${ROS_DOMAIN_ID:-42}"
export ROS_LOCALHOST_ONLY=1
export CYCLONEDDS_URI="${CYCLONEDDS_URI:-<CycloneDDS><Domain><Discovery><MaxAutoParticipantIndex>256</MaxAutoParticipantIndex></Discovery></Domain>}"
export TURTLEBOT3_MODEL=waffle
export LIBGL_ALWAYS_SOFTWARE=1
export GAZEBO_MODEL_PATH="/opt/ros/humble/share/turtlebot3_gazebo/models:/usr/share/gazebo-11/models"
export GAZEBO_MODEL_DATABASE_URI=http://127.0.0.1:9
export GAZEBO_MASTER_URI="${GAZEBO_MASTER_URI:-http://127.0.0.1:11345}"

ROBOT_BRIDGE_PORT="${ROBOT_BRIDGE_PORT:-8000}"
CONTROL_CENTER_PORT="${CONTROL_CENTER_PORT:-8080}"
ROBOT_BRIDGE_URL="http://127.0.0.1:${ROBOT_BRIDGE_PORT}"
CONTROL_CENTER_URL="http://127.0.0.1:${CONTROL_CENTER_PORT}"
SIM_TIMEOUT="${SIM_TIMEOUT:-0}"
PIDS=()
cleanup() {
  for pid in "${PIDS[@]}"; do
    kill -INT "${pid}" 2>/dev/null || true
  done
  sleep 5
  for pid in "${PIDS[@]}"; do
    kill -TERM "${pid}" 2>/dev/null || true
  done
  sleep 2
  for pid in "${PIDS[@]}"; do
    kill -KILL "${pid}" 2>/dev/null || true
  done
  wait 2>/dev/null || true
}
trap cleanup EXIT INT TERM

SCENE_DIR="${HOME}/flyfield-scene"
export SIM_SCENE_DIR="${SCENE_DIR}"
export SIM_SCENE_PLY="${SIM_SCENE_PLY:-/opt/holoagent/flyfield-scanner.ply}"
python3 /opt/holoagent/scene.py "${SCENE_DIR}" "${SIM_SCENE_PLY}" --object-goals
if [[ "${SIM_RENDER_BACKEND:-cpu}" == cpu ]]; then
  c++ -O3 -std=c++17 -shared -fPIC -fopenmp /opt/holoagent/gaussian_raster.cpp \
    -o "${SCENE_DIR}/gaussian_raster.so"
fi
read -r SIM_SPAWN_X SIM_SPAWN_Y SIM_SPAWN_Z SIM_SPAWN_YAW < <(python3 -c 'import json,sys; d=json.load(open(sys.argv[1])); print(*d["spawn"], d["spawn_yaw"])' "${SCENE_DIR}/scene.json")
export SIM_SPAWN_X SIM_SPAWN_Y SIM_SPAWN_Z SIM_SPAWN_YAW
LAUNCH_ARGS=(headless:=True use_rviz:=False "world:=${SCENE_DIR}/flyfield.world"
  "map:=${SCENE_DIR}/flyfield.yaml" "x_pose:=${SIM_SPAWN_X}" "y_pose:=${SIM_SPAWN_Y}"
  "z_pose:=${SIM_SPAWN_Z}" "yaw:=${SIM_SPAWN_YAW}")

export SIM_GEOMETRY_MODE="${SIM_GEOMETRY_MODE:-prebuilt_geometry}"
case "${SIM_GEOMETRY_MODE}" in
  prebuilt_geometry) ;;
  online_unknown)
    NAV2_PARAMS="${SCENE_DIR}/nav2-observed.yaml"
    python3 - "${NAV2_PARAMS}" <<'PYCFG'
from pathlib import Path
import sys
import yaml
data = yaml.safe_load(Path('/opt/ros/humble/share/nav2_bringup/params/nav2_params.yaml').read_text())
params = data['global_costmap']['global_costmap']['ros__parameters']
params['static_layer']['map_topic'] = '/observed_map'
params['track_unknown_space'] = True
data['planner_server']['ros__parameters']['GridBased']['allow_unknown'] = False
Path(sys.argv[1]).write_text(yaml.safe_dump(data))
PYCFG
    LAUNCH_ARGS+=("params_file:=${NAV2_PARAMS}")
    ;;
  *) printf 'Unknown SIM_GEOMETRY_MODE: %s\n' "${SIM_GEOMETRY_MODE}" >&2; exit 2 ;;
esac

if [[ "${SIM_TIMEOUT}" == "0" ]]; then
  ros2 launch nav2_bringup tb3_simulation_launch.py \
    "${LAUNCH_ARGS[@]}" &
else
  timeout --signal=SIGINT "${SIM_TIMEOUT}s" \
    ros2 launch nav2_bringup tb3_simulation_launch.py \
    "${LAUNCH_ARGS[@]}" &
fi
SIM_PID=$!
PIDS+=("${SIM_PID}")

sleep 15
/opt/holoagent/publish_initial_pose.sh

python3 /opt/holoagent/sim_nav_adapter.py &
SIM_NAV_ADAPTER_PID=$!
export SIM_NAV_ADAPTER_PID
PIDS+=("$SIM_NAV_ADAPTER_PID")
PYTHONUNBUFFERED=1 python3 /opt/holoagent/ply_camera.py &
PIDS+=("$!")

# Fast visual retrieval runs on the GPU inside this container, so the project
# needs neither a second holoagent image nor a sidecar CLIP container.
if [[ "${CLIP_IN_CONTAINER:-0}" == "1" && -x "${AGENTIC_PYTHON:-}" \
      && -d "${HF_HOME:-/opt/holoagent-clip/huggingface}" ]]; then
  PYTHONUNBUFFERED=1 "${AGENTIC_PYTHON}" /opt/holoagent/clip_retriever.py \
    --host 127.0.0.1 --port "${CLIP_PORT:-$((18000 + ROS_DOMAIN_ID))}" \
    --device "${CLIP_DEVICE:-cuda:0}" \
    >>/var/lib/holoagent/clip-retriever.log 2>&1 &
  PIDS+=("$!")
fi

BRIDGE_CONFIG="${HOME}/bridge_config.yaml"
HOLOAGENT_ROOT="${HOLOAGENT_ROOT:-/home/hj/hj/HoloAgent}"
BRIDGE_SOURCE="${HOLOAGENT_ROOT}/agentic_robot/services/src/robot_bridge/config/bridge_config.yaml"
ROBOT_BRIDGE_PORT="${ROBOT_BRIDGE_PORT}" CONTROL_CENTER_URL="${CONTROL_CENTER_URL}" \
  BRIDGE_SOURCE="${BRIDGE_SOURCE}" \
  python3 - <<'PY'
import os
import yaml
source = os.environ["BRIDGE_SOURCE"]
target = os.path.join(os.environ["HOME"], "bridge_config.yaml")
with open(source, encoding="utf-8") as stream:
    config = yaml.safe_load(stream)
config["http"]["host"] = "127.0.0.1"
config["http"]["port"] = int(os.environ["ROBOT_BRIDGE_PORT"])
config["control_url"] = os.environ["CONTROL_CENTER_URL"]
with open(target, "w", encoding="utf-8") as stream:
    yaml.safe_dump(config, stream)
PY

ROBOT_ID=11 CONTROL_URL="${CONTROL_CENTER_URL}" \
  python3 "${HOLOAGENT_ROOT}/agentic_robot/services/src/robot_bridge/robot_bridge/robot_bridge_node.py" \
  --ros-args -p config_path:="${BRIDGE_CONFIG}" &
PIDS+=("$!")
ROBOT_11_URL="${ROBOT_BRIDGE_URL}" EXPECTED_ROBOTS=11 \
MULTI_ROBOT_CONTROL_CENTER_URL="${CONTROL_CENTER_URL}" \
  python3 -m uvicorn agentic_web:app \
  --app-dir /opt/holoagent \
  --host 127.0.0.1 --port "${CONTROL_CENTER_PORT}" &
PIDS+=("$!")

for _ in $(seq 1 30); do
  if curl -sf "${ROBOT_BRIDGE_URL}/health" >/dev/null; then
    break
  fi
  sleep 1
done
curl -sf "${ROBOT_BRIDGE_URL}/health" >/dev/null
curl -sf -X POST "${CONTROL_CENTER_URL}/reset_reached" \
  -H 'Content-Type: application/json' -d '{"robot_ids":[11]}' >/dev/null
for _ in $(seq 1 60); do
  if ros2 lifecycle get /bt_navigator | grep -q 'active \[3\]'; then
    break
  fi
  sleep 1
done
ros2 lifecycle get /bt_navigator | grep -q 'active \[3\]'
for _ in $(seq 1 20); do
  [[ -s "${SIM_TELEMETRY_DIR}/camera-rgb.png" ]] && break
  sleep 0.25
done
if [[ ! -s "${SIM_TELEMETRY_DIR}/camera-rgb.png" ]]; then
  printf 'PLY virtual RGB-D camera did not publish an initial frame\n' >&2
  exit 1
fi
printf 'Agentic services ready: robot_bridge=%s control_center=%s\n' \
  "${ROBOT_BRIDGE_URL}" "${CONTROL_CENTER_URL}"

if [[ "${NAV_RECOVERY_DISABLED:-0}" != "1" ]]; then
  python3 /opt/holoagent/nav_recovery.py &
  PIDS+=("$!")
fi

if [[ -n "${AGENT_INSTRUCTION:-}" ]]; then
  CONTROL_CENTER_URL="${CONTROL_CENTER_URL}" python3 - <<'PY'
import os
import requests
response = requests.post(
    os.environ["CONTROL_CENTER_URL"] + "/api/agent/tasks",
    json={"instruction": os.environ["AGENT_INSTRUCTION"]}, timeout=10)
if not response.ok:
    print("Initial Agent instruction was not accepted; configure the model in the web UI.")
else:
    print("Initial Agent instruction submitted; follow its progress in the web UI.")
PY
fi

set +e
wait "${SIM_PID}"
STATUS=$?
set -e
if [[ "${STATUS}" -ne 0 && "${STATUS}" -ne 124 ]]; then
  exit "${STATUS}"
fi
