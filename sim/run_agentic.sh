#!/usr/bin/env bash
set -euo pipefail

DOCKER_MODE=()
case "${1:-}" in
  '') ;;
  --detach) DOCKER_MODE=(--detach) ;;
  *) printf 'Usage: %s [--detach]\n' "$0" >&2; exit 2 ;;
esac
if (( $# > 1 )); then
  printf 'Usage: %s [--detach]\n' "$0" >&2
  exit 2
fi

IMAGE="${IMAGE:-holoagent-sim:latest}"
SIM_TIMEOUT="${SIM_TIMEOUT:-0}"
AGENT_INSTRUCTION="${AGENT_INSTRUCTION:-}"
SIM_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(cd -- "${SIM_DIR}/.." && pwd)"
# Host-side data directory (models, datasets). Defaults to "<repo>-data" as a
# sibling of the checkout, so no machine-specific path is required.
DATA_ROOT="${HOLOAGENT_DATA_ROOT:-${PROJECT_DIR}-data}"
# Repository root as installed inside the prepared holoagent-sim image.
HOLOAGENT_ROOT="${HOLOAGENT_ROOT:-/home/hj/hj/HoloAgent}"
AGENTIC_PYTHON="${AGENTIC_PYTHON:-$(dirname -- "${HOLOAGENT_ROOT}")/HoloAgent-venv/bin/python}"
DATA_MOUNTS=()
if [[ -d "${DATA_ROOT}" ]]; then
  DATA_MOUNTS=(--mount "type=bind,src=${DATA_ROOT},dst=${DATA_ROOT},readonly")
fi
mkdir -p "${SIM_DIR}/runtime/${ROS_DOMAIN_ID:-42}"
# CLIP runs inside the simulation container on the GPU so the project needs a
# single Docker image. Weights and tokenizer stay in a shared host cache.
CLIP_CACHE="${SIM_DIR}/runtime/clip"
mkdir -p "${CLIP_CACHE}"
CLIP_PORT="${CLIP_PORT:-$((18000 + ${ROS_DOMAIN_ID:-42}))}"
CLIP_DEVICE="${CLIP_DEVICE:-cuda:0}"
CLIP_IN_CONTAINER="${CLIP_IN_CONTAINER:-1}"
export CLIP_PORT CLIP_DEVICE CLIP_IN_CONTAINER

SIM_RENDER_BACKEND="${SIM_RENDER_BACKEND:-cpu}"
if [[ "$SIM_RENDER_BACKEND" == gsplat ]]; then
  bash "$SIM_DIR/gsplat_container.sh" start
  trap 'bash "$SIM_DIR/gsplat_container.sh" stop' EXIT
elif [[ "$SIM_RENDER_BACKEND" != cpu ]]; then
  printf 'Unknown SIM_RENDER_BACKEND: %s\n' "$SIM_RENDER_BACKEND" >&2
  exit 2
fi

RUN=(docker run --rm --init \
  "${DOCKER_MODE[@]}" \
  --name "holoagent-sim-${ROS_DOMAIN_ID:-42}" \
  --gpus all \
  --network host \
  --ipc host \
  --user 1000:1000 \
  --mount "type=bind,src=${SIM_DIR},dst=/opt/holoagent,readonly" \
  --mount "type=bind,src=${SIM_DIR}/runtime/${ROS_DOMAIN_ID:-42},dst=/var/lib/holoagent" \
  --mount "type=bind,src=${CLIP_CACHE},dst=/opt/holoagent-clip" \
  "${DATA_MOUNTS[@]}" \
  -e HOME=/tmp/holoagent-home \
  -e HOLOAGENT_ROOT="${HOLOAGENT_ROOT}" \
  -e AGENTIC_PYTHON="${AGENTIC_PYTHON}" \
  -e AGENTIC_RUNTIME_DIR=/var/lib/holoagent \
  -e SIM_TIMEOUT="${SIM_TIMEOUT}" \
  -e AGENT_INSTRUCTION="${AGENT_INSTRUCTION}" \
  -e ROS_DOMAIN_ID \
  -e SIM_START_XY \
  -e SIM_START_YAW \
  -e SIM_EPISODE_ID \
  -e SIM_GEOMETRY_MODE \
  -e SIM_RENDER_BACKEND="$SIM_RENDER_BACKEND" \
  -e GAZEBO_MASTER_URI \
  -e ROBOT_BRIDGE_PORT \
  -e CONTROL_CENTER_PORT \
  -e GPT_PROVIDER \
  -e OPENAI_API_KEY \
  -e OPENAI_BASE_URL \
  -e OPENAI_MODEL \
  -e AZURE_OPENAI_API_KEY \
  -e AZURE_OPENAI_ENDPOINT \
  -e AZURE_OPENAI_API_VERSION \
  -e AZURE_OPENAI_DEPLOYMENT \
  -e CLIP_RETRIEVER_URL \
  -e CLIP_MODEL \
  -e CLIP_PRETRAINED \
  -e CLIP_MODEL_ID \
  -e CLIP_FAST_MATCH_MIN_SCORE \
  -e CLIP_INSTANCE_MIN_SCORE \
  -e CLIP_PORT \
  -e CLIP_DEVICE \
  -e CLIP_IN_CONTAINER \
  -e HF_HOME=/opt/holoagent-clip/huggingface \
  -e HF_HUB_OFFLINE=1 \
  -e HF_HUB_DISABLE_XET=1 \
  -e CLIP_TOKENIZER_PATH=/opt/holoagent-clip/tokenizer \
  -e ACTIVE_EXPLORATION_MAX_GOALS \
  -e FSR_HMSG_PATH \
  -e HOLOAGENT_DATA_ROOT="${DATA_ROOT}" \
  -e NAV_RECOVERY_DISABLED \
  "${IMAGE}" /opt/holoagent/agentic_simulation.sh)
if [[ "$SIM_RENDER_BACKEND" == cpu ]]; then
  exec "${RUN[@]}"
fi
"${RUN[@]}"
if (( ${#DOCKER_MODE[@]} )); then trap - EXIT; fi
