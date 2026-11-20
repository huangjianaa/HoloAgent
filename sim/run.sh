#!/usr/bin/env bash
set -euo pipefail

IMAGE="${IMAGE:-holoagent-sim:latest}"
SIM_TIMEOUT="${SIM_TIMEOUT:-240}"

exec docker run --rm --init \
  --gpus all \
  --network host \
  --ipc host \
  --user 1000:1000 \
  -e HOME=/tmp/holoagent-home \
  -e SIM_TIMEOUT="${SIM_TIMEOUT}" \
  "${IMAGE}" /opt/holoagent/launch_simulation.sh
