#!/usr/bin/env bash
# The camera renderer shares only the scan and a private Unix socket with ROS.
set -euo pipefail

SIM_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
DOMAIN="${ROS_DOMAIN_ID:-42}"
if [[ ! "$DOMAIN" =~ ^[0-9]+$ ]]; then
  printf 'Invalid ROS_DOMAIN_ID for gsplat\n' >&2
  exit 2
fi
RUNTIME="$SIM_DIR/runtime/$DOMAIN"
NAME="holoagent-gsplat-$DOMAIN"
SOCKET="$RUNTIME/.gsplat-camera.sock"

stop_renderer() {
  local owner
  if ! owner="$(docker container inspect --format '{{index .Config.Labels "holoagent.sim.runtime"}}' "$NAME" 2>/dev/null)"; then
    return 0
  fi
  if [[ "$owner" != "$RUNTIME" ]]; then
    printf '保留现有渲染容器 %s，其工作目录与当前实例不同。\n' "$NAME" >&2
    return 1
  fi
  docker logs "$NAME" > "$RUNTIME/gsplat.log" 2>&1 || true
  docker stop --time 3 "$NAME" >/dev/null
}

case "${1:-}" in
  start)
    IMAGE="${SIM_GSPLAT_IMAGE:?请设置 SIM_GSPLAT_IMAGE 为本机 CUDA gsplat 镜像}"
    docker image inspect "$IMAGE" >/dev/null
    mkdir -p "$RUNTIME"
    if docker container inspect "$NAME" >/dev/null 2>&1; then
      printf '渲染容器 %s 已存在，请先停止对应仿真实例。\n' "$NAME" >&2
      exit 1
    fi
    if [[ -S "$SOCKET" ]]; then unlink "$SOCKET"; fi
    docker run --rm --detach --init --name "$NAME" --network none --gpus all \
      --label "holoagent.sim.runtime=$RUNTIME" --user 1000:1000 \
      --mount "type=bind,src=$SIM_DIR,dst=/opt/holoagent,readonly" \
      --mount "type=bind,src=$RUNTIME,dst=/var/lib/holoagent" \
      --entrypoint /opt/conda/bin/python "$IMAGE" \
      /opt/holoagent/gsplat_camera.py /opt/holoagent/flyfield-scanner.ply /var/lib/holoagent/.gsplat-camera.sock >/dev/null
    ;;
  stop) stop_renderer ;;
  *) printf 'Usage: %s start|stop\n' "$0" >&2; exit 2 ;;
esac
