#!/usr/bin/env bash
# One entry point for the local HoloAgent simulation. Safe from any working directory.
set -euo pipefail

PROJECT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
DOMAIN="${ROS_DOMAIN_ID:-42}"
START_TIMEOUT="${HOLOAGENT_START_TIMEOUT:-90}"
if [[ ! "$DOMAIN" =~ ^[0-9]+$ || ! "$START_TIMEOUT" =~ ^[1-9][0-9]*$ ]]; then
  printf 'ROS_DOMAIN_ID 必须是非负整数，HOLOAGENT_START_TIMEOUT 必须是正整数。\n' >&2
  exit 2
fi
CONTAINER="holoagent-sim-${DOMAIN}"
RUNTIME="${PROJECT_DIR}/sim/runtime/${DOMAIN}"
SAVED_LOG="${RUNTIME}/container.log"
LIVE_STATE=''
WEB_PORT="${CONTROL_CENTER_PORT:-8080}"
BRIDGE_PORT="${ROBOT_BRIDGE_PORT:-8000}"
CLIP_PORT="$((18000 + DOMAIN))"
CLIP_CACHE_ROOT="${HOLOAGENT_CLIP_HOME:-${XDG_CACHE_HOME:-${HOME}/.cache}/holoagent-clip}"
CLIP_VENV="${HOLOAGENT_CLIP_VENV:-${CLIP_CACHE_ROOT}/venv}"
CLIP_HF_HOME="${HF_HOME:-${CLIP_CACHE_ROOT}/huggingface}"
CLIP_TOKENIZER_PATH="${CLIP_TOKENIZER_PATH:-${CLIP_CACHE_ROOT}/tokenizer}"
CLIP_PYTHON="${CLIP_VENV}/bin/python"
CLIP_PID_FILE="${RUNTIME}/clip-retriever.pid"
CLIP_LOG_FILE="${RUNTIME}/clip-retriever.log"
if [[ -n "${CLIP_RETRIEVER_URL:-}" ]]; then
  CLIP_URL="${CLIP_RETRIEVER_URL%/}"
  START_LOCAL_CLIP=0
  CLIP_IN_CONTAINER=0
else
  CLIP_URL="http://127.0.0.1:${CLIP_PORT}"
  START_LOCAL_CLIP=1
  CLIP_IN_CONTAINER="${CLIP_IN_CONTAINER:-1}"
fi
CLIP_DEVICE="${CLIP_DEVICE:-cuda:0}"
CLIP_MODEL="${CLIP_MODEL:-xlm-roberta-base-ViT-B-32}"
CLIP_PRETRAINED="${CLIP_PRETRAINED:-laion5b_s13b_b90k}"
CLIP_MODEL_ID="${CLIP_MODEL_ID:-${CLIP_MODEL}:${CLIP_PRETRAINED}}"
CLIP_FAST_MATCH_MIN_SCORE="${CLIP_FAST_MATCH_MIN_SCORE:-0.20}"
CLIP_INSTANCE_MIN_SCORE="${CLIP_INSTANCE_MIN_SCORE:-0.85}"
export CLIP_RETRIEVER_URL="${CLIP_URL}" CLIP_MODEL CLIP_PRETRAINED CLIP_MODEL_ID CLIP_FAST_MATCH_MIN_SCORE CLIP_INSTANCE_MIN_SCORE
export CLIP_PORT CLIP_DEVICE CLIP_IN_CONTAINER

help_text() {
  cat <<'HELP'
用法：bash holoagent.sh [命令]

  start       后台启动，等待导航就绪；已运行时复用现有实例
  stop        停止整个项目，先将日志保存到 sim/runtime/<domain>/container.log
  restart     停止后重新启动（页面填写的模型密钥需重新配置）
  status      查看容器、网页、导航、桥接、模型配置和任务状态
  logs        实时查看日志，Ctrl+C 退出查看；停止后查看已保存的日志
  stop-task   只停止当前任务，保留仿真和网页
  help        查看帮助

不带参数显示中文菜单。默认 ROS_DOMAIN_ID=42，网页 http://127.0.0.1:8080/。
可沿用 run_agentic.sh 的 IMAGE、模型和端口环境变量。
HOLOAGENT_START_TIMEOUT 设置启动等待秒数（默认 90）。
HELP
}

require_tools() {
  local tool
  for tool in docker python3; do
    command -v "$tool" >/dev/null || { printf '缺少命令：%s\n' "$tool" >&2; return 1; }
  done
  docker info >/dev/null 2>&1 || {
    printf '无法连接 Docker，请确认 Docker 已启动且当前用户有访问权限。\n' >&2
    return 1
  }
}

# Do not print inspect output: Config.Env may contain model credentials.
# Existing containers created by the original launcher are supported as well.
load_container() {
  local details metadata
  if ! details="$(docker container inspect "$CONTAINER" 2>/dev/null)"; then
    LIVE_STATE=''
    return 1
  fi
  if ! metadata="$(python3 -c '
import json, sys
c = json.load(sys.stdin)[0]
if "/opt/holoagent/agentic_simulation.sh" not in (c["Config"].get("Cmd") or []):
    print("同名容器不是 HoloAgent 仿真实例，拒绝操作。", file=sys.stderr)
    sys.exit(2)
env = dict(e.split("=", 1) for e in c["Config"].get("Env", []) if "=" in e)
print(c["State"]["Status"], env.get("CONTROL_CENTER_PORT") or "8080",
      env.get("ROBOT_BRIDGE_PORT") or "8000", sep="\t")
' <<< "$details")"; then
    return 2
  fi
  IFS=$'\t' read -r LIVE_STATE WEB_PORT BRIDGE_PORT <<< "$metadata"
}

probe() {
  python3 - "$1" "$WEB_PORT" "$BRIDGE_PORT" <<'PY'
import json
import sys
import urllib.request

mode, web_port, bridge_port = sys.argv[1:]
base = f'http://127.0.0.1:{web_port}'
opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

def request(url, method='GET'):
    try:
        with opener.open(urllib.request.Request(url, method=method), timeout=2) as response:
            return json.load(response)
    except (OSError, ValueError):
        return None

if mode == 'stop-task':
    result = request(base + '/api/agent/stop', 'POST')
    if not isinstance(result, dict) or result.get('status') != 'cancelled':
        print('停止请求失败，请查看项目日志或网页提示。', file=sys.stderr)
        sys.exit(1)
    print(result.get('message', '已发送停止请求。'))
    sys.exit(0)

state = request(base + '/api/sim/state') or {}
health = request(f'http://127.0.0.1:{bridge_port}/health') or {}
ready = state.get('connected') is True and state.get('nav_ready') is True
if mode == 'ready':
    sys.exit(0 if ready and state.get('camera', {}).get('connected') is True
             and health.get('status') == 'ok' else 1)

config = request(base + '/api/agent/config')
tasks = request(base + '/api/agent/tasks')
print('网页：' + base + '/')
camera = state.get('camera') or {}
if camera.get('renderer'):
    print('相机渲染：' + camera['renderer'] + ('（在线）' if camera.get('connected') else '（断开）'))
print('导航：' + ('已就绪' if ready else '初始化中' if state.get('connected') else '未连接'))
print('桥接：' + ('正常' if health.get('status') == 'ok' else '未连接'))
if not isinstance(config, dict):
    print('模型：配置服务暂不可用')
elif config.get('configured'):
    print('模型：已配置 ' + config.get('model', '') + '（配置状态不代表接口连通性）')
else:
    print('模型：未配置，请打开网页右上角「模型设置」')
if not isinstance(tasks, list):
    print('任务：状态服务暂不可用')
elif not tasks:
    print('任务：暂无任务')
else:
    active = sum(t.get('state') == 'active' for t in tasks)
    labels = {'active':'执行中', 'completed':'已完成', 'failed':'失败',
              'cancelled':'已取消', 'interrupted':'已中断', 'stop_failed':'停止请求失败'}
    latest = tasks[0].get('state', 'unknown')
    print(f'任务：{active} 个执行中；最近任务：{labels.get(latest, latest)}')
PY
}

clip_health() {
  python3 - "${CLIP_URL}/health" "${CLIP_MODEL_ID}" <<'PY'
import json
import sys
import urllib.request

try:
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open(sys.argv[1], timeout=2) as response:
        payload = json.load(response)
    if payload.get('status') != 'ok' or payload.get('model_id') != sys.argv[2]:
        sys.exit(1)
    print(json.dumps(payload))
except (OSError, ValueError):
    sys.exit(1)
PY
}

clip_status() {
  local health
  if health="$(clip_health)"; then
    python3 -c 'import json,sys; h=json.loads(sys.argv[1]); print("CLIP：可用 " + h.get("model_id", "") + "（" + h.get("device", "未知设备") + "）")' "$health"
  elif [[ "${START_LOCAL_CLIP}" == 0 ]]; then
    printf 'CLIP：外部检索器未连接\n'
  elif [[ -x "${CLIP_PYTHON}" ]]; then
    printf 'CLIP：已安装，服务未运行\n'
  else
    printf 'CLIP：未安装，快速检索未启用\n'
  fi
}

start_clip_service() {
  local pid
  if [[ "${START_LOCAL_CLIP}" == 0 ]]; then
    clip_status
    return 0
  fi
  if [[ "${CLIP_IN_CONTAINER}" == 1 ]]; then
    printf 'CLIP：随仿真容器在 GPU 内启动\n'
    return 0
  fi
  if [[ ! -x "${CLIP_PYTHON}" ]]; then
    printf 'CLIP：快速检索未安装；可运行 bash sim/setup_clip_retriever.sh 启用\n'
    return 0
  fi
  if clip_health >/dev/null; then
    printf 'CLIP：本地检索器已就绪\n'
    return 0
  fi
  mkdir -p "${RUNTIME}"
  nohup env HF_HOME="${CLIP_HF_HOME}" HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}" \
    HF_HUB_DISABLE_XET="${HF_HUB_DISABLE_XET:-1}" \
    CLIP_TOKENIZER_PATH="${CLIP_TOKENIZER_PATH}" \
    CLIP_MODEL="${CLIP_MODEL}" CLIP_PRETRAINED="${CLIP_PRETRAINED}" \
    "${CLIP_PYTHON}" "${PROJECT_DIR}/sim/clip_retriever.py" \
    --host 127.0.0.1 --port "${CLIP_PORT}" \
    >>"${CLIP_LOG_FILE}" 2>&1 </dev/null &
  pid=$!
  printf '%s\n' "${pid}" > "${CLIP_PID_FILE}"
  for _ in $(seq 1 90); do
    if clip_health >/dev/null; then
      printf 'CLIP：本地检索器已就绪\n'
      return 0
    fi
    if ! kill -0 "${pid}" 2>/dev/null; then break; fi
    sleep 1
  done
  printf 'CLIP：检索器未能启动，仿真仍会使用 VLM 慢速检索；日志：%s\n' "${CLIP_LOG_FILE}"
  stop_clip_service
}

stop_clip_service() {
  local pid command_line
  if [[ -f "${CLIP_PID_FILE}" ]]; then
    pid="$(cat "${CLIP_PID_FILE}")"
    command_line="$(ps -p "${pid}" -o args= 2>/dev/null || true)"
    if [[ "${command_line}" == *"${PROJECT_DIR}/sim/clip_retriever.py"* ]]; then
      kill -TERM "${pid}" 2>/dev/null || true
      for _ in $(seq 1 10); do
        kill -0 "${pid}" 2>/dev/null || break
        sleep .2
      done
      kill -KILL "${pid}" 2>/dev/null || true
    fi
    rm -f "${CLIP_PID_FILE}"
  fi
}

show_status() {
  local result
  if load_container; then
    printf '容器：%s（%s）\n' "$CONTAINER" "$LIVE_STATE"
    if [[ "$LIVE_STATE" == running ]]; then probe status; fi
  else
    result=$?
    if (( result == 2 )); then return 2; fi
    printf '项目：已停止（%s 不存在）\n' "$CONTAINER"
  fi
  clip_status
  printf '任务记录：%s\n' "$RUNTIME"
  if [[ -f "$SAVED_LOG" ]]; then printf '已保存日志：%s\n' "$SAVED_LOG"; fi
}

save_logs() {
  local temporary
  mkdir -p "$RUNTIME"
  temporary="$(mktemp "$RUNTIME/.container-log.XXXXXX")" || return
  if docker logs --timestamps "$CONTAINER" > "$temporary" 2>&1; then
    mv -f -- "$temporary" "$SAVED_LOG"
  else
    unlink "$temporary"
  fi
}

wait_ready() {
  local deadline=$((SECONDS + START_TIMEOUT)) result
  printf '等待导航就绪（最多 %s 秒）…\n' "$START_TIMEOUT"
  while (( SECONDS < deadline )); do
    if ! load_container; then
      printf '容器已退出或不可访问，请查看启动输出及保存的日志。\n' >&2
      return 1
    fi
    if [[ "$LIVE_STATE" != running ]]; then
      save_logs
      printf '启动未完成：容器状态为 %s。\n' "$LIVE_STATE" >&2
      return 1
    fi
    if probe ready; then
      printf 'HoloAgent 已就绪，后台运行中。\n'
      show_status
      return
    fi
    sleep 2
  done
  printf '等待超时，容器仍保留运行。使用 status 查看进度，或 logs 查看日志。\n' >&2
  show_status
  return 1
}

start_project() {
  local result
  if load_container; then
    case "$LIVE_STATE" in
      running)
        printf '现有实例已在运行，不会重复创建。\n'
        start_clip_service
        wait_ready
        return ;;
      exited|dead)
        save_logs
        docker container rm "$CONTAINER" >/dev/null || return ;;
      *) printf '容器状态为 %s，请先使用 stop 停止它。\n' "$LIVE_STATE" >&2; return 1 ;;
    esac
  else
    result=$?
    if (( result == 2 )); then return 2; fi
  fi
  if ! docker image inspect "${IMAGE:-holoagent-sim:latest}" >/dev/null 2>&1; then
    printf '未找到镜像 %s，请按 sim/README.md 准备镜像。\n' "${IMAGE:-holoagent-sim:latest}" >&2
    return 1
  fi
  start_clip_service
  printf '正在后台启动 %s…\n' "$CONTAINER"
  bash "${PROJECT_DIR}/sim/run_agentic.sh" --detach || return
  wait_ready
}

stop_renderer() {
  bash "${PROJECT_DIR}/sim/gsplat_container.sh" stop
}

stop_project() {
  local result
  if load_container; then
    save_logs
    if [[ "$LIVE_STATE" == paused ]]; then docker unpause "$CONTAINER" >/dev/null || return; fi
    if [[ "$LIVE_STATE" == exited || "$LIVE_STATE" == dead ]]; then
      docker container rm "$CONTAINER" >/dev/null || return
    else
      docker stop --timeout 15 "$CONTAINER" >/dev/null || return
    fi
    stop_renderer || return
    stop_clip_service
    printf '项目已停止。停止前的日志：%s\n' "$SAVED_LOG"
  else
    result=$?
    if (( result == 2 )); then return 2; fi
    stop_renderer || return
    stop_clip_service
    printf '项目已经停止。\n'
  fi
}

show_logs() {
  local result
  if load_container; then
    printf '正在查看 %s 日志；Ctrl+C 退出查看，不会停止项目。\n' "$CONTAINER"
    docker logs --tail 100 -f "$CONTAINER"
  else
    result=$?
    if (( result == 2 )); then return 2; fi
    if [[ -f "$SAVED_LOG" ]]; then
      printf '项目已停止，以下为保存日志的最后 100 行：\n'
      tail -n 100 "$SAVED_LOG"
    else
      printf '项目未运行，暂无保存的日志。\n'
    fi
  fi
}

run_action() {
  local action="$1" result=0
  case "$action" in
    help|-h|--help) help_text; return ;;
    start|stop|restart|status|logs|stop-task) ;;
    *) printf '未知命令：%s\n' "$action" >&2; help_text; return 2 ;;
  esac
  require_tools || return
  case "$action" in
    start|stop|restart)
      command -v flock >/dev/null || { printf '缺少 flock 命令（Linux util-linux）。\n' >&2; return 1; }
      mkdir -p "$RUNTIME"
      local lock="${RUNTIME}/.control.lock"
      if [[ ! -e "$lock" ]]; then : >> "$lock" || return; fi
      exec 9< "$lock" || return
      flock -n 9 || { printf '另一个启动或停止操作正在进行，请稍后再试。\n' >&2; exec 9>&-; return 1; }
      case "$action" in
        start) start_project || result=$? ;;
        stop) stop_project || result=$? ;;
        restart) stop_project && start_project || result=$? ;;
      esac
      flock -u 9
      exec 9>&-
      return "$result" ;;
    status) show_status ;;
    logs) show_logs ;;
    stop-task)
      if load_container && [[ "$LIVE_STATE" == running ]]; then
        probe stop-task
      else
        printf '没有可操作的运行中实例。\n' >&2
        return 1
      fi ;;
  esac
}

if (( $# > 1 )); then help_text; exit 2; fi
if (( $# == 1 )); then
  run_action "$1"
  exit $?
fi

while true; do
  printf '\nHoloAgent 管理菜单（domain %s）\n' "$DOMAIN"
  printf '  1) 启动项目\n  2) 停止项目\n  3) 重启项目\n  4) 查看状态\n  5) 查看日志\n  6) 停止当前任务\n  0) 退出菜单\n'
  if ! read -r -p '请选择 [0-6]：' choice; then printf '\n'; break; fi
  case "$choice" in
    1) action=start ;; 2) action=stop ;; 3) action=restart ;;
    4) action=status ;; 5) action=logs ;; 6) action=stop-task ;;
    0|q|quit|exit) break ;;
    *) printf '请输入 0 到 6。\n'; continue ;;
  esac
  if ! run_action "$action"; then printf '操作未完成，可选择「查看日志」排查。\n' >&2; fi
done
