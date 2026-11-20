#!/usr/bin/env bash
# Build the official OVO/HMSG pipeline from the active PLY virtual camera.
set -euo pipefail

PROJECT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
FSR_DIR="${PROJECT_DIR}/agentic_robot/fsr_vln"
DOMAIN="${ROS_DOMAIN_ID:-42}"
CONTAINER="holoagent-sim-${DOMAIN}"
DATA_ROOT="${HOLOAGENT_DATA_ROOT:-${PROJECT_DIR}-data}"
DATA_DIR="${DATA_ROOT}/VLN/instance_tracking/data"
EXPERIMENT="${OVO_EXPERIMENT:-holoagent_mapping-flyfield-smoke32}"
SCENE=flyfield_virtual
CLIP_VENV="${HOLOAGENT_CLIP_VENV:-${HOME}/.cache/holoagent-clip/venv}"
PYTHON="${CLIP_VENV}/bin/python"
OVO_HOME="${HOLOAGENT_OVO_HOME:-${HOME}/.cache/holoagent-ovo}"
SAM2_DIR="${OVO_HOME}/segment-anything-2"
INPUT_LINK="${DATA_DIR}/input/datasets/G1/decoded_scans/${SCENE}"
OUTPUT_DIR="${DATA_DIR}/output/Flyfield/${EXPERIMENT}/${SCENE}"

if [[ ! -x "${PYTHON}" ]]; then
  printf '缺少 CUDA/OpenCLIP 环境，请先运行 sim/setup_clip_retriever.sh。\n' >&2
  exit 1
fi
if [[ ! -d "${DATA_ROOT}/models" ]]; then
  printf '缺少 SAM2/SigLIP 模型目录：%s/models\n' "${DATA_ROOT}" >&2
  exit 1
fi
if ! docker container inspect "${CONTAINER}" >/dev/null 2>&1; then
  printf 'PLY 仿真容器未运行：%s\n' "${CONTAINER}" >&2
  exit 1
fi

mkdir -p "${OVO_HOME}"
if [[ ! -d "${SAM2_DIR}/sam2" ]]; then
  SAM2_IMAGE_PATH="${HOLOAGENT_IMAGE_SAM2_PATH:-/home/hj/hj/segment-anything-2}"
  docker cp "${CONTAINER}:${SAM2_IMAGE_PATH}" "${SAM2_DIR}"
fi

# Do not let the dependency resolver replace the host's CUDA PyTorch build.
uv pip install --python "${PYTHON}" --no-deps \
  omegaconf==2.3.0 antlr4-python3-runtime==4.9.3 \
  torchmetrics==1.8.0 lightning-utilities \
  imageio==2.37.3 plyfile==1.1.3 scikit-fmm==2025.6.23 \
  trimesh==4.11.0 seaborn==0.13.2 hydra-core==1.3.2 faiss-cpu==1.13.2 \
  matplotlib==3.10.8 pyparsing==3.2.5 iopath==0.1.10 \
  pyvista==0.46.3 scooby==0.11.0

RUNTIME_INPUT="${PROJECT_DIR}/sim/runtime/${DOMAIN}/ovo_input/${SCENE}"
if [[ ! -f "${RUNTIME_INPUT}/metadata.json" ]]; then
  docker exec "${CONTAINER}" python3 /opt/holoagent/export_ovo_dataset.py \
    /tmp/holoagent-home/flyfield-scene "${RUNTIME_INPUT}" --headings 8
fi
if [[ ! -e "${INPUT_LINK}" && ! -L "${INPUT_LINK}" ]]; then
  ln -s "${RUNTIME_INPUT}" "${INPUT_LINK}"
fi
if [[ ! -e "${DATA_DIR}/input/datasets/Flyfield" && ! -L "${DATA_DIR}/input/datasets/Flyfield" ]]; then
  ln -s G1 "${DATA_DIR}/input/datasets/Flyfield"
fi

export HF_HOME="${DATA_ROOT}/huggingface"
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 DISABLE_WANDB=true
export HOLOAGENT_DATA_ROOT="${DATA_ROOT}"
export PYTHONPATH="${FSR_DIR}:${SAM2_DIR}"

if [[ ! -f "${OUTPUT_DIR}/ovo_map.ckpt" || "${OVO_OVERWRITE:-0}" == "1" ]]; then
  cd "${FSR_DIR}"
  "${PYTHON}" run_holoagent_mapping.py \
    --data_dir "${DATA_DIR}" --dataset_name Flyfield \
    --experiment_name "${EXPERIMENT}" --scenes_list "${SCENE}" \
    --run --build_hmsg \
    --hmsg_config_path configs/hmsg_bridge_flyfield.yaml \
    --cfg_path configs/ovo_flyfield.yaml
fi

GRAPH_PATH="$(find "${OUTPUT_DIR}" -maxdepth 1 -type d -name 'graph_*' | sort | tail -1)"
if [[ -z "${GRAPH_PATH}" ]]; then
  printf '没有找到官方 HMSG 输出；如需重建请设置 OVO_OVERWRITE=1。\n' >&2
  exit 1
fi
printf 'Official OVO/HMSG ready: %s\n' "${GRAPH_PATH}"
printf 'Load it in the workbench:\nFSR_HMSG_PATH=%s bash %s/holoagent.sh restart\n' \
  "${GRAPH_PATH}" "${PROJECT_DIR}"
