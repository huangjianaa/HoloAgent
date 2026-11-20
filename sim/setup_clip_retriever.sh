#!/usr/bin/env bash
set -euo pipefail

BASE_PYTHON="${HOLOAGENT_CLIP_BASE_PYTHON:-/usr/bin/python3.10}"
CACHE_ROOT="${HOLOAGENT_CLIP_HOME:-${XDG_CACHE_HOME:-${HOME}/.cache}/holoagent-clip}"
VENV="${HOLOAGENT_CLIP_VENV:-${CACHE_ROOT}/venv}"
HF_HOME="${HF_HOME:-${CACHE_ROOT}/huggingface}"
CLIP_TOKENIZER_PATH="${CLIP_TOKENIZER_PATH:-${CACHE_ROOT}/tokenizer}"

if [[ ! -x "${BASE_PYTHON}" ]]; then
  printf '找不到 Python 3.10：%s\n' "${BASE_PYTHON}" >&2
  exit 1
fi
if ! command -v uv >/dev/null 2>&1; then
  printf '缺少 uv。请先安装 uv，再重新运行本脚本。\n' >&2
  exit 1
fi

mkdir -p "${CACHE_ROOT}" "${HF_HOME}"
export HF_HOME CLIP_TOKENIZER_PATH
if "${BASE_PYTHON}" -c 'import torch; raise SystemExit(0 if torch.cuda.is_available() else 1)' >/dev/null 2>&1; then
  # Reuse a working system CUDA build instead of downloading another multi-GB runtime.
  if [[ -x "${VENV}/bin/python" ]] && ! grep -Eq '^include-system-site-packages *= *true$' "${VENV}/pyvenv.cfg"; then
    rm -rf "${VENV}"
  fi
  if [[ ! -x "${VENV}/bin/python" ]]; then
    uv venv --python "${BASE_PYTHON}" --system-site-packages "${VENV}"
  fi
  uv pip install --python "${VENV}/bin/python" --no-deps \
    open-clip-torch==3.2.0 transformers==4.57.3 timm==1.0.31 \
    ftfy==6.3.1 sentencepiece==0.2.1 huggingface-hub==0.36.2
  printf '复用系统 CUDA PyTorch：%s\n' "$("${BASE_PYTHON}" -c 'import torch; print(torch.__version__)')"
else
  if [[ ! -x "${VENV}/bin/python" ]]; then
    uv venv --python "${BASE_PYTHON}" "${VENV}"
  fi
  uv pip install --python "${VENV}/bin/python" \
    torch==2.8.0 torchvision==0.23.0 \
    --index-url https://download.pytorch.org/whl/cu128
  uv pip install --python "${VENV}/bin/python" \
    open-clip-torch==3.2.0 transformers==4.57.3
fi

"${VENV}/bin/python" - <<'PY'
import open_clip
import os
import torch
from transformers import AutoTokenizer
from open_clip.tokenizer import HFTokenizer

model_name = 'xlm-roberta-base-ViT-B-32'
pretrained = 'laion5b_s13b_b90k'
device = 'cuda:0' if torch.cuda.is_available() else 'cpu'
model, _, _ = open_clip.create_model_and_transforms(
    model_name, pretrained=pretrained, device=device)
model.eval()
AutoTokenizer.from_pretrained('xlm-roberta-base').save_pretrained(
    os.environ['CLIP_TOKENIZER_PATH'])
text_config = (open_clip.get_model_config(model_name) or {}).get('text_cfg', {})
tokenizer = HFTokenizer(
    os.environ['CLIP_TOKENIZER_PATH'],
    context_length=text_config.get('context_length', 77),
    tokenizer_mode=text_config.get('tokenizer_mode'),
    **text_config.get('tokenizer_kwargs', {}))
tokens = tokenizer(['盆栽', 'reception plant'])
if tokens.shape[0] != 2:
    raise RuntimeError('OpenCLIP tokenizer validation failed')
print(f'OpenCLIP weights ready: {model_name}:{pretrained} on {device}')
print(f'CUDA available: {torch.cuda.is_available()}')
PY

printf 'CLIP venv: %s\nHF cache: %s\nTokenizer: %s\n' \
  "${VENV}" "${HF_HOME}" "${CLIP_TOKENIZER_PATH}"
