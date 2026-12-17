#!/usr/bin/env bash
set -euo pipefail
WORK="$HOME/qwen4"
VENV="$WORK/vllm-env"
PY="$VENV/bin/python"
MODEL_REPO="RadixArk/Qwen4-35B-A3B-NVFP4"
MODEL_DIR="$WORK/models/Qwen4-35B-A3B-NVFP4"
mkdir -p "$WORK"
uv venv --python 3.12 "$VENV"
uv pip install --python "$PY" -U --prerelease=allow vllm hf_transfer huggingface_hub \
  --extra-index-url https://wheels.vllm.ai/nightly --index-strategy unsafe-best-match
PATH="$VENV/bin:$PATH" "$VENV/bin/vllm" download-kernels
uv pip install --python "$PY" flashinfer-jit-cache==0.7.7 --index-url https://flashinfer.ai/whl/cu130
HF_HUB_ENABLE_HF_TRANSFER=1 "$VENV/bin/hf" download "$MODEL_REPO" --local-dir "$MODEL_DIR"
