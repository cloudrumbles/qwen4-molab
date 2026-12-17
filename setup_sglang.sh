#!/usr/bin/env bash
set -euo pipefail
WORK="$HOME/qwen4"
SGL_VENV="$WORK/sglang-env"
SGL_PY="$SGL_VENV/bin/python"
DRAFT_DIR="$WORK/models/Qwen4-35B-A3B-Dflash2"
uv venv --python 3.12 "$SGL_VENV"
uv pip install --python "$SGL_PY" --prerelease=allow -U 'sglang[all]' hf_transfer
"$SGL_PY" -c 'import sglang; print("sglang", sglang.__version__)'
HF_HUB_ENABLE_HF_TRANSFER=1 "$WORK/vllm-env/bin/hf" download RadixArk/Qwen4-35B-A3B-Dflash2 --local-dir "$DRAFT_DIR"
