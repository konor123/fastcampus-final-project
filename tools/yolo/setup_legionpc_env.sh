#!/usr/bin/env bash
set -euo pipefail

export PATH="$HOME/.local/bin:$PATH"

VENV_DIR="${1:-$HOME/.venvs/final-project-yolo}"
PYTHON_BIN="/usr/bin/python3"
TORCH_INDEX_URL="https://download.pytorch.org/whl/cu128"

if [ ! -x "$PYTHON_BIN" ]; then
  PYTHON_BIN="$(command -v python3)"
fi

USE_UV=0
if command -v uv >/dev/null 2>&1; then
  USE_UV=1
fi

echo "[setup] VENV_DIR=$VENV_DIR"
echo "[setup] PYTHON_BIN=$PYTHON_BIN"
echo "[setup] USE_UV=$USE_UV"

if [ ! -x "$VENV_DIR/bin/python" ]; then
  mkdir -p "$(dirname "$VENV_DIR")"
  if [ "$USE_UV" -eq 1 ]; then
    uv venv --python "$PYTHON_BIN" "$VENV_DIR"
  else
    "$PYTHON_BIN" -m venv "$VENV_DIR"
  fi
else
  echo "[setup] Reusing existing virtual environment: $VENV_DIR"
fi

VENV_PY="$VENV_DIR/bin/python"

echo "[setup] Installing torch and torchvision from PyTorch cu128 index..."
if [ "$USE_UV" -eq 1 ]; then
  uv pip install --python "$VENV_PY" --index-url "$TORCH_INDEX_URL" torch torchvision
else
  "$VENV_PY" -m pip install --upgrade pip
  "$VENV_PY" -m pip install --index-url "$TORCH_INDEX_URL" torch torchvision
fi

CONSTRAINTS_FILE="$(mktemp)"
trap 'rm -f "$CONSTRAINTS_FILE"' EXIT

"$VENV_PY" - <<'PY' > "$CONSTRAINTS_FILE"
import torch
import torchvision
print(f"torch=={torch.__version__}")
print(f"torchvision=={torchvision.__version__}")
PY

echo "[setup] Pinned CUDA stack:"
cat "$CONSTRAINTS_FILE"

echo "[setup] Installing ultralytics, roboflow, pyyaml, pillow..."
if [ "$USE_UV" -eq 1 ]; then
  uv pip install --python "$VENV_PY" \
    --constraint "$CONSTRAINTS_FILE" \
    --extra-index-url "$TORCH_INDEX_URL" \
    --index-strategy unsafe-best-match \
    ultralytics roboflow pyyaml pillow
  uv cache clean
else
  "$VENV_PY" -m pip install \
    --constraint "$CONSTRAINTS_FILE" \
    --extra-index-url "$TORCH_INDEX_URL" \
    ultralytics roboflow pyyaml pillow
  rm -rf "$HOME/.cache/pip"
fi

echo "[setup] Verifying environment and CUDA kernel execution..."
"$VENV_PY" - <<'PY'
import torch
import torchvision
import ultralytics
import roboflow
import yaml
import cv2
import PIL

print(f"torch={torch.__version__} cuda={torch.version.cuda}")
print(f"torchvision={torchvision.__version__}")
print(f"ultralytics={ultralytics.__version__}")
print(f"roboflow={roboflow.__version__}")
print(f"cv2={cv2.__version__}")
print(f"yaml={yaml.__version__}")
print(f"pillow={PIL.__version__}")

assert torch.cuda.is_available(), "CUDA is not available"
assert torch.version.cuda is not None and "cu128" in torch.__version__, (
    f"Expected cu128 torch build, got {torch.__version__} (cuda={torch.version.cuda})"
)
archs = torch.cuda.get_arch_list()
gpu_name = torch.cuda.get_device_name(0)
cap = torch.cuda.get_device_capability(0)
print(f"gpu={gpu_name} capability=sm_{cap[0]}{cap[1]} archs={archs}")

a = torch.randn(64, 64, device="cuda")
b = a @ a
torch.cuda.synchronize()
print(f"cuda_matmul_ok shape={tuple(b.shape)} finite={bool(torch.isfinite(b).all().item())}")
PY

echo "[setup] Done."
