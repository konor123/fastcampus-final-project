#!/usr/bin/env bash
set -euo pipefail

# Dedicated WSL2 Ubuntu-24.04 environment for AMD Radeon RX 6700 XT (gfx1031) via TheRock ROCm.
# Leaves existing ~/genesis-wsl completely untouched.

BASE_DIR="${1:-$HOME/yolo-rocm}"
VENV_DIR="$BASE_DIR/.venv"
ROCM_INDEX_URL="https://nightly.repo.amd.com/rocm/whl-next/"
PYTHON_BIN="/usr/bin/python3"

if [ ! -x "$PYTHON_BIN" ]; then
  PYTHON_BIN="$(command -v python3)"
fi

echo "[homepc-setup] BASE_DIR=$BASE_DIR"
echo "[homepc-setup] VENV_DIR=$VENV_DIR"
mkdir -p "$BASE_DIR"

if [ ! -x "$VENV_DIR/bin/python" ]; then
  # WSL2 Ubuntu-24.04 lacks python3-venv ensurepip in default setup
  "$PYTHON_BIN" -m venv --without-pip "$VENV_DIR"
  GET_PIP="$(mktemp)"
  trap 'rm -f "$GET_PIP"' EXIT
  curl -fsSL https://bootstrap.pypa.io/get-pip.py -o "$GET_PIP"
  "$VENV_DIR/bin/python" "$GET_PIP"
else
  echo "[homepc-setup] Reusing existing venv: $VENV_DIR"
fi

PY="$VENV_DIR/bin/python"

echo "[homepc-setup] Installing TheRock nightly torch and torchvision (gfx1031)..."
"$PY" -m pip install --no-cache-dir --upgrade pip
"$PY" -m pip install --no-cache-dir --pre --index-url "$ROCM_INDEX_URL" \
  "torch[device-gfx1031]" "torchvision[device-gfx1031]"

CONSTRAINTS_FILE="$(mktemp)"
trap 'rm -f "$CONSTRAINTS_FILE"' EXIT
"$PY" - <<'PY' > "$CONSTRAINTS_FILE"
import importlib.metadata as md
for pkg in ("torch", "torchvision", "amd-torch-device-gfx1031", "amd-torchvision-device-gfx1031"):
    try:
        print(f"{pkg}=={md.version(pkg)}")
    except md.PackageNotFoundError:
        pass
PY

echo "[homepc-setup] Pinned ROCm stack:"
cat "$CONSTRAINTS_FILE"

echo "[homepc-setup] Installing ultralytics, roboflow, pyyaml, pillow, onnx tools..."
"$PY" -m pip install --no-cache-dir --constraint "$CONSTRAINTS_FILE" \
  ultralytics roboflow pyyaml pillow onnx onnxslim onnxruntime

ENV_FILE="$BASE_DIR/env.sh"
cat > "$ENV_FILE" <<EOF
# Source before running YOLO training on homePC WSL2 (AMD RX 6700 XT)
# HIP device 0 is the CPU iGPU (misreported as gfx1031 under WSL); device 1 is RX 6700 XT.
export HIP_VISIBLE_DEVICES=1
# Avoid TheRock nightly Triton bmm_outer_product ConvertWarpPipeline crash on gfx1031.
export TORCH_DISABLE_NATIVE_JIT=1
export TORCH_DISABLE_NATIVE_AOT=1
source "$VENV_DIR/bin/activate"
EOF
echo "[homepc-setup] Wrote $ENV_FILE"

echo "[homepc-setup] Verifying RX 6700 XT (HIP_VISIBLE_DEVICES=1)..."
export HIP_VISIBLE_DEVICES=1
"$PY" - <<'PY'
import torch
import torchvision
import ultralytics
import roboflow
import yaml
import cv2
import PIL
import onnx
import onnxslim
import onnxruntime

print(f"torch={torch.__version__} hip={getattr(torch.version, 'hip', None)}")
print(f"torchvision={torchvision.__version__}")
print(f"ultralytics={ultralytics.__version__} roboflow={roboflow.__version__}")
print(f"cv2={cv2.__version__} yaml={yaml.__version__} pillow={PIL.__version__}")
print(f"onnx={onnx.__version__} onnxslim={onnxslim.__version__} onnxruntime={onnxruntime.__version__}")
assert torch.cuda.is_available(), "ROCm/HIP device not visible via torch.cuda"
dev_name = torch.cuda.get_device_name(0)
print(f"device[0]={dev_name}")
if "RX 6700 XT" not in dev_name.upper():
    raise RuntimeError(f"Expected AMD Radeon RX 6700 XT at HIP_VISIBLE_DEVICES=1, got: {dev_name}")
for dt in (torch.float32, torch.float16):
    a = torch.randn(256, 256, device="cuda", dtype=dt)
    b = a @ a
    torch.cuda.synchronize()
    assert bool(torch.isfinite(b).all().item()), f"Non-finite matmul for {dt}"
    print(f"matmul_ok dtype={dt}")
boxes = torch.tensor([[0.0, 0.0, 10.0, 10.0], [1.0, 1.0, 11.0, 11.0]], device="cuda")
scores = torch.tensor([0.9, 0.8], device="cuda")
keep = torchvision.ops.nms(boxes, scores, 0.5)
torch.cuda.synchronize()
print(f"nms_ok keep={keep.tolist()}")
PY

echo "[homepc-setup] Done."
