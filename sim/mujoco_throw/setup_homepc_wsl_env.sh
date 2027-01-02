#!/usr/bin/env bash
set -euo pipefail

# Dedicated WSL2 Ubuntu-24.04 MuJoCo + MJX(JAX) environment for SPEC-410 simulation.
# Leaves ~/genesis-wsl and ~/yolo-rocm untouched and avoids PyTorch/pip cache bloat.

BASE_DIR="${1:-$HOME/sim-mujoco}"
VENV_DIR="$BASE_DIR/.venv"
ROCM_INDEX_URL="https://nightly.repo.amd.com/rocm/whl-next/"
ROCM_JAX_EXACT="jax-rocm10-plugin[with-rocm,device-gfx1030,device-gfx1031]==0.12.2.dev20261220+rocm10.4.0a20261221"
ROCM_JAX_FALLBACK="jax-rocm10-plugin[with-rocm,device-gfx1030,device-gfx1031]>=0.12.2.dev0,<0.12.3"
PYTHON_BIN="/usr/bin/python3"

if [ ! -x "$PYTHON_BIN" ]; then
  PYTHON_BIN="$(command -v python3)"
fi

echo "[sim-mujoco-setup] BASE_DIR=$BASE_DIR"
echo "[sim-mujoco-setup] VENV_DIR=$VENV_DIR"
mkdir -p "$BASE_DIR"

TMP_DIR="$(mktemp -d)"
cleanup() {
  rm -rf "$TMP_DIR"
}
trap cleanup EXIT

if [ ! -x "$VENV_DIR/bin/python" ]; then
  # WSL2 Ubuntu-24.04 omits ensurepip when python3-venv is not installed.
  "$PYTHON_BIN" -m venv --without-pip "$VENV_DIR"
  GET_PIP="$TMP_DIR/get-pip.py"
  curl -fsSL https://bootstrap.pypa.io/get-pip.py -o "$GET_PIP"
  "$VENV_DIR/bin/python" "$GET_PIP" --no-cache-dir
else
  echo "[sim-mujoco-setup] Reusing existing venv: $VENV_DIR"
fi

PY="$VENV_DIR/bin/python"

echo "[sim-mujoco-setup] Upgrading pip and installing JAX 0.12.2 core..."
"$PY" -m pip install --no-cache-dir --upgrade pip
"$PY" -m pip install --no-cache-dir "jax==0.12.2" "jaxlib==0.12.2"

ROCM_PLUGIN_OK=0
if [ "${SKIP_ROCM:-0}" != "1" ]; then
  echo "[sim-mujoco-setup] Installing AMD TheRock jax-rocm10-plugin (gfx1031)..."
  if "$PY" -m pip install --no-cache-dir --pre \
    --extra-index-url "$ROCM_INDEX_URL" \
    "$ROCM_JAX_EXACT"; then
    ROCM_PLUGIN_OK=1
  else
    echo "[sim-mujoco-setup] Exact pin unavailable, trying compatible 0.12.2.dev range..."
    if "$PY" -m pip install --no-cache-dir --pre \
      --extra-index-url "$ROCM_INDEX_URL" \
      "$ROCM_JAX_FALLBACK"; then
      ROCM_PLUGIN_OK=1
    else
      echo "[sim-mujoco-setup] WARNING: jax-rocm10-plugin install failed; continuing with CPU JAX."
    fi
  fi
else
  echo "[sim-mujoco-setup] SKIP_ROCM=1; skipping ROCm JAX plugin."
fi

CONSTRAINTS_FILE="$TMP_DIR/constraints.txt"
"$PY" - <<'PY' > "$CONSTRAINTS_FILE"
import importlib.metadata as md

for dist in md.distributions():
    name = dist.metadata["Name"]
    norm = name.lower().replace("_", "-")
    if norm in ("jax", "jaxlib") or norm.startswith(("jax-rocm", "rocm")):
        print(f"{name}=={dist.version}")
PY

echo "[sim-mujoco-setup] Pinned JAX/ROCm constraints:"
cat "$CONSTRAINTS_FILE"

echo "[sim-mujoco-setup] Installing mujoco==4.2.0, mujoco-mjx==4.2.0, RL & test deps..."
"$PY" -m pip install --no-cache-dir --constraint "$CONSTRAINTS_FILE" \
  "mujoco==4.2.0" \
  "mujoco-mjx==4.2.0" \
  flax \
  optax \
  scipy \
  pyyaml \
  onnxruntime \
  pytest

ENV_FILE="$BASE_DIR/env.sh"
cat > "$ENV_FILE" <<EOF
# Source before running MuJoCo/MJX simulation on home PC WSL2.
# Set SIM_BACKEND=cpu to force CPU fallback explicitly.
source "$VENV_DIR/bin/activate"

_SIM_ROCM_LIB_DIRS=""
for _d in "$VENV_DIR"/lib/python*/site-packages/_rocm_sdk*/lib; do
  if [ -d "\$_d" ]; then
    if [ -z "\$_SIM_ROCM_LIB_DIRS" ]; then
      _SIM_ROCM_LIB_DIRS="\$_d"
    else
      _SIM_ROCM_LIB_DIRS="\${_SIM_ROCM_LIB_DIRS}:\$_d"
    fi
  fi
done
if [ -n "\$_SIM_ROCM_LIB_DIRS" ]; then
  export LD_LIBRARY_PATH="\${_SIM_ROCM_LIB_DIRS}\${LD_LIBRARY_PATH:+:\$LD_LIBRARY_PATH}"
fi
unset _SIM_ROCM_LIB_DIRS _d

for _b in "$VENV_DIR"/lib/python*/site-packages/_rocm_sdk_devel/bin "$VENV_DIR"/lib/python*/site-packages/_rocm_sdk_core/lib/llvm/bin; do
  if [ -d "\$_b" ]; then
    export PATH="\$_b:\$PATH"
  fi
done
unset _b

export MUJOCO_GL=egl
export XLA_PYTHON_CLIENT_PREALLOCATE=false

if [ "\${SIM_BACKEND:-rocm}" = "cpu" ]; then
  unset HIP_VISIBLE_DEVICES ROCR_VISIBLE_DEVICES HSA_OVERRIDE_GFX_VERSION XLA_FLAGS
  export JAX_PLATFORMS=cpu
else
  # HIP device 0 on WSL2 is the CPU iGPU; device 1 is RX 6700 XT (gfx1031).
  # Never set both HIP_VISIBLE_DEVICES and ROCR_VISIBLE_DEVICES simultaneously.
  # jax-rocm10-plugin 0.12.2 requires HSA_OVERRIDE_GFX_VERSION=10.3.0 with
  # rocm-sdk-device-gfx1030 and Triton-bypass XLA flags for RX 6700 XT MJX.
  unset ROCR_VISIBLE_DEVICES JAX_PLATFORMS
  if [ -z "\${HIP_VISIBLE_DEVICES+x}" ]; then
    export HIP_VISIBLE_DEVICES=1
  fi
  export HSA_OVERRIDE_GFX_VERSION=10.3.0
  export XLA_FLAGS="--xla_gpu_autotune_level=0 --xla_gpu_enable_triton_gemm=false --xla_gpu_gemm_rewrite_size_threshold=1000000000 --xla_gpu_experimental_enable_fusion_block_level_rewriter=false --xla_disable_hlo_passes=triton-softmax-rewriter,triton-gemm-rewriter,scan-rewriter-triton"
fi
EOF
echo "[sim-mujoco-setup] Wrote $ENV_FILE (ROCM_PLUGIN_OK=$ROCM_PLUGIN_OK)"

echo "[sim-mujoco-setup] Running smoke check..."
# shellcheck disable=SC1090
source "$ENV_FILE"
"$PY" - <<'PY'
import importlib.metadata as md
import os
import jax
import jax.numpy as jnp
import mujoco
from mujoco import mjx
import flax
import optax
import numpy as np
import scipy
import onnxruntime

def ver(pkg):
    try:
        return md.version(pkg)
    except md.PackageNotFoundError:
        return "not-installed"

print("versions:", {
    "mujoco": mujoco.__version__,
    "mujoco-mjx": ver("mujoco-mjx"),
    "jax": jax.__version__,
    "jaxlib": ver("jaxlib"),
    "jax-rocm10-plugin": ver("jax-rocm10-plugin"),
    "jax-rocm10-pjrt": ver("jax-rocm10-pjrt"),
    "flax": flax.__version__,
    "optax": optax.__version__,
    "numpy": np.__version__,
    "scipy": scipy.__version__,
    "onnxruntime": onnxruntime.__version__,
})
print("MUJOCO_GL=", os.environ.get("MUJOCO_GL"))
print("HIP_VISIBLE_DEVICES=", os.environ.get("HIP_VISIBLE_DEVICES"))
print("ROCR_VISIBLE_DEVICES=", os.environ.get("ROCR_VISIBLE_DEVICES"))
print("JAX_PLATFORMS=", os.environ.get("JAX_PLATFORMS"))

try:
    devs = jax.devices()
    print("jax.default_backend()=", jax.default_backend())
    print("jax.devices()=", [(str(d), d.platform, getattr(d, "device_kind", "")) for d in devs])
    a = jnp.ones((128, 128), dtype=jnp.float32)
    b = (a @ a).block_until_ready()
    print("matmul_ok mean=", float(b.mean()))
    xml = """
    <mujoco>
      <option timestep="0.0005" gravity="0 0 -9.81" density="0" viscosity="0"/>
      <worldbody>
        <geom type="plane" size="2 2 0.1"/>
        <body name="s" pos="0 0 0.5">
          <freejoint/>
          <inertial pos="0 0 0" mass="0.02" diaginertia="1e-5 1e-5 1e-5"/>
          <geom type="sphere" size="0.03" mass="0"/>
        </body>
      </worldbody>
    </mujoco>
    """
    m = mujoco.MjModel.from_xml_string(xml)
    mx = mjx.put_model(m, impl="jax")
    dx = mjx.make_data(m, impl="jax")
    step_fn = jax.jit(lambda d: mjx.step(mx, d))
    dx = step_fn(dx)
    dx.qpos.block_until_ready()
    print("mjx_step_ok z=", float(dx.qpos[2]))
except Exception as exc:
    print(f"JAX_BACKEND_ERROR: {type(exc).__name__}: {exc}")

try:
    m_r = mujoco.MjModel.from_xml_string(
        "<mujoco><worldbody><light pos='0 0 3'/><geom type='plane' size='1 1 0.1'/>"
        "<body pos='0 0 0.5'><geom type='sphere' size='0.1'/></body></worldbody></mujoco>"
    )
    d_r = mujoco.MjData(m_r)
    mujoco.mj_forward(m_r, d_r)
    renderer = mujoco.Renderer(m_r, height=120, width=160)
    renderer.update_scene(d_r)
    img = renderer.render()
    renderer.close()
    print("egl_render_ok shape=", img.shape, "mean=", float(img.mean()))
except Exception as exc:
    print(f"EGL_RENDER_ERROR: {type(exc).__name__}: {exc}")
PY

echo "[sim-mujoco-setup] Done."
