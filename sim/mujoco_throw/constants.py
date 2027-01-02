"""SI physical constants, bin geometry, and quaternion helpers for MuJoCo/MJX."""
from __future__ import annotations

import math

import numpy as np

# Physical constants (SPEC-400 / SPEC-410).
RHO_AIR_KGM3 = 1.225
GRAVITY_MPS2 = 9.81

# Open rectangular bin dimensions in mouth frame (SPEC-410 Section 3).
BIN_INNER_WIDTH_M = 0.250
BIN_INNER_HALF_WIDTH_M = 0.125
BIN_DEPTH_M = 0.380
BIN_WALL_THICKNESS_M = 0.008
BIN_FLOOR_THICKNESS_M = 0.010

# Integration and settling criteria (SPEC-410 Section 3).
DEFAULT_DT_S = 0.0005
SUBSTEPS_PER_2MS = 4
SETTLE_LIN_VEL_MPS = 0.03
SETTLE_ANG_VEL_RADPS = 1.0
SETTLE_DURATION_S = 0.25

# Bin count and IDs (0=plastic/pet, 1=can, 2=general/other).
NUM_BINS = 3
BIN_IDS = (0, 1, 2)

# Outcome codes (REQ-SIM-002).
OUTCOME_IN = 0
OUTCOME_WRONG_BIN = 1
OUTCOME_ENTER_THEN_EXIT = 2
OUTCOME_MISS = 3
OUTCOME_NAMES = {
    OUTCOME_IN: "IN_sim",
    OUTCOME_WRONG_BIN: "WRONG_BIN_sim",
    OUTCOME_ENTER_THEN_EXIT: "ENTER_THEN_EXIT",
    OUTCOME_MISS: "MISS_sim",
}

# Reference ODE regression points from PLAN.md 2.2 / SPEC-400 (theta=20 deg, k=0.15 /m, dt=0.5 ms).
ODE_REF_POINTS = (
    # (d_m, h_m, theta_deg, k_nom, v0_free, v0_drag, t_flight_s)
    (0.32, 0.28, 20.0, 0.15, 1.19778, 1.21968, 0.28750),
    (0.51, 0.37, 20.0, 0.15, 1.61255, 1.65870, 0.34218),
    (0.72, 0.14, 20.0, 0.15, 2.67622, 2.77894, 0.29171),
)


def default_bin_layout() -> tuple[np.ndarray, np.ndarray]:
    """Return default 3-bin mouth poses (pos: (3, 3) m, quat_wxyz: (3, 4))."""
    bin_pos = np.array(
        [
            [0.51, -0.34, -0.37],
            [0.51, 0.00, -0.37],
            [0.51, 0.34, -0.37],
        ],
        dtype=np.float64,
    )
    bin_quat = np.tile(np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float64), (NUM_BINS, 1))
    return bin_pos, bin_quat


def quat_wxyz_to_xyzw(q_wxyz: np.ndarray) -> np.ndarray:
    """Convert quaternion(s) from MuJoCo (w, x, y, z) to ROS/SciPy (x, y, z, w)."""
    q = np.asarray(q_wxyz, dtype=np.float64)
    if q.shape[-1] != 4:
        raise ValueError(f"Expected trailing dim 4, got shape {q.shape}")
    return np.concatenate([q[..., 1:4], q[..., 0:1]], axis=-1)


def quat_xyzw_to_wxyz(q_xyzw: np.ndarray) -> np.ndarray:
    """Convert quaternion(s) from ROS/SciPy (x, y, z, w) to MuJoCo (w, x, y, z)."""
    q = np.asarray(q_xyzw, dtype=np.float64)
    if q.shape[-1] != 4:
        raise ValueError(f"Expected trailing dim 4, got shape {q.shape}")
    return np.concatenate([q[..., 3:4], q[..., 0:3]], axis=-1)


def normalize_quat_wxyz_np(q_wxyz: np.ndarray) -> np.ndarray:
    q = np.asarray(q_wxyz, dtype=np.float64)
    norm = np.linalg.norm(q, axis=-1, keepdims=True)
    if np.any(norm < 1e-12):
        raise ValueError("Cannot normalize near-zero quaternion.")
    return q / norm


def quat_wxyz_to_rotmat_np(q_wxyz: np.ndarray) -> np.ndarray:
    """Convert unit quaternion (w, x, y, z) to 3x3 body->world rotation matrix."""
    w, x, y, z = normalize_quat_wxyz_np(q_wxyz)
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - w * z), 2.0 * (x * z + w * y)],
            [2.0 * (x * y + w * z), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - w * x)],
            [2.0 * (x * z - w * y), 2.0 * (y * z + w * x), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


def quat_wxyz_to_rotmat_jax(q_wxyz):
    """JAX equivalent of quat_wxyz_to_rotmat_np for (w, x, y, z) quaternions."""
    import jax.numpy as jnp

    norm = jnp.maximum(jnp.linalg.norm(q_wxyz), 1e-12)
    q = q_wxyz / norm
    w, x, y, z = q[0], q[1], q[2], q[3]
    return jnp.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - w * z), 2.0 * (x * z + w * y)],
            [2.0 * (x * y + w * z), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - w * x)],
            [2.0 * (x * z - w * y), 2.0 * (y * z + w * x), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=q_wxyz.dtype,
    )


def yaw_to_quat_wxyz_np(yaw_rad: float) -> np.ndarray:
    """Create a (w, x, y, z) quaternion rotating about world +Z by yaw_rad."""
    half = 0.5 * float(yaw_rad)
    return np.array([math.cos(half), 0.0, 0.0, math.sin(half)], dtype=np.float64)


def yaw_to_quat_wxyz_jax(yaw_rad):
    """JAX equivalent of yaw_to_quat_wxyz_np."""
    import jax.numpy as jnp

    half = 0.5 * yaw_rad
    zero = jnp.zeros_like(half)
    return jnp.stack([jnp.cos(half), zero, zero, jnp.sin(half)])


def euler_xyz_to_quat_wxyz_np(roll_rad: float, pitch_rad: float, yaw_rad: float) -> np.ndarray:
    """Convert intrinsic XYZ (roll, pitch, yaw) Euler angles in rad to (w, x, y, z)."""
    cr, sr = math.cos(0.5 * float(roll_rad)), math.sin(0.5 * float(roll_rad))
    cp, sp = math.cos(0.5 * float(pitch_rad)), math.sin(0.5 * float(pitch_rad))
    cy, sy = math.cos(0.5 * float(yaw_rad)), math.sin(0.5 * float(yaw_rad))
    w = cr * cp * cy - sr * sp * sy
    x = sr * cp * cy + cr * sp * sy
    y = cr * sp * cy - sr * cp * sy
    z = cr * cp * sy + sr * sp * cy
    return normalize_quat_wxyz_np(np.array([w, x, y, z], dtype=np.float64))
