"""Attitude-dependent quadratic pressure drag and CP torque (NumPy & JAX)."""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Literal

import numpy as np

from sim.mujoco_throw.constants import quat_wxyz_to_rotmat_jax, quat_wxyz_to_rotmat_np

AreaMode = Literal["axisymmetric", "box"]


@dataclass(frozen=True)
class AeroParams:
    """Aerodynamic parameters applied via xfrc_applied (SPEC-410 REQ-SIM-001)."""

    mass_kg: float = 0.020
    k_max: float = 0.15
    a_side_m2: float = 1.0
    a_end_m2: float = 1.0
    a_max_m2: float = 1.0
    a_min_ratio: float = 0.45
    area_face_xyz_m2: tuple[float, float, float] = (1.0, 1.0, 1.0)
    r_cp_body_m: tuple[float, float, float] = (0.0, 0.0, 0.0)
    c_omega_nms_per_rad: float = 0.0
    v_air_world_mps: tuple[float, float, float] = (0.0, 0.0, 0.0)
    area_mode: AreaMode = "axisymmetric"

    @classmethod
    def isotropic(cls, mass_kg: float, k_nom: float) -> "AeroParams":
        """Create isotropic quadratic drag with zero CP offset and zero rotational damping."""
        return cls(
            mass_kg=float(mass_kg),
            k_max=float(k_nom),
            a_side_m2=1.0,
            a_end_m2=1.0,
            a_max_m2=1.0,
            a_min_ratio=1.0,
            area_face_xyz_m2=(1.0 / math.sqrt(3.0),) * 3,
            r_cp_body_m=(0.0, 0.0, 0.0),
            c_omega_nms_per_rad=0.0,
            v_air_world_mps=(0.0, 0.0, 0.0),
            area_mode="axisymmetric",
        )


def compute_aero_wrench_np(
    qpos: np.ndarray,
    qvel: np.ndarray,
    params: AeroParams,
) -> np.ndarray:
    """Return 6-vector world wrench [Fx, Fy, Fz, Tx, Ty, Tz] for xfrc_applied.

    MuJoCo freejoint conventions:
      - qpos[0:3]: world COM position
      - qpos[3:7]: body->world quaternion (w, x, y, z)
      - qvel[0:3]: world linear velocity
      - qvel[3:6]: BODY-frame angular velocity (rotated to world before damping)
    """
    R = quat_wxyz_to_rotmat_np(qpos[3:7])
    v_world = np.asarray(qvel[0:3], dtype=np.float64)
    omega_body = np.asarray(qvel[3:6], dtype=np.float64)
    v_air = np.asarray(params.v_air_world_mps, dtype=np.float64)
    v_rel = v_world - v_air
    speed = float(np.linalg.norm(v_rel))

    if speed < 1e-9:
        F_world = np.zeros(3, dtype=np.float64)
    else:
        u_body = R.T @ (v_rel / speed)
        if params.area_mode == "axisymmetric":
            sin_a = math.sqrt(max(1.0 - float(u_body[2] * u_body[2]), 0.0))
            a_proj = params.a_end_m2 + (params.a_side_m2 - params.a_end_m2) * sin_a
        elif params.area_mode == "box":
            ax, ay, az = params.area_face_xyz_m2
            a_proj = ax * abs(float(u_body[0])) + ay * abs(float(u_body[1])) + az * abs(float(u_body[2]))
        else:
            raise ValueError(f"Unsupported area_mode: {params.area_mode!r}")
        a_ratio = float(np.clip(a_proj / max(params.a_max_m2, 1e-12), params.a_min_ratio, 1.0))
        k_eff = params.k_max * a_ratio
        F_world = -params.mass_kg * k_eff * speed * v_rel

    r_cp_world = R @ np.asarray(params.r_cp_body_m, dtype=np.float64)
    omega_world = R @ omega_body
    tau_world = np.cross(r_cp_world, F_world) - params.c_omega_nms_per_rad * omega_world
    return np.concatenate([F_world, tau_world])


def compute_aero_wrench_jax(
    qpos,
    qvel,
    *,
    mass_kg,
    k_max,
    a_side_m2,
    a_end_m2,
    a_max_m2,
    a_min_ratio,
    area_face_xyz_m2,
    r_cp_body_m,
    c_omega,
    v_air_world_mps,
    use_box_area: bool = False,
):
    """JAX equivalent of compute_aero_wrench_np with branch-free safe zero speed."""
    import jax.numpy as jnp

    R = quat_wxyz_to_rotmat_jax(qpos[3:7])
    v_world = qvel[0:3]
    omega_body = qvel[3:6]
    v_rel = v_world - v_air_world_mps
    speed_sq = jnp.sum(v_rel * v_rel)
    safe_speed = jnp.sqrt(jnp.maximum(speed_sq, 1e-18))
    u_body = R.T @ (v_rel / safe_speed)

    if use_box_area:
        a_proj = jnp.sum(area_face_xyz_m2 * jnp.abs(u_body))
    else:
        sin_a = jnp.sqrt(jnp.maximum(1.0 - u_body[2] * u_body[2], 0.0))
        a_proj = a_end_m2 + (a_side_m2 - a_end_m2) * sin_a

    a_ratio = jnp.clip(a_proj / jnp.maximum(a_max_m2, 1e-12), a_min_ratio, 1.0)
    k_eff = k_max * a_ratio
    nonzero = speed_sq > 1e-18
    F_world = jnp.where(nonzero, -mass_kg * k_eff * safe_speed * v_rel, jnp.zeros(3, dtype=v_rel.dtype))

    r_cp_world = R @ r_cp_body_m
    omega_world = R @ omega_body
    tau_world = jnp.cross(r_cp_world, F_world) - c_omega * omega_world
    return jnp.concatenate([F_world, tau_world])
