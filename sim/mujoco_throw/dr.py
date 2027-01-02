"""Coupled Domain Randomization sampler and constraint validator (REQ-SIM-004)."""
from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np

from sim.mujoco_throw.constants import RHO_AIR_KGM3


@dataclass(frozen=True)
class DRConfig:
    """DR ranges from PLAN.md 2.3."""

    mass_range_kg: tuple[float, float] = (0.010, 0.030)
    dim_scale_range: tuple[float, float] = (0.90, 1.10)
    k_max_range: tuple[float, float] = (0.03, 0.30)
    a_min_ratio_range: tuple[float, float] = (0.45, 1.00)
    base_radius_m: float = 0.026
    base_half_length_m: float = 0.020
    att_jitter_deg: float = 15.0
    r_cp_max_m: float = 0.003
    tau_omega_range_s: tuple[float, float] = (0.20, 2.00)
    undamped_prob: float = 0.10
    grasp_offset_std_m: float = 0.003
    grasp_offset_clip_m: float = 0.010
    slip_along_max_m: float = 0.008
    extra_spin_max_radps: float = 20.0
    speed_scale_range: tuple[float, float] = (0.97, 1.03)
    angle_bias_deg: float = 1.0
    angle_sigma_deg: float = 1.0
    delay_mean_range_s: tuple[float, float] = (0.020, 0.090)
    delay_jitter_std_s: float = 0.006
    delay_jitter_clip_s: float = 0.025
    wall_restitution_range: tuple[float, float] = (0.10, 0.65)
    wall_friction_range: tuple[float, float] = (0.15, 0.65)
    floor_restitution_range: tuple[float, float] = (0.05, 0.45)
    floor_friction_range: tuple[float, float] = (0.25, 0.90)


def _truncated_normal(rng: np.random.Generator, std: float, clip_abs: float, shape: tuple[int, ...]) -> np.ndarray:
    vals = rng.normal(0.0, std, size=shape)
    return np.clip(vals, -clip_abs, clip_abs)


def _capsule_diag_inertia(mass: np.ndarray, r: np.ndarray, h: np.ndarray) -> np.ndarray:
    L = 2.0 * h
    v_cyl = math.pi * r * r * L
    v_sph = (4.0 / 3.0) * math.pi * r * r * r
    v_tot = v_cyl + v_sph
    m_c = mass * (v_cyl / v_tot)
    m_h = 0.5 * mass * (v_sph / v_tot)
    i_zz_c = 0.5 * m_c * r * r
    i_xx_c = m_c * (0.25 * r * r + (L * L) / 12.0)
    d_cm = (3.0 / 8.0) * r
    i_zz_h = (2.0 / 5.0) * m_h * r * r
    i_xx_h_cm = i_zz_h - m_h * d_cm * d_cm
    i_xx_h = i_xx_h_cm + m_h * (h + d_cm) ** 2
    i_zz = i_zz_c + 2.0 * i_zz_h
    i_xx = i_xx_c + 2.0 * i_xx_h
    return np.stack([i_xx, i_xx, i_zz], axis=-1)


def sample_dr_params(seed: int, n: int, config: DRConfig | None = None) -> dict[str, np.ndarray]:
    """Sample n coupled DR instances obeying rho=1.225 kg/m^3 and mass-inertia-area consistency."""
    cfg = config if config is not None else DRConfig()
    if n <= 0:
        raise ValueError(f"n must be positive, got {n}")
    rng = np.random.default_rng(int(seed))

    mass_kg = rng.uniform(*cfg.mass_range_kg, size=n)
    dim_scale = rng.uniform(*cfg.dim_scale_range, size=n)

    # Derive geometry areas consistently from dim_scale and a_min_ratio.
    r = cfg.base_radius_m * dim_scale
    h = cfg.base_half_length_m * dim_scale
    a_min_ratio = rng.uniform(*cfg.a_min_ratio_range, size=n)
    a_max_m2 = math.pi * r * r + 4.0 * r * h
    a_min_m2 = a_max_m2 * a_min_ratio

    # Sample k_max in [0.03, 0.30] /m and solve exact consistent C_d = 2 m k_max / (rho A_max).
    k_max = rng.uniform(*cfg.k_max_range, size=n)
    cd = (2.0 * mass_kg * k_max) / (RHO_AIR_KGM3 * a_max_m2)

    inertia = _capsule_diag_inertia(mass_kg, r, h)

    att_jitter_rad = np.radians(rng.uniform(-cfg.att_jitter_deg, cfg.att_jitter_deg, size=(n, 3)))
    cp_dir = rng.normal(size=(n, 3))
    cp_dir = cp_dir / np.maximum(np.linalg.norm(cp_dir, axis=1, keepdims=True), 1e-12)
    cp_mag = rng.uniform(0.0, cfg.r_cp_max_m, size=(n, 1))
    r_cp_body_m = cp_dir * cp_mag

    tau_omega_s = rng.uniform(*cfg.tau_omega_range_s, size=n)
    i_mean = np.mean(inertia, axis=1)
    c_omega = i_mean / tau_omega_s
    undamped_mask = rng.random(size=n) < cfg.undamped_prob
    c_omega = np.where(undamped_mask, 0.0, c_omega)

    grasp_offset_m = _truncated_normal(rng, cfg.grasp_offset_std_m, cfg.grasp_offset_clip_m, (n, 3))
    slip_along_m = rng.uniform(0.0, cfg.slip_along_max_m, size=n)
    extra_spin_radps = rng.uniform(0.0, cfg.extra_spin_max_radps, size=(n, 3))

    speed_scale = rng.uniform(*cfg.speed_scale_range, size=n)
    angle_err_rad = np.radians(
        rng.uniform(-cfg.angle_bias_deg, cfg.angle_bias_deg, size=(n, 2))
        + rng.normal(0.0, cfg.angle_sigma_deg, size=(n, 2))
    )
    delay_mean_s = rng.uniform(*cfg.delay_mean_range_s, size=n)
    delay_jitter_s = _truncated_normal(rng, cfg.delay_jitter_std_s, cfg.delay_jitter_clip_s, (n,))
    delay_total_s = np.maximum(0.0, delay_mean_s + delay_jitter_s)

    wall_e = rng.uniform(*cfg.wall_restitution_range, size=n)
    wall_mu = rng.uniform(*cfg.wall_friction_range, size=n)
    floor_e = rng.uniform(*cfg.floor_restitution_range, size=n)
    floor_mu = rng.uniform(*cfg.floor_friction_range, size=n)

    return {
        "mass_kg": mass_kg,
        "dim_scale": dim_scale,
        "radius_m": r,
        "half_length_m": h,
        "inertia_diag": inertia,
        "a_max_m2": a_max_m2,
        "a_min_m2": a_min_m2,
        "a_min_ratio": a_min_ratio,
        "cd": cd,
        "k_max": k_max,
        "att_jitter_rad": att_jitter_rad,
        "r_cp_body_m": r_cp_body_m,
        "tau_omega_s": tau_omega_s,
        "c_omega": c_omega,
        "grasp_offset_m": grasp_offset_m,
        "slip_along_m": slip_along_m,
        "extra_spin_radps": extra_spin_radps,
        "speed_scale": speed_scale,
        "angle_err_rad": angle_err_rad,
        "delay_total_s": delay_total_s,
        "wall_e": wall_e,
        "wall_mu": wall_mu,
        "floor_e": floor_e,
        "floor_mu": floor_mu,
    }


def validate_dr_constraints(sample: dict[str, np.ndarray], config: DRConfig | None = None) -> list[str]:
    """Validate physical coupling constraints across a DR sample batch."""
    cfg = config if config is not None else DRConfig()
    errors: list[str] = []

    mass = sample["mass_kg"]
    scale = sample["dim_scale"]
    inertia = sample["inertia_diag"]
    a_max = sample["a_max_m2"]
    a_min = sample["a_min_m2"]
    a_ratio = sample["a_min_ratio"]
    cd = sample["cd"]
    k_max = sample["k_max"]

    if np.any((mass < cfg.mass_range_kg[0] - 1e-12) | (mass > cfg.mass_range_kg[1] + 1e-12)):
        errors.append("mass_kg out of bounds")
    if np.any((scale < cfg.dim_scale_range[0] - 1e-12) | (scale > cfg.dim_scale_range[1] + 1e-12)):
        errors.append("dim_scale out of bounds")
    if np.any((k_max < cfg.k_max_range[0] - 1e-12) | (k_max > cfg.k_max_range[1] + 1e-12)):
        errors.append("k_max out of bounds")
    if np.any((a_ratio < cfg.a_min_ratio_range[0] - 1e-12) | (a_ratio > cfg.a_min_ratio_range[1] + 1e-12)):
        errors.append("a_min_ratio out of bounds")
    if np.any(np.abs(a_min / a_max - a_ratio) > 1e-9):
        errors.append("a_min/a_max != a_min_ratio")
    if np.any(inertia <= 0.0) or not np.all(np.isfinite(inertia)):
        errors.append("inertia not strictly positive finite")

    expected_r = cfg.base_radius_m * scale
    expected_h = cfg.base_half_length_m * scale
    expected_inertia = _capsule_diag_inertia(mass, expected_r, expected_h)
    if np.max(np.abs(inertia - expected_inertia)) > 1e-12:
        errors.append("inertia inconsistent with mass_kg and dim_scale")

    k_check = 0.5 * RHO_AIR_KGM3 * cd * a_max / mass
    if np.max(np.abs(k_max - k_check)) > 1e-9:
        errors.append("k_max inconsistent with 0.5 * rho * C_d * A_max / m")

    if np.any(sample["c_omega"] < 0.0) or not np.all(np.isfinite(sample["c_omega"])):
        errors.append("invalid c_omega")
    if np.any((sample["wall_e"] < cfg.wall_restitution_range[0] - 1e-12) | (sample["wall_e"] > cfg.wall_restitution_range[1] + 1e-12)):
        errors.append("wall_e out of bounds")
    if np.any((sample["wall_mu"] < cfg.wall_friction_range[0] - 1e-12) | (sample["wall_mu"] > cfg.wall_friction_range[1] + 1e-12)):
        errors.append("wall_mu out of bounds")
    if np.any((sample["floor_e"] < cfg.floor_restitution_range[0] - 1e-12) | (sample["floor_e"] > cfg.floor_restitution_range[1] + 1e-12)):
        errors.append("floor_e out of bounds")
    if np.any((sample["floor_mu"] < cfg.floor_friction_range[0] - 1e-12) | (sample["floor_mu"] > cfg.floor_friction_range[1] + 1e-12)):
        errors.append("floor_mu out of bounds")

    return errors
