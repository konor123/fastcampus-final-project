"""WHIP-C45-E5 and WHIP-LONG-Y swing profiles, waypoints, and velocity scaling."""
from __future__ import annotations

import functools
import math

import numpy as np

from sort_motion.core.kinematics import fk_e0509
from sort_motion.core.limits import (
    LONG_COM_Z_OFFSET_M,
    LONG_J6_DEG,
    LONG_MAX_VEL_SCALE,
    LONG_WAYPOINTS_DEG,
    MAX_VEL_SCALE,
    WHIP_J5_GRID,
    WHIP_R_GRID,
    WHIP_S_GRID,
    WHIP_T_REF_76_S,
    WHIP_U_GRID,
    WHIP_VY_GRID,
    WHIP_VZ_GRID,
    WHIP_Z_GRID,
    is_long_profile,
    long_t_ref_88_s,
)


def whip_state_at_u(
    u: float,
    vel_scale: float,
    T_ref_76: float = WHIP_T_REF_76_S,
    v_gain: float = 1.0,
) -> dict[str, float]:
    uc = float(np.clip(u, 0.0, 1.0))
    r_m = float(np.interp(uc, WHIP_U_GRID, WHIP_R_GRID))
    z_m = float(np.interp(uc, WHIP_U_GRID, WHIP_Z_GRID))
    j5 = float(np.interp(uc, WHIP_U_GRID, WHIP_J5_GRID))
    vy_76 = float(np.interp(uc, WHIP_U_GRID, WHIP_VY_GRID))
    vz_76 = float(np.interp(uc, WHIP_U_GRID, WHIP_VZ_GRID))
    ratio = (float(vel_scale) / MAX_VEL_SCALE) * float(v_gain)
    vr = vy_76 * ratio
    vz = vz_76 * ratio
    v_mag = math.hypot(vr, vz)
    elev_deg = math.degrees(math.atan2(vz, vr)) if v_mag > 1e-6 else 0.0
    T_s = float(T_ref_76) * (MAX_VEL_SCALE / float(vel_scale))
    return {
        "u": uc,
        "dt_s": uc * T_s,
        "T_s": T_s,
        "j5_deg": j5,
        "r_m": r_m,
        "z_m": z_m,
        "v_mps": v_mag,
        "vr_mps": vr,
        "vz_mps": vz,
        "elev_deg": elev_deg,
    }


def whip_vel_acc_for_scale(vel_scale: float) -> tuple[list[float], list[float]]:
    s = float(vel_scale)
    vel = [
        120.0,
        float(max(10, round(120.0 * s))),
        float(max(12, round(150.0 * s))),
        225.0,
        float(max(18, round(225.0 * s))),
        225.0,
    ]
    acc_ratio = s * (s / MAX_VEL_SCALE)
    acc = [
        240.0,
        float(max(30, round(240.0 * acc_ratio))),
        float(max(30, round(300.0 * acc_ratio))),
        450.0,
        float(max(30, round(450.0 * acc_ratio))),
        450.0,
    ]
    return vel, acc


def build_whip_waypoints(j1_throw_deg: float, profile: str = "c45") -> dict[str, list[float]]:
    j1 = float(j1_throw_deg)
    if is_long_profile(profile):
        j2_s, j2_e, j3_s, j3_e, j5_s, j5_e = LONG_WAYPOINTS_DEG[profile]
        return {
            "p_mid_trans": [round(0.5 * j1, 3), -5.0, 30.0, 0.0, 10.0, -45.0],
            "p_pre_start": [round(j1, 3), 10.0, -30.0, 0.0, -80.0, -90.0],
            "p_start": [round(j1, 3), j2_s, j3_s, 0.0, j5_s, LONG_J6_DEG],
            "p_end": [round(j1, 3), j2_e, j3_e, 0.0, j5_e, LONG_J6_DEG],
            "p_return_mid": [round(j1, 3), 15.0, 30.0, 0.0, 10.0, -45.0],
        }
    if profile != "c45":
        raise ValueError(f"지원하지 않는 profile: {profile!r}")
    return {
        "p_mid_trans": [round(0.5 * j1, 3), -15.0, 75.0, 0.0, 20.0, round(0.5 * j1, 3)],
        "p_pre_start": [round(j1, 3), -28.0, 60.0, 0.0, -45.0, 90.0],
        "p_start": [round(j1, 3), -45.0, 45.0, 0.0, -95.0, 90.0],
        "p_end": [round(j1, 3), 5.0, 85.0, 0.0, -10.0, 90.0],
    }


@functools.lru_cache(maxsize=64)
def _long_pos_curve(tcp_z_offset_m: float, profile: str = "long") -> np.ndarray:
    j2_s, j2_e, j3_s, j3_e, j5_s, j5_e = LONG_WAYPOINTS_DEG[profile]
    pos = np.array(
        [
            fk_e0509(
                [
                    0.0,
                    j2_s + s * (j2_e - j2_s),
                    j3_s + s * (j3_e - j3_s),
                    0.0,
                    j5_s + s * (j5_e - j5_s),
                    LONG_J6_DEG,
                ],
                tcp_z_offset_m=float(tcp_z_offset_m),
            )[0]
            for s in WHIP_S_GRID
        ],
        dtype=float,
    )
    pos.flags.writeable = False
    return pos


@functools.lru_cache(maxsize=64)
def _long_vel_curve(
    T_s: float, v_gain: float, com_z_offset_m: float, profile: str = "long"
) -> tuple[np.ndarray, np.ndarray, float]:
    pos_com = _long_pos_curve(float(com_z_offset_m), profile)
    pos_fl = _long_pos_curve(0.0, profile)
    vel_com = np.gradient(pos_com, WHIP_U_GRID * float(T_s), axis=0) * float(v_gain)
    vel_com.flags.writeable = False
    vel_fl = np.gradient(pos_fl, WHIP_U_GRID * float(T_s), axis=0)
    v_fl_peak = float(np.max(np.linalg.norm(vel_fl, axis=1)))
    return vel_com, pos_com, v_fl_peak


def long_state_at_u(
    u: float,
    vel_scale: float,
    T_ref_88: float | None = None,
    v_gain: float = 1.0,
    com_z_offset_m: float = LONG_COM_Z_OFFSET_M,
    profile: str = "long",
) -> dict[str, float]:
    uc = float(np.clip(u, 0.0, 1.0))
    T_ref_88 = long_t_ref_88_s(profile) if T_ref_88 is None else T_ref_88
    j5_s, j5_e = LONG_WAYPOINTS_DEG[profile][4:]
    T_s = float(T_ref_88) * (LONG_MAX_VEL_SCALE / float(vel_scale))
    vel_com, pos_com, v_fl_peak = _long_vel_curve(float(T_s), float(v_gain), float(com_z_offset_m), profile)
    r_m = float(np.interp(uc, WHIP_U_GRID, pos_com[:, 0]))
    z_m = float(np.interp(uc, WHIP_U_GRID, pos_com[:, 2]))
    vr = float(np.interp(uc, WHIP_U_GRID, vel_com[:, 0]))
    vz = float(np.interp(uc, WHIP_U_GRID, vel_com[:, 2]))
    v_mag = math.hypot(vr, vz)
    elev_deg = math.degrees(math.atan2(vz, vr)) if v_mag > 1e-6 else 0.0
    j5 = float(j5_s + float(np.interp(uc, WHIP_U_GRID, WHIP_S_GRID)) * (j5_e - j5_s))
    return {
        "u": uc,
        "dt_s": uc * T_s,
        "T_s": T_s,
        "j5_deg": j5,
        "r_m": r_m,
        "z_m": z_m,
        "v_mps": v_mag,
        "vr_mps": vr,
        "vz_mps": vz,
        "elev_deg": elev_deg,
        "v_fl_peak_mps": v_fl_peak,
    }


def long_vel_acc_for_scale(vel_scale: float) -> tuple[list[float], list[float]]:
    s = float(vel_scale)
    vel = [
        120.0,
        float(max(10, round(120.0 * s))),
        float(max(12, round(150.0 * s))),
        225.0,
        float(max(18, round(225.0 * s))),
        225.0,
    ]
    acc_ratio = s * (s / LONG_MAX_VEL_SCALE)
    acc = [
        240.0,
        float(max(30, round(240.0 * acc_ratio))),
        float(max(30, round(300.0 * acc_ratio))),
        450.0,
        float(max(30, round(450.0 * acc_ratio))),
        450.0,
    ]
    return vel, acc


def flip_wrist(plan: dict) -> dict:
    """Same swing with J6 turned by 180 deg: the jaws hold the bottle the other way round."""
    return {**plan, "waypoints": {k: [*q[:5], -q[5]] for k, q in plan["waypoints"].items()}}
