"""E0509 forward kinematics (SI rad core + deg wrapper) and swing metrics."""
from __future__ import annotations

import math

import numpy as np

from sort_motion.core.limits import DEFAULT_TCP_Z_OFFSET_M, validate_waypoints_deg

# e0509.urdf joint origins and rpy (base_link -> link_6)
_E0509_JOINTS = (
    ((0.0, 0.0, 0.2045), (0.0, 0.0, 0.0)),
    ((0.0, 0.0, 0.0), (0.0, -math.pi / 2.0, -math.pi / 2.0)),
    ((0.373, 0.0, 0.0), (0.0, 0.0, math.pi / 2.0)),
    ((0.0, -0.373, 0.0), (math.pi / 2.0, 0.0, 0.0)),
    ((0.0, 0.0, 0.0), (-math.pi / 2.0, 0.0, 0.0)),
    ((0.0, -0.1725, 0.0), (math.pi / 2.0, 0.0, 0.0)),
)


def _rpy_to_mat(r: float, p: float, y: float) -> np.ndarray:
    cr, sr = math.cos(r), math.sin(r)
    cp, sp = math.cos(p), math.sin(p)
    cy, sy = math.cos(y), math.sin(y)
    rx = np.array([[1.0, 0.0, 0.0], [0.0, cr, -sr], [0.0, sr, cr]])
    ry = np.array([[cp, 0.0, sp], [0.0, 1.0, 0.0], [-sp, 0.0, cp]])
    rz = np.array([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]])
    return rz @ ry @ rx


def _rot_z(q: float) -> np.ndarray:
    c, s = math.cos(q), math.sin(q)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def fk_e0509_rad(
    q_rad: list[float] | np.ndarray,
    tcp_z_offset_m: float = DEFAULT_TCP_Z_OFFSET_M,
) -> tuple[np.ndarray, np.ndarray]:
    if len(q_rad) != 6:
        raise ValueError(f"q_rad 길이가 6이 아닙니다: {len(q_rad)}")
    t_mat = np.eye(4, dtype=float)
    for (xyz, rpy), qr in zip(_E0509_JOINTS, q_rad):
        tf = np.eye(4, dtype=float)
        tf[:3, :3] = _rpy_to_mat(*rpy)
        tf[:3, 3] = xyz
        t_mat = t_mat @ tf
        tq = np.eye(4, dtype=float)
        tq[:3, :3] = _rot_z(float(qr))
        t_mat = t_mat @ tq
    if tcp_z_offset_m:
        tt = np.eye(4, dtype=float)
        tt[2, 3] = float(tcp_z_offset_m)
        t_mat = t_mat @ tt
    return t_mat[:3, 3].copy(), t_mat[:3, :3].copy()


def fk_e0509(
    q_deg: list[float] | np.ndarray,
    tcp_z_offset_m: float = DEFAULT_TCP_Z_OFFSET_M,
) -> tuple[np.ndarray, np.ndarray]:
    if len(q_deg) != 6:
        raise ValueError(f"q_deg 길이가 6이 아닙니다: {len(q_deg)}")
    return fk_e0509_rad([math.radians(float(v)) for v in q_deg], tcp_z_offset_m=tcp_z_offset_m)


def build_swing_waypoints(
    center_posj: list[float],
    swing_mode: str,
    sweep_deg: float,
) -> tuple[list[float], list[float], list[float], int, int]:
    if len(center_posj) != 6:
        raise ValueError("center_posj는 6개 관절 각도(deg)여야 합니다.")
    s = float(sweep_deg)
    if not math.isfinite(s) or abs(s) < 1.0:
        raise ValueError(f"sweep_deg 크기는 1 deg 이상이어야 합니다: {sweep_deg}")

    p_mid = [float(v) for v in center_posj]
    p_start = list(p_mid)
    p_end = list(p_mid)

    if swing_mode == "j1":
        p_start[0] -= s
        p_end[0] += s
        primary_joint_idx = 0
        trigger_dir = 1 if s > 0 else -1
    elif swing_mode == "whip":
        p_start[1] -= 0.6 * s
        p_end[1] += 0.6 * s
        p_start[2] += 0.8 * s
        p_end[2] -= 0.8 * s
        p_start[4] += 1.0 * s
        p_end[4] -= 1.0 * s
        primary_joint_idx = 4
        trigger_dir = -1 if s > 0 else 1
    else:
        raise ValueError(f"지원하지 않는 swing_mode: {swing_mode!r}")

    validate_waypoints_deg([p_start, p_mid, p_end])
    return p_start, p_mid, p_end, primary_joint_idx, trigger_dir


def compute_swing_metrics(
    times_s: list[float],
    posj_deg_list: list[list[float]],
    t_cmd_s: float | None = None,
    tcp_z_offset_m: float = DEFAULT_TCP_Z_OFFSET_M,
    onset_deg: float = 0.02,
) -> dict:
    if len(times_s) < 3 or len(times_s) != len(posj_deg_list):
        raise ValueError("최소 3개 이상의 동일한 길이 시계열이 필요합니다.")

    t = np.asarray(times_s, dtype=float)
    q = np.asarray(posj_deg_list, dtype=float)
    if np.any(np.diff(t) <= 0.0):
        raise ValueError("times_s는 엄격히 단조 증가해야 합니다.")

    q_ref = q[0]
    t_onset_s: float | None = None
    for idx in range(len(t)):
        if t_cmd_s is not None and t[idx] < t_cmd_s:
            continue
        if np.max(np.abs(q[idx] - q_ref)) >= onset_deg:
            t_onset_s = float(t[idx] - (t_cmd_s if t_cmd_s is not None else t[0]))
            break

    pos = np.array([fk_e0509(row, tcp_z_offset_m)[0] for row in q], dtype=float)
    dq_dt = np.gradient(q, t, axis=0)
    d2q_dt2 = np.gradient(dq_dt, t, axis=0)
    vel = np.gradient(pos, t, axis=0)
    speed = np.linalg.norm(vel, axis=1)
    acc = np.gradient(vel, t, axis=0)
    acc_mag = np.linalg.norm(acc, axis=1)

    peak_idx = int(np.argmax(speed))
    seg_len = np.linalg.norm(np.diff(pos, axis=0), axis=1)
    total_arc = float(np.sum(seg_len))
    decel_arc = float(np.sum(seg_len[peak_idx:])) if peak_idx < len(seg_len) else 0.0

    return {
        "samples": int(len(t)),
        "duration_s": float(t[-1] - t[0]),
        "t_onset_s": t_onset_s,
        "joint_vel_peak_dps": [float(v) for v in np.max(np.abs(dq_dt), axis=0)],
        "joint_acc_peak_dps2": [float(v) for v in np.max(np.abs(d2q_dt2), axis=0)],
        "v_tcp_peak_mps": float(speed[peak_idx]),
        "v_tcp_peak_t_s": float(t[peak_idx]),
        "v_tcp_peak_vec_mps": [float(v) for v in vel[peak_idx]],
        "pos_at_peak_m": [float(v) for v in pos[peak_idx]],
        "a_tcp_peak_mps2": float(np.max(acc_mag)),
        "total_arc_m": total_arc,
        "decel_arc_m": decel_arc,
    }


def interpolate_speed_at_time(
    times_s: list[float],
    posj_deg_list: list[list[float]],
    query_t_s: float,
    tcp_z_offset_m: float = DEFAULT_TCP_Z_OFFSET_M,
) -> dict | None:
    if len(times_s) < 3 or query_t_s < times_s[0] or query_t_s > times_s[-1]:
        return None
    t = np.asarray(times_s, dtype=float)
    q = np.asarray(posj_deg_list, dtype=float)
    pos = np.array([fk_e0509(row, tcp_z_offset_m)[0] for row in q], dtype=float)
    vel = np.gradient(pos, t, axis=0)
    speed = np.linalg.norm(vel, axis=1)
    idx = int(np.argmin(np.abs(t - query_t_s)))
    return {
        "sample_t_s": float(t[idx]),
        "dt_s": float(t[idx] - query_t_s),
        "pos_m": [float(v) for v in pos[idx]],
        "posj_deg": [float(v) for v in q[idx]],
        "v_tcp_mps": float(speed[idx]),
        "vel_vec_mps": [float(v) for v in vel[idx]],
    }
