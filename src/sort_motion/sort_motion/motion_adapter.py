"""Single conversion boundary between Doosan mm/deg/ZYZ and SI m/rad/SE(3)."""
from __future__ import annotations

import math

import numpy as np

from sort_motion.core.kinematics import fk_e0509


def _rz(rad: float) -> np.ndarray:
    c, s = math.cos(rad), math.sin(rad)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)


def _ry(rad: float) -> np.ndarray:
    c, s = math.cos(rad), math.sin(rad)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=np.float64)


def parse_posj(text: str) -> list[float]:
    parts = [p.strip() for p in text.split(",") if p.strip()]
    if len(parts) != 6:
        raise ValueError(f"posj는 쉼표로 구분된 6개 각도(deg)여야 합니다: {text!r}")
    return [float(p) for p in parts]


def posx_to_T(posx_mm_deg: list[float] | np.ndarray) -> np.ndarray:
    """Doosan posx [x, y, z, rx, ry, rz] (mm, intrinsic ZYZ deg) -> 4x4 T_base_ee (m)."""
    if len(posx_mm_deg) < 6:
        raise ValueError(f"posx 길이 오류: {len(posx_mm_deg)}")
    rx, ry, rz = [math.radians(float(v)) for v in posx_mm_deg[3:6]]
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = _rz(rx) @ _ry(ry) @ _rz(rz)
    T[:3, 3] = np.array([float(posx_mm_deg[0]), float(posx_mm_deg[1]), float(posx_mm_deg[2])]) / 1000.0
    return T


def posj_to_T_flange(posj_deg: list[float] | np.ndarray) -> np.ndarray:
    p_fl, R_fl = fk_e0509(posj_deg, tcp_z_offset_m=0.0)
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = R_fl
    T[:3, 3] = p_fl
    return T


def rotation_angle_deg(R_a: np.ndarray, R_b: np.ndarray) -> float:
    tr = float(np.trace(R_a.T @ R_b))
    c = max(-1.0, min(1.0, 0.5 * (tr - 1.0)))
    return math.degrees(math.acos(c))


def check_posx_vs_fk(
    posx_mm_deg: list[float],
    posj_deg: list[float],
    max_pos_mm: float = 3.0,
    max_rot_deg: float = 1.0,
) -> tuple[float, float]:
    T_px = posx_to_T(posx_mm_deg)
    T_fk = posj_to_T_flange(posj_deg)
    pos_err_mm = float(np.linalg.norm(T_px[:3, 3] - T_fk[:3, 3]) * 1000.0)
    rot_err_deg = rotation_angle_deg(T_px[:3, :3], T_fk[:3, :3])
    if pos_err_mm > max_pos_mm or rot_err_deg > max_rot_deg:
        raise RuntimeError(f"posx vs FK 불일치: pos={pos_err_mm:.2f} mm, rot={rot_err_deg:.2f} deg")
    return pos_err_mm, rot_err_deg
