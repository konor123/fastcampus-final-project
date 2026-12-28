"""Pure SI 3D geometry, SO(3) averaging, MAD pose fusion, and ray triangulation."""
from __future__ import annotations

import math
from typing import Any

import cv2
import numpy as np


def rotation_angle_deg(R_a: np.ndarray, R_b: np.ndarray) -> float:
    tr = float(np.trace(R_a.T @ R_b))
    c = max(-1.0, min(1.0, 0.5 * (tr - 1.0)))
    return math.degrees(math.acos(c))


def marker_to_mouth_T(dy_m: float = 0.120, dz_m: float = -0.125) -> np.ndarray:
    """Flat-mounted AprilTag marker -> bin mouth center transform.

    marker frame: (+X right, +Y up, +Z out toward robot)
    mouth frame:  (+X right, +Y into bin, +Z up)
    """
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = np.array(
        [
            [1.0, 0.0, 0.0],
            [0.0, 0.0, 1.0],
            [0.0, -1.0, 0.0],
        ],
        dtype=np.float64,
    )
    T[:3, 3] = np.array([0.0, float(dy_m), float(dz_m)], dtype=np.float64)
    return T


def average_rotations_svd(R_list: list[np.ndarray]) -> np.ndarray:
    M = np.zeros((3, 3), dtype=np.float64)
    for Rm in R_list:
        M += Rm
    U, _, Vt = np.linalg.svd(M)
    R_avg = U @ Vt
    if np.linalg.det(R_avg) < 0.0:
        U[:, -1] *= -1.0
        R_avg = U @ Vt
    return R_avg


def fuse_poses(T_list: list[np.ndarray], min_thresh_m: float = 0.015) -> tuple[np.ndarray, dict[str, Any]]:
    if not T_list:
        raise ValueError("빈 포즈 목록")
    ts = np.array([T[:3, 3] for T in T_list], dtype=np.float64)
    med = np.median(ts, axis=0)
    dists = np.linalg.norm(ts - med, axis=1)
    mad = float(np.median(dists))
    thresh = max(3.5 * mad * 1.4826, min_thresh_m)
    keep = np.where(dists <= thresh)[0]
    if len(keep) == 0:
        keep = np.arange(len(T_list))
    kept_ts = ts[keep]
    kept_Rs = [T_list[int(i)][:3, :3] for i in keep]
    T_fused = np.eye(4, dtype=np.float64)
    T_fused[:3, :3] = average_rotations_svd(kept_Rs)
    T_fused[:3, 3] = np.median(kept_ts, axis=0)
    spread_mm = np.linalg.norm(kept_ts - T_fused[:3, 3], axis=1) * 1000.0
    rot_spread = [rotation_angle_deg(T_fused[:3, :3], Rm) for Rm in kept_Rs]
    return T_fused, {
        "total": int(len(T_list)),
        "kept": int(len(keep)),
        "rejected": int(len(T_list) - len(keep)),
        "pos_spread_mm_max": round(float(np.max(spread_mm)), 2),
        "pos_spread_mm_mean": round(float(np.mean(spread_mm)), 2),
        "rot_spread_deg_max": round(float(np.max(rot_spread)), 3),
        "rot_spread_deg_mean": round(float(np.mean(rot_spread)), 3),
    }


def pixel_ray_base(
    u: float,
    v: float,
    K: np.ndarray,
    dist: np.ndarray,
    T_base_cam: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    pt = np.array([[[float(u), float(v)]]], dtype=np.float64)
    und = cv2.undistortPoints(pt, K, dist)[0, 0]
    ray_cam = np.array([und[0], und[1], 1.0], dtype=np.float64)
    ray_cam /= np.linalg.norm(ray_cam)
    ray_base = T_base_cam[:3, :3] @ ray_cam
    return T_base_cam[:3, 3].copy(), ray_base


def project_pixel_to_z(
    u: float,
    v: float,
    z_plane_m: float,
    K: np.ndarray,
    dist: np.ndarray,
    T_base_cam: np.ndarray,
) -> np.ndarray:
    orig, ray = pixel_ray_base(u, v, K, dist, T_base_cam)
    if abs(ray[2]) < 1e-6:
        raise RuntimeError("시선이 수평면과 평행합니다.")
    t = (float(z_plane_m) - orig[2]) / ray[2]
    return orig + t * ray


def triangulate_rays(
    o1: np.ndarray,
    d1: np.ndarray,
    o2: np.ndarray,
    d2: np.ndarray,
) -> tuple[np.ndarray, float]:
    """Closest-point midpoint between two 3D rays and their skew gap (m)."""
    d1 = d1 / np.linalg.norm(d1)
    d2 = d2 / np.linalg.norm(d2)
    b = float(np.dot(d1, d2))
    denom = 1.0 - b * b
    if abs(denom) < 1e-5:
        raise RuntimeError("기선 시차 부족으로 삼각측량 불가")
    w0 = o1 - o2
    d = float(np.dot(d1, w0))
    e = float(np.dot(d2, w0))
    s = (b * e - d) / denom
    t = (e - b * d) / denom
    p1 = o1 + s * d1
    p2 = o2 + t * d2
    return 0.5 * (p1 + p2), float(np.linalg.norm(p1 - p2))
