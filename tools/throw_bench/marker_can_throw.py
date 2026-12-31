#!/usr/bin/env python3
"""AprilTag 36h11 bin measurement + WHIP-C45-E5 inverse-ballistics can throw.

Coexists with the live dashboard stack (e0509_bringup, robot_bridge.py, server.py)
by grabbing full-resolution 1280x800 frames and YOLO detections from local
http://127.0.0.1:8090 while issuing robot/DRL commands directly over ROS 2.

Subcommands:
  scan-bin       Scan +Y poses for AprilTag 36h11, compute T_base_mouth & plan
  stage-a        Execute empty-hand WHIP-C45-E5 calibration swing & refine plan
  pick-and-throw Pick an isolated upright can, 3-way GRASP_VERIFY, throw, verify
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import http.client
import json
import math
import pathlib
import shutil
import sys
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2
import numpy as np

_THIS_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _THIS_DIR.parents[1]
if str(_THIS_DIR) not in sys.path:
    sys.path.insert(0, str(_THIS_DIR))
import common  # noqa: E402

ALLOWED_SERIAL = "341522302478"
BLOCKED_SERIAL = "313522301601"
DEFAULT_CAL_DIR = _REPO_ROOT / "cal" / "2026-12-21-handeye-341522302478"
DEFAULT_OUT_DIR = _REPO_ROOT / "records" / "bench" / "throw_bench"
DEFAULT_PIN_FILE = Path("/tmp/final-project-dashboard/pin.txt")
DEFAULT_SCAN_JSON = Path("/tmp/scan_y_result.json")
DEFAULT_SCAN_OVERLAY = Path("/tmp/scan_y_overlay.png")
DEFAULT_STAGE_A_JSON = Path("/tmp/stage_a_result.json")
DEFAULT_LANDING_CAM = "/dev/v4l/by-id/usb-Jieli_Technology_USB_Composite_Device-video-index0"

HOME_POSJ = [0.0, 0.0, 90.0, 0.0, 90.0, 0.0]
TRANS_HOME_TO_Y = [45.0, -10.0, 80.0, 0.0, 65.0, 45.0]
SCAN_Y_POSES: list[tuple[str, list[float]]] = [
    ("SCAN_Y_MID", [90.0, -15.0, 80.0, 0.0, 45.0, 90.0]),
    ("SCAN_Y_DOWN", [90.0, -15.0, 75.0, 0.0, 65.0, 90.0]),
    ("SCAN_Y_FWD_HIGH_R", [78.0, 5.0, 50.0, 0.0, 75.0, 90.0]),
    ("SCAN_Y_UP_C", [82.0, -10.0, 55.0, 0.0, 85.0, 90.0]),
    ("SCAN_Y_HIGH", [90.0, -25.0, 75.0, 0.0, 50.0, 90.0]),
    ("SCAN_Y_LEFT", [112.0, -15.0, 80.0, 0.0, 45.0, 90.0]),
    ("SCAN_Y_RIGHT", [68.0, -15.0, 80.0, 0.0, 45.0, 90.0]),
    ("SCAN_Y_DOWN_LEFT", [112.0, -15.0, 75.0, 0.0, 65.0, 90.0]),
    ("SCAN_Y_DOWN_RIGHT", [68.0, -15.0, 75.0, 0.0, 65.0, 90.0]),
    ("SCAN_Y_VERY_DOWN", [90.0, -10.0, 70.0, 0.0, 80.0, 90.0]),
]

DEFAULT_Z_TABLE_MM = -25.7
NOMINAL_CAN_HEIGHT_MM = 105.0
GRAVITY_MPS2 = 9.81
MAX_VEL_SCALE = 0.76
MIN_VEL_SCALE = 0.22
MAX_FLANGE_SPEED_MPS = 2.45
J1_SECTOR_BOUNDS = (40.0, 140.0)
BIN_MOUTH_SIZE_M = 0.250
GRASP_Z_MIN_MM = 140.0
GRASP_Z_MAX_MM = 260.0
VERIFY_FLANGE_XYZ_MM = (480.0, 0.0, 485.0)
OPEN_PULSE = 0
OPEN_BOOST_MA = 650
GRASP_TARGET_PULSE = 680
GRASP_CURRENT_MA = 280
READ_TIMEOUT_S = 0.5

# WHIP-C45-E5 reference trajectory sampled from overhand_stageB_live_20261224T072745Z.csv
# (vel_scale = 0.76, T_ref_76 = 0.950 s, P_START = [J1, -45, 45, 0, -95, 90], P_END = [J1, 5, 85, 0, -10, 90]).
WHIP_T_REF_76_S = 0.950
WHIP_U_GRID = np.array([
    0.0, 0.025, 0.05, 0.075, 0.1, 0.125, 0.15, 0.175, 0.2, 0.225,
    0.25, 0.275, 0.3, 0.325, 0.35, 0.375, 0.4, 0.425, 0.45, 0.475,
    0.5, 0.525, 0.55, 0.575, 0.6, 0.625, 0.65, 0.675, 0.7, 0.725,
    0.75, 0.775, 0.8, 0.825, 0.85, 0.875, 0.9, 0.925, 0.95, 0.975, 1.0,
], dtype=float)
WHIP_J5_GRID = np.array([
    -94.92, -94.75, -94.449, -93.985, -93.309, -92.433, -91.299, -89.908, -88.33, -86.312,
    -84.09, -81.643, -78.933, -75.981, -72.844, -69.485, -65.962, -62.411, -58.739, -55.066,
    -51.444, -47.871, -44.169, -40.593, -37.068, -33.703, -30.459, -27.434, -24.619, -22.034,
    -19.711, -17.664, -15.881, -14.388, -13.111, -12.078, -11.362, -10.793, -10.415, -10.182, -10.065,
], dtype=float)
WHIP_R_GRID = np.array([
    -0.5996, -0.5983, -0.5957, -0.5916, -0.5854, -0.577, -0.5657, -0.5512, -0.5327, -0.509,
    -0.4803, -0.4458, -0.4044, -0.3575, -0.3035, -0.2437, -0.1788, -0.1087, -0.0357, 0.0384,
    0.1134, 0.1873, 0.2607, 0.3315, 0.3965, 0.4553, 0.5084, 0.5546, 0.5936, 0.6269,
    0.6542, 0.6761, 0.6935, 0.7069, 0.7172, 0.7248, 0.7299, 0.7335, 0.7359, 0.7373, 0.7379,
], dtype=float)
WHIP_Z_GRID = np.array([
    0.8135, 0.8158, 0.8202, 0.827, 0.8368, 0.8496, 0.8658, 0.8852, 0.9079, 0.9342,
    0.9626, 0.9927, 1.024, 1.0542, 1.0829, 1.1084, 1.1295, 1.145, 1.1539, 1.1558,
    1.15, 1.1371, 1.1164, 1.0888, 1.0559, 1.0185, 0.9779, 0.9359, 0.8939, 0.8526,
    0.8135, 0.7777, 0.7455, 0.7177, 0.6939, 0.6748, 0.6606, 0.6502, 0.643, 0.6386, 0.6365,
], dtype=float)
WHIP_VY_GRID = np.array([
    0.037, 0.0808, 0.1379, 0.2142, 0.3069, 0.412, 0.5402, 0.6871, 0.8747, 1.1002,
    1.3404, 1.5813, 1.8465, 2.1179, 2.4045, 2.6657, 2.8414, 3.0165, 3.0849, 3.1897,
    3.1104, 3.0919, 3.042, 2.8672, 2.6121, 2.3481, 2.1083, 1.7901, 1.5153, 1.2671,
    1.0364, 0.8243, 0.6462, 0.4913, 0.377, 0.2653, 0.1809, 0.1229, 0.0771, 0.0428, 0.0192,
], dtype=float)
WHIP_VZ_GRID = np.array([
    0.0654, 0.1404, 0.2322, 0.3481, 0.4781, 0.6093, 0.7497, 0.8821, 1.0241, 1.158,
    1.2484, 1.2869, 1.2912, 1.2481, 1.1533, 0.9992, 0.7729, 0.5173, 0.2247, -0.0832,
    -0.3902, -0.7073, -1.0165, -1.2842, -1.4833, -1.6408, -1.763, -1.775, -1.7532, -1.6942,
    -1.5883, -1.4361, -1.2684, -1.0759, -0.9112, -0.6993, -0.5143, -0.3692, -0.2407, -0.1355, -0.0603,
], dtype=float)

# WHIP-LONG-Y reference profile: extends J2/J3/J5 to a longer, lower sweep with J6=-90 deg
# keeping the D455F outside the wrist fold (209 mm forearm clearance). COM offset = 165.6 mm
# fingertip + 22.5 mm can COM height.
LONG_MAX_VEL_SCALE = 0.88
LONG_MIN_VEL_SCALE = 0.45
LONG_T_REF_88_S = 1.12
LONG_COM_Z_OFFSET_M = 0.188
LONG_J2_START, LONG_J2_END = 20.0, 55.0
LONG_J3_START, LONG_J3_END = -60.0, 10.0
LONG_J5_START, LONG_J5_END = -120.0, 10.0
LONG_J6_DEG = -90.0
LONG_U_REL = 0.550
_WHIP_S_GRID = (WHIP_J5_GRID - (-95.0)) / 85.0
_WHIP_S_GRID[0] = 0.0
_WHIP_S_GRID[-1] = 1.0
WHIP_S_GRID = _WHIP_S_GRID

_LONG_POS_COM_CACHE: dict[tuple[float, float], np.ndarray] = {}
_LONG_POS_FL_CACHE: dict[float, np.ndarray] = {}
_LONG_VEL_CACHE: dict[tuple[float, float, float], tuple[np.ndarray, np.ndarray, float]] = {}


# ------------------------------------------------------------ Calibration & Transforms

def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fp:
        for chunk in iter(lambda: fp.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def load_verified_calibration(cal_dir: Path = DEFAULT_CAL_DIR) -> dict[str, Any]:
    sums_path = cal_dir / "SHA256SUMS"
    if not sums_path.is_file():
        raise RuntimeError(f"SHA256SUMS 없음: {sums_path}")
    expected: dict[str, str] = {}
    for line in sums_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        parts = line.split()
        if len(parts) >= 2:
            expected[parts[-1].lstrip("*")] = parts[0].lower()

    for name in ("camera.json", "T_ee_cam.json"):
        fpath = cal_dir / name
        if not fpath.is_file():
            raise RuntimeError(f"보정 파일 누락: {fpath}")
        if name not in expected:
            raise RuntimeError(f"SHA256SUMS에 {name} 항목 누락")
        actual = _sha256_file(fpath)
        if actual != expected[name]:
            raise RuntimeError(f"보정 파일 해시 불일치({name}): {actual} != {expected[name]}")

    cam = json.loads((cal_dir / "camera.json").read_text(encoding="utf-8"))
    he = json.loads((cal_dir / "T_ee_cam.json").read_text(encoding="utf-8"))
    for label, obj in (("camera.json", cam), ("T_ee_cam.json", he)):
        serial = str(obj.get("serial") or obj.get("camera_serial") or "")
        if serial == BLOCKED_SERIAL:
            raise RuntimeError(f"구 시리얼 {BLOCKED_SERIAL} 거부({label})")
        if serial != ALLOWED_SERIAL:
            raise RuntimeError(f"시리얼 불일치({label}): {serial} != {ALLOWED_SERIAL}")

    return {
        "cal_dir": str(cal_dir),
        "serial": ALLOWED_SERIAL,
        "width": int(cam["width"]),
        "height": int(cam["height"]),
        "K": np.array(cam["K"], dtype=np.float64),
        "dist": np.array(cam["dist"], dtype=np.float64),
        "T_ee_cam": np.array(he["matrix"], dtype=np.float64),
    }


def _rz(rad: float) -> np.ndarray:
    c, s = math.cos(rad), math.sin(rad)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)


def _ry(rad: float) -> np.ndarray:
    c, s = math.cos(rad), math.sin(rad)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=np.float64)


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
    p_fl, R_fl = common.fk_e0509(posj_deg, tcp_z_offset_m=0.0)
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = R_fl
    T[:3, 3] = p_fl
    return T


def rotation_angle_deg(R_a: np.ndarray, R_b: np.ndarray) -> float:
    tr = float(np.trace(R_a.T @ R_b))
    c = max(-1.0, min(1.0, 0.5 * (tr - 1.0)))
    return math.degrees(math.acos(c))


def check_posx_vs_fk(posx_mm_deg: list[float], posj_deg: list[float], max_pos_mm: float = 3.0, max_rot_deg: float = 1.0) -> tuple[float, float]:
    T_px = posx_to_T(posx_mm_deg)
    T_fk = posj_to_T_flange(posj_deg)
    pos_err_mm = float(np.linalg.norm(T_px[:3, 3] - T_fk[:3, 3]) * 1000.0)
    rot_err_deg = rotation_angle_deg(T_px[:3, :3], T_fk[:3, :3])
    if pos_err_mm > max_pos_mm or rot_err_deg > max_rot_deg:
        raise RuntimeError(f"posx vs FK 불일치: pos={pos_err_mm:.2f} mm, rot={rot_err_deg:.2f} deg")
    return pos_err_mm, rot_err_deg


def marker_to_mouth_T(dy_m: float = 0.120, dz_m: float = -0.125) -> np.ndarray:
    """Flat-mounted AprilTag marker -> bin mouth center transform (assets/markers/README.md).

    marker frame: (+X right, +Y up ^TOP, +Z out toward robot)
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


def _make_aruco_detector(dict_id: int, subpix: bool = True):
    adict = cv2.aruco.getPredefinedDictionary(dict_id)
    if hasattr(cv2.aruco, "ArucoDetector"):
        params = cv2.aruco.DetectorParameters()
        if subpix:
            params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
        return cv2.aruco.ArucoDetector(adict, params), None
    params = cv2.aruco.DetectorParameters_create()
    if subpix:
        params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    return adict, params


def _detect_raw_markers(gray: np.ndarray, dict_id: int, subpix: bool = True):
    det, params = _make_aruco_detector(dict_id, subpix=subpix)
    if params is None:
        return det.detectMarkers(gray)
    return cv2.aruco.detectMarkers(gray, det, parameters=params)


def detect_apriltag_36h11(
    gray: np.ndarray,
    K: np.ndarray,
    dist: np.ndarray,
    tag_size_m: float = 0.160,
) -> list[dict[str, Any]]:
    h, w = gray.shape[:2]
    corners, ids, _ = _detect_raw_markers(gray, cv2.aruco.DICT_APRILTAG_36H11, subpix=True)
    if ids is None or len(ids) == 0:
        return []
    half = float(tag_size_m) / 2.0
    obj_pts = np.array(
        [[-half, half, 0.0], [half, half, 0.0], [half, -half, 0.0], [-half, -half, 0.0]],
        dtype=np.float64,
    )
    out: list[dict[str, Any]] = []
    for c, mid in zip(corners, ids.ravel()):
        pts_raw = c[0].astype(np.float64)
        # Official AprilTag 36h11 orientation requires [2, 3, 0, 1] reorder for OpenCV.
        pts_pnp = pts_raw[[2, 3, 0, 1]]
        ok, rvec, tvec = cv2.solvePnP(obj_pts, pts_pnp, K, dist, flags=cv2.SOLVEPNP_IPPE_SQUARE)
        if not ok:
            continue
        if hasattr(cv2, "solvePnPRefineLM"):
            try:
                rvec, tvec = cv2.solvePnPRefineLM(obj_pts, pts_pnp, K, dist, rvec, tvec)
            except cv2.error:
                pass
        R_cm, _ = cv2.Rodrigues(rvec)
        T_cm = np.eye(4, dtype=np.float64)
        T_cm[:3, :3] = R_cm
        T_cm[:3, 3] = tvec.ravel()
        proj, _ = cv2.projectPoints(obj_pts, rvec, tvec, K, dist)
        reproj_px = float(np.mean(np.linalg.norm(proj.reshape(-1, 2) - pts_pnp, axis=1)))
        edges = [float(np.linalg.norm(pts_pnp[(k + 1) % 4] - pts_pnp[k])) for k in range(4)]
        margins = [
            float(np.min(pts_pnp[:, 0])),
            float(np.min(pts_pnp[:, 1])),
            float(w - 1 - np.max(pts_pnp[:, 0])),
            float(h - 1 - np.max(pts_pnp[:, 1])),
        ]
        out.append(
            {
                "id": int(mid),
                "corners_raw": pts_raw.tolist(),
                "corners_canonical": pts_pnp.tolist(),
                "T_cam_marker": T_cm,
                "rvec": rvec.ravel().tolist(),
                "tvec": tvec.ravel().tolist(),
                "distance_m": float(np.linalg.norm(tvec)),
                "reproj_px": reproj_px,
                "min_edge_px": min(edges),
                "min_margin_px": min(margins),
            }
        )
    return out


def detect_aruco_diag(gray: np.ndarray) -> list[int]:
    _, ids, _ = _detect_raw_markers(gray, cv2.aruco.DICT_4X4_50, subpix=False)
    if ids is None:
        return []
    return [int(x) for x in ids.ravel().tolist()]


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


def _pixel_ray_base(u: float, v: float, K: np.ndarray, dist: np.ndarray, T_base_cam: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    pt = np.array([[[float(u), float(v)]]], dtype=np.float64)
    und = cv2.undistortPoints(pt, K, dist)[0, 0]
    ray_cam = np.array([und[0], und[1], 1.0], dtype=np.float64)
    ray_cam /= np.linalg.norm(ray_cam)
    ray_base = T_base_cam[:3, :3] @ ray_cam
    return T_base_cam[:3, 3].copy(), ray_base


def project_pixel_to_z(u: float, v: float, z_plane_m: float, K: np.ndarray, dist: np.ndarray, T_base_cam: np.ndarray) -> np.ndarray:
    orig, ray = _pixel_ray_base(u, v, K, dist, T_base_cam)
    if abs(ray[2]) < 1e-6:
        raise RuntimeError("시선이 수평면과 평행합니다.")
    t = (float(z_plane_m) - orig[2]) / ray[2]
    return orig + t * ray


def triangulate_rays(o1: np.ndarray, d1: np.ndarray, o2: np.ndarray, d2: np.ndarray) -> tuple[np.ndarray, float]:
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


def clamp_grasp_z_flange_mm(z_top_mm: float, offset_mm: float = 130.0) -> float:
    return float(max(GRASP_Z_MIN_MM, min(GRASP_Z_MAX_MM, float(z_top_mm) + float(offset_mm))))


# ------------------------------------------------------------ 2nd-order Drag ODE & WHIP-C45-E5 Planner

def simulate_flight(
    v0: float,
    theta_rad: float,
    k_drag: float,
    d_target: float,
    z0: float = 0.0,
    dt: float = 0.0005,
    t_max: float = 3.0,
) -> tuple[float | None, float | None, float | None]:
    """Integrate 2D quadratic-drag flight (RK4) and interpolate state at x = d_target."""
    if d_target <= 0.0 or v0 <= 0.0:
        return None, None, None
    x, z = 0.0, float(z0)
    vx = float(v0) * math.cos(theta_rad)
    vz = float(v0) * math.sin(theta_rad)
    if vx <= 1e-6:
        return None, None, None
    k = float(k_drag)
    t = 0.0
    steps = int(t_max / dt)
    for _ in range(steps):
        sp1 = math.hypot(vx, vz)
        ax1, az1 = -k * sp1 * vx, -GRAVITY_MPS2 - k * sp1 * vz
        vx2, vz2 = vx + 0.5 * dt * ax1, vz + 0.5 * dt * az1
        sp2 = math.hypot(vx2, vz2)
        ax2, az2 = -k * sp2 * vx2, -GRAVITY_MPS2 - k * sp2 * vz2
        vx3, vz3 = vx + 0.5 * dt * ax2, vz + 0.5 * dt * az2
        sp3 = math.hypot(vx3, vz3)
        ax3, az3 = -k * sp3 * vx3, -GRAVITY_MPS2 - k * sp3 * vz3
        vx4, vz4 = vx + dt * ax3, vz + dt * az3
        sp4 = math.hypot(vx4, vz4)
        ax4, az4 = -k * sp4 * vx4, -GRAVITY_MPS2 - k * sp4 * vz4

        nx = x + (dt / 6.0) * (vx + 2.0 * vx2 + 2.0 * vx3 + vx4)
        nz = z + (dt / 6.0) * (vz + 2.0 * vz2 + 2.0 * vz3 + vz4)
        nvx = vx + (dt / 6.0) * (ax1 + 2.0 * ax2 + 2.0 * ax3 + ax4)
        nvz = vz + (dt / 6.0) * (az1 + 2.0 * az2 + 2.0 * az3 + az4)
        if x < d_target <= nx:
            alpha = (d_target - x) / (nx - x)
            return z + alpha * (nz - z), vz + alpha * (nvz - vz), t + alpha * dt
        x, z, vx, vz, t = nx, nz, nvx, nvz, t + dt
    return None, None, None


def simulate_landing_r(
    r0: float,
    z0: float,
    v0: float,
    theta_rad: float,
    k_drag: float,
    z_target: float,
    dt: float = 0.0005,
    t_max: float = 3.0,
) -> tuple[float | None, float | None, float | None]:
    """Forward integrate from (r0, z0) until descending crossing at z = z_target."""
    r, z = float(r0), float(z0)
    vr = float(v0) * math.cos(theta_rad)
    vz = float(v0) * math.sin(theta_rad)
    k = float(k_drag)
    t = 0.0
    steps = int(t_max / dt)
    for _ in range(steps):
        sp1 = math.hypot(vr, vz)
        ar1, az1 = -k * sp1 * vr, -GRAVITY_MPS2 - k * sp1 * vz
        vr2, vz2 = vr + 0.5 * dt * ar1, vz + 0.5 * dt * az1
        sp2 = math.hypot(vr2, vz2)
        ar2, az2 = -k * sp2 * vr2, -GRAVITY_MPS2 - k * sp2 * vz2
        vr3, vz3 = vr + 0.5 * dt * ar2, vz + 0.5 * dt * az2
        sp3 = math.hypot(vr3, vz3)
        ar3, az3 = -k * sp3 * vr3, -GRAVITY_MPS2 - k * sp3 * vz3
        vr4, vz4 = vr + dt * ar3, vz + dt * az3
        sp4 = math.hypot(vr4, vz4)
        ar4, az4 = -k * sp4 * vr4, -GRAVITY_MPS2 - k * sp4 * vz4

        nr = r + (dt / 6.0) * (vr + 2.0 * vr2 + 2.0 * vr3 + vr4)
        nz = z + (dt / 6.0) * (vz + 2.0 * vz2 + 2.0 * vz3 + vz4)
        nvr = vr + (dt / 6.0) * (ar1 + 2.0 * ar2 + 2.0 * ar3 + ar4)
        nvz = vz + (dt / 6.0) * (az1 + 2.0 * az2 + 2.0 * az3 + az4)
        if z >= z_target > nz and nvz < 0.0:
            alpha = (z - z_target) / (z - nz)
            return r + alpha * (nr - r), nvz, t + alpha * dt
        r, z, vr, vz, t = nr, nz, nvr, nvz, t + dt
    return None, None, None


def solve_v0_for_target(
    d_target: float,
    h_drop: float,
    theta_deg: float,
    k_drag: float = 0.15,
    dt: float = 0.0005,
) -> tuple[float | None, float | None, float | None, str]:
    """Bisection solve for launch speed v0 crossing (d_target, -h_drop) while descending."""
    if d_target < 0.10:
        return None, None, None, "d_too_small"
    th = math.radians(float(theta_deg))
    z_tgt = -float(h_drop)
    z_hi, vz_hi, _ = simulate_flight(8.0, th, k_drag, d_target, dt=dt)
    if z_hi is None or z_hi < z_tgt:
        return None, None, None, "unreachable"
    lo, hi = 0.05, 8.0
    for _ in range(45):
        mid = 0.5 * (lo + hi)
        z_d, _, _ = simulate_flight(mid, th, k_drag, d_target, dt=dt)
        if z_d is None or z_d < z_tgt:
            lo = mid
        else:
            hi = mid
    v0 = 0.5 * (lo + hi)
    z_d, vz_d, t_d = simulate_flight(v0, th, k_drag, d_target, dt=dt)
    if z_d is None or abs(z_d - z_tgt) > 0.005:
        return None, None, None, "no_convergence"
    if vz_d is None or vz_d >= 0.0:
        return None, None, None, "ascending_crossing"
    return v0, vz_d, t_d, "ok"


def _whip_state_at_u(u: float, vel_scale: float, T_ref_76: float = WHIP_T_REF_76_S, v_gain: float = 1.0) -> dict[str, float]:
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


def _whip_vel_acc_for_scale(vel_scale: float) -> tuple[list[float], list[float]]:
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
    if profile == "long":
        return {
            "p_mid_trans": [round(0.5 * j1, 3), -5.0, 30.0, 0.0, 10.0, -45.0],
            "p_pre_start": [round(j1, 3), 10.0, -30.0, 0.0, -80.0, -90.0],
            "p_start": [round(j1, 3), 20.0, -60.0, 0.0, -120.0, -90.0],
            "p_end": [round(j1, 3), 55.0, 10.0, 0.0, 10.0, -90.0],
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


def _long_state_at_u(
    u: float,
    vel_scale: float,
    T_ref_88: float = LONG_T_REF_88_S,
    v_gain: float = 1.0,
    com_z_offset_m: float = LONG_COM_Z_OFFSET_M,
) -> dict[str, float]:
    uc = float(np.clip(u, 0.0, 1.0))
    T_s = float(T_ref_88) * (LONG_MAX_VEL_SCALE / float(vel_scale))
    vkey = (float(T_s), float(v_gain), float(com_z_offset_m))
    cached = _LONG_VEL_CACHE.get(vkey)
    if cached is None:
        pkey = (float(com_z_offset_m), 0.0)
        pos_com = _LONG_POS_COM_CACHE.get(pkey)
        if pos_com is None:
            pos_com = np.array(
                [
                    common.fk_e0509([0.0, LONG_J2_START + s * (LONG_J2_END - LONG_J2_START), LONG_J3_START + s * (LONG_J3_END - LONG_J3_START), 0.0, LONG_J5_START + s * (LONG_J5_END - LONG_J5_START), LONG_J6_DEG], tcp_z_offset_m=float(com_z_offset_m))[0]
                    for s in WHIP_S_GRID
                ],
                dtype=float,
            )
            _LONG_POS_COM_CACHE[pkey] = pos_com
        pos_fl = _LONG_POS_FL_CACHE.get(0.0)
        if pos_fl is None:
            pos_fl = np.array(
                [
                    common.fk_e0509([0.0, LONG_J2_START + s * (LONG_J2_END - LONG_J2_START), LONG_J3_START + s * (LONG_J3_END - LONG_J3_START), 0.0, LONG_J5_START + s * (LONG_J5_END - LONG_J5_START), LONG_J6_DEG], tcp_z_offset_m=0.0)[0]
                    for s in WHIP_S_GRID
                ],
                dtype=float,
            )
            _LONG_POS_FL_CACHE[0.0] = pos_fl
        vel_com = np.gradient(pos_com, WHIP_U_GRID * T_s, axis=0) * float(v_gain)
        vel_fl = np.gradient(pos_fl, WHIP_U_GRID * T_s, axis=0)
        v_fl_peak = float(np.max(np.linalg.norm(vel_fl, axis=1)))
        cached = (vel_com, pos_com, v_fl_peak)
        _LONG_VEL_CACHE[vkey] = cached
    vel_com, pos_com, v_fl_peak = cached
    r_m = float(np.interp(uc, WHIP_U_GRID, pos_com[:, 0]))
    z_m = float(np.interp(uc, WHIP_U_GRID, pos_com[:, 2]))
    vr = float(np.interp(uc, WHIP_U_GRID, vel_com[:, 0]))
    vz = float(np.interp(uc, WHIP_U_GRID, vel_com[:, 2]))
    v_mag = math.hypot(vr, vz)
    elev_deg = math.degrees(math.atan2(vz, vr)) if v_mag > 1e-6 else 0.0
    j5 = float(LONG_J5_START + float(np.interp(uc, WHIP_U_GRID, WHIP_S_GRID)) * (LONG_J5_END - LONG_J5_START))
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


def _long_vel_acc_for_scale(vel_scale: float) -> tuple[list[float], list[float]]:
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


def plan_whip_long_throw(
    g_xyz_m: list[float] | tuple[float, float, float] | np.ndarray,
    k_drag: float = 0.18,
    tau_lead_s: float = 0.305,
    vel_scale_min: float = LONG_MIN_VEL_SCALE,
    vel_scale_max: float = LONG_MAX_VEL_SCALE,
    j1_bounds: tuple[float, float] = J1_SECTOR_BOUNDS,
    T_ref_88: float = LONG_T_REF_88_S,
    v_gain: float = 1.0,
    com_z_offset_m: float = LONG_COM_Z_OFFSET_M,
    v_eff: float = 1.0,
) -> dict[str, Any]:
    gx, gy, gz = [float(v) for v in g_xyz_m]
    R_bin = math.hypot(gx, gy)
    j1_throw = math.degrees(math.atan2(gy, gx))
    base_info = {
        "g_xyz_m": [round(gx, 4), round(gy, 4), round(gz, 4)],
        "R_bin_m": round(R_bin, 4),
        "j1_throw_deg": round(j1_throw, 3),
        "k_drag": float(k_drag),
        "tau_lead_s": float(tau_lead_s),
        "profile": "long",
        "com_z_offset_m": float(com_z_offset_m),
        "v_eff": float(v_eff),
    }
    infeasible = {**base_info, "feasible": False, "reason": "NO_FEASIBLE_PLAN"}

    if not (j1_bounds[0] <= j1_throw <= j1_bounds[1]):
        return {**infeasible, "detail": f"J1={j1_throw:.1f} deg outside {j1_bounds}"}
    if R_bin < 0.32:
        return {**infeasible, "detail": f"R_bin={R_bin:.3f} m < 0.32 m"}

    u_rel = LONG_U_REL

    def _land_at(s: float) -> tuple[dict[str, float], float | None, float | None, float | None]:
        st = _long_state_at_u(u_rel, s, T_ref_88=T_ref_88, v_gain=v_gain, com_z_offset_m=com_z_offset_m)
        r_pred, vz_pred, tf_pred = simulate_landing_r(
            st["r_m"], st["z_m"], st["v_mps"] * float(v_eff), math.radians(st["elev_deg"]), k_drag, gz
        )
        return st, r_pred, vz_pred, tf_pred

    st_hi, r_hi, _, _ = _land_at(vel_scale_max)
    if r_hi is None or r_hi < R_bin - 0.005:
        return {**infeasible, "detail": f"R_bin={R_bin:.3f} m exceeds max-range plan (best {r_hi})"}
    st_lo, r_lo, _, _ = _land_at(vel_scale_min)
    if r_lo is None or r_lo > R_bin + 0.005:
        return {**infeasible, "detail": f"R_bin={R_bin:.3f} m below min-range plan (nearest {r_lo})"}

    lo, hi = float(vel_scale_min), float(vel_scale_max)
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        _, r_mid, _, _ = _land_at(mid)
        if r_mid is not None and r_mid < R_bin:
            lo = mid
        else:
            hi = mid
    vs = 0.5 * (lo + hi)
    st, r_pred, vz_pred, tf_pred = _land_at(vs)
    if r_pred is None or abs(r_pred - R_bin) > 0.005:
        return {**infeasible, "detail": f"bisection failed at R_bin={R_bin:.3f} m (pred={r_pred})"}
    if st["v_fl_peak_mps"] > 2.38:
        return {**infeasible, "detail": f"flange speed {st['v_fl_peak_mps']:.3f} m/s > 2.38 m/s"}
    u_fire = (st["dt_s"] - float(tau_lead_s)) / st["T_s"]
    if u_fire < 0.04:
        return {**infeasible, "detail": f"u_fire={u_fire:.3f} < 0.04"}
    trig_j5 = LONG_J5_START + float(np.interp(u_fire, WHIP_U_GRID, WHIP_S_GRID)) * (LONG_J5_END - LONG_J5_START)
    if not (-119.5 <= trig_j5 <= -20.0):
        return {**infeasible, "detail": f"trig_j5_deg={trig_j5:.2f} out of range"}

    vel_dps, acc_dps2 = _long_vel_acc_for_scale(vs)
    wps = build_whip_waypoints(j1_throw, profile="long")
    common.validate_waypoints_deg(list(wps.values()))

    return {
        **base_info,
        "feasible": True,
        "reason": "OK",
        "mode": "long_y",
        "vel_scale": round(vs, 4),
        "vel_dps": vel_dps,
        "acc_dps2": acc_dps2,
        "u_rel": round(u_rel, 4),
        "u_fire": round(u_fire, 4),
        "T_est_s": round(st["T_s"], 4),
        "trig_j5_deg": round(trig_j5, 2),
        "rel_r_m": round(st["r_m"], 4),
        "rel_z_m": round(st["z_m"], 4),
        "rel_v_mps": round(st["v_mps"], 3),
        "rel_elev_deg": round(st["elev_deg"], 2),
        "pred_R_land_m": round(r_pred, 4),
        "pred_err_mm": round((r_pred - R_bin) * 1000.0, 1),
        "pred_vz_land_mps": round(vz_pred, 3),
        "flight_time_s": round(tf_pred, 4),
        "waypoints": wps,
        "v_flange_est_mps": round(float(st["v_fl_peak_mps"]), 3),
        "T_ref_88_s": round(float(T_ref_88), 4),
        "v_gain": round(float(v_gain), 4),
    }


def plan_whip_throw(
    g_xyz_m: list[float] | tuple[float, float, float] | np.ndarray,
    k_drag: float = 0.18,
    tau_lead_s: float = 0.305,
    vel_scale_min: float = MIN_VEL_SCALE,
    vel_scale_max: float = MAX_VEL_SCALE,
    j1_bounds: tuple[float, float] = J1_SECTOR_BOUNDS,
    T_ref_76: float = WHIP_T_REF_76_S,
    v_gain: float = 1.0,
    profile: str = "auto",
    com_z_offset_m: float = LONG_COM_Z_OFFSET_M,
    v_eff: float = 1.0,
) -> dict[str, Any]:
    if profile not in ("auto", "c45", "long"):
        raise ValueError(f"지원하지 않는 profile: {profile!r}")
    if profile == "long":
        return plan_whip_long_throw(
            g_xyz_m, k_drag=k_drag, tau_lead_s=tau_lead_s,
            j1_bounds=j1_bounds, v_gain=v_gain, com_z_offset_m=com_z_offset_m,
            v_eff=v_eff,
        )
    c45 = _plan_whip_throw_c45(
        g_xyz_m, k_drag=k_drag, tau_lead_s=tau_lead_s,
        vel_scale_min=vel_scale_min, vel_scale_max=vel_scale_max,
        j1_bounds=j1_bounds, T_ref_76=T_ref_76, v_gain=v_gain, v_eff=v_eff,
    )
    if c45.get("feasible") or profile == "c45":
        return c45
    return plan_whip_long_throw(
        g_xyz_m, k_drag=k_drag, tau_lead_s=tau_lead_s,
        j1_bounds=j1_bounds, v_gain=v_gain, com_z_offset_m=com_z_offset_m,
        v_eff=v_eff,
    )


def _plan_whip_throw_c45(
    g_xyz_m: list[float] | tuple[float, float, float] | np.ndarray,
    k_drag: float = 0.18,
    tau_lead_s: float = 0.305,
    vel_scale_min: float = MIN_VEL_SCALE,
    vel_scale_max: float = MAX_VEL_SCALE,
    j1_bounds: tuple[float, float] = J1_SECTOR_BOUNDS,
    T_ref_76: float = WHIP_T_REF_76_S,
    v_gain: float = 1.0,
    v_eff: float = 1.0,
) -> dict[str, Any]:
    gx, gy, gz = [float(v) for v in g_xyz_m]
    R_bin = math.hypot(gx, gy)
    j1_throw = math.degrees(math.atan2(gy, gx))
    base_info = {
        "g_xyz_m": [round(gx, 4), round(gy, 4), round(gz, 4)],
        "R_bin_m": round(R_bin, 4),
        "j1_throw_deg": round(j1_throw, 3),
        "k_drag": float(k_drag),
        "tau_lead_s": float(tau_lead_s),
        "v_eff": float(v_eff),
    }

    if not (j1_bounds[0] <= j1_throw <= j1_bounds[1]):
        return {**base_info, "feasible": False, "reason": "NO_FEASIBLE_PLAN", "detail": f"J1={j1_throw:.1f} deg outside {j1_bounds}"}
    if R_bin < 0.32:
        return {**base_info, "feasible": False, "reason": "NO_FEASIBLE_PLAN", "detail": f"R_bin={R_bin:.3f} m < 0.32 m"}

    # Step 1: nominal apex release u_rel = 0.453 (elev ~ +3.5 deg)
    u_nom = 0.453
    st_nom = _whip_state_at_u(u_nom, MAX_VEL_SCALE, T_ref_76=T_ref_76, v_gain=v_gain)
    d_nom = R_bin - st_nom["r_m"]
    h_nom = st_nom["z_m"] - gz
    v0_req, vz_land, t_flight, status = solve_v0_for_target(d_nom, h_nom, st_nom["elev_deg"], k_drag=k_drag)

    chosen: dict[str, Any] | None = None
    if status == "ok" and v0_req is not None:
        vs = MAX_VEL_SCALE * ((v0_req / float(v_eff)) / st_nom["v_mps"])
        if vel_scale_min <= vs <= vel_scale_max:
            st_rel = _whip_state_at_u(u_nom, vs, T_ref_76=T_ref_76, v_gain=v_gain)
            u_fire = (st_rel["dt_s"] - tau_lead_s) / st_rel["T_s"]
            if u_fire >= 0.04:
                j5_trig = float(np.interp(u_fire, WHIP_U_GRID, WHIP_J5_GRID))
                if -94.7 <= j5_trig <= -45.0:
                    r_pred, vz_pred, tf_pred = simulate_landing_r(
                        st_rel["r_m"], st_rel["z_m"], st_rel["v_mps"] * float(v_eff), math.radians(st_rel["elev_deg"]), k_drag, gz
                    )
                    if r_pred is not None:
                        chosen = {
                            "mode": "nominal_apex",
                            "vel_scale": vs,
                            "u_rel": u_nom,
                            "u_fire": u_fire,
                            "trig_j5_deg": j5_trig,
                            "rel_state": st_rel,
                            "pred_R_land_m": r_pred,
                            "pred_vz_land_mps": vz_pred,
                            "flight_time_s": tf_pred,
                        }
        elif vs < vel_scale_min:
            return {**base_info, "feasible": False, "reason": "NO_FEASIBLE_PLAN", "detail": f"required vel_scale={vs:.3f} < {vel_scale_min}"}

    # Step 2: if nominal apex exceeds vel_scale_max, search earlier loft phases at vel_scale_max
    if chosen is None and (status != "ok" or (v0_req is not None and MAX_VEL_SCALE * ((v0_req / float(v_eff)) / st_nom["v_mps"]) > vel_scale_max)):
        T_max = float(T_ref_76)
        best_cand = None
        for u_cand in np.arange(0.525, 0.369, -0.005):
            st_c = _whip_state_at_u(float(u_cand), vel_scale_max, T_ref_76=T_ref_76, v_gain=v_gain)
            u_fire = (st_c["dt_s"] - tau_lead_s) / T_max
            if u_fire < 0.04:
                continue
            r_pred, vz_pred, tf_pred = simulate_landing_r(
                st_c["r_m"], st_c["z_m"], st_c["v_mps"] * float(v_eff), math.radians(st_c["elev_deg"]), k_drag, gz
            )
            if r_pred is None:
                continue
            err = abs(r_pred - R_bin)
            j5_trig = float(np.interp(u_fire, WHIP_U_GRID, WHIP_J5_GRID))
            if -94.7 <= j5_trig <= -45.0:
                if best_cand is None or err < best_cand["err"]:
                    best_cand = {
                        "err": err,
                        "mode": "loft_76pct",
                        "vel_scale": vel_scale_max,
                        "u_rel": float(u_cand),
                        "u_fire": u_fire,
                        "trig_j5_deg": j5_trig,
                        "rel_state": st_c,
                        "pred_R_land_m": r_pred,
                        "pred_vz_land_mps": vz_pred,
                        "flight_time_s": tf_pred,
                    }
        if best_cand is not None and best_cand["err"] <= 0.020:
            chosen = {k: v for k, v in best_cand.items() if k != "err"}

    if chosen is None:
        return {
            **base_info,
            "feasible": False,
            "reason": "NO_FEASIBLE_PLAN",
            "detail": f"target R={R_bin:.3f}m, gz={gz:.3f}m unreachable within vel_scale<={vel_scale_max:.2f}",
        }

    vs_clamped = float(min(vel_scale_max, chosen["vel_scale"]))
    vel_dps, acc_dps2 = _whip_vel_acc_for_scale(vs_clamped)
    wps = build_whip_waypoints(j1_throw)
    common.validate_waypoints_deg(list(wps.values()))

    return {
        **base_info,
        "feasible": True,
        "reason": "OK",
        "mode": chosen["mode"],
        "profile": "c45",
        "com_z_offset_m": common.DEFAULT_TCP_Z_OFFSET_M,
        "vel_scale": round(vs_clamped, 4),
        "vel_dps": vel_dps,
        "acc_dps2": acc_dps2,
        "u_rel": round(chosen["u_rel"], 4),
        "u_fire": round(chosen["u_fire"], 4),
        "T_est_s": round(chosen["rel_state"]["T_s"], 4),
        "trig_j5_deg": round(chosen["trig_j5_deg"], 2),
        "rel_r_m": round(chosen["rel_state"]["r_m"], 4),
        "rel_z_m": round(chosen["rel_state"]["z_m"], 4),
        "rel_v_mps": round(chosen["rel_state"]["v_mps"], 3),
        "rel_elev_deg": round(chosen["rel_state"]["elev_deg"], 2),
        "pred_R_land_m": round(chosen["pred_R_land_m"], 4),
        "pred_err_mm": round((chosen["pred_R_land_m"] - R_bin) * 1000.0, 1),
        "pred_vz_land_mps": round(chosen["pred_vz_land_mps"], 3),
        "flight_time_s": round(chosen["flight_time_s"], 4),
        "waypoints": wps,
        "v_flange_est_mps": round(2.43 * (vs_clamped / MAX_VEL_SCALE), 3),
        "T_ref_76_s": round(float(T_ref_76), 4),
        "v_gain": round(float(v_gain), 4),
    }


def analyze_whip_csv_run(
    times_s: list[float],
    posj_list: list[list[float]],
    trig_j5_cmd_deg: float,
    q_fire_j5_drl: int | None,
    tcp_z_offset_m: float = common.DEFAULT_TCP_Z_OFFSET_M,
) -> dict[str, Any]:
    ts = np.asarray(times_s, dtype=float)
    qs = np.asarray(posj_list, dtype=float)
    q0 = qs[0]
    q_end = qs[-1]
    idx0 = next((i for i in range(len(ts)) if np.max(np.abs(qs[i] - q0)) > 0.05), 0)
    idx1 = next((i for i in range(idx0, len(ts)) if np.max(np.abs(qs[i] - q_end)) < 0.15), len(ts) - 1)
    t_onset = float(ts[idx0])
    T_move = float(ts[idx1] - ts[idx0])

    pos_tcp = np.array([common.fk_e0509(q, tcp_z_offset_m)[0] for q in qs], dtype=float)
    pos_fl = np.array([common.fk_e0509(q, 0.0)[0] for q in qs], dtype=float)
    vel_tcp = np.gradient(pos_tcp, ts, axis=0)
    vel_fl = np.gradient(pos_fl, ts, axis=0)
    v_fl_peak = float(np.max(np.linalg.norm(vel_fl, axis=1)))
    v_tcp_peak = float(np.max(np.linalg.norm(vel_tcp, axis=1)))

    # Radial direction from J1 at onset
    j1_rad = math.radians(float(np.median(qs[idx0:idx1+1, 0])))
    r_hat = np.array([math.cos(j1_rad), math.sin(j1_rad), 0.0], dtype=float)

    # Smoothed velocity for release interpolation
    k5 = np.ones(5) / 5.0
    pad = np.pad(pos_tcp, ((2, 2), (0, 0)), mode="edge")
    pos_s = sum(pad[k:k + len(pos_tcp)] for k in range(5)) / 5.0
    vel_s = np.gradient(pos_s, ts, axis=0)
    r_arr = pos_s @ r_hat
    z_arr = pos_s[:, 2]
    vr_arr = vel_s @ r_hat
    vz_arr = vel_s[:, 2]

    idx_cmd = next((i for i in range(idx0, len(ts)) if qs[i, 4] >= float(trig_j5_cmd_deg)), None)
    dt_j5_cmd = None if idx_cmd is None else float(ts[idx_cmd] - t_onset)
    dt_j5_drl = None
    if q_fire_j5_drl is not None:
        idx_drl = next((i for i in range(idx0, len(ts)) if qs[i, 4] >= float(q_fire_j5_drl)), None)
        if idx_drl is not None:
            dt_j5_drl = float(ts[idx_drl] - t_onset)

    return {
        "t_onset_s": t_onset,
        "T_move_s": T_move,
        "v_flange_peak_mps": v_fl_peak,
        "v_tcp_peak_mps": v_tcp_peak,
        "dt_j5_cmd_s": dt_j5_cmd,
        "dt_j5_drl_s": dt_j5_drl,
        "drl_lag_s": (dt_j5_drl - dt_j5_cmd) if (dt_j5_drl is not None and dt_j5_cmd is not None) else 0.050,
        "ts": ts,
        "qs": qs,
        "r_arr": r_arr,
        "z_arr": z_arr,
        "vr_arr": vr_arr,
        "vz_arr": vz_arr,
    }


def refine_plan_from_stage_a(
    plan: dict[str, Any],
    stage_a_times: list[float],
    stage_a_posj: list[list[float]],
    q_fire_j5_drl: int | None,
    g_xyz_m: list[float] | tuple[float, float, float] | np.ndarray,
    k_drag: float = 0.18,
    tau_gripper_s: float = 0.255,
    v_eff: float = 1.0,
) -> dict[str, Any]:
    """Use measured Stage A 100 Hz motion & DRL trigger lag to refine Stage B plan."""
    prof = str(plan.get("profile") or "c45")
    offset_m = float(plan.get("com_z_offset_m", LONG_COM_Z_OFFSET_M if prof == "long" else common.DEFAULT_TCP_Z_OFFSET_M))
    ana = analyze_whip_csv_run(
        stage_a_times, stage_a_posj, float(plan["trig_j5_deg"]), q_fire_j5_drl, tcp_z_offset_m=offset_m
    )
    vs_a = float(plan["vel_scale"])
    if prof == "long":
        T_ref_meas = ana["T_move_s"] * (vs_a / LONG_MAX_VEL_SCALE)
    else:
        T_ref_meas = ana["T_move_s"] * (vs_a / MAX_VEL_SCALE)
    dt_drl = ana["dt_j5_drl_s"] if ana["dt_j5_drl_s"] is not None else (ana["dt_j5_cmd_s"] or 0.15)
    t_rel_actual = ana["t_onset_s"] + dt_drl + float(tau_gripper_s)

    r_act = float(np.interp(t_rel_actual, ana["ts"], ana["r_arr"]))
    z_act = float(np.interp(t_rel_actual, ana["ts"], ana["z_arr"]))
    vr_act = float(np.interp(t_rel_actual, ana["ts"], ana["vr_arr"]))
    vz_act = float(np.interp(t_rel_actual, ana["ts"], ana["vz_arr"]))
    v_act = math.hypot(vr_act, vz_act)
    elev_act = math.degrees(math.atan2(vz_act, vr_act)) if v_act > 1e-6 else 0.0

    gx, gy, gz = [float(v) for v in g_xyz_m]
    R_bin = math.hypot(gx, gy)
    r_land_a, _, _ = simulate_landing_r(r_act, z_act, v_act * float(v_eff), math.radians(elev_act), k_drag, gz)

    # Measure empirical speed ratio vs embedded reference curve at the same normalized phase.
    u_act = (t_rel_actual - ana["t_onset_s"]) / max(ana["T_move_s"], 0.1)
    drl_lag_eff = float(np.clip(ana["drl_lag_s"], 0.0, 0.15))
    tau_lead_eff = drl_lag_eff + float(tau_gripper_s)

    if prof == "long":
        ref_at_u = _long_state_at_u(
            u_act, vs_a, T_ref_88=LONG_T_REF_88_S, v_gain=1.0, com_z_offset_m=offset_m
        )
        v_gain_meas = float(np.clip(v_act / max(ref_at_u["v_mps"], 0.1), 0.75, 1.30))
        refined = plan_whip_long_throw(
            g_xyz_m,
            k_drag=k_drag,
            tau_lead_s=tau_lead_eff,
            T_ref_88=T_ref_meas,
            v_gain=v_gain_meas,
            com_z_offset_m=offset_m,
            v_eff=v_eff,
        )
        if refined.get("feasible") and float(refined.get("v_flange_est_mps", 0.0)) >= 2.40:
            vs_lim = float(refined["vel_scale"]) * (2.39 / float(refined["v_flange_est_mps"]))
            refined = plan_whip_long_throw(
                g_xyz_m,
                k_drag=k_drag,
                tau_lead_s=tau_lead_eff,
                vel_scale_max=max(LONG_MIN_VEL_SCALE, min(LONG_MAX_VEL_SCALE, vs_lim)),
                T_ref_88=T_ref_meas,
                v_gain=v_gain_meas,
                com_z_offset_m=offset_m,
                v_eff=v_eff,
            )
    else:
        ref_at_u = _whip_state_at_u(u_act, vs_a, T_ref_76=WHIP_T_REF_76_S, v_gain=1.0)
        v_gain_meas = float(np.clip(v_act / max(ref_at_u["v_mps"], 0.1), 0.75, 1.30))
        refined = plan_whip_throw(
            g_xyz_m,
            k_drag=k_drag,
            tau_lead_s=tau_lead_eff,
            T_ref_76=T_ref_meas,
            v_gain=v_gain_meas,
            v_eff=v_eff,
        )
    refined["stage_a_measured"] = {
        "T_move_s": round(ana["T_move_s"], 4),
        **({"T_ref_88_meas_s": round(T_ref_meas, 4)} if prof == "long" else {"T_ref_76_meas_s": round(T_ref_meas, 4)}),
        "v_flange_peak_mps": round(ana["v_flange_peak_mps"], 3),
        "v_tcp_peak_mps": round(ana["v_tcp_peak_mps"], 3),
        "q_fire_j5_drl": q_fire_j5_drl,
        "dt_j5_cmd_s": None if ana["dt_j5_cmd_s"] is None else round(ana["dt_j5_cmd_s"], 4),
        "dt_j5_drl_s": None if ana["dt_j5_drl_s"] is None else round(ana["dt_j5_drl_s"], 4),
        "drl_lag_s": round(drl_lag_eff, 4),
        "tau_lead_eff_s": round(tau_lead_eff, 4),
        "v_gain_meas": round(v_gain_meas, 4),
        "stage_a_u_rel": round(u_act, 4),
        "stage_a_r_rel_m": round(r_act, 4),
        "stage_a_z_rel_m": round(z_act, 4),
        "stage_a_v_rel_mps": round(v_act, 3),
        "stage_a_elev_deg": round(elev_act, 2),
        "stage_a_pred_R_land_m": None if r_land_a is None else round(r_land_a, 4),
        "stage_a_pred_err_mm": None if r_land_a is None else round((r_land_a - R_bin) * 1000.0, 1),
    }
    return refined


# ------------------------------------------------------------ Landing Camera Recording

def rotate_frame(frame: np.ndarray, rotate_deg: int) -> np.ndarray:
    deg = int(rotate_deg)
    if deg == 0:
        return frame
    if deg == 90:
        return cv2.rotate(frame, cv2.ROTATE_90_CLOCKWISE)
    if deg == 180:
        return cv2.rotate(frame, cv2.ROTATE_180)
    if deg == 270:
        return cv2.rotate(frame, cv2.ROTATE_90_COUNTERCLOCKWISE)
    raise ValueError(f"지원하지 않는 회전 각도: {rotate_deg}")


def build_motion_contact_sheet(
    frames: list[tuple[float, np.ndarray]],
    pre_frame: np.ndarray,
    out_path: Path,
    max_tiles: int = 12,
) -> dict[str, Any]:
    pre_gray = cv2.resize(cv2.cvtColor(pre_frame, cv2.COLOR_BGR2GRAY), (320, 180))
    scores: list[float] = []
    for _, fr in frames:
        gray = cv2.resize(cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY), (320, 180))
        diff = cv2.absdiff(gray, pre_gray)
        scores.append(0.5 * float(np.mean(diff)) + 0.5 * float(np.percentile(diff, 99.5)))
    if frames:
        peak_idx = int(np.argmax(scores))
        peak_t_s = round(float(frames[peak_idx][0]), 3)
        peak_score = round(float(scores[peak_idx]), 2)
    else:
        peak_idx = -1
        peak_t_s = 0.0
        peak_score = 0.0
    if len(frames) <= max_tiles:
        selected = list(range(len(frames)))
    elif frames:
        start = max(0, min(peak_idx - 3, len(frames) - max_tiles))
        end = min(len(frames), start + max_tiles)
        selected = list(range(start, end))
    else:
        selected = []

    canvas = np.full((180 * 3, 320 * 4, 3), (18, 22, 26), dtype=np.uint8)
    for k, idx in enumerate(selected):
        t_s, fr = frames[idx]
        tile = cv2.resize(fr, (320, 180))
        label = f"#{idx} t={float(t_s):.2f}s m={scores[idx]:.1f}"
        row, col = k // 4, k % 4
        y0, x0 = row * 180, col * 320
        canvas[y0 : y0 + 180, x0 : x0 + 320] = tile
        cv2.putText(canvas, label, (x0 + 8, y0 + 22), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (0, 0, 0), 3)
        cv2.putText(canvas, label, (x0 + 8, y0 + 22), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (80, 255, 140), 1)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    if out_path.suffix.lower() in (".jpg", ".jpeg"):
        cv2.imwrite(str(out_path), canvas, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
    else:
        cv2.imwrite(str(out_path), canvas)
    return {
        "num_frames": len(frames),
        "peak_idx": peak_idx,
        "peak_t_s": peak_t_s,
        "peak_score": peak_score,
        "selected_indices": selected,
        "contact_path": str(out_path),
    }


class LandingCamRecorder:
    def __init__(
        self,
        device: str,
        rotate_deg: int = 180,
        width: int = 1280,
        height: int = 720,
        fps: float = 30.0,
        max_frames: int = 300,
    ) -> None:
        self.device = device
        self.rotate_deg = int(rotate_deg)
        self.width = int(width)
        self.height = int(height)
        self.fps = float(fps)
        self.max_frames = int(max_frames)
        self.active = False
        self.cap = None
        self.pre_frame: np.ndarray | None = None
        self.frames: list[tuple[float, np.ndarray]] = []
        self._stop = threading.Event()
        self._thread = None
        self._t0 = 0.0
        self.error: str | None = None

    def start(self) -> bool:
        if not self.device or not Path(self.device).exists():
            self.error = "device_missing"
            return False
        cap = cv2.VideoCapture(self.device, cv2.CAP_V4L2)
        if not cap.isOpened():
            self.error = "open_failed"
            cap.release()
            return False
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        cap.set(cv2.CAP_PROP_FPS, self.fps)
        last = None
        for _ in range(8):
            ok, fr = cap.read()
            if ok and fr is not None:
                last = fr
        if last is None:
            self.error = "warmup_failed"
            cap.release()
            return False
        self.cap = cap
        self.pre_frame = rotate_frame(last, self.rotate_deg)
        self._t0 = time.monotonic()
        self._stop.clear()
        self.frames = []
        self.active = True
        self.error = None
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()
        return True

    def _loop(self) -> None:
        while not self._stop.is_set() and len(self.frames) < self.max_frames:
            cap = self.cap
            if cap is None:
                break
            ok, fr = cap.read()
            if not ok or fr is None:
                time.sleep(0.005)
                continue
            self.frames.append((time.monotonic() - self._t0, rotate_frame(fr, self.rotate_deg)))

    def stop_and_save(self, out_dir: Path, stamp: str, post_tail_s: float = 0.8) -> dict[str, Any]:
        if not self.active and self.cap is None:
            return {"active": False, "error": self.error, "device": self.device}
        try:
            if self.active:
                time.sleep(max(0.0, float(post_tail_s)))
            self._stop.set()
            if self._thread is not None:
                self._thread.join(timeout=3.0)
                self._thread = None
        finally:
            if self.cap is not None:
                self.cap.release()
            self.cap = None
            self.active = False
        if not self.frames:
            return {"active": False, "error": self.error or "no_frames", "device": self.device}

        out_dir.mkdir(parents=True, exist_ok=True)
        dur = max(0.05, self.frames[-1][0] - self.frames[0][0])
        fps_meas = len(self.frames) / dur if len(self.frames) > 1 else self.fps
        fps_write = float(max(10.0, min(30.0, fps_meas)))
        first = self.frames[0][1]
        h, w = first.shape[:2]
        clip_path = out_dir / f"landing_throw_{stamp}.avi"
        writer = cv2.VideoWriter(str(clip_path), cv2.VideoWriter_fourcc(*"MJPG"), fps_write, (w, h))
        for _, fr in self.frames:
            writer.write(fr)
        writer.release()

        pre_img = self.pre_frame if self.pre_frame is not None else first
        pre_path = out_dir / f"landing_throw_{stamp}_pre.jpg"
        post_path = out_dir / f"landing_throw_{stamp}_post.jpg"
        contact_path = out_dir / f"landing_throw_{stamp}_contact.jpg"
        cv2.imwrite(str(pre_path), pre_img, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
        cv2.imwrite(str(post_path), self.frames[-1][1], [int(cv2.IMWRITE_JPEG_QUALITY), 92])
        contact_stats = build_motion_contact_sheet(self.frames, pre_img, contact_path)

        latest_paths = {
            "clip": "/tmp/landing_cam_latest_clip.avi",
            "pre": "/tmp/landing_cam_latest_pre.jpg",
            "post": "/tmp/landing_cam_latest_post.jpg",
            "contact": "/tmp/landing_cam_latest_contact.jpg",
        }
        shutil.copy2(clip_path, latest_paths["clip"])
        shutil.copy2(pre_path, latest_paths["pre"])
        shutil.copy2(post_path, latest_paths["post"])
        shutil.copy2(contact_path, latest_paths["contact"])

        return {
            "active": True,
            "device": self.device,
            "rotate_deg": self.rotate_deg,
            "num_frames": len(self.frames),
            "duration_s": round(float(dur), 3),
            "fps_measured": round(float(fps_meas), 2),
            "fps_written": round(float(fps_write), 2),
            "clip_path": str(clip_path),
            "pre_path": str(pre_path),
            "post_path": str(post_path),
            "contact_path": str(contact_path),
            "latest_paths": latest_paths,
            "contact_stats": contact_stats,
        }


# ------------------------------------------------------------ DRL Generators (ZERO exit() anywhere)

def render_gripper_cmd_drl(pulse: int, current_ma: int, wait_s: float = 1.0, read_timeout_s: float = READ_TIMEOUT_S) -> str:
    """Move RH-P12-RN(A) to pulse at current_ma and return final state in regs 15..22. No exit()."""
    if not 0 <= int(pulse) <= 1150:
        raise ValueError(f"pulse 범위 오류: {pulse}")
    if not 1 <= int(current_ma) <= 660:
        raise ValueError(f"current_ma 범위 오류: {current_ma}")
    code = f"""# RH-P12-RN(A) single command + readback (registers 15..22).
READ_TIMEOUT = {repr(float(read_timeout_s))}
{common._DRL_MODBUS_HELPER}
set_output_register_int(15, 0)
flange_serial_open(baudrate=57600, bytesize=DR_EIGHTBITS, parity=DR_PARITY_NONE, stopbits=DR_STOPBITS_ONE)
flange_serial_read(READ_TIMEOUT)
ok = True
status_code = 250
ram0 = read_words(256, 4)
if ram0 is None:
    ok = False
    status_code = 240
elif (ram0[3] & 255) != 0:
    ok = False
    status_code = 245
elif ram0[0] != 1:
    if not write_checked([1, 6, 1, 0, 0, 1]):
        ok = False
        status_code = 240
    else:
        wait(0.22)
if ok:
    if not write_current_checked({int(current_ma)}):
        ok = False
        status_code = 241
if ok:
    wait(0.22)
    if not write_pos_checked({int(pulse)}):
        ok = False
        status_code = 242
if ok:
    wait({repr(float(wait_s))})
    flange_serial_read(0.20)
    st = read_words(287, 5)
    if st is not None:
        set_output_register_int(17, (st[3] >> 8) & 255)
        set_output_register_int(18, st[3] & 255)
        set_output_register_int(19, (st[4] >> 8) & 255)
        set_output_register_int(20, st[4] & 255)
        set_output_register_int(21, (st[0] >> 8) & 255)
        set_output_register_int(22, st[0] & 255)
    else:
        status_code = 244
flange_serial_close()
set_output_register_int(15, status_code)
"""
    assert "exit(" not in code
    return common.validate_drl_code(code)


def render_whip_throw_drl(
    p_end: list[float],
    vel_dps: list[float],
    acc_dps2: list[float],
    trig_j5_deg: float,
    open_pulse: int = OPEN_PULSE,
    open_current_ma: int = OPEN_BOOST_MA,
    pre_close_pulse: int | None = None,
    pre_close_current_ma: int = GRASP_CURRENT_MA,
    read_timeout_s: float = READ_TIMEOUT_S,
) -> str:
    """Zero-delay 2-loop DRL overhand whip throw. No exit() anywhere."""
    common.validate_waypoints_deg([p_end])
    if not (-120.0 <= float(trig_j5_deg) <= 10.0):
        raise ValueError(f"trig_j5_deg 범위 오류: {trig_j5_deg}")
    if not (1 <= int(open_current_ma) <= 660):
        raise ValueError(f"open_current_ma 범위 오류: {open_current_ma}")

    vel_str = ", ".join(f"{float(v):.1f}" for v in vel_dps)
    acc_str = ", ".join(f"{float(a):.1f}" for a in acc_dps2)
    pos_str = ", ".join(f"{float(v):.3f}" for v in p_end)

    pre_close_block = ""
    if pre_close_pulse is not None:
        pre_close_block = (
            f"if ok:\n"
            f"    if not write_current_checked({int(pre_close_current_ma)}):\n"
            f"        ok = False\n"
            f"        status_code = 241\n"
            f"if ok:\n"
            f"    wait(0.22)\n"
            f"    if not write_pos_checked({int(pre_close_pulse)}):\n"
            f"        ok = False\n"
            f"        status_code = 242\n"
            f"if ok:\n"
            f"    wait(0.90)\n"
        )
    post_open_wait_s = 1.25 if int(open_current_ma) < 450 else 0.80

    code = f"""# WHIP-C45-E5 zero-delay 2-loop throw DRL (registers 15..23, +120 signed J5 offset).
READ_TIMEOUT = {repr(float(read_timeout_s))}
TRIG_J5 = {repr(float(trig_j5_deg))}
{common._DRL_MODBUS_HELPER}
set_output_register_int(15, 0)
set_output_register_int(16, 0)
set_output_register_int(23, 0)
flange_serial_open(baudrate=57600, bytesize=DR_EIGHTBITS, parity=DR_PARITY_NONE, stopbits=DR_STOPBITS_ONE)
flange_serial_read(READ_TIMEOUT)
ok = True
status_code = 250
ram0 = read_words(256, 4)
if ram0 is None:
    ok = False
    status_code = 240
elif (ram0[3] & 255) != 0:
    ok = False
    status_code = 245
elif ram0[0] != 1:
    if not write_checked([1, 6, 1, 0, 0, 1]):
        ok = False
        status_code = 240
    else:
        wait(0.22)
{pre_close_block}if ok:
    mid_ram = read_words(276, 6)
    if mid_ram is None:
        ok = False
        status_code = 243
if ok:
    open_frame = make_atomic_open_frame({int(open_current_ma)}, mid_ram, {int(open_pulse)})
    fired = 0
    set_output_register_int(15, 10)
    amovej(posj({pos_str}), vel=[{vel_str}], acc=[{acc_str}])
    elapsed = 0.0
    while elapsed < 4.5:
        q = get_current_posj()
        if q[4] >= TRIG_J5:
            flange_serial_write(open_frame)
            fired = 1
            q_enc = int(round(q[4])) + 120
            if q_enc < 0:
                q_enc = 0
            if q_enc > 240:
                q_enc = 240
            set_output_register_int(23, q_enc)
            set_output_register_int(16, 1)
            set_output_register_int(15, 101)
            break
        wait(0.002)
        elapsed = elapsed + 0.002
    settle_t = 0.0
    while settle_t < 5.0:
        if check_motion() == 0 and (elapsed + settle_t) > 0.15:
            break
        wait(0.005)
        settle_t = settle_t + 0.005
    wait({repr(float(post_open_wait_s))})
    flange_serial_read(0.25)
    st = read_words(287, 5)
    if st is not None:
        set_output_register_int(17, (st[3] >> 8) & 255)
        set_output_register_int(18, st[3] & 255)
        set_output_register_int(19, (st[4] >> 8) & 255)
        set_output_register_int(20, st[4] & 255)
        set_output_register_int(21, (st[0] >> 8) & 255)
        set_output_register_int(22, st[0] & 255)
    else:
        status_code = 244
flange_serial_close()
set_output_register_int(15, status_code)
"""
    assert "exit(" not in code
    return common.validate_drl_code(code)


# ------------------------------------------------------------ Local Dashboard Client

class LocalDashboardClient:
    """Reads live 1280x800 frames & YOLO detections from local dashboard without disrupting viewers."""

    def __init__(self, host: str = "127.0.0.1", port: int = 8090, pin_file: Path = DEFAULT_PIN_FILE):
        self.host = host
        self.port = int(port)
        self.pin_file = Path(pin_file)
        self._cookie: str | None = None

    def _conn(self, timeout: float = 5.0) -> http.client.HTTPConnection:
        return http.client.HTTPConnection(self.host, self.port, timeout=timeout)

    def login(self) -> None:
        pin = self.pin_file.read_text(encoding="utf-8").strip()
        conn = self._conn()
        try:
            body = json.dumps({"pin": pin, "name": "throw-agent"}).encode("utf-8")
            conn.request(
                "POST",
                "/api/auth/login",
                body=body,
                headers={"Content-Type": "application/json", "Origin": f"http://{self.host}:{self.port}"},
            )
            resp = conn.getresponse()
            raw = resp.read()
            if resp.status != 200:
                raise RuntimeError(f"대시보드 로컬 로그인 실패: HTTP {resp.status}")
            ck = resp.getheader("Set-Cookie", "")
            self._cookie = ck.split(";", 1)[0]
            _ = raw
        finally:
            conn.close()

    def close(self) -> None:
        if not self._cookie:
            return
        conn = self._conn(timeout=3.0)
        try:
            conn.request(
                "POST",
                "/api/auth/logout",
                body=b"{}",
                headers={
                    "Content-Type": "application/json",
                    "Cookie": self._cookie,
                    "Origin": f"http://{self.host}:{self.port}",
                },
            )
            conn.getresponse().read()
        except Exception:
            pass
        finally:
            self._cookie = None
            conn.close()

    def __enter__(self) -> "LocalDashboardClient":
        self.login()
        return self

    def __exit__(self, *args) -> None:
        self.close()

    def get_state(self) -> dict[str, Any]:
        last_err: Exception | None = None
        for attempt in range(3):
            conn = self._conn()
            try:
                conn.request("GET", "/api/state", headers={"Cookie": self._cookie or ""})
                resp = conn.getresponse()
                data = resp.read()
                if resp.status == 401 and attempt < 2:
                    conn.close()
                    self.login()
                    continue
                if resp.status != 200:
                    raise RuntimeError(f"/api/state 실패: HTTP {resp.status}")
                return json.loads(data.decode("utf-8"))
            except (ConnectionError, http.client.HTTPException, OSError) as exc:
                last_err = exc
                if attempt < 2:
                    time.sleep(0.2)
                    try:
                        self.login()
                    except Exception:
                        pass
            finally:
                try:
                    conn.close()
                except Exception:
                    pass
        raise RuntimeError(f"/api/state 연결 실패: {last_err}")

    def wait_fresh_state(self, min_frame_id: int = 0, min_advances: int = 3, timeout_s: float = 5.0) -> dict[str, Any]:
        start_fid = min_frame_id
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            st = self.get_state()
            vis = st.get("vision", {})
            fid = int(vis.get("frame_id") or 0)
            if start_fid == 0 and fid > 0:
                start_fid = fid
            if fid >= start_fid + min_advances and not vis.get("stale", False):
                return st
            time.sleep(0.08)
        raise RuntimeError("대시보드 신규 프레임 대기 시간 초과")

    def grab_raw_snapshot(self) -> tuple[int, np.ndarray]:
        last_err: Exception | None = None
        for attempt in range(3):
            conn = self._conn()
            try:
                conn.request("GET", "/api/snapshot?view=raw", headers={"Cookie": self._cookie or ""})
                resp = conn.getresponse()
                data = resp.read()
                if resp.status == 401 and attempt < 2:
                    conn.close()
                    self.login()
                    continue
                if resp.status != 200:
                    raise RuntimeError(f"/api/snapshot 실패: HTTP {resp.status}")
                fid = int(resp.getheader("X-Frame-Id") or "0")
                stale = resp.getheader("X-Frame-Stale") == "1"
                if stale:
                    raise RuntimeError("카메라 프레임 stale")
                arr = np.frombuffer(data, dtype=np.uint8)
                img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
                if img is None:
                    raise RuntimeError("JPEG 디코딩 실패")
                return fid, img
            except (ConnectionError, http.client.HTTPException, OSError) as exc:
                last_err = exc
                if attempt < 2:
                    time.sleep(0.2)
                    try:
                        self.login()
                    except Exception:
                        pass
            finally:
                try:
                    conn.close()
                except Exception:
                    pass
        raise RuntimeError(f"/api/snapshot 연결 실패: {last_err}")

    def grab_distinct_raw_frames(self, n: int = 10, min_frame_id: int = 0, timeout_s: float = 6.0) -> list[tuple[int, np.ndarray]]:
        frames: list[tuple[int, np.ndarray]] = []
        last_fid = int(min_frame_id)
        deadline = time.monotonic() + timeout_s
        while len(frames) < n and time.monotonic() < deadline:
            fid, img = self.grab_raw_snapshot()
            if fid > last_fid:
                frames.append((fid, img))
                last_fid = fid
            else:
                time.sleep(0.04)
        if len(frames) < n:
            raise RuntimeError(f"프레임 {n}장 수집 실패 ({len(frames)}장)")
        return frames


# ------------------------------------------------------------ ROS Helpers

def _decode_i16(word: int) -> int:
    w = int(word) & 0xFFFF
    return w - 0x10000 if w >= 0x8000 else w


def _read_u16(bot: common.DoosanBenchClient, hi_addr: int) -> int:
    return (bot.read_reg_byte(hi_addr) << 8) | bot.read_reg_byte(hi_addr + 1)


def move_line(
    bot: common.DoosanBenchClient,
    posx_mm_deg: list[float],
    vel: tuple[float, float] = (50.0, 20.0),
    acc: tuple[float, float] = (100.0, 40.0),
    sync_type: int = 0,
    timeout_s: float = 30.0,
) -> bool:
    from dsr_msgs2.srv import MoveLine

    res = bot.call(
        MoveLine,
        "motion/move_line",
        timeout_s=timeout_s,
        pos=[float(v) for v in posx_mm_deg],
        vel=[float(vel[0]), float(vel[1])],
        acc=[float(acc[0]), float(acc[1])],
        time=0.0,
        radius=0.0,
        ref=0,
        mode=0,
        blend_type=0,
        sync_type=int(sync_type),
    )
    return bool(res.success)


def wait_drl_idle(bot: common.DoosanBenchClient, timeout_s: float = 15.0) -> int:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        ds = bot.get_drl_state()
        if ds in common.DRL_IDLE_STATES:
            return ds
        time.sleep(0.08)
    raise RuntimeError(f"DRL 종료 대기 시간 초과 (drl_state={bot.get_drl_state()})")


def assert_normal_drl_stop(bot: common.DoosanBenchClient, context: str) -> dict[str, Any]:
    st = bot.get_status()
    alarm = (st["alarm_level"], st["alarm_group"], st["alarm_index"])
    if st["robot_state"] != common.ROBOT_STATE_STANDBY:
        raise RuntimeError(f"{context}: robot_state={st['robot_state']} (expected 1 STANDBY), alarm={alarm}")
    if alarm != (1, 1, 2007):
        raise RuntimeError(f"{context}: 비정상 알람 {alarm} (expected (1, 1, 2007))")
    return st


def preflight_check(bot: common.DoosanBenchClient, dash: LocalDashboardClient) -> dict[str, Any]:
    d_state = dash.get_state()
    lock = d_state.get("lock", {})
    if lock.get("armed", False):
        raise RuntimeError("대시보드 lock.armed == true: 제어기 충돌 방지를 위해 중단합니다.")
    if lock.get("stop_latched", False):
        raise RuntimeError("대시보드 lock.stop_latched == true: 정지 잠금 해제 전 실행 금지.")
    if not d_state.get("vision", {}).get("connected", False):
        raise RuntimeError("D455F 카메라 미연결")
    if not d_state.get("vision", {}).get("serial_ok", False):
        raise RuntimeError("D455F 시리얼 불일치")

    st = bot.get_status()
    if st["robot_state"] != common.ROBOT_STATE_STANDBY:
        raise RuntimeError(f"robot_state={st['robot_state']} (expected 1 STANDBY)")
    if st["robot_mode"] != 1:
        bot.ensure_autonomous_mode()
        st = bot.get_status()
    if st["drl_state"] not in common.DRL_IDLE_STATES:
        raise RuntimeError(f"다른 DRL 실행 중 (drl_state={st['drl_state']})")
    if st["alarm_level"] >= 3:
        raise RuntimeError(f"치명 알람 존재: {(st['alarm_level'], st['alarm_group'], st['alarm_index'])}")
    return {"robot_status": st, "dashboard_lock": lock, "vision_frame_id": d_state["vision"].get("frame_id", 0)}


def run_gripper_drl(bot: common.DoosanBenchClient, pulse: int, current_ma: int, wait_s: float = 1.5, context: str = "gripper") -> dict[str, Any]:
    # Clear stale register marker before starting DRL so we never read a previous run's 250.
    bot.write_reg_byte(15, 0)
    for addr in range(17, 23):
        bot.write_reg_byte(addr, 0)
    time.sleep(0.05)
    code = render_gripper_cmd_drl(pulse, current_ma, wait_s=wait_s)
    if not bot.drl_start(code):
        raise RuntimeError(f"{context}: drl_start 실패")
    deadline = time.monotonic() + 15.0
    marker = 0
    while time.monotonic() < deadline:
        marker = bot.read_reg_byte(15)
        if marker in (240, 241, 242, 244, 245, 250):
            break
        time.sleep(0.05)
    if marker not in (240, 241, 242, 244, 245, 250):
        raise RuntimeError(f"{context}: 그리퍼 DRL 완료 대기 시간 초과 (marker={marker})")
    ds = wait_drl_idle(bot, timeout_s=8.0)
    st = assert_normal_drl_stop(bot, context)
    pos_pulse = _read_u16(bot, 17) | (_read_u16(bot, 19) << 16)
    cur_ma = _decode_i16(_read_u16(bot, 21))
    if marker != 250:
        raise RuntimeError(f"{context}: 그리퍼 DRL 오류 마커 {marker}")
    return {"marker": marker, "pos_pulse": int(pos_pulse), "cur_ma": int(cur_ma), "drl_state_after": ds, "status_after": st}


def move_joint_settled(bot: common.DoosanBenchClient, rec: common.JointStateRecorder, node, rclpy, target: list[float], vel: float = 20.0, acc: float = 40.0) -> None:
    if not bot.move_joint(target, vel_dps=vel, acc_dps2=acc, sync_type=0):
        raise RuntimeError(f"move_joint 실패: {target}")
    if not common.wait_settled(rec, target, lambda s: rclpy.spin_once(node, timeout_sec=s), timeout_s=12.0):
        raise RuntimeError(f"정착 시간 초과: {target}")


def run_whip_swing_drl(
    bot: common.DoosanBenchClient,
    rec: common.JointStateRecorder,
    node,
    rclpy,
    plan: dict[str, Any],
    pre_close_pulse: int | None,
    label: str,
    grasp_current_ma: int = GRASP_CURRENT_MA,
    open_current_ma: int = OPEN_BOOST_MA,
) -> dict[str, Any]:
    wps = plan["waypoints"]
    code = render_whip_throw_drl(
        p_end=wps["p_end"],
        vel_dps=plan["vel_dps"],
        acc_dps2=plan["acc_dps2"],
        trig_j5_deg=plan["trig_j5_deg"],
        open_pulse=OPEN_PULSE,
        open_current_ma=int(open_current_ma),
        pre_close_pulse=pre_close_pulse,
        pre_close_current_ma=int(grasp_current_ma),
    )
    # Clear stale trigger/status registers before starting swing DRL.
    bot.write_reg_byte(15, 0)
    bot.write_reg_byte(16, 0)
    bot.write_reg_byte(23, 0)
    time.sleep(0.05)
    rec.start()
    t_cmd = time.monotonic()
    if not bot.drl_start(code):
        rec.stop()
        raise RuntimeError(f"{label}: drl_start 실패")
    marker = 0
    fired = 0
    q_fire_j5_drl = None
    deadline = time.monotonic() + 18.0
    while time.monotonic() < deadline:
        rclpy.spin_once(node, timeout_sec=0.01)
        m = bot.read_reg_byte(15)
        if m != marker:
            marker = m
        if marker in (240, 241, 242, 243, 244, 245, 246, 250):
            break
    if marker not in (240, 241, 242, 243, 244, 245, 246, 250):
        rec.stop()
        raise RuntimeError(f"{label}: 스윙 DRL 완료 대기 시간 초과 (marker={marker})")
    ds = wait_drl_idle(bot, timeout_s=8.0)
    common.wait_settled(rec, wps["p_end"], lambda s: rclpy.spin_once(node, timeout_sec=s), timeout_s=5.0)
    times, posj = rec.stop()
    st_after = assert_normal_drl_stop(bot, label)

    fired = bot.read_reg_byte(16)
    q_enc = bot.read_reg_byte(23)
    if fired == 1:
        q_fire_j5_drl = int(q_enc) - 120
    final_pos_pulse = _read_u16(bot, 17) | (_read_u16(bot, 19) << 16)
    final_cur_ma = _decode_i16(_read_u16(bot, 21))
    times_rel = [float(t - t_cmd) for t in times]

    ana = analyze_whip_csv_run(
        times_rel,
        posj,
        float(plan["trig_j5_deg"]),
        q_fire_j5_drl,
        tcp_z_offset_m=float(plan.get("com_z_offset_m", common.DEFAULT_TCP_Z_OFFSET_M)),
    )
    return {
        "label": label,
        "marker": marker,
        "fired": int(fired),
        "q_fire_j5_drl": q_fire_j5_drl,
        "final_pos_pulse": int(final_pos_pulse),
        "final_cur_ma": int(final_cur_ma),
        "drl_state_after": ds,
        "status_after": st_after,
        "T_move_s": round(ana["T_move_s"], 4),
        "v_flange_peak_mps": round(ana["v_flange_peak_mps"], 3),
        "v_tcp_peak_mps": round(ana["v_tcp_peak_mps"], 3),
        "dt_j5_cmd_s": None if ana["dt_j5_cmd_s"] is None else round(ana["dt_j5_cmd_s"], 4),
        "dt_j5_drl_s": None if ana["dt_j5_drl_s"] is None else round(ana["dt_j5_drl_s"], 4),
        "drl_lag_s": round(ana["drl_lag_s"], 4),
        "times_rel": times_rel,
        "posj": posj,
    }


def _draw_bin_overlay(
    img_bgr: np.ndarray,
    K: np.ndarray,
    dist: np.ndarray,
    T_base_cam: np.ndarray,
    T_base_marker: np.ndarray,
    T_base_mouth: np.ndarray,
    tag_id: int,
    tag_size_m: float,
    mouth_size_m: float = BIN_MOUTH_SIZE_M,
) -> np.ndarray:
    canvas = img_bgr.copy()
    T_cam_base = np.linalg.inv(T_base_cam)
    T_cam_marker = T_cam_base @ T_base_marker
    T_cam_mouth = T_cam_base @ T_base_mouth

    def _proj_pts(T_cm: np.ndarray, pts_local: np.ndarray) -> np.ndarray:
        rvec, _ = cv2.Rodrigues(T_cm[:3, :3])
        tvec = T_cm[:3, 3].reshape(3, 1)
        p2, _ = cv2.projectPoints(pts_local.astype(np.float64), rvec, tvec, K, dist)
        return p2.reshape(-1, 2).astype(np.int32)

    # Marker square (cyan) and axes
    h = tag_size_m / 2.0
    mk_sq = np.array([[-h, h, 0], [h, h, 0], [h, -h, 0], [-h, -h, 0]], dtype=np.float64)
    cv2.polylines(canvas, [_proj_pts(T_cam_marker, mk_sq)], True, (255, 230, 0), 3)
    axes_pts = np.array([[0, 0, 0], [0.10, 0, 0], [0, 0.10, 0], [0, 0, 0.10]], dtype=np.float64)
    ap = _proj_pts(T_cam_marker, axes_pts)
    cv2.line(canvas, tuple(ap[0]), tuple(ap[1]), (0, 0, 255), 3)    # +X red
    cv2.line(canvas, tuple(ap[0]), tuple(ap[2]), (0, 255, 0), 3)    # +Y green
    cv2.line(canvas, tuple(ap[0]), tuple(ap[3]), (255, 0, 0), 3)    # +Z blue

    # Bin mouth square (bright green) & center cross
    hm = mouth_size_m / 2.0
    mouth_sq = np.array([[-hm, -hm, 0], [hm, -hm, 0], [hm, hm, 0], [-hm, hm, 0]], dtype=np.float64)
    mp = _proj_pts(T_cam_mouth, mouth_sq)
    cv2.polylines(canvas, [mp], True, (0, 255, 80), 4)
    mc = _proj_pts(T_cam_mouth, np.array([[0, 0, 0]], dtype=np.float64))[0]
    cv2.drawMarker(canvas, (int(mc[0]), int(mc[1])), (0, 255, 80), cv2.MARKER_CROSS, 24, 3)

    g = T_base_mouth[:3, 3]
    r_bin = math.hypot(float(g[0]), float(g[1]))
    az = math.degrees(math.atan2(float(g[1]), float(g[0])))
    txt = f"TAG#{tag_id} R={r_bin:.3f}m az={az:.1f}deg g=({g[0]:+.3f},{g[1]:+.3f},{g[2]:+.3f})m"
    cv2.rectangle(canvas, (10, 10), (900, 52), (18, 22, 26), -1)
    cv2.putText(canvas, txt, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.78, (80, 255, 140), 2)
    return canvas


def select_isolated_can(
    detections: list[dict[str, Any]],
    K: np.ndarray,
    dist: np.ndarray,
    T_base_cam: np.ndarray,
    z_est_mm: float = DEFAULT_Z_TABLE_MM + NOMINAL_CAN_HEIGHT_MM,
) -> dict[str, Any]:
    others = [d for d in detections if float(d.get("conf", 0.0)) >= 0.20]
    cands = []
    for d in detections:
        if str(d.get("cls_name")) != "can":
            continue
        conf = float(d.get("conf", 0.0))
        if conf < 0.70:
            continue
        gap = d.get("overlap_gap")
        if gap is not None and float(gap) < 0.15:
            continue
        x1, y1, x2, y2 = [float(v) for v in d["xyxy"]]
        cx, cy = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
        p_b = project_pixel_to_z(cx, cy, z_est_mm / 1000.0, K, dist, T_base_cam)
        xb, yb = float(p_b[0] * 1000.0), float(p_b[1] * 1000.0)
        if not (240.0 <= xb <= 560.0 and -220.0 <= yb <= 270.0):
            continue
        # Min pixel clearance to any other detection bbox
        min_clear = 1e9
        for o in others:
            ox1, oy1, ox2, oy2 = [float(v) for v in o["xyxy"]]
            if abs(ox1 - x1) < 2.0 and abs(oy1 - y1) < 2.0 and str(o.get("cls_name")) == "can":
                continue
            dx = max(0.0, ox1 - x2, x1 - ox2)
            dy = max(0.0, oy1 - y2, y1 - oy2)
            dist_px = math.hypot(dx, dy)
            if dist_px < min_clear:
                min_clear = dist_px
        cands.append({
            "det": d,
            "cx": cx,
            "cy": cy,
            "X_est_mm": round(xb, 2),
            "Y_est_mm": round(yb, 2),
            "min_clear_px": round(min_clear, 1),
        })
    if not cands:
        raise RuntimeError("안전 파지 범위 내 고립된 캔(conf>=0.70)을 찾지 못했습니다.")
    cands.sort(key=lambda c: (c["min_clear_px"], float(c["det"]["conf"])), reverse=True)
    return cands[0]


def _pick_matching_can(detections: list[dict[str, Any]], expected_xy_mm: tuple[float, float], z_est_m: float, K: np.ndarray, dist: np.ndarray, T_base_cam: np.ndarray, max_dist_mm: float = 95.0) -> dict[str, Any] | None:
    best = None
    best_d = 1e9
    for d in detections:
        if str(d.get("cls_name")) != "can" or float(d.get("conf", 0.0)) < 0.45:
            continue
        x1, y1, x2, y2 = [float(v) for v in d["xyxy"]]
        cx, cy = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
        p_b = project_pixel_to_z(cx, cy, z_est_m, K, dist, T_base_cam)
        err = math.hypot(float(p_b[0] * 1000.0) - expected_xy_mm[0], float(p_b[1] * 1000.0) - expected_xy_mm[1])
        if err < best_d and err <= max_dist_mm:
            best_d = err
            best = {"det": d, "cx": cx, "cy": cy, "err_mm": err, "X_mm": float(p_b[0] * 1000.0), "Y_mm": float(p_b[1] * 1000.0)}
    return best


def _write_csv(path: Path, times_rel: list[float], posj: list[list[float]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as cf:
        wr = csv.writer(cf)
        wr.writerow(["t_s", "j1", "j2", "j3", "j4", "j5", "j6"])
        for tv, row in zip(times_rel, posj):
            wr.writerow([f"{tv:.6f}"] + [f"{x:.4f}" for x in row])


# ------------------------------------------------------------ Subcommands

def cmd_scan_bin(args) -> int:
    import rclpy

    cal = load_verified_calibration(args.cal_dir)
    rclpy.init()
    node = rclpy.create_node("marker_scan_bin")
    try:
        bot = common.DoosanBenchClient(node, args.ns)
        rec = common.JointStateRecorder(node, args.ns)
        with LocalDashboardClient(port=args.dashboard_port, pin_file=args.pin_file) as dash:
            pre = preflight_check(bot, dash)
            print("PREFLIGHT OK:", json.dumps(pre["robot_status"]))

            q_now0 = bot.get_current_posj()
            if max(abs(a - b) for a, b in zip(q_now0, SCAN_Y_POSES[0][1])) >= 2.0:
                move_joint_settled(bot, rec, node, rclpy, TRANS_HOME_TO_Y, vel=20.0, acc=40.0)
            chosen_scan = None
            diag_notes: list[dict[str, Any]] = []
            saved_fallback_img = None

            for pose_name, q_scan in SCAN_Y_POSES:
                print(f"Scanning at {pose_name}: {q_scan}")
                move_joint_settled(bot, rec, node, rclpy, q_scan, vel=20.0, acc=40.0)
                time.sleep(0.35)
                q_now = bot.get_current_posj()
                px_now = bot.get_current_posx()
                pos_err, rot_err = check_posx_vs_fk(px_now, q_now)
                T_base_ee = posx_to_T(px_now)
                T_base_cam = T_base_ee @ cal["T_ee_cam"]

                st_f = dash.wait_fresh_state(min_advances=2, timeout_s=4.0)
                frames = dash.grab_distinct_raw_frames(n=10, min_frame_id=int(st_f["vision"]["frame_id"]), timeout_s=6.0)
                q_after = bot.get_current_posj()
                drift = max(abs(a - b) for a, b in zip(q_now, q_after))
                if drift > 0.5:
                    raise RuntimeError(f"스캔 중 관절 흔들림 감지: {drift:.2f} deg")

                per_id: dict[int, list[dict[str, Any]]] = {}
                aruco_seen: set[int] = set()
                for _, img in frames:
                    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
                    dets = detect_apriltag_36h11(gray, cal["K"], cal["dist"], tag_size_m=args.tag_size_m)
                    for d in dets:
                        per_id.setdefault(d["id"], []).append(d)
                    if not dets:
                        aruco_seen.update(detect_aruco_diag(gray))

                counts = {str(k): len(v) for k, v in per_id.items()}
                diag_notes.append({"pose": pose_name, "apriltag_counts": counts, "aruco_4x4_50": sorted(aruco_seen)})
                print(f"  {pose_name}: apriltag={counts}, aruco4x4={sorted(aruco_seen)}, px_fk_err=({pos_err:.2f}mm, {rot_err:.2f}deg)")
                if saved_fallback_img is None:
                    saved_fallback_img = (pose_name, frames[-1][1].copy())

                valid_ids = [mid for mid, lst in per_id.items() if len(lst) >= 8]
                if args.target_tag_id is not None:
                    valid_ids = [mid for mid in valid_ids if mid == int(args.target_tag_id)]
                if valid_ids:
                    tid = 1 if 1 in valid_ids else sorted(valid_ids)[0]
                    T_cm_list = [d["T_cam_marker"] for d in per_id[tid]]
                    T_cm_fused, stats = fuse_poses(T_cm_list)
                    T_base_marker = T_base_cam @ T_cm_fused
                    T_base_mouth = T_base_marker @ marker_to_mouth_T(args.mouth_dy_m, args.mouth_dz_m)
                    reproj_mean = float(np.mean([d["reproj_px"] for d in per_id[tid]]))
                    edge_min = float(np.min([d["min_edge_px"] for d in per_id[tid]]))
                    margin_min = float(np.min([d["min_margin_px"] for d in per_id[tid]]))
                    ov = _draw_bin_overlay(frames[-1][1], cal["K"], cal["dist"], T_base_cam, T_base_marker, T_base_mouth, tid, args.tag_size_m)
                    cv2.imwrite(str(args.overlay_out), ov)
                    chosen_scan = {
                        "pose_name": pose_name,
                        "pose_posj_deg": q_now,
                        "pose_posx_mm_deg": px_now,
                        "px_vs_fk_err": {"pos_mm": round(pos_err, 3), "rot_deg": round(rot_err, 3)},
                        "tag_id": tid,
                        "all_detected_counts": counts,
                        "tag_size_m": float(args.tag_size_m),
                        "mouth_dy_m": float(args.mouth_dy_m),
                        "mouth_dz_m": float(args.mouth_dz_m),
                        "fuse_stats": stats,
                        "reproj_px_mean": round(reproj_mean, 3),
                        "min_edge_px": round(edge_min, 1),
                        "min_margin_px": round(margin_min, 1),
                        "marker_up_z": round(float(T_base_marker[2, 1]), 4),
                        "marker_normal_base": [round(float(x), 4) for x in T_base_marker[:3, 2]],
                        "marker_pos_base_m": [round(float(x), 4) for x in T_base_marker[:3, 3]],
                        "T_base_cam": T_base_cam.tolist(),
                        "T_base_marker": T_base_marker.tolist(),
                        "T_base_mouth": T_base_mouth.tolist(),
                        "g_xyz_m": [round(float(x), 4) for x in T_base_mouth[:3, 3]],
                    }
                    break

            # Return home safely
            move_joint_settled(bot, rec, node, rclpy, TRANS_HOME_TO_Y, vel=20.0, acc=40.0)
            move_joint_settled(bot, rec, node, rclpy, HOME_POSJ, vel=20.0, acc=40.0)

            if chosen_scan is None:
                if saved_fallback_img is not None:
                    cv2.imwrite(str(args.overlay_out), saved_fallback_img[1])
                out = {"ts": datetime.now(timezone.utc).isoformat(), "found": False, "diag": diag_notes}
                args.out_json.write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
                print("NO_APRILTAG_FOUND:", json.dumps(out, ensure_ascii=False, indent=2))
                return 2

            plan = plan_whip_throw(
                chosen_scan["g_xyz_m"], k_drag=args.k_drag, tau_lead_s=args.tau_lead_s, profile=args.profile,
                v_eff=args.v_eff,
            )
            out = {
                "ts": datetime.now(timezone.utc).isoformat(),
                "found": True,
                "scan": chosen_scan,
                "plan_preview": plan,
                "diag": diag_notes,
                "overlay_path": str(args.overlay_out),
            }
            args.out_json.write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            print(json.dumps(out, ensure_ascii=False, indent=2))
            return 0 if plan.get("feasible") else 3
    finally:
        node.destroy_node()
        rclpy.shutdown()


def cmd_stage_a(args) -> int:
    import rclpy

    scan_doc = json.loads(args.scan_json.read_text(encoding="utf-8"))
    if not scan_doc.get("found"):
        raise RuntimeError("scan-bin 결과에 마커 검출 성공 기록이 없습니다.")
    scan = scan_doc["scan"]
    T_base_marker = np.array(scan["T_base_marker"], dtype=np.float64)
    dy = scan["mouth_dy_m"] if args.mouth_dy_m is None else float(args.mouth_dy_m)
    dz = scan["mouth_dz_m"] if args.mouth_dz_m is None else float(args.mouth_dz_m)
    T_base_mouth = T_base_marker @ marker_to_mouth_T(dy, dz)
    g_xyz = [float(x) for x in T_base_mouth[:3, 3]]

    plan = plan_whip_throw(g_xyz, k_drag=args.k_drag, tau_lead_s=args.tau_lead_s, profile=args.profile, v_eff=args.v_eff)
    if not plan.get("feasible"):
        print(json.dumps({"ok": False, "plan": plan}, ensure_ascii=False, indent=2))
        return 3

    rclpy.init()
    node = rclpy.create_node("marker_stage_a")
    try:
        bot = common.DoosanBenchClient(node, args.ns)
        rec = common.JointStateRecorder(node, args.ns)
        with LocalDashboardClient(port=args.dashboard_port, pin_file=args.pin_file) as dash:
            preflight_check(bot, dash)
            wps = plan["waypoints"]
            move_joint_settled(bot, rec, node, rclpy, wps["p_mid_trans"], vel=20.0, acc=40.0)
            move_joint_settled(bot, rec, node, rclpy, wps["p_pre_start"], vel=20.0, acc=40.0)
            move_joint_settled(bot, rec, node, rclpy, wps["p_start"], vel=20.0, acc=40.0)

            res = run_whip_swing_drl(bot, rec, node, rclpy, plan, pre_close_pulse=380, label="stageA_empty")
            stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
            csv_path = args.out_dir / f"marker_stageA_empty_{stamp}.csv"
            _write_csv(csv_path, res["times_rel"], res["posj"])

            # Safely return home
            if plan.get("profile") == "long":
                move_joint_settled(bot, rec, node, rclpy, wps["p_return_mid"], vel=20.0, acc=40.0)
            else:
                move_joint_settled(bot, rec, node, rclpy, wps["p_pre_start"], vel=20.0, acc=40.0)
            move_joint_settled(bot, rec, node, rclpy, wps["p_mid_trans"], vel=20.0, acc=40.0)
            move_joint_settled(bot, rec, node, rclpy, HOME_POSJ, vel=20.0, acc=40.0)

            ok = (
                res["marker"] == 250
                and res["fired"] == 1
                and res["final_pos_pulse"] <= 25
                and res["v_flange_peak_mps"] < MAX_FLANGE_SPEED_MPS
                and res["v_flange_peak_mps"] < 2.45
            )
            if not ok:
                raise RuntimeError(
                    f"Stage A 검증 실패: marker={res['marker']}, fired={res['fired']}, "
                    f"final_pulse={res['final_pos_pulse']}, v_fl={res['v_flange_peak_mps']}"
                )

            refined = refine_plan_from_stage_a(
                plan,
                res["times_rel"],
                res["posj"],
                res["q_fire_j5_drl"],
                g_xyz,
                k_drag=args.k_drag,
                tau_gripper_s=args.tau_gripper_s,
                v_eff=args.v_eff,
            )
            out = {
                "ts": datetime.now(timezone.utc).isoformat(),
                "ok": bool(refined.get("feasible")),
                "scan_pose_name": scan["pose_name"],
                "scan_pose_posj_deg": scan["pose_posj_deg"],
                "tag_id": scan["tag_id"],
                "mouth_dy_m": dy,
                "mouth_dz_m": dz,
                "g_xyz_m": [round(v, 4) for v in g_xyz],
                "initial_plan": plan,
                "stage_a": {k: v for k, v in res.items() if k not in ("times_rel", "posj")},
                "stage_a_csv": str(csv_path),
                "refined_plan": refined,
            }
            args.out_json.write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            print(json.dumps(out, ensure_ascii=False, indent=2))
            return 0 if refined.get("feasible") else 3
    finally:
        node.destroy_node()
        rclpy.shutdown()


def cmd_pick_and_throw(args) -> int:
    import rclpy

    cal = load_verified_calibration(args.cal_dir)
    sa_doc = json.loads(args.stage_a_json.read_text(encoding="utf-8"))
    if not sa_doc.get("ok"):
        raise RuntimeError("stage-a 통과 기록이 없습니다.")
    plan = sa_doc["refined_plan"]
    if not plan.get("feasible"):
        raise RuntimeError(f"refined_plan 불가: {plan}")
    vs_limit = LONG_MAX_VEL_SCALE if str(plan.get("profile") or "c45") == "long" else MAX_VEL_SCALE
    if float(plan["vel_scale"]) > vs_limit:
        raise RuntimeError(f"vel_scale 안전 상한 초과: {plan['vel_scale']}")
    if args.trig_j5_override is not None:
        plan = dict(plan)
        plan["trig_j5_deg"] = float(args.trig_j5_override)
    grasp_ma = int(args.grasp_current_ma)
    if not (100 <= grasp_ma <= 400):
        raise RuntimeError(f"grasp_current_ma 범위 오류: {grasp_ma} (100..400 mA)")
    open_ma = int(args.open_current_ma)
    if not (150 <= open_ma <= 660):
        raise RuntimeError(f"open_current_ma 범위 오류: {open_ma} (150..660 mA)")
    if args.vel_scale_override is not None:
        plan = dict(plan)
        is_long = str(plan.get("profile") or "c45") == "long"
        vs_min = LONG_MIN_VEL_SCALE if is_long else MIN_VEL_SCALE
        vs_max = LONG_MAX_VEL_SCALE if is_long else MAX_VEL_SCALE
        vs_ov = float(args.vel_scale_override)
        if not (vs_min <= vs_ov <= vs_max):
            raise RuntimeError(f"vel_scale_override 범위 오류: {vs_ov} not in [{vs_min}, {vs_max}]")
        vel_dps, acc_dps2 = (
            _long_vel_acc_for_scale(vs_ov) if is_long else _whip_vel_acc_for_scale(vs_ov)
        )
        plan["vel_scale"] = round(vs_ov, 4)
        plan["vel_dps"] = vel_dps
        plan["acc_dps2"] = acc_dps2

    rclpy.init()
    node = rclpy.create_node("marker_pick_and_throw")
    try:
        bot = common.DoosanBenchClient(node, args.ns)
        rec = common.JointStateRecorder(node, args.ns)
        with LocalDashboardClient(port=args.dashboard_port, pin_file=args.pin_file) as dash:
            preflight_check(bot, dash)

            # 1) Move to HOME and capture home orientation
            move_joint_settled(bot, rec, node, rclpy, HOME_POSJ, vel=20.0, acc=40.0)
            time.sleep(0.35)
            q_home = bot.get_current_posj()
            px_home = bot.get_current_posx()
            check_posx_vs_fk(px_home, q_home)
            home_ori = list(px_home[3:6])

            # 2) Pre-pick VERIFY_POSE observation: select can directly on VERIFY_POSE detections
            verify_px = [VERIFY_FLANGE_XYZ_MM[0], VERIFY_FLANGE_XYZ_MM[1], VERIFY_FLANGE_XYZ_MM[2], *home_ori]
            if not move_line(bot, verify_px, vel=(60.0, 20.0), acc=(120.0, 40.0)):
                raise RuntimeError("VERIFY_POSE 이동 실패")
            time.sleep(0.35)
            px_ver = bot.get_current_posx()
            check_posx_vs_fk(px_ver, bot.get_current_posj())
            T_bc_ver = posx_to_T(px_ver) @ cal["T_ee_cam"]
            st_ver = dash.wait_fresh_state(min_advances=3, timeout_s=5.0)
            _, img_ver_before = dash.grab_raw_snapshot()
            cv2.imwrite("/tmp/can_verify_before.jpg", img_ver_before)
            target = select_isolated_can(st_ver["vision"]["detections"], cal["K"], cal["dist"], T_bc_ver)
            print("SELECTED CAN:", json.dumps(target, ensure_ascii=False))
            ver_uv = (target["cx"], target["cy"])
            print(f"VERIFY_POSE before: ({round(ver_uv[0],1)}, {round(ver_uv[1],1)})")

            # 3) Centered View 2 directly overhead the target can (zero side-wall parallax)
            tx1, ty1 = target["X_est_mm"], target["Y_est_mm"]
            v2_flange_x = float(np.clip(tx1 - 21.5, 220.0, 580.0))
            v2_flange_y = float(np.clip(ty1 - 43.3, -260.0, 280.0))
            view2_px = [v2_flange_x, v2_flange_y, 460.0, *home_ori]
            if not move_line(bot, view2_px, vel=(60.0, 20.0), acc=(120.0, 40.0)):
                raise RuntimeError("View 2 이동 실패")
            time.sleep(0.35)
            px_v2 = bot.get_current_posx()
            check_posx_vs_fk(px_v2, bot.get_current_posj())
            T_bc_v2 = posx_to_T(px_v2) @ cal["T_ee_cam"]
            st_v2 = dash.wait_fresh_state(min_advances=3, timeout_s=5.0)
            _, img_v2 = dash.grab_raw_snapshot()
            m_v2 = _pick_matching_can(
                st_v2["vision"]["detections"],
                (tx1, ty1),
                (DEFAULT_Z_TABLE_MM + NOMINAL_CAN_HEIGHT_MM) / 1000.0,
                cal["K"], cal["dist"], T_bc_v2,
            )
            if m_v2 is None:
                raise RuntimeError("View 2 중앙 시점에서 대상 캔 재검출 실패")

            # Optional View 3 if baseline from VERIFY_POSE is < 75 mm
            baseline_ver = float(np.linalg.norm(T_bc_v2[:2, 3] - T_bc_ver[:2, 3]) * 1000.0)
            stereo_pair = ("VERIFY", T_bc_ver, target["cx"], target["cy"])
            if baseline_ver < 75.0:
                lat_dx = -90.0 if v2_flange_x > 480.0 else 90.0
                lat_x = float(np.clip(v2_flange_x + lat_dx, 220.0, 600.0))
                view3_px = [lat_x, v2_flange_y, 460.0, *home_ori]
                if move_line(bot, view3_px, vel=(60.0, 20.0), acc=(120.0, 40.0)):
                    time.sleep(0.35)
                    px_v3 = bot.get_current_posx()
                    T_bc_v3 = posx_to_T(px_v3) @ cal["T_ee_cam"]
                    st_v3 = dash.wait_fresh_state(min_advances=3, timeout_s=5.0)
                    m_v3 = _pick_matching_can(
                        st_v3["vision"]["detections"],
                        (m_v2["X_mm"], m_v2["Y_mm"]),
                        (DEFAULT_Z_TABLE_MM + NOMINAL_CAN_HEIGHT_MM) / 1000.0,
                        cal["K"], cal["dist"], T_bc_v3,
                    )
                    if m_v3 is not None:
                        stereo_pair = ("VIEW3_LAT", T_bc_v3, m_v3["cx"], m_v3["cy"])

            # Stereo Z_top estimation with sanity bounds
            o1, d1 = _pixel_ray_base(stereo_pair[2], stereo_pair[3], cal["K"], cal["dist"], stereo_pair[1])
            o2, d2 = _pixel_ray_base(m_v2["cx"], m_v2["cy"], cal["K"], cal["dist"], T_bc_v2)
            z_top_source = f"nominal_{int(NOMINAL_CAN_HEIGHT_MM)}mm"
            z_top_mm = DEFAULT_Z_TABLE_MM + NOMINAL_CAN_HEIGHT_MM
            skew_mm = None
            h_est_mm_log = None
            try:
                p_tri, skew_m = triangulate_rays(o1, d1, o2, d2)
                skew_mm = round(skew_m * 1000.0, 2)
                h_est_mm = float(p_tri[2] * 1000.0) - DEFAULT_Z_TABLE_MM
                h_est_mm_log = round(h_est_mm, 2)
                if 25.0 <= h_est_mm <= 155.0 and skew_m <= 0.025:
                    h_top_mm = min(122.0, h_est_mm * 1.35) if h_est_mm < 85.0 else h_est_mm
                    z_top_mm = DEFAULT_Z_TABLE_MM + h_top_mm
                    z_top_source = f"stereo_{stereo_pair[0]}"
            except Exception:
                pass

            # Re-project centered View 2 pixel at z_top_mm for exact (X_can, Y_can)
            p_can = project_pixel_to_z(m_v2["cx"], m_v2["cy"], z_top_mm / 1000.0, cal["K"], cal["dist"], T_bc_v2)
            X_can_mm, Y_can_mm = float(p_can[0] * 1000.0), float(p_can[1] * 1000.0)
            x1, y1, x2, y2 = [float(v) for v in m_v2["det"]["xyxy"]]
            p_l = project_pixel_to_z(x1, m_v2["cy"], z_top_mm / 1000.0, cal["K"], cal["dist"], T_bc_v2)
            p_r = project_pixel_to_z(x2, m_v2["cy"], z_top_mm / 1000.0, cal["K"], cal["dist"], T_bc_v2)
            d_can_mm = float(np.linalg.norm(p_r - p_l) * 1000.0)
            if not (35.0 <= d_can_mm <= 90.0):
                raise RuntimeError(f"View 2 캔 직경 이상: {d_can_mm:.1f} mm")

            # Draw View 2 diagnostic image
            vis_v2 = img_v2.copy()
            cv2.rectangle(vis_v2, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 80), 3)
            cv2.drawMarker(vis_v2, (int(m_v2["cx"]), int(m_v2["cy"])), (0, 255, 255), cv2.MARKER_CROSS, 24, 3)
            cv2.putText(
                vis_v2,
                f"XY=({X_can_mm:.1f},{Y_can_mm:.1f})mm Ztop={z_top_mm:.1f}mm ({z_top_source}) D={d_can_mm:.1f}mm",
                (16, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (0, 255, 80), 2,
            )
            cv2.imwrite("/tmp/can_view2.jpg", vis_v2)

            z_flange_grasp = clamp_grasp_z_flange_mm(z_top_mm, offset_mm=125.0)
            can_loc = {
                "X_can_mm": round(X_can_mm, 2),
                "Y_can_mm": round(Y_can_mm, 2),
                "z_top_mm": round(z_top_mm, 2),
                "z_top_source": z_top_source,
                "stereo_h_est_mm": h_est_mm_log,
                "stereo_skew_mm": skew_mm,
                "d_can_mm": round(d_can_mm, 1),
                "z_flange_grasp_mm": round(z_flange_grasp, 2),
                "view2_conf": m_v2["det"]["conf"],
            }
            print("CAN LOCATED:", json.dumps(can_loc, ensure_ascii=False))

            # 4) Pre-open fully (0 pulse), approach, descend, grasp
            preopen = run_gripper_drl(bot, OPEN_PULSE, 450, wait_s=1.4, context="preopen")
            if preopen["pos_pulse"] > 25:
                raise RuntimeError(f"완전 개방 실패: pos_pulse={preopen['pos_pulse']}")

            approach_px = [X_can_mm, Y_can_mm, min(485.0, z_top_mm + 240.0), *home_ori]
            grasp_px = [X_can_mm, Y_can_mm, z_flange_grasp, *home_ori]
            if not move_line(bot, approach_px, vel=(60.0, 20.0), acc=(120.0, 40.0)):
                raise RuntimeError("approach 이동 실패")
            if not move_line(bot, grasp_px, vel=(30.0, 15.0), acc=(60.0, 30.0)):
                raise RuntimeError("descend 이동 실패")

            grasp = run_gripper_drl(bot, GRASP_TARGET_PULSE, grasp_ma, wait_s=3.0, context="grasp")
            pulse_ok = 150 <= grasp["pos_pulse"] <= 620
            cur_ok = abs(grasp["cur_ma"]) >= 80
            print(f"GRASP: pulse={grasp['pos_pulse']} (ok={pulse_ok}), cur={grasp['cur_ma']}mA (ok={cur_ok})")

            # 5) Lift high to clear all tabletop items, check lift_hold_ok & vision_ok
            lift_px = [X_can_mm, Y_can_mm, 485.0, *home_ori]
            if not move_line(bot, lift_px, vel=(40.0, 15.0), acc=(80.0, 30.0)):
                raise RuntimeError("lift 이동 실패")
            lift_read = run_gripper_drl(bot, GRASP_TARGET_PULSE, grasp_ma, wait_s=0.45, context="lift_hold_check")
            lift_hold_ok = (
                150 <= lift_read["pos_pulse"] <= 620
                and abs(lift_read["cur_ma"]) >= 70
                and abs(lift_read["pos_pulse"] - grasp["pos_pulse"]) <= 45
            )

            # Move horizontally at Z=485 to VERIFY_POSE
            if not move_line(bot, verify_px, vel=(60.0, 20.0), acc=(120.0, 40.0)):
                raise RuntimeError("VERIFY_POSE 복귀 이동 실패")
            time.sleep(0.35)
            st_ver_after = dash.wait_fresh_state(min_advances=3, timeout_s=5.0)
            _, img_ver_after = dash.grab_raw_snapshot()
            cv2.imwrite("/tmp/can_verify_after.jpg", img_ver_after)
            vision_ok = None
            if ver_uv is not None:
                still_there = False
                for d in st_ver_after["vision"]["detections"]:
                    if str(d.get("cls_name")) == "can" and float(d.get("conf", 0.0)) >= 0.45:
                        x1a, y1a, x2a, y2a = [float(v) for v in d["xyxy"]]
                        if math.hypot(0.5 * (x1a + x2a) - ver_uv[0], 0.5 * (y1a + y2a) - ver_uv[1]) < 80.0:
                            still_there = True
                            break
                vision_ok = not still_there

            gv = {
                "pulse_ok": pulse_ok,
                "cur_ok": cur_ok,
                "lift_hold_ok": lift_hold_ok,
                "vision_ok": vision_ok,
                "grasp_pos_pulse": grasp["pos_pulse"],
                "grasp_cur_ma": grasp["cur_ma"],
                "lift_pos_pulse": lift_read["pos_pulse"],
                "lift_cur_ma": lift_read["cur_ma"],
            }
            print("GRASP_VERIFY:", json.dumps(gv, ensure_ascii=False))

            if not (pulse_ok and cur_ok and lift_hold_ok):
                print("GRASP_VERIFY FAILED — safely aborting throw.")
                if 150 <= lift_read["pos_pulse"] <= 620:
                    # Still holding an object: place it back gently, then release.
                    move_line(bot, lift_px, vel=(50.0, 20.0), acc=(100.0, 40.0))
                    abort_descend_px = [
                        grasp_px[0],
                        grasp_px[1],
                        max(grasp_px[2] + 15.0, 155.0),
                        *grasp_px[3:6],
                    ]
                    move_line(bot, abort_descend_px, vel=(30.0, 15.0), acc=(60.0, 30.0))
                    run_gripper_drl(bot, OPEN_PULSE, 400, wait_s=1.0, context="abort_release")
                    move_line(bot, lift_px, vel=(40.0, 15.0), acc=(80.0, 30.0))
                else:
                    # Empty closed or open jaws: stay high at Z=485, never descend.
                    run_gripper_drl(bot, OPEN_PULSE, 400, wait_s=1.0, context="abort_release")
                move_joint_settled(bot, rec, node, rclpy, HOME_POSJ, vel=20.0, acc=40.0)
                return 4

            # 6) Move smoothly to P_START and throw!
            wps = plan["waypoints"]
            move_joint_settled(bot, rec, node, rclpy, wps["p_mid_trans"], vel=20.0, acc=40.0)
            move_joint_settled(bot, rec, node, rclpy, wps["p_pre_start"], vel=20.0, acc=40.0)
            move_joint_settled(bot, rec, node, rclpy, wps["p_start"], vel=20.0, acc=40.0)

            stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
            rec_cam = LandingCamRecorder(args.landing_cam, rotate_deg=args.landing_cam_rotate)
            cam_started = rec_cam.start()
            if cam_started:
                time.sleep(0.35)
            try:
                throw_res = run_whip_swing_drl(
                    bot, rec, node, rclpy, plan, pre_close_pulse=None, label="stageB_live_can",
                    grasp_current_ma=grasp_ma,
                    open_current_ma=open_ma,
                )
            finally:
                landing_cam_info = rec_cam.stop_and_save(args.out_dir, stamp, post_tail_s=0.8)
            args.out_dir.mkdir(parents=True, exist_ok=True)
            csv_path = args.out_dir / f"marker_can_throw_{stamp}.csv"
            json_path = args.out_dir / f"marker_can_throw_{stamp}.json"
            _write_csv(csv_path, throw_res["times_rel"], throw_res["posj"])

            # 7) Post-throw bin photo at scan pose, then HOME table photo
            scan_pose = sa_doc["scan_pose_posj_deg"]
            if plan.get("profile") == "long":
                move_joint_settled(bot, rec, node, rclpy, wps["p_return_mid"], vel=20.0, acc=40.0)
            else:
                move_joint_settled(bot, rec, node, rclpy, wps["p_pre_start"], vel=20.0, acc=40.0)
            move_joint_settled(bot, rec, node, rclpy, scan_pose, vel=20.0, acc=40.0)
            time.sleep(0.45)
            st_pb = dash.wait_fresh_state(min_advances=2, timeout_s=4.0)
            _, img_bin = dash.grab_raw_snapshot()
            cv2.imwrite("/tmp/post_throw_bin.jpg", img_bin)

            move_joint_settled(bot, rec, node, rclpy, TRANS_HOME_TO_Y, vel=20.0, acc=40.0)
            move_joint_settled(bot, rec, node, rclpy, HOME_POSJ, vel=20.0, acc=40.0)
            time.sleep(0.45)
            dash.wait_fresh_state(min_advances=2, timeout_s=4.0)
            _, img_tbl = dash.grab_raw_snapshot()
            cv2.imwrite("/tmp/post_throw_table.jpg", img_tbl)

            record = {
                "ts": datetime.now(timezone.utc).isoformat(),
                "tag_id": sa_doc["tag_id"],
                "g_xyz_m": sa_doc["g_xyz_m"],
                "plan_used": plan,
                "can_location": can_loc,
                "grasp_current_ma": grasp_ma,
                "open_current_ma": open_ma,
                "preopen": preopen,
                "grasp": grasp,
                "grasp_verify": gv,
                "landing_cam": landing_cam_info,
                "throw": {k: v for k, v in throw_res.items() if k not in ("times_rel", "posj")},
                "csv_path": str(csv_path),
                "json_path": str(json_path),
                "post_bin_frame_id": st_pb["vision"]["frame_id"],
            }
            json_path.write_text(json.dumps(record, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
            print(json.dumps(record, ensure_ascii=False, indent=2))
            return 0 if (throw_res["marker"] == 250 and throw_res["fired"] == 1 and throw_res["final_pos_pulse"] <= 25) else 5
    finally:
        node.destroy_node()
        rclpy.shutdown()


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="AprilTag 36h11 마커 측정 및 WHIP-C45-E5 캔 투척")
    ap.add_argument("--cal-dir", type=Path, default=DEFAULT_CAL_DIR)
    ap.add_argument("--ns", default=common.DEFAULT_NS)
    ap.add_argument("--dashboard-port", type=int, default=8090)
    ap.add_argument("--pin-file", type=Path, default=DEFAULT_PIN_FILE)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_scan = sub.add_parser("scan-bin")
    p_scan.add_argument("--tag-size-m", type=float, default=0.160)
    p_scan.add_argument("--mouth-dy-m", type=float, default=0.120)
    p_scan.add_argument("--mouth-dz-m", type=float, default=-0.125)
    p_scan.add_argument("--k-drag", type=float, default=0.18)
    p_scan.add_argument("--tau-lead-s", type=float, default=0.305)
    p_scan.add_argument("--profile", choices=("auto", "c45", "long"), default="auto")
    p_scan.add_argument("--v-eff", type=float, default=1.0)
    p_scan.add_argument("--target-tag-id", type=int, default=None)
    p_scan.add_argument("--out-json", type=Path, default=DEFAULT_SCAN_JSON)
    p_scan.add_argument("--overlay-out", type=Path, default=DEFAULT_SCAN_OVERLAY)

    p_sa = sub.add_parser("stage-a")
    p_sa.add_argument("--scan-json", type=Path, default=DEFAULT_SCAN_JSON)
    p_sa.add_argument("--mouth-dy-m", type=float, default=None)
    p_sa.add_argument("--mouth-dz-m", type=float, default=None)
    p_sa.add_argument("--k-drag", type=float, default=0.18)
    p_sa.add_argument("--tau-lead-s", type=float, default=0.305)
    p_sa.add_argument("--profile", choices=("auto", "c45", "long"), default="auto")
    p_sa.add_argument("--tau-gripper-s", type=float, default=0.255)
    p_sa.add_argument("--v-eff", type=float, default=1.0)
    p_sa.add_argument("--out-json", type=Path, default=DEFAULT_STAGE_A_JSON)

    p_pt = sub.add_parser("pick-and-throw")
    p_pt.add_argument("--stage-a-json", type=Path, default=DEFAULT_STAGE_A_JSON)
    p_pt.add_argument("--trig-j5-override", type=float, default=None)
    p_pt.add_argument("--grasp-current-ma", type=int, default=GRASP_CURRENT_MA)
    p_pt.add_argument("--open-current-ma", type=int, default=OPEN_BOOST_MA)
    p_pt.add_argument("--vel-scale-override", type=float, default=None)
    p_pt.add_argument("--landing-cam", type=str, default=DEFAULT_LANDING_CAM)
    p_pt.add_argument("--landing-cam-rotate", type=int, choices=(0, 90, 180, 270), default=180)
    return ap


def main() -> int:
    args = build_parser().parse_args()
    if args.cmd == "scan-bin":
        return cmd_scan_bin(args)
    if args.cmd == "stage-a":
        return cmd_stage_a(args)
    if args.cmd == "pick-and-throw":
        return cmd_pick_and_throw(args)
    raise ValueError(args.cmd)


if __name__ == "__main__":
    raise SystemExit(main())
