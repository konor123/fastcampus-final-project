"""Can candidate selection, stereo top-height estimation, grasp Z clamping, and overlays."""
from __future__ import annotations

import math
from typing import Any

import cv2
import numpy as np

from sort_perception.core.geometry import project_pixel_to_z, triangulate_rays

DEFAULT_Z_TABLE_MM = -25.7
NOMINAL_CAN_HEIGHT_MM = 105.0
BIN_MOUTH_SIZE_M = 0.250
GRASP_Z_MIN_MM = 140.0
GRASP_Z_MAX_MM = 260.0


def clamp_grasp_z_flange_mm(z_top_mm: float, offset_mm: float = 130.0) -> float:
    return float(max(GRASP_Z_MIN_MM, min(GRASP_Z_MAX_MM, float(z_top_mm) + float(offset_mm))))


def estimate_can_stereo_z_top_mm(
    o1: np.ndarray,
    d1: np.ndarray,
    o2: np.ndarray,
    d2: np.ndarray,
    stereo_label: str,
    z_table_mm: float = DEFAULT_Z_TABLE_MM,
    nominal_height_mm: float = NOMINAL_CAN_HEIGHT_MM,
    apply_sidewall_boost: bool = True,
) -> tuple[float, str, float | None, float | None]:
    z_top_source = f"nominal_{int(nominal_height_mm)}mm"
    z_top_mm = float(z_table_mm) + float(nominal_height_mm)
    skew_mm = None
    h_est_mm_log = None
    try:
        p_tri, skew_m = triangulate_rays(o1, d1, o2, d2)
        skew_mm = round(skew_m * 1000.0, 2)
        h_est_mm = float(p_tri[2] * 1000.0) - float(z_table_mm)
        h_est_mm_log = round(h_est_mm, 2)
        if 25.0 <= h_est_mm <= 155.0 and skew_m <= 0.025:
            h_top_mm = min(122.0, h_est_mm * 1.35) if (apply_sidewall_boost and h_est_mm < 85.0) else h_est_mm
            z_top_mm = float(z_table_mm) + h_top_mm
            z_top_source = f"stereo_{stereo_label}"
    except Exception:
        pass
    return z_top_mm, z_top_source, h_est_mm_log, skew_mm


def select_isolated_can(
    detections: list[dict[str, Any]],
    K: np.ndarray,
    dist: np.ndarray,
    T_base_cam: np.ndarray,
    z_est_mm: float = DEFAULT_Z_TABLE_MM + NOMINAL_CAN_HEIGHT_MM,
    target_cls: str = "can",
) -> dict[str, Any]:
    others = [d for d in detections if float(d.get("conf", 0.0)) >= 0.20]
    cands = []
    for d in detections:
        if str(d.get("cls_name")) != target_cls:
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
        min_clear = 1e9
        for o in others:
            ox1, oy1, ox2, oy2 = [float(v) for v in o["xyxy"]]
            if abs(ox1 - x1) < 2.0 and abs(oy1 - y1) < 2.0 and str(o.get("cls_name")) == target_cls:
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
        label = "캔" if target_cls == "can" else target_cls
        raise RuntimeError(f"안전 파지 범위 내 고립된 {label}(conf>=0.70)을 찾지 못했습니다.")
    cands.sort(key=lambda c: (c["min_clear_px"], float(c["det"]["conf"])), reverse=True)
    return cands[0]


def pick_matching_can(
    detections: list[dict[str, Any]],
    expected_xy_mm: tuple[float, float],
    z_est_m: float,
    K: np.ndarray,
    dist: np.ndarray,
    T_base_cam: np.ndarray,
    max_dist_mm: float = 95.0,
    target_cls: str = "can",
) -> dict[str, Any] | None:
    best = None
    best_d = 1e9
    for d in detections:
        if str(d.get("cls_name")) != target_cls or float(d.get("conf", 0.0)) < 0.45:
            continue
        x1, y1, x2, y2 = [float(v) for v in d["xyxy"]]
        cx, cy = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
        p_b = project_pixel_to_z(cx, cy, z_est_m, K, dist, T_base_cam)
        err = math.hypot(float(p_b[0] * 1000.0) - expected_xy_mm[0], float(p_b[1] * 1000.0) - expected_xy_mm[1])
        if err < best_d and err <= max_dist_mm:
            best_d = err
            best = {
                "det": d,
                "cx": cx,
                "cy": cy,
                "err_mm": err,
                "X_mm": float(p_b[0] * 1000.0),
                "Y_mm": float(p_b[1] * 1000.0),
            }
    return best


def draw_bin_overlay(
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

    h = tag_size_m / 2.0
    mk_sq = np.array([[-h, h, 0], [h, h, 0], [h, -h, 0], [-h, -h, 0]], dtype=np.float64)
    cv2.polylines(canvas, [_proj_pts(T_cam_marker, mk_sq)], True, (255, 230, 0), 3)
    axes_pts = np.array([[0, 0, 0], [0.10, 0, 0], [0, 0.10, 0], [0, 0, 0.10]], dtype=np.float64)
    ap = _proj_pts(T_cam_marker, axes_pts)
    cv2.line(canvas, tuple(ap[0]), tuple(ap[1]), (0, 0, 255), 3)
    cv2.line(canvas, tuple(ap[0]), tuple(ap[2]), (0, 255, 0), 3)
    cv2.line(canvas, tuple(ap[0]), tuple(ap[3]), (255, 0, 0), 3)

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


def draw_can_view2_overlay(
    img_bgr: np.ndarray,
    xyxy: list[float] | tuple[float, float, float, float],
    center_uv: tuple[float, float],
    x_can_mm: float,
    y_can_mm: float,
    z_top_mm: float,
    z_top_source: str,
    d_can_mm: float,
) -> np.ndarray:
    x1, y1, x2, y2 = [float(v) for v in xyxy]
    vis_v2 = img_bgr.copy()
    cv2.rectangle(vis_v2, (int(x1), int(y1)), (int(x2), int(y2)), (0, 255, 80), 3)
    cv2.drawMarker(vis_v2, (int(center_uv[0]), int(center_uv[1])), (0, 255, 255), cv2.MARKER_CROSS, 24, 3)
    cv2.putText(
        vis_v2,
        f"XY=({x_can_mm:.1f},{y_can_mm:.1f})mm Ztop={z_top_mm:.1f}mm ({z_top_source}) D={d_can_mm:.1f}mm",
        (16, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (0, 255, 80), 2,
    )
    return vis_v2
