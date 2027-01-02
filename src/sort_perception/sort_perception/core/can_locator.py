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

CLASS_TAG_IDS: dict[str, int] = {"pet": 0, "can": 1, "other": 2}
TAG_ID_TO_CLASS: dict[int, str] = {v: k for k, v in CLASS_TAG_IDS.items()}
CLASS_NOMINAL_HEIGHT_MM: dict[str, float] = {"can": 105.0, "pet": 68.0, "other": 70.0}
GRASP_ZONE_X_MM: tuple[float, float] = (240.0, 560.0)
GRASP_ZONE_Y_MM: tuple[float, float] = (-220.0, 270.0)


class NoTargetFoundError(RuntimeError):
    """Raised when no valid target candidate exists inside the safe grasp zone."""


class AmbiguousTargetError(RuntimeError):
    """Raised when two or more same-class candidates are too close to disambiguate."""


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


def _finger_room_mm(c: dict[str, Any]) -> float:
    """Free space beside the open fingers, when the camera source planned the grasp from masks."""
    return float((c["det"].get("grasp") or {}).get("free_mm", 0.0))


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
        raise NoTargetFoundError(f"안전 파지 범위 내 고립된 {label}(conf>=0.70)을 찾지 못했습니다.")
    cands.sort(key=lambda c: (_finger_room_mm(c), c["min_clear_px"], float(c["det"]["conf"])), reverse=True)
    return cands[0]


def select_isolated_target(
    detections: list[dict[str, Any]],
    K: np.ndarray,
    dist: np.ndarray,
    T_base_cam: np.ndarray,
    allowed_classes: tuple[str, ...] = ("can", "pet"),
    nominal_heights_mm: dict[str, float] | None = None,
    min_conf: float = 0.70,
    min_overlap_gap: float = 0.15,
) -> dict[str, Any]:
    allowed = {str(c) for c in allowed_classes}
    heights = CLASS_NOMINAL_HEIGHT_MM if nominal_heights_mm is None else nominal_heights_mm
    others = [d for d in detections if float(d.get("conf", 0.0)) >= 0.20]
    cands: list[dict[str, Any]] = []
    for d in detections:
        cls_name = str(d.get("cls_name", ""))
        if cls_name not in allowed:
            continue
        conf = float(d.get("conf", 0.0))
        if conf < min_conf:
            continue
        gap = d.get("overlap_gap")
        if gap is not None and float(gap) < min_overlap_gap:
            continue
        x1, y1, x2, y2 = [float(v) for v in d["xyxy"]]
        cx, cy = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
        z_est_mm = DEFAULT_Z_TABLE_MM + float(heights.get(cls_name, NOMINAL_CAN_HEIGHT_MM))
        p_b = project_pixel_to_z(cx, cy, z_est_mm / 1000.0, K, dist, T_base_cam)
        xb, yb = float(p_b[0] * 1000.0), float(p_b[1] * 1000.0)
        if not (GRASP_ZONE_X_MM[0] <= xb <= GRASP_ZONE_X_MM[1] and GRASP_ZONE_Y_MM[0] <= yb <= GRASP_ZONE_Y_MM[1]):
            continue
        min_clear = 1e9
        for o in others:
            ox1, oy1, ox2, oy2 = [float(v) for v in o["xyxy"]]
            if abs(ox1 - x1) < 2.0 and abs(oy1 - y1) < 2.0 and str(o.get("cls_name")) == cls_name:
                continue
            dx = max(0.0, ox1 - x2, x1 - ox2)
            dy = max(0.0, oy1 - y2, y1 - oy2)
            dist_px = math.hypot(dx, dy)
            if dist_px < min_clear:
                min_clear = dist_px
        cands.append({
            "cls_name": cls_name,
            "det": d,
            "cx": cx,
            "cy": cy,
            "X_est_mm": round(xb, 2),
            "Y_est_mm": round(yb, 2),
            "min_clear_px": round(min_clear, 1),
        })
    if not cands:
        cls_list = ",".join(sorted(allowed)) or "none"
        raise NoTargetFoundError(f"안전 파지 범위 내 고립된 대상({cls_list}, conf>={min_conf:.2f})을 찾지 못했습니다.")
    cands.sort(key=lambda c: (_finger_room_mm(c), c["min_clear_px"], float(c["det"]["conf"])), reverse=True)
    return cands[0]


def select_target_near_xy(
    detections: list[dict[str, Any]],
    target_xy_mm: tuple[float, float],
    K: np.ndarray,
    dist: np.ndarray,
    T_base_cam: np.ndarray,
    z_est_mm: float,
    target_cls: str,
    max_dist_mm: float = 125.0,
    ambiguity_margin_mm: float = 35.0,
    min_conf: float = 0.50,
) -> dict[str, Any]:
    tx, ty = float(target_xy_mm[0]), float(target_xy_mm[1])
    others = [d for d in detections if float(d.get("conf", 0.0)) >= 0.20]
    cands: list[dict[str, Any]] = []
    for d in detections:
        if str(d.get("cls_name")) != target_cls:
            continue
        conf = float(d.get("conf", 0.0))
        if conf < min_conf:
            continue
        x1, y1, x2, y2 = [float(v) for v in d["xyxy"]]
        cx, cy = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
        p_b = project_pixel_to_z(cx, cy, float(z_est_mm) / 1000.0, K, dist, T_base_cam)
        xb, yb = float(p_b[0] * 1000.0), float(p_b[1] * 1000.0)
        if not (GRASP_ZONE_X_MM[0] <= xb <= GRASP_ZONE_X_MM[1] and GRASP_ZONE_Y_MM[0] <= yb <= GRASP_ZONE_Y_MM[1]):
            continue
        err_mm = math.hypot(xb - tx, yb - ty)
        if err_mm > max_dist_mm:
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
            "cls_name": target_cls,
            "det": d,
            "cx": cx,
            "cy": cy,
            "X_est_mm": round(xb, 2),
            "Y_est_mm": round(yb, 2),
            "err_mm": round(err_mm, 2),
            "min_clear_px": round(min_clear, 1),
        })
    if not cands:
        raise NoTargetFoundError(
            f"선택 위치 ({tx:.0f},{ty:.0f}) mm 반경 {max_dist_mm:.0f} mm 내 안전 파지 가능한 {target_cls}(conf>={min_conf:.2f}) 없음"
        )
    cands.sort(key=lambda c: (c["err_mm"], -float(c["det"]["conf"])))
    if len(cands) >= 2 and (cands[1]["err_mm"] - cands[0]["err_mm"]) < ambiguity_margin_mm:
        raise AmbiguousTargetError(
            f"선택 위치 근처 동일 클래스({target_cls}) 후보가 모호합니다: "
            f"1위 {cands[0]['err_mm']:.1f} mm vs 2위 {cands[1]['err_mm']:.1f} mm (최소 격차 {ambiguity_margin_mm:.0f} mm)"
        )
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
    require_unique: bool = False,
    ambiguity_margin_mm: float = 25.0,
) -> dict[str, Any] | None:
    matches: list[dict[str, Any]] = []
    for d in detections:
        if str(d.get("cls_name")) != target_cls or float(d.get("conf", 0.0)) < 0.45:
            continue
        x1, y1, x2, y2 = [float(v) for v in d["xyxy"]]
        cx, cy = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
        p_b = project_pixel_to_z(cx, cy, z_est_m, K, dist, T_base_cam)
        err = math.hypot(float(p_b[0] * 1000.0) - expected_xy_mm[0], float(p_b[1] * 1000.0) - expected_xy_mm[1])
        if err <= max_dist_mm:
            matches.append({
                "det": d,
                "cx": cx,
                "cy": cy,
                "err_mm": err,
                "X_mm": float(p_b[0] * 1000.0),
                "Y_mm": float(p_b[1] * 1000.0),
            })
    if not matches:
        return None
    matches.sort(key=lambda m: (m["err_mm"], -float(m["det"]["conf"])))
    if require_unique and len(matches) >= 2 and (matches[1]["err_mm"] - matches[0]["err_mm"]) < ambiguity_margin_mm:
        raise AmbiguousTargetError(
            f"재검출 시 동일 클래스({target_cls}) 후보가 모호합니다: "
            f"1위 {matches[0]['err_mm']:.1f} mm vs 2위 {matches[1]['err_mm']:.1f} mm (최소 격차 {ambiguity_margin_mm:.0f} mm)"
        )
    return matches[0]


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
