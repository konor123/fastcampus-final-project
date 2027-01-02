"""Decoupled D455F capture + YOLO inference + atomic FrameBundle dataset capture."""
from __future__ import annotations

import collections
import hashlib
import json
import math
import os
import re
import sys
import threading
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

import cv2
import numpy as np

ALLOWED_SERIAL = "341522302478"
BLOCKED_SERIAL = "313522301601"
SPEC_MIN_Z_M = 0.520
SPEC_CONF_TAU_DEFAULT = 0.75
SPEC_MARGIN_TAU_DEFAULT = 0.15
DIAGNOSTIC_CANDIDATE_CONF = 0.25
DEFAULT_CONF_THRESH = 0.50
STABLE_AFTER_S = 2.0
STALE_AFTER_S = 2.0
RS_SITE_FALLBACK = "/home/umm/.local/lib/python3.12/site-packages"

DEFAULT_Z_TABLE_MM = -25.7
CLASS_NOMINAL_HEIGHT_MM: dict[str, float] = {"can": 105.0, "pet": 68.0, "other": 70.0}
GRASP_ZONE_X_MM: tuple[float, float] = (240.0, 560.0)
GRASP_ZONE_Y_MM: tuple[float, float] = (-220.0, 270.0)

_MOCK_K = np.array(
    [[645.6415405273438, 0.0, 646.6026611328125], [0.0, 645.0780029296875, 420.176513671875], [0.0, 0.0, 1.0]],
    dtype=np.float64,
)
_MOCK_DIST = np.array(
    [-0.054762206971645355, 0.06272073090076447, -0.00016056546883191913, 0.00034611945739015937, -0.020069943740963936],
    dtype=np.float64,
)
_MOCK_T_EE_CAM = np.array(
    [
        [-0.9996165645774358, 0.012143932066865128, 0.02488470888637856, -0.021484799572090242],
        [-0.012080365347259772, -0.9999233758171194, 0.0027031958072132878, 0.04325197455397117],
        [0.024915629542140105, 0.002401542931279088, 0.9996866729111014, 0.03685279876968226],
        [0.0, 0.0, 0.0, 1.0],
    ],
    dtype=np.float64,
)

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))
_SORT_PERCEPTION_ROOT = _REPO_ROOT / "src" / "sort_perception"
if _SORT_PERCEPTION_ROOT.is_dir() and str(_SORT_PERCEPTION_ROOT) not in sys.path:
    sys.path.insert(0, str(_SORT_PERCEPTION_ROOT))

from sort_perception.core.mask_geometry import (  # noqa: E402
    analyze_mask_geometry,
    project_mask_geometry_to_base,
)
from sort_perception.core.physical_prior import estimate_physical_properties  # noqa: E402


def _rz(rad: float) -> np.ndarray:
    c, s = math.cos(rad), math.sin(rad)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)


def _ry(rad: float) -> np.ndarray:
    c, s = math.cos(rad), math.sin(rad)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=np.float64)


def _posx_to_T(posx_mm_deg: list[float] | np.ndarray) -> np.ndarray:
    rx, ry, rz = [math.radians(float(v)) for v in posx_mm_deg[3:6]]
    T = np.eye(4, dtype=np.float64)
    T[:3, :3] = _rz(rx) @ _ry(ry) @ _rz(rz)
    T[:3, 3] = np.array([float(posx_mm_deg[0]), float(posx_mm_deg[1]), float(posx_mm_deg[2])]) / 1000.0
    return T


def _fk_flange_pos_mm(posj_deg: list[float]) -> np.ndarray | None:
    try:
        from tools.throw_bench.common import fk_e0509

        p_fl, _ = fk_e0509(posj_deg, tcp_z_offset_m=0.0)
        return np.asarray(p_fl, dtype=np.float64) * 1000.0
    except Exception:
        return None


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fp:
        for chunk in iter(lambda: fp.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _load_verified_handeye(
    project_root: Path,
    mock_camera: bool = False,
) -> tuple[np.ndarray | None, np.ndarray | None, np.ndarray | None, str | None, bool]:
    cal_dir = project_root / "cal" / "2026-12-21-handeye-341522302478"
    cam_path = cal_dir / "camera.json"
    tee_path = cal_dir / "T_ee_cam.json"
    sums_path = cal_dir / "SHA256SUMS"
    if not (cam_path.is_file() and tee_path.is_file() and sums_path.is_file()):
        if mock_camera:
            return _MOCK_K.copy(), _MOCK_DIST.copy(), _MOCK_T_EE_CAM.copy(), "mock_handeye", True
        return None, None, None, None, False
    expected: dict[str, str] = {}
    for line in sums_path.read_text(encoding="utf-8").splitlines():
        parts = line.strip().split()
        if len(parts) == 2:
            expected[parts[1].lstrip("*")] = parts[0]
    for name, fpath in (("camera.json", cam_path), ("T_ee_cam.json", tee_path)):
        if name not in expected or _sha256_file(fpath) != expected[name]:
            return None, None, None, str(cam_path), False
    cam_data = json.loads(cam_path.read_text(encoding="utf-8"))
    tee_data = json.loads(tee_path.read_text(encoding="utf-8"))
    if str(cam_data.get("serial")) != ALLOWED_SERIAL or str(tee_data.get("camera_serial")) != ALLOWED_SERIAL:
        return None, None, None, str(cam_path), False
    k_mat = np.array(cam_data["K"], dtype=np.float64)
    dist = np.array(cam_data["dist"], dtype=np.float64)
    t_ee_cam = np.array(tee_data["matrix"], dtype=np.float64)
    return k_mat, dist, t_ee_cam, str(cam_path), True


def check_table_view_ready(
    robot_snapshot: dict[str, Any] | None,
    t_ee_cam: np.ndarray | None,
    max_fk_err_mm: float = 10.0,
) -> tuple[bool, np.ndarray | None, str | None]:
    if t_ee_cam is None:
        return False, None, "handeye_missing"
    if not isinstance(robot_snapshot, dict) or not robot_snapshot.get("connected"):
        return False, None, "robot_disconnected"
    if robot_snapshot.get("robot_state") != 1:
        return False, None, "robot_not_standby"
    if robot_snapshot.get("busy"):
        return False, None, "robot_busy"
    age = robot_snapshot.get("posj_age_s")
    if age is None or float(age) > 1.0:
        return False, None, "stale_robot_pose"
    posx = robot_snapshot.get("posx_mm_deg")
    posj = robot_snapshot.get("posj_deg")
    if not (isinstance(posx, list) and len(posx) == 6 and isinstance(posj, list) and len(posj) == 6):
        return False, None, "missing_robot_pose"
    fk_mm = _fk_flange_pos_mm(posj)
    if fk_mm is not None:
        px_mm = np.array([float(posx[0]), float(posx[1]), float(posx[2])], dtype=np.float64)
        if float(np.linalg.norm(px_mm - fk_mm)) > max_fk_err_mm:
            return False, None, "fk_posx_mismatch"
    T_base_cam = _posx_to_T(posx) @ t_ee_cam
    if float(T_base_cam[2, 2]) >= -0.5:
        return False, None, "camera_not_downward"
    return True, T_base_cam, None


def project_pixel_to_table_xy(
    u: float,
    v: float,
    z_est_mm: float,
    robot_snapshot: dict[str, Any] | None,
    k_mat: np.ndarray | None,
    dist: np.ndarray | None,
    t_ee_cam: np.ndarray | None,
    t_base_cam: np.ndarray | None = None,
) -> tuple[float, float, bool] | None:
    if k_mat is None or dist is None or t_ee_cam is None:
        return None
    if t_base_cam is None:
        ready, t_base_cam, _ = check_table_view_ready(robot_snapshot, t_ee_cam)
        if not ready or t_base_cam is None:
            return None
    pts = np.array([[[float(u), float(v)]]], dtype=np.float64)
    und = cv2.undistortPoints(pts, k_mat, dist)
    xn, yn = float(und[0, 0, 0]), float(und[0, 0, 1])
    d_cam = np.array([xn, yn, 1.0], dtype=np.float64)
    d_cam /= np.linalg.norm(d_cam)
    d_base = t_base_cam[:3, :3] @ d_cam
    o_base = t_base_cam[:3, 3]
    if abs(float(d_base[2])) < 1e-6:
        return None
    t = (float(z_est_mm) / 1000.0 - float(o_base[2])) / float(d_base[2])
    if t <= 0.0:
        return None
    p = o_base + t * d_base
    x_mm = float(p[0] * 1000.0)
    y_mm = float(p[1] * 1000.0)
    in_zone = (GRASP_ZONE_X_MM[0] <= x_mm <= GRASP_ZONE_X_MM[1]) and (GRASP_ZONE_Y_MM[0] <= y_mm <= GRASP_ZONE_Y_MM[1])
    return round(x_mm, 1), round(y_mm, 1), bool(in_zone)

DATASET_LABELS = ("pet", "can", "other", "ood_reject", "unlabeled")
LEGACY_LABEL_ALIASES = {"plastic": "pet", "general": "other"}
CLASS_COLORS_BGR = {
    "pet": (235, 190, 40),
    "can": (70, 210, 120),
    "other": (210, 140, 240),
    # Legacy 4-class / 2-class display colors
    "plastic": (235, 190, 40),
    "general": (180, 180, 200),
}

SCHEMA_3CLASS = {0: "pet", 1: "can", 2: "other"}
SCHEMA_4CLASS = {0: "plastic", 1: "can", 2: "general", 3: "other"}
SCHEMA_2CLASS = {0: "plastic", 1: "can"}


def detect_model_schema(model_names: dict[Any, Any] | list[Any] | None) -> tuple[str, frozenset[str] | None]:
    """Classify exact model.names into schema and reject-class set.

    Returns (schema_id, reject_classes_or_None). None means unknown schema -> HOLD all detections.
    """
    if model_names is None:
        return "unknown", None
    if isinstance(model_names, list):
        norm = {int(i): str(v).strip().lower() for i, v in enumerate(model_names)}
    elif isinstance(model_names, dict):
        try:
            norm = {int(k): str(v).strip().lower() for k, v in model_names.items()}
        except (TypeError, ValueError):
            return "unknown", None
    else:
        return "unknown", None

    if norm == SCHEMA_3CLASS:
        # 3-class: id 2 ('other') is a valid destination (bin 2), not unconditional HOLD.
        return "3class", frozenset()
    if norm == SCHEMA_4CLASS:
        # Legacy 4-class: id 3 ('other') has no bin and must HOLD.
        return "4class", frozenset({"other"})
    if norm == SCHEMA_2CLASS:
        return "2class", frozenset()
    return "unknown", None


def compute_iou(a: list[float] | tuple[float, ...], b: list[float] | tuple[float, ...]) -> float:
    x1 = max(float(a[0]), float(b[0]))
    y1 = max(float(a[1]), float(b[1]))
    x2 = min(float(a[2]), float(b[2]))
    y2 = min(float(a[3]), float(b[3]))
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, float(a[2]) - float(a[0])) * max(0.0, float(a[3]) - float(a[1]))
    area_b = max(0.0, float(b[2]) - float(b[0])) * max(0.0, float(b[3]) - float(b[1]))
    denom = area_a + area_b - inter
    return inter / denom if denom > 0.0 else 0.0


def evaluate_spec300_detections(
    raw_dets: list[dict[str, Any]],
    depth_u16: np.ndarray | None,
    depth_scale: float,
    spec_conf_tau: float = SPEC_CONF_TAU_DEFAULT,
    spec_margin_tau: float = SPEC_MARGIN_TAU_DEFAULT,
    overlap_iou_thresh: float = 0.50,
    display_conf: float = 0.05,
    thresholds_frozen: bool = False,
    model_names: dict[Any, Any] | list[Any] | None = None,
    color_bgr: np.ndarray | None = None,
) -> list[dict[str, Any]]:
    """Evaluate raw YOLO detections with SPEC-300 HOLD priority.

    Uses exact model_names schema detection:
    - 3-class {0: 'pet', 1: 'can', 2: 'other'}: 'other' is valid bin-2 candidate (not unconditional HOLD).
    - Legacy 4-class {0: 'plastic', 1: 'can', 2: 'general', 3: 'other'}: 'other' always HOLDs ('class_other').
    - Unknown schema: every detection HOLDs ('unknown_model_schema').
    Never maps unknown/low-conf detections to 'other' or 'general'.
    Reports overlapping different-class score gaps honestly as 'overlap_gap'
    (not same-anchor logit margins). Per-detection depth metrics
    (depth_valid_ratio, depth_invalid_ratio, depth_median_m) are still
    calculated for telemetry and capture, while depth_sparse and below_min_z
    are not added to hold_reasons.
    """
    if model_names is not None:
        schema_id, reject_classes = detect_model_schema(model_names)
    else:
        # Backwards-compatible fallback only when callers omit model_names in unit tests.
        seen_cls = {str(d.get("cls_name", "")).strip().lower() for d in raw_dets}
        if "plastic" in seen_cls or "general" in seen_cls:
            schema_id, reject_classes = "4class", frozenset({"other"})
        elif seen_cls <= {"pet", "can", "other"}:
            schema_id, reject_classes = "3class", frozenset()
        else:
            schema_id, reject_classes = "unknown", None

    ordered = sorted(raw_dets, key=lambda d: float(d["conf"]), reverse=True)
    h, w = (depth_u16.shape[:2] if depth_u16 is not None else (0, 0))
    results: list[dict[str, Any]] = []

    for idx, det in enumerate(ordered):
        conf = float(det["conf"])
        if conf < display_conf:
            continue
        cls_name = str(det["cls_name"])
        xyxy = [float(v) for v in det["xyxy"]]

        overlap_class: str | None = None
        overlap_conf: float | None = None
        overlap_gap: float | None = None
        for j, other in enumerate(ordered):
            if j == idx or str(other["cls_name"]) == cls_name:
                continue
            if compute_iou(xyxy, other["xyxy"]) >= overlap_iou_thresh:
                oc = float(other["conf"])
                if overlap_conf is None or oc > overlap_conf:
                    overlap_class = str(other["cls_name"])
                    overlap_conf = oc
                    overlap_gap = round(conf - oc, 4)

        mask_area = det.get("mask_area_px")
        depth_valid_ratio: float | None = None
        depth_median_m: float | None = None
        if depth_u16 is not None and depth_u16.size > 0 and depth_scale > 0.0:
            mask_full = det.get("mask_full")
            if mask_full is not None and mask_full.shape == (h, w) and mask_full.any():
                vals = depth_u16[mask_full]
                valid = vals > 0
                depth_valid_ratio = float(valid.mean())
                if valid.any():
                    depth_median_m = float(np.median(vals[valid]) * depth_scale)
            else:
                xi1, yi1 = max(0, int(xyxy[0])), max(0, int(xyxy[1]))
                xi2, yi2 = min(w, int(xyxy[2])), min(h, int(xyxy[3]))
                roi = depth_u16[yi1:yi2, xi1:xi2]
                if roi.size > 0:
                    valid = roi > 0
                    depth_valid_ratio = float(valid.mean())
                    if valid.any():
                        depth_median_m = float(np.median(roi[valid]) * depth_scale)

        hard_reasons: list[str] = []
        if reject_classes is None:
            hard_reasons.append("unknown_model_schema")
        elif cls_name.strip().lower() in reject_classes:
            hard_reasons.append("class_other")
        if conf < spec_conf_tau:
            hard_reasons.append("low_conf")
        if overlap_class is not None and (conf - float(overlap_conf)) < spec_margin_tau:
            hard_reasons.append("narrow_overlap_gap")

        hold_reasons = list(hard_reasons)
        if not thresholds_frozen:
            hold_reasons.append("unfrozen_thresholds_no_5frame_vote")

        mask_geom = analyze_mask_geometry(det.get("mask_full"), color_bgr=color_bgr, cls_name=cls_name)

        results.append(
            {
                "cls_id": int(det.get("cls_id", -1)),
                "cls_name": cls_name,
                "schema": schema_id,
                "conf": round(conf, 4),
                "xyxy": [round(v, 1) for v in xyxy],
                "bbox_wh": [round(xyxy[2] - xyxy[0], 1), round(xyxy[3] - xyxy[1], 1)],
                "mask_area_px": int(mask_area) if mask_area is not None else None,
                "mask_geom_valid": mask_geom["mask_geom_valid"],
                "mask_solidity": mask_geom["mask_solidity"],
                "mask_compactness": mask_geom["mask_compactness"],
                "mask_rectangularity": mask_geom["mask_rectangularity"],
                "mask_aspect_ratio": mask_geom["mask_aspect_ratio"],
                "mask_wrinkle_density": mask_geom["mask_wrinkle_density"],
                "mask_color_chroma_med": mask_geom["mask_color_chroma_med"],
                "mask_color_lab_std": mask_geom["mask_color_lab_std"],
                "mask_grasp_uv": mask_geom["mask_grasp_uv"],
                "mask_chord_uv": mask_geom["mask_chord_uv"],
                "mask_w_vis_px": mask_geom["mask_w_vis_px"],
                "mask_yaw_img_rad": mask_geom["mask_yaw_img_rad"],
                "mask_yaw_informative": mask_geom["mask_yaw_informative"],
                "mask_grasp_method": mask_geom["mask_grasp_method"],
                "mask_j6_mode_hint": mask_geom["mask_j6_mode_hint"],
                "mask_wide_end": mask_geom["mask_wide_end"],
                "mask_width_asym_ratio": mask_geom["mask_width_asym_ratio"],
                "mask_cap_blob_hint": mask_geom["mask_cap_blob_hint"],
                "mask_cap_end": mask_geom["mask_cap_end"],
                "mask_cap_score": mask_geom["mask_cap_score"],
                "mask_major_endpoints_uv": mask_geom["mask_major_endpoints_uv"],
                "mask_visual_prior": mask_geom["mask_visual_prior"],
                "overlap_class": overlap_class,
                "overlap_conf": round(overlap_conf, 4) if overlap_conf is not None else None,
                "overlap_gap": overlap_gap,
                "margin_note": "overlap_box_gap" if overlap_class is not None else "unavailable_single_pass",
                "depth_valid_ratio": round(depth_valid_ratio, 4) if depth_valid_ratio is not None else None,
                "depth_invalid_ratio": (
                    round(1.0 - depth_valid_ratio, 4) if depth_valid_ratio is not None else None
                ),
                "depth_median_m": round(depth_median_m, 4) if depth_median_m is not None else None,
                "diagnostic_only": conf < DIAGNOSTIC_CANDIDATE_CONF,
                "would_pass_thresholds": len(hard_reasons) == 0,
                "decision": "PASS" if len(hold_reasons) == 0 else "HOLD",
                "hold_reasons": hold_reasons,
                "first_hold_reason": hold_reasons[0] if hold_reasons else None,
            }
        )
    return results


def _import_pyrealsense2():
    try:
        import pyrealsense2 as rs  # type: ignore

        return rs
    except ImportError:
        if os.path.isdir(RS_SITE_FALLBACK) and RS_SITE_FALLBACK not in sys.path:
            # Append only so venv numpy/cv2 are never shadowed.
            sys.path.append(RS_SITE_FALLBACK)
        import pyrealsense2 as rs  # type: ignore

        return rs


def discover_models(project_root: Path) -> list[dict[str, str]]:
    candidates = [
        ("3class_pet_can_other", "3클래스 PET/CAN/OTHER (YOLO11s-seg)", "models/yolo11s_seg_3class_pet_can_other/best.pt"),
        ("4class_taco_aihub", "구 4클래스 TACO+AI-Hub (YOLO11s-seg)", "models/yolo11s_seg_4class_taco_aihub/best.pt"),
        ("4class_taco", "구 4클래스 TACO 단독 (YOLO11s-seg)", "models/yolo11s_seg_4class_taco/best.pt"),
        ("2class_baseline", "구 2클래스 베이스라인 (Detect)", "runs/plastic_can_baseline/weights/best.pt"),
    ]
    out = []
    for key, label, rel in candidates:
        full = project_root / rel
        if full.exists():
            out.append({"key": key, "label": label, "path": str(full), "rel_path": rel})
    return out


def _load_camera_intrinsics(project_root: Path) -> tuple[np.ndarray | None, np.ndarray | None, str | None]:
    cal_path = project_root / "cal" / "2026-12-21-handeye-341522302478" / "camera.json"
    if not cal_path.exists():
        return None, None, None
    data = json.loads(cal_path.read_text(encoding="utf-8"))
    k_mat = np.array(data["K"], dtype=np.float64)
    dist = np.array(data["dist"], dtype=np.float64)
    return k_mat, dist, str(cal_path)


def _slugify(text: str) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9_-]+", "_", text.strip())
    return cleaned.strip("_")[:32] or "sample"


def _make_mock_frame(tick: int) -> tuple[np.ndarray, np.ndarray, float]:
    """Synthetic 1280x800 workbench frame with PET & crumpled paper shapes."""
    h, w = 800, 1280
    img = np.full((h, w, 3), (186, 188, 190), dtype=np.uint8)
    # Optical breadboard M6 holes on 25 mm grid (left region)
    for gy in range(40, 740, 48):
        for gx in range(200, 560, 48):
            cv2.circle(img, (gx, gy), 5, (72, 74, 78), -1)
    # Red/black PET bottle silhouette
    shift = int(4 * np.sin(tick * 0.25))
    pts = np.array(
        [[420 + shift, 550], [490 + shift, 580], [670 + shift, 355], [605 + shift, 305]],
        dtype=np.int32,
    )
    cv2.fillPoly(img, [pts], (58, 72, 185))
    cv2.circle(img, (440 + shift, 575), 34, (32, 34, 38), -1)
    cv2.putText(img, "PET", (510 + shift, 455), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (240, 240, 245), 2)
    # Crumpled paper ball (general)
    cv2.circle(img, (690, 485), 52, (208, 210, 215), -1)
    cv2.polylines(
        img,
        [np.array([[655, 470], [685, 450], [722, 482], [690, 520], [662, 495]], np.int32)],
        False,
        (135, 138, 145),
        2,
    )
    # Sparse depth map (~10.5% validity mimicking real D455F below Min-Z on breadboard)
    rng = np.random.default_rng(tick % 17)
    depth = np.zeros((h, w), dtype=np.uint16)
    mask = rng.random((h, w)) < 0.105
    depth[mask] = rng.integers(760, 820, size=int(mask.sum()), dtype=np.uint16)
    # Add realistic sub-Min-Z return on PET region
    pet_mask = np.zeros((h, w), dtype=np.uint8)
    cv2.fillPoly(pet_mask, [pts], 1)
    pet_valid = (pet_mask > 0) & (rng.random((h, w)) < 0.087)
    depth[pet_valid] = 498
    return img, depth, 0.001


@dataclass(frozen=True)
class RawFrame:
    camera_gen: int
    frame_id: int
    t_capture_mono: float
    t_capture_wall: float
    color_bgr: np.ndarray
    depth_u16: np.ndarray | None
    depth_scale: float
    serial: str


@dataclass(frozen=True)
class FrameBundle:
    camera_gen: int
    frame_id: int
    t_capture_mono: float
    t_capture_wall: float
    serial: str
    model_key: str
    conf_thresh: float
    iou_thresh: float
    infer_ms: float
    raw_bgr: np.ndarray
    depth_u16: np.ndarray | None
    depth_scale: float
    overlay_jpeg: bytes
    raw_jpeg: bytes
    depth_jpeg: bytes
    detections: list[dict[str, Any]]
    markers: dict[str, list[dict[str, Any]]]
    depth_stats: dict[str, Any]
    robot_snapshot: dict[str, Any] | None = None
    extra: dict[str, Any] = field(default_factory=dict)
    raw_masks: dict[int, np.ndarray] = field(default_factory=dict)


class VisionWorker:
    """Two-thread pipeline: capture -> latest-1 slot -> inference/encoding -> FrameBundle."""

    def __init__(
        self,
        project_root: Path | str,
        mock_camera: bool = False,
        default_model: str = "3class_pet_can_other",
        robot_snapshot_fn: Callable[[], dict[str, Any] | None] | None = None,
        jpeg_quality: int = 80,
    ):
        self.project_root = Path(project_root).resolve()
        self.mock_camera = bool(mock_camera)
        self.robot_snapshot_fn = robot_snapshot_fn
        self.jpeg_quality = int(jpeg_quality)
        self.capture_root = self.project_root / "datasets" / "field_captures"

        self.models = discover_models(self.project_root)
        self.model_map = {m["key"]: m for m in self.models}
        self._k_mat, self._dist, self._t_ee_cam, self._cal_path, self._cal_verified = _load_verified_handeye(
            self.project_root, mock_camera=self.mock_camera
        )
        self._select_lock = threading.Lock()
        self._selected_previews: dict[str, bytes] = {}
        self._selected_order: list[str] = []
        self._track_lock = threading.Lock()
        self._next_track_id = 1
        self._tracks: dict[int, dict[str, Any]] = {}
        self._recent_bundles: collections.deque[FrameBundle] = collections.deque(maxlen=15)

        self._cfg_lock = threading.Lock()
        self._config = {
            "model_key": default_model if default_model in self.model_map else (self.models[0]["key"] if self.models else "mock"),
            "conf_thresh": DEFAULT_CONF_THRESH,
            "iou_thresh": 0.45,
            "show_masks": True,
            "show_boxes": True,
            "detect_markers": True,
            "spec_conf_tau": SPEC_CONF_TAU_DEFAULT,
            "spec_margin_tau": SPEC_MARGIN_TAU_DEFAULT,
        }

        self._mailbox_lock = threading.Lock()
        self._mailbox_event = threading.Event()
        self._pending_frame: RawFrame | None = None

        self._bundle_cond = threading.Condition()
        self._bundle: FrameBundle | None = None
        self._camera_gen = 0
        self._frame_seq = 0

        self._status_lock = threading.Lock()
        self._camera_status: dict[str, Any] = {
            "connected": False,
            "mock": self.mock_camera,
            "serial": ALLOWED_SERIAL if self.mock_camera else None,
            "serial_ok": self.mock_camera,
            "error": None,
            "capture_fps": 0.0,
            "infer_fps": 0.0,
            "device": "mock" if self.mock_camera else "cpu",
            "model_error": None,
            "depth_resolution": "1280x720->1280x800",
            "color_resolution": "1280x800",
            "cal_path": self._cal_path,
        }

        self._freeze_lock = threading.Lock()
        self._frozen: dict[str, FrameBundle] = {}
        self._freeze_order: list[str] = []

        self._loaded_model_key: str | None = None
        self._loaded_model: Any = None
        self._stop_event = threading.Event()
        self._cap_thread: threading.Thread | None = None
        self._inf_thread: threading.Thread | None = None

    def start(self) -> None:
        if self._cap_thread is not None:
            return
        self._stop_event.clear()
        self._cap_thread = threading.Thread(target=self._capture_loop, name="vision_capture", daemon=True)
        self._inf_thread = threading.Thread(target=self._infer_loop, name="vision_infer", daemon=True)
        self._cap_thread.start()
        self._inf_thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        self._mailbox_event.set()
        with self._bundle_cond:
            self._bundle_cond.notify_all()
        for t in (self._cap_thread, self._inf_thread):
            if t is not None:
                t.join(timeout=3.0)
        self._cap_thread = None
        self._inf_thread = None

    def get_config(self) -> dict[str, Any]:
        with self._cfg_lock:
            return dict(self._config)

    def update_config(self, patch: dict[str, Any]) -> dict[str, Any]:
        with self._cfg_lock:
            if "model_key" in patch and patch["model_key"] is not None:
                mk = str(patch["model_key"])
                if not self.mock_camera and mk not in self.model_map:
                    raise ValueError(f"지원하지 않는 모델 키입니다: {mk}")
                self._config["model_key"] = mk
            if "conf_thresh" in patch and patch["conf_thresh"] is not None:
                val = float(patch["conf_thresh"])
                if not 0.05 <= val <= 0.95:
                    raise ValueError("conf_thresh는 0.05..0.95 범위여야 합니다.")
                self._config["conf_thresh"] = round(val, 2)
            if "iou_thresh" in patch and patch["iou_thresh"] is not None:
                val = float(patch["iou_thresh"])
                if not 0.10 <= val <= 0.90:
                    raise ValueError("iou_thresh는 0.10..0.90 범위여야 합니다.")
                self._config["iou_thresh"] = round(val, 2)
            if "spec_conf_tau" in patch and patch["spec_conf_tau"] is not None:
                val = float(patch["spec_conf_tau"])
                if not 0.25 <= val <= 0.99:
                    raise ValueError("spec_conf_tau는 0.25..0.99 범위여야 합니다.")
                self._config["spec_conf_tau"] = round(val, 2)
            if "spec_margin_tau" in patch and patch["spec_margin_tau"] is not None:
                val = float(patch["spec_margin_tau"])
                if not 0.0 <= val <= 0.80:
                    raise ValueError("spec_margin_tau는 0.00..0.80 범위여야 합니다.")
                self._config["spec_margin_tau"] = round(val, 2)
            for key in ("show_masks", "show_boxes", "detect_markers"):
                if key in patch and patch[key] is not None:
                    self._config[key] = bool(patch[key])
            return dict(self._config)

    def _set_status(self, **kwargs: Any) -> None:
        with self._status_lock:
            self._camera_status.update(kwargs)

    def _push_mailbox(self, frame: RawFrame) -> None:
        with self._mailbox_lock:
            self._pending_frame = frame
            self._mailbox_event.set()

    def _pop_mailbox(self, timeout_s: float = 0.5) -> RawFrame | None:
        if not self._mailbox_event.wait(timeout=timeout_s):
            return None
        with self._mailbox_lock:
            frame = self._pending_frame
            self._pending_frame = None
            self._mailbox_event.clear()
            return frame

    def _clear_mailbox(self) -> None:
        with self._mailbox_lock:
            self._pending_frame = None
            self._mailbox_event.clear()

    def _capture_loop(self) -> None:
        if self.mock_camera:
            self._capture_mock_loop()
            return
        backoff = 1.0
        while not self._stop_event.is_set():
            pipe = None
            try:
                rs = _import_pyrealsense2()
                pipe = rs.pipeline()
                cfg = rs.config()
                cfg.enable_stream(rs.stream.color, 1280, 800, rs.format.bgr8, 30)
                cfg.enable_stream(rs.stream.depth, 1280, 720, rs.format.z16, 30)
                prof = pipe.start(cfg)
                dev = prof.get_device()
                serial = dev.get_info(rs.camera_info.serial_number)
                if serial == BLOCKED_SERIAL:
                    raise RuntimeError(f"구형 카메라 시리얼 {BLOCKED_SERIAL} 감지: SPEC-000 기준 사용 금지")
                depth_scale = float(dev.first_depth_sensor().get_depth_scale())
                align = rs.align(rs.stream.color)
                self._camera_gen += 1
                gen = self._camera_gen
                self._clear_mailbox()
                self._set_status(
                    connected=True,
                    serial=serial,
                    serial_ok=(serial == ALLOWED_SERIAL),
                    error=None if serial == ALLOWED_SERIAL else f"허용되지 않은 시리얼: {serial}",
                    depth_scale=depth_scale,
                )
                backoff = 1.0
                # Short warmup for auto-exposure.
                for _ in range(10):
                    if self._stop_event.is_set():
                        return
                    pipe.wait_for_frames(timeout_ms=3000)

                fps_t0 = time.monotonic()
                fps_n = 0
                while not self._stop_event.is_set():
                    fs = pipe.wait_for_frames(timeout_ms=3000)
                    aligned = align.process(fs)
                    cf = aligned.get_color_frame()
                    df = aligned.get_depth_frame()
                    if not cf:
                        continue
                    t_mono = time.monotonic()
                    t_wall = time.time()
                    color = np.asanyarray(cf.get_data()).copy()
                    depth = np.asanyarray(df.get_data()).copy() if df else None
                    self._frame_seq += 1
                    self._push_mailbox(
                        RawFrame(
                            camera_gen=gen,
                            frame_id=self._frame_seq,
                            t_capture_mono=t_mono,
                            t_capture_wall=t_wall,
                            color_bgr=color,
                            depth_u16=depth,
                            depth_scale=depth_scale,
                            serial=serial,
                        )
                    )
                    fps_n += 1
                    dt = t_mono - fps_t0
                    if dt >= 1.0:
                        self._set_status(capture_fps=round(fps_n / dt, 1))
                        fps_t0 = t_mono
                        fps_n = 0
            except Exception as exc:
                self._set_status(connected=False, error=str(exc)[:240], capture_fps=0.0)
                self._clear_mailbox()
                time.sleep(backoff)
                backoff = min(10.0, backoff * 2.0)
            finally:
                if pipe is not None:
                    try:
                        pipe.stop()
                    except Exception:
                        pass

    def _capture_mock_loop(self) -> None:
        self._camera_gen += 1
        gen = self._camera_gen
        self._set_status(
            connected=True,
            serial=ALLOWED_SERIAL,
            serial_ok=True,
            error=None,
            depth_scale=0.001,
        )
        tick = 0
        fps_t0 = time.monotonic()
        fps_n = 0
        while not self._stop_event.is_set():
            tick += 1
            color, depth, dscale = _make_mock_frame(tick)
            t_mono = time.monotonic()
            t_wall = time.time()
            self._frame_seq += 1
            self._push_mailbox(
                RawFrame(
                    camera_gen=gen,
                    frame_id=self._frame_seq,
                    t_capture_mono=t_mono,
                    t_capture_wall=t_wall,
                    color_bgr=color,
                    depth_u16=depth,
                    depth_scale=dscale,
                    serial=ALLOWED_SERIAL,
                )
            )
            fps_n += 1
            if t_mono - fps_t0 >= 1.0:
                self._set_status(capture_fps=round(fps_n / (t_mono - fps_t0), 1))
                fps_t0 = t_mono
                fps_n = 0
            time.sleep(0.08)

    def _ensure_model(self, model_key: str) -> tuple[Any, str]:
        if self.mock_camera:
            return None, "mock"
        if self._loaded_model is not None and self._loaded_model_key == model_key:
            return self._loaded_model, self._camera_status.get("device", "cpu")
        info = self.model_map.get(model_key)
        if not info:
            raise RuntimeError(f"모델 파일 없음: {model_key}")
        import torch
        from ultralytics import YOLO

        device = "cuda:0" if torch.cuda.is_available() else "cpu"
        model = YOLO(info["path"])
        self._loaded_model = model
        self._loaded_model_key = model_key
        self._set_status(device=device, model_error=None)
        return model, device

    def _detect_markers(self, gray: np.ndarray) -> dict[str, list[dict[str, Any]]]:
        out: dict[str, list[dict[str, Any]]] = {"apriltag_36h11": [], "aruco_4x4_50": []}
        specs = (
            ("apriltag_36h11", cv2.aruco.DICT_APRILTAG_36H11, 0.160),
            ("aruco_4x4_50", cv2.aruco.DICT_4X4_50, 0.060),
        )
        for name, dconst, size_m in specs:
            try:
                adict = cv2.aruco.getPredefinedDictionary(dconst)
                if hasattr(cv2.aruco, "ArucoDetector"):
                    det = cv2.aruco.ArucoDetector(adict, cv2.aruco.DetectorParameters())
                    corners, ids, _ = det.detectMarkers(gray)
                else:
                    corners, ids, _ = cv2.aruco.detectMarkers(
                        gray, adict, parameters=cv2.aruco.DetectorParameters_create()
                    )
                if ids is None:
                    continue
                half = size_m / 2.0
                obj_pts = np.array(
                    [[-half, half, 0], [half, half, 0], [half, -half, 0], [-half, -half, 0]],
                    dtype=np.float64,
                )
                for c, mid in zip(corners, ids.ravel()):
                    pts = c[0].astype(np.float64)
                    if name == "apriltag_36h11":
                        # SPEC-200 corner reorder equivalence with apriltag_ros
                        pts_pnp = pts[[2, 3, 0, 1]]
                    else:
                        pts_pnp = pts
                    dist_mm = None
                    if self._k_mat is not None and self._dist is not None:
                        ok, _, tvec = cv2.solvePnP(
                            obj_pts, pts_pnp, self._k_mat, self._dist, flags=cv2.SOLVEPNP_IPPE_SQUARE
                        )
                        if ok:
                            dist_mm = round(float(np.linalg.norm(tvec)) * 1000.0, 1)
                    out[name].append(
                        {
                            "id": int(mid),
                            "corners": [[round(float(x), 1), round(float(y), 1)] for x, y in pts],
                            "distance_mm": dist_mm,
                        }
                    )
            except Exception:
                continue
        return out

    def _run_mock_inference(self, frame: RawFrame) -> tuple[list[dict[str, Any]], float]:
        t0 = time.perf_counter()
        h, w = frame.color_bgr.shape[:2]
        pet_mask = np.zeros((h, w), dtype=np.uint8)
        pet_pts = np.array([[420, 550], [490, 580], [670, 355], [605, 305]], dtype=np.int32)
        cv2.fillPoly(pet_mask, [pet_pts], 1)
        other_mask = np.zeros((h, w), dtype=np.uint8)
        cv2.circle(other_mask, (690, 485), 52, 1, -1)
        raw_dets = [
            {
                "cls_id": 0,
                "cls_name": "pet",
                "conf": 0.685,
                "xyxy": [400.0, 290.0, 690.0, 615.0],
                "mask_area_px": int(pet_mask.sum()),
                "mask_full": pet_mask > 0,
            },
            {
                "cls_id": 2,
                "cls_name": "other",
                "conf": 0.442,
                "xyxy": [635.0, 430.0, 745.0, 540.0],
                "mask_area_px": int(other_mask.sum()),
                "mask_full": other_mask > 0,
            },
        ]
        time.sleep(0.01)
        return raw_dets, round((time.perf_counter() - t0) * 1000.0, 1)

    def _run_yolo_inference(self, model: Any, device: str, frame: RawFrame, cfg: dict[str, Any]) -> tuple[list[dict[str, Any]], float]:
        t0 = time.perf_counter()
        dev_arg = 0 if device.startswith("cuda") else "cpu"
        # Run low-conf pass (0.05) so overlapping rival classes can be reported as overlap_gap.
        res = model.predict(
            frame.color_bgr,
            imgsz=640,
            conf=0.05,
            iou=float(cfg["iou_thresh"]),
            device=dev_arg,
            verbose=False,
        )[0]
        infer_ms = round((time.perf_counter() - t0) * 1000.0, 1)
        h, w = frame.color_bgr.shape[:2]
        raw_dets: list[dict[str, Any]] = []
        boxes = res.boxes
        masks = res.masks
        if boxes is None:
            return raw_dets, infer_ms
        for i in range(len(boxes)):
            cls_id = int(boxes.cls[i].item())
            cls_name = str(model.names[cls_id])
            conf = float(boxes.conf[i].item())
            xyxy = [float(v) for v in boxes.xyxy[i].tolist()]
            mask_full = None
            mask_area = None
            if masks is not None and masks.data is not None and i < len(masks.data):
                mk = masks.data[i].cpu().numpy()
                mask_full = cv2.resize(mk, (w, h), interpolation=cv2.INTER_NEAREST) > 0.5
                mask_area = int(mask_full.sum())
            raw_dets.append(
                {
                    "cls_id": cls_id,
                    "cls_name": cls_name,
                    "conf": conf,
                    "xyxy": xyxy,
                    "mask_area_px": mask_area,
                    "mask_full": mask_full,
                }
            )
        return raw_dets, infer_ms

    def _colorize_depth(self, depth_u16: np.ndarray | None, depth_scale: float) -> tuple[np.ndarray, dict[str, Any]]:
        if depth_u16 is None or depth_u16.size == 0:
            blank = np.zeros((800, 1280, 3), dtype=np.uint8)
            cv2.putText(blank, "NO DEPTH", (520, 410), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (120, 120, 120), 2)
            return blank, {
                "valid_ratio": 0.0,
                "invalid_ratio": 1.0,
                "min_m": None,
                "median_m": None,
                "below_min_z_ratio": 0.0,
                "min_z_m": SPEC_MIN_Z_M,
            }
        valid = depth_u16 > 0
        valid_ratio = float(valid.mean())
        z_m = depth_u16[valid].astype(np.float32) * float(depth_scale) if valid.any() else np.array([], dtype=np.float32)
        below_min_z_ratio = float((z_m < SPEC_MIN_Z_M).mean()) if z_m.size else 0.0
        clipped = np.clip((depth_u16.astype(np.float32) * depth_scale - 0.35) / 1.15, 0.0, 1.0)
        gray8 = (clipped * 255.0).astype(np.uint8)
        vis = cv2.applyColorMap(gray8, cv2.COLORMAP_TURBO)
        vis[~valid] = (12, 14, 18)
        stats = {
            "valid_ratio": round(valid_ratio, 4),
            "invalid_ratio": round(1.0 - valid_ratio, 4),
            "min_m": round(float(z_m.min()), 3) if z_m.size else None,
            "median_m": round(float(np.median(z_m)), 3) if z_m.size else None,
            "below_min_z_ratio": round(below_min_z_ratio, 4),
            "min_z_m": SPEC_MIN_Z_M,
        }
        return vis, stats

    def _draw_overlay(
        self,
        raw_bgr: np.ndarray,
        raw_dets: list[dict[str, Any]],
        evaluated: list[dict[str, Any]],
        markers: dict[str, list[dict[str, Any]]],
        cfg: dict[str, Any],
    ) -> np.ndarray:
        canvas = raw_bgr.copy()
        show_masks = bool(cfg["show_masks"])
        show_boxes = bool(cfg["show_boxes"])
        conf_thresh = float(cfg["conf_thresh"])

        if show_masks:
            for d in raw_dets:
                if float(d["conf"]) < conf_thresh:
                    continue
                mk = d.get("mask_full")
                if mk is None:
                    continue
                col = np.array(CLASS_COLORS_BGR.get(str(d["cls_name"]), (180, 180, 180)), dtype=np.uint8)
                roi = canvas[mk]
                canvas[mk] = (roi * 0.55 + col * 0.45).astype(np.uint8)

        for ev in evaluated:
            if float(ev["conf"]) < conf_thresh:
                continue
            x1, y1, x2, y2 = [int(round(v)) for v in ev["xyxy"]]
            color = CLASS_COLORS_BGR.get(ev["cls_name"], (180, 180, 180))
            if show_boxes:
                thickness = 2 if ev["diagnostic_only"] else 3
                cv2.rectangle(canvas, (x1, y1), (x2, y2), color, thickness)
            tag = f"{ev['cls_name']} {ev['conf']:.2f}"
            if ev["decision"] == "HOLD":
                tag += " [HOLD]"
            if ev["overlap_gap"] is not None:
                tag += f" gap={ev['overlap_gap']:.2f}"
            (tw, th), _ = cv2.getTextSize(tag, cv2.FONT_HERSHEY_SIMPLEX, 0.58, 2)
            ty = max(th + 8, y1 - 6)
            cv2.rectangle(canvas, (x1, ty - th - 6), (x1 + tw + 8, ty + 4), color, -1)
            cv2.putText(canvas, tag, (x1 + 4, ty - 2), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (15, 18, 22), 2)

        if cfg["detect_markers"]:
            for mtype, items in markers.items():
                mcolor = (0, 230, 255) if mtype == "apriltag_36h11" else (80, 255, 140)
                short = "TAG" if mtype == "apriltag_36h11" else "ARU"
                for item in items:
                    pts = np.array(item["corners"], dtype=np.int32).reshape((-1, 1, 2))
                    cv2.polylines(canvas, [pts], True, mcolor, 2)
                    cx, cy = int(pts[:, 0, 0].mean()), int(pts[:, 0, 1].mean())
                    label = f"{short}#{item['id']}"
                    if item.get("distance_mm") is not None:
                        label += f" {item['distance_mm']:.0f}mm"
                    cv2.putText(canvas, label, (cx - 40, cy), cv2.FONT_HERSHEY_SIMPLEX, 0.55, mcolor, 2)
        return canvas

    def _assign_track_ids(self, evaluated: list[dict[str, Any]], frame_id: int) -> None:
        with self._track_lock:
            used_tids: set[int] = set()
            for ev in evaluated:
                cls_name = str(ev.get("cls_name") or "")
                xyxy = [float(v) for v in ev["xyxy"]]
                cx, cy = 0.5 * (xyxy[0] + xyxy[2]), 0.5 * (xyxy[1] + xyxy[3])
                best_tid: int | None = None
                best_score = -1.0
                for tid, tr in self._tracks.items():
                    if tid in used_tids or tr["cls_name"] != cls_name:
                        continue
                    iou = compute_iou(xyxy, tr["xyxy"])
                    dist = math.hypot(cx - tr["cx"], cy - tr["cy"])
                    if iou >= 0.30 or dist <= 75.0:
                        score = iou + max(0.0, 1.0 - dist / 150.0) * 0.5
                        if score > best_score:
                            best_score = score
                            best_tid = tid
                if best_tid is None:
                    best_tid = self._next_track_id
                    self._next_track_id += 1
                used_tids.add(best_tid)
                self._tracks[best_tid] = {
                    "cls_name": cls_name,
                    "xyxy": xyxy,
                    "cx": cx,
                    "cy": cy,
                    "last_frame_id": frame_id,
                    "missed": 0,
                }
                ev["track_id"] = int(best_tid)

            stale_tids: list[int] = []
            for tid, tr in self._tracks.items():
                if tid not in used_tids:
                    tr["missed"] = int(tr.get("missed", 0)) + 1
                    if tr["missed"] > 10:
                        stale_tids.append(tid)
            for tid in stale_tids:
                self._tracks.pop(tid, None)

    def _infer_loop(self) -> None:
        fps_t0 = time.monotonic()
        fps_n = 0
        enc_params = [cv2.IMWRITE_JPEG_QUALITY, self.jpeg_quality]
        while not self._stop_event.is_set():
            frame = self._pop_mailbox(timeout_s=0.4)
            if frame is None:
                continue
            cfg = self.get_config()
            model_names: dict[Any, Any] | None = None
            try:
                if self.mock_camera:
                    raw_dets, infer_ms = self._run_mock_inference(frame)
                    model_names = dict(SCHEMA_3CLASS)
                else:
                    model, device = self._ensure_model(cfg["model_key"])
                    model_names = dict(model.names) if isinstance(model.names, dict) else model.names
                    raw_dets, infer_ms = self._run_yolo_inference(model, device, frame, cfg)
            except Exception as exc:
                self._set_status(model_error=str(exc)[:240])
                raw_dets, infer_ms = [], 0.0

            markers = (
                self._detect_markers(cv2.cvtColor(frame.color_bgr, cv2.COLOR_BGR2GRAY))
                if cfg["detect_markers"]
                else {"apriltag_36h11": [], "aruco_4x4_50": []}
            )
            evaluated = evaluate_spec300_detections(
                raw_dets,
                frame.depth_u16,
                frame.depth_scale,
                spec_conf_tau=cfg["spec_conf_tau"],
                spec_margin_tau=cfg["spec_margin_tau"],
                display_conf=0.05,
                thresholds_frozen=False,
                model_names=model_names,
                color_bgr=frame.color_bgr,
            )
            overlay_bgr = self._draw_overlay(frame.color_bgr, raw_dets, evaluated, markers, cfg)
            depth_vis, depth_stats = self._colorize_depth(frame.depth_u16, frame.depth_scale)

            raw_dets_filtered = [
                d
                for d in sorted(raw_dets, key=lambda d: float(d["conf"]), reverse=True)
                if float(d["conf"]) >= 0.05
            ]
            raw_masks: dict[int, np.ndarray] = {}
            robot_snap = self.robot_snapshot_fn() if self.robot_snapshot_fn else None
            ready, T_bc_now, _ = check_table_view_ready(robot_snap, self._t_ee_cam)
            for idx_d, ev in enumerate(evaluated):
                x1, y1, x2, y2 = [float(v) for v in ev["xyxy"]]
                cx, cy = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
                ev["det_idx"] = idx_d
                ev["cx"] = round(cx, 1)
                ev["cy"] = round(cy, 1)
                if idx_d < len(raw_dets_filtered):
                    mk = raw_dets_filtered[idx_d].get("mask_full")
                    if mk is not None:
                        raw_masks[idx_d] = mk
                if ready and T_bc_now is not None:
                    z_est_mm = DEFAULT_Z_TABLE_MM + float(CLASS_NOMINAL_HEIGHT_MM.get(str(ev.get("cls_name")), 70.0))
                    proj = project_pixel_to_table_xy(
                        cx, cy, z_est_mm, robot_snap, self._k_mat, self._dist, self._t_ee_cam, t_base_cam=T_bc_now
                    )
                    if proj is not None:
                        ev["est_base_xy_mm"] = [proj[0], proj[1]]
                        ev["in_grasp_zone"] = proj[2]
                    else:
                        ev["est_base_xy_mm"] = None
                        ev["in_grasp_zone"] = False
                    if (
                        self._k_mat is not None
                        and self._dist is not None
                        and ev.get("mask_geom_valid")
                    ):
                        m_proj = project_mask_geometry_to_base(ev, self._k_mat, self._dist, T_bc_now, z_est_mm)
                        ev.update(m_proj)
                        ev["physical_prior"] = estimate_physical_properties(ev, cls_name=str(ev.get("cls_name") or ""))
                    else:
                        ev.update(
                            {
                                "mask_grasp_base_xy_mm": None,
                                "mask_w_vis_mm": None,
                                "mask_yaw_rad": None,
                                "mask_area_proj_mm2": None,
                                "mask_major_len_mm": None,
                                "physical_prior": None,
                            }
                        )
                else:
                    ev["est_base_xy_mm"] = None
                    ev["in_grasp_zone"] = False
                    ev.update(
                        {
                            "mask_grasp_base_xy_mm": None,
                            "mask_w_vis_mm": None,
                            "mask_yaw_rad": None,
                            "mask_area_proj_mm2": None,
                            "mask_major_len_mm": None,
                            "physical_prior": None,
                        }
                    )

            self._assign_track_ids(evaluated, frame.frame_id)

            # Encode once outside locks so all MJPEG viewers share identical bytes.
            ok_ov, ov_buf = cv2.imencode(".jpg", overlay_bgr, enc_params)
            ok_rw, rw_buf = cv2.imencode(".jpg", frame.color_bgr, enc_params)
            ok_dp, dp_buf = cv2.imencode(".jpg", depth_vis, enc_params)
            if not (ok_ov and ok_rw and ok_dp):
                continue

            robot_snap = self.robot_snapshot_fn() if self.robot_snapshot_fn else None
            bundle = FrameBundle(
                camera_gen=frame.camera_gen,
                frame_id=frame.frame_id,
                t_capture_mono=frame.t_capture_mono,
                t_capture_wall=frame.t_capture_wall,
                serial=frame.serial,
                model_key=cfg["model_key"],
                conf_thresh=cfg["conf_thresh"],
                iou_thresh=cfg["iou_thresh"],
                infer_ms=infer_ms,
                raw_bgr=frame.color_bgr,
                depth_u16=frame.depth_u16,
                depth_scale=frame.depth_scale,
                overlay_jpeg=ov_buf.tobytes(),
                raw_jpeg=rw_buf.tobytes(),
                depth_jpeg=dp_buf.tobytes(),
                detections=evaluated,
                markers=markers,
                depth_stats=depth_stats,
                robot_snapshot=robot_snap,
                raw_masks=raw_masks,
            )
            with self._bundle_cond:
                self._bundle = bundle
                self._recent_bundles.append(bundle)
                self._bundle_cond.notify_all()

            fps_n += 1
            now = time.monotonic()
            if now - fps_t0 >= 1.0:
                self._set_status(infer_fps=round(fps_n / (now - fps_t0), 1))
                fps_t0 = now
                fps_n = 0

    def get_latest_bundle(self) -> FrameBundle | None:
        with self._bundle_cond:
            return self._bundle

    def wait_next_jpeg(self, view: str, last_frame_id: int, timeout_s: float = 2.0) -> tuple[int, bytes | None, bool]:
        """Returns (frame_id, jpeg_bytes_or_None, is_stale). Never re-sends stale frame as live."""
        with self._bundle_cond:
            if self._bundle is None or self._bundle.frame_id == last_frame_id:
                self._bundle_cond.wait_for(
                    lambda: self._stop_event.is_set()
                    or (self._bundle is not None and self._bundle.frame_id != last_frame_id),
                    timeout=timeout_s,
                )
            bundle = self._bundle
        if bundle is None:
            return last_frame_id, None, True
        age = time.monotonic() - bundle.t_capture_mono
        if age > STALE_AFTER_S:
            return bundle.frame_id, None, True
        if view == "raw":
            return bundle.frame_id, bundle.raw_jpeg, False
        if view == "depth":
            return bundle.frame_id, bundle.depth_jpeg, False
        return bundle.frame_id, bundle.overlay_jpeg, False

    def get_status(self) -> dict[str, Any]:
        with self._status_lock:
            st = dict(self._camera_status)
        bundle = self.get_latest_bundle()
        if bundle is None:
            st.update(
                {
                    "has_frame": False,
                    "stale": True,
                    "frame_age_s": None,
                    "frame_id": 0,
                    "camera_gen": self._camera_gen,
                    "infer_ms": None,
                    "detections": [],
                    "markers": {"apriltag_36h11": [], "aruco_4x4_50": []},
                    "depth_stats": None,
                    "summary_decision": "HOLD",
                    "first_hold_reason": "no_frame",
                }
            )
        else:
            age = max(0.0, time.monotonic() - bundle.t_capture_mono)
            stale = age > STALE_AFTER_S
            cfg = self.get_config()
            visible_dets = [d for d in bundle.detections if float(d["conf"]) >= float(cfg["conf_thresh"])]
            first_reason = None
            if stale:
                first_reason = "camera_stale"
            elif not visible_dets:
                first_reason = "no_detection"
            elif visible_dets[0]["decision"] == "HOLD":
                first_reason = visible_dets[0]["first_hold_reason"]
            st.update(
                {
                    "has_frame": True,
                    "stale": stale,
                    "frame_age_s": round(age, 2),
                    "frame_id": bundle.frame_id,
                    "camera_gen": bundle.camera_gen,
                    "t_capture_wall": bundle.t_capture_wall,
                    "infer_ms": bundle.infer_ms,
                    "model_key": bundle.model_key,
                    "detections": bundle.detections,
                    "markers": bundle.markers,
                    "depth_stats": bundle.depth_stats,
                    "summary_decision": "HOLD" if (stale or not visible_dets or any(d["decision"] == "HOLD" for d in visible_dets)) else "PASS",
                    "first_hold_reason": first_reason,
                    "image_size": [int(bundle.raw_bgr.shape[1]), int(bundle.raw_bgr.shape[0])],
                    "cal_verified": bool(self._cal_verified),
                }
            )
        robot_snap_now = self.robot_snapshot_fn() if self.robot_snapshot_fn else None
        tv_ready, _, tv_reason = check_table_view_ready(robot_snap_now, self._t_ee_cam)
        st["table_view_ready"] = bool(tv_ready and self._cal_verified)
        st["table_view_reason"] = None if st["table_view_ready"] else (tv_reason or "cal_unverified")
        st["config"] = self.get_config()
        st["models"] = [{"key": m["key"], "label": m["label"]} for m in self.models]
        return st

    def _get_bundle_for_selection(self, frame_id: int | None) -> tuple[FrameBundle | None, FrameBundle | None]:
        with self._bundle_cond:
            latest = self._bundle
            matched = None
            if frame_id is not None:
                fid = int(frame_id)
                for b in reversed(self._recent_bundles):
                    if b.frame_id == fid:
                        age = max(0.0, time.monotonic() - b.t_capture_mono)
                        if age <= STALE_AFTER_S + 1.0:
                            matched = b
                        break
            return (matched or latest), latest

    def select_detection_at_pixel(
        self,
        u: float | None = None,
        v: float | None = None,
        det_idx: int | None = None,
        frame_id: int | None = None,
        track_id: int | None = None,
        tol_px: float = 28.0,
        robot_snapshot: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        bundle, latest = self._get_bundle_for_selection(frame_id)
        if bundle is None:
            raise ValueError("영상 프레임이 없습니다.")
        age = max(0.0, time.monotonic() - bundle.t_capture_mono)
        if age > STALE_AFTER_S + 1.0:
            raise ValueError("카메라 프레임이 지연(STALE) 상태입니다.")
        if bundle.serial != ALLOWED_SERIAL:
            raise ValueError("허용되지 않은 카메라 시리얼입니다.")
        if not self._cal_verified:
            raise ValueError("검증된 핸드아이 보정값이 없습니다.")
        ready, T_bc, reason = check_table_view_ready(robot_snapshot, self._t_ee_cam)
        if not ready or T_bc is None:
            raise ValueError(f"현재 로봇 자세에서는 작업대 좌표를 확정할 수 없습니다 ({reason}).")

        cfg = self.get_config()
        min_sel_conf = float(cfg["conf_thresh"])
        dets = bundle.detections
        chosen: dict[str, Any] | None = None
        overlapping_cands: list[dict[str, Any]] = []

        if track_id is not None:
            tid_want = int(track_id)
            for d in dets:
                if int(d.get("track_id", -1)) == tid_want:
                    chosen = d
                    break
            if chosen is None and latest is not None and latest is not bundle:
                for d in latest.detections:
                    if int(d.get("track_id", -1)) == tid_want:
                        bundle = latest
                        dets = latest.detections
                        chosen = d
                        break
            if chosen is None:
                raise ValueError("선택한 트랙을 최신 프레임에서 찾을 수 없습니다.")
        elif det_idx is not None:
            target_idx = int(det_idx)
            for d in dets:
                if int(d.get("det_idx", -1)) == target_idx:
                    chosen = d
                    break
            if chosen is None:
                raise ValueError("선택한 검출 항목을 최신 프레임에서 찾을 수 없습니다.")
        else:
            if u is None or v is None:
                raise ValueError("클릭 좌표(u, v) 또는 det_idx가 필요합니다.")
            px_u, px_v = float(u), float(v)
            h, w = bundle.raw_bgr.shape[:2]
            if not (0.0 <= px_u <= float(w) and 0.0 <= px_v <= float(h)):
                raise ValueError("클릭 좌표가 영상 범위를 벗어났습니다.")
            iu = min(w - 1, max(0, int(round(px_u))))
            iv = min(h - 1, max(0, int(round(px_v))))
            tol_use = min(80.0, max(12.0, float(tol_px)))

            mask_hits: list[tuple[int, dict[str, Any]]] = []
            box_hits: list[tuple[float, dict[str, Any]]] = []
            nearest: list[tuple[float, dict[str, Any]]] = []
            for d in dets:
                if float(d.get("conf", 0.0)) < min_sel_conf:
                    continue
                d_idx = int(d.get("det_idx", -1))
                mk = bundle.raw_masks.get(d_idx)
                if mk is not None and mk.shape == (h, w) and bool(mk[iv, iu]):
                    mask_hits.append((int(d.get("mask_area_px") or int(mk.sum())), d))
                x1, y1, x2, y2 = [float(val) for val in d["xyxy"]]
                if x1 <= px_u <= x2 and y1 <= px_v <= y2:
                    area = max(1.0, (x2 - x1) * (y2 - y1))
                    box_hits.append((area, d))
                else:
                    dx = max(0.0, x1 - px_u, px_u - x2)
                    dy = max(0.0, y1 - px_v, px_v - y2)
                    dist_px = math.hypot(dx, dy)
                    if dist_px <= tol_use:
                        nearest.append((dist_px, d))
            if mask_hits:
                mask_hits.sort(key=lambda item: item[0])
                chosen = mask_hits[0][1]
                overlap_src = [item[1] for item in mask_hits]
            elif box_hits:
                box_hits.sort(key=lambda item: item[0])
                chosen = box_hits[0][1]
                overlap_src = [item[1] for item in box_hits]
            elif nearest:
                nearest.sort(key=lambda item: item[0])
                if len(nearest) == 1 or (nearest[1][0] - nearest[0][0]) >= 8.0:
                    chosen = nearest[0][1]
                overlap_src = []
            else:
                overlap_src = []
            if len(overlap_src) > 1:
                overlapping_cands = [
                    {
                        "track_id": item.get("track_id"),
                        "det_idx": item.get("det_idx"),
                        "cls_name": str(item.get("cls_name")),
                        "conf": float(item.get("conf", 0.0)),
                    }
                    for item in overlap_src
                ]
            if chosen is None:
                raise ValueError("클릭 위치에 선택 가능한 객체가 없습니다.")

        cls_name = str(chosen["cls_name"])
        x1, y1, x2, y2 = [float(val) for val in chosen["xyxy"]]
        cx, cy = 0.5 * (x1 + x2), 0.5 * (y1 + y2)
        z_est_mm = DEFAULT_Z_TABLE_MM + float(CLASS_NOMINAL_HEIGHT_MM.get(cls_name, 70.0))
        proj = project_pixel_to_table_xy(
            cx, cy, z_est_mm, robot_snapshot, self._k_mat, self._dist, self._t_ee_cam, t_base_cam=T_bc
        )
        if proj is None:
            raise ValueError("픽셀→작업대 좌표 투영에 실패했습니다.")
        est_x, est_y, in_zone = proj

        min_same_dist: float | None = None
        for d in dets:
            if int(d.get("det_idx", -1)) == int(chosen.get("det_idx", -2)):
                continue
            if str(d.get("cls_name")) != cls_name or float(d.get("conf", 0.0)) < 0.45:
                continue
            ox1, oy1, ox2, oy2 = [float(val) for val in d["xyxy"]]
            ocx, ocy = 0.5 * (ox1 + ox2), 0.5 * (oy1 + oy2)
            oproj = project_pixel_to_table_xy(
                ocx, ocy, z_est_mm, robot_snapshot, self._k_mat, self._dist, self._t_ee_cam, t_base_cam=T_bc
            )
            if oproj is not None:
                dm = math.hypot(oproj[0] - est_x, oproj[1] - est_y)
                if min_same_dist is None or dm < min_same_dist:
                    min_same_dist = round(dm, 1)

        vis = bundle.raw_bgr.copy()
        sel_col = (255, 225, 0) if in_zone else (0, 120, 255)
        cv2.rectangle(vis, (int(round(x1)), int(round(y1))), (int(round(x2)), int(round(y2))), sel_col, 4)
        cv2.drawMarker(vis, (int(round(cx)), int(round(cy))), sel_col, cv2.MARKER_CROSS, 28, 3)
        lbl = f"SEL {cls_name} {chosen['conf']:.2f} ({est_x:.0f},{est_y:.0f})mm"
        cv2.rectangle(vis, (12, 12), (min(vis.shape[1] - 12, 12 + len(lbl) * 14), 52), (16, 20, 26), -1)
        cv2.putText(vis, lbl, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.72, sel_col, 2)
        ok_enc, buf = cv2.imencode(".jpg", vis, [cv2.IMWRITE_JPEG_QUALITY, self.jpeg_quality])
        sel_id = uuid.uuid4().hex[:12]
        if ok_enc:
            with self._select_lock:
                self._selected_previews[sel_id] = buf.tobytes()
                self._selected_order.append(sel_id)
                while len(self._selected_order) > 10:
                    old = self._selected_order.pop(0)
                    self._selected_previews.pop(old, None)

        pp = chosen.get("physical_prior") if isinstance(chosen.get("physical_prior"), dict) else None
        pp_summary = (
            {
                "material_profile": pp.get("material_profile"),
                "dims_mm": pp.get("dims_mm"),
                "mass_est_g": pp.get("mass_est_g"),
                "k_drag_lo": pp.get("k_drag_lo"),
                "k_drag_est": pp.get("k_drag_est"),
                "k_drag_hi": pp.get("k_drag_hi"),
                "needs_palpation_for_throw": bool(pp.get("needs_palpation_for_throw", False)),
            }
            if pp and pp.get("valid")
            else None
        )

        return {
            "select_id": sel_id,
            "frame_id": bundle.frame_id,
            "track_id": chosen.get("track_id"),
            "det_idx": int(chosen.get("det_idx", 0)),
            "cls_name": cls_name,
            "conf": float(chosen["conf"]),
            "xyxy": [round(val, 1) for val in chosen["xyxy"]],
            "cx": round(cx, 1),
            "cy": round(cy, 1),
            "est_base_xy_mm": [est_x, est_y],
            "mask_grasp_base_xy_mm": chosen.get("mask_grasp_base_xy_mm"),
            "mask_w_vis_mm": chosen.get("mask_w_vis_mm"),
            "mask_yaw_rad": chosen.get("mask_yaw_rad"),
            "physical_prior": pp_summary,
            "overlapping_candidates": overlapping_cands,
            "in_grasp_zone": in_zone,
            "min_same_class_dist_mm": min_same_dist,
            "ambiguous_neighbor": bool(min_same_dist is not None and min_same_dist < 110.0),
            "robot_pose_posj_deg": list(robot_snapshot["posj_deg"]) if robot_snapshot and robot_snapshot.get("posj_deg") else None,
            "preview_url": f"/api/sort/select_preview/{sel_id}",
        }

    def get_selection_preview(self, select_id: str) -> bytes | None:
        with self._select_lock:
            return self._selected_previews.get(select_id)

    def freeze_current(self, robot_snapshot: dict[str, Any] | None = None) -> dict[str, Any]:
        bundle = self.get_latest_bundle()
        if bundle is None:
            raise RuntimeError("캡처할 프레임이 아직 없습니다.")
        if robot_snapshot is not None:
            bundle = FrameBundle(**{**bundle.__dict__, "robot_snapshot": robot_snapshot})
        fid = uuid.uuid4().hex[:12]
        with self._freeze_lock:
            self._frozen[fid] = bundle
            self._freeze_order.append(fid)
            while len(self._freeze_order) > 10:
                old = self._freeze_order.pop(0)
                self._frozen.pop(old, None)
        return {
            "freeze_id": fid,
            "camera_gen": bundle.camera_gen,
            "frame_id": bundle.frame_id,
            "t_capture_wall": bundle.t_capture_wall,
            "detections": bundle.detections,
            "depth_stats": bundle.depth_stats,
            "preview_url": f"/api/dataset/preview/{fid}",
        }

    def get_frozen_preview(self, freeze_id: str) -> bytes | None:
        with self._freeze_lock:
            b = self._frozen.get(freeze_id)
            return b.overlay_jpeg if b is not None else None

    def _write_bundle_atomic(self, bundle: FrameBundle, label: str, note: str, operator: str) -> dict[str, Any]:
        if label not in DATASET_LABELS:
            raise ValueError(f"허용되지 않는 라벨입니다: {label}")
        date_str = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        ts_slug = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%f")[:-3] + "Z"
        day_dir = self.capture_root / date_str
        day_dir.mkdir(parents=True, exist_ok=True)
        final_name = f"{ts_slug}_{_slugify(label)}_f{bundle.frame_id}"
        tmp_dir = day_dir / f".tmp-{uuid.uuid4().hex[:10]}"
        final_dir = day_dir / final_name
        tmp_dir.mkdir(parents=True, exist_ok=False)
        try:
            cv2.imwrite(str(tmp_dir / "raw_color.png"), bundle.raw_bgr)
            (tmp_dir / "overlay.jpg").write_bytes(bundle.overlay_jpeg)
            has_depth = bundle.depth_u16 is not None
            if has_depth:
                np.save(str(tmp_dir / "depth_u16.npy"), bundle.depth_u16)
            meta = {
                "captured_at": datetime.fromtimestamp(bundle.t_capture_wall, tz=timezone.utc).isoformat(),
                "t_capture_wall": bundle.t_capture_wall,
                "camera_gen": bundle.camera_gen,
                "frame_id": bundle.frame_id,
                "serial": bundle.serial,
                "label": label,
                "note": str(note or "")[:300],
                "operator": str(operator or "unknown")[:24],
                "model_key": bundle.model_key,
                "conf_thresh": bundle.conf_thresh,
                "iou_thresh": bundle.iou_thresh,
                "depth_scale": bundle.depth_scale,
                "has_depth_u16": has_depth,
                "depth_stats": bundle.depth_stats,
                "detections": bundle.detections,
                "markers": bundle.markers,
                "robot_snapshot": bundle.robot_snapshot,
            }
            (tmp_dir / "meta.json").write_text(json.dumps(meta, indent=2, ensure_ascii=False), encoding="utf-8")
            os.rename(tmp_dir, final_dir)
        except Exception:
            for p in tmp_dir.glob("*"):
                try:
                    p.unlink()
                except Exception:
                    pass
            try:
                tmp_dir.rmdir()
            except Exception:
                pass
            raise
        return {
            "saved_path": str(final_dir),
            "folder": final_name,
            "date": date_str,
            "label": label,
            "frame_id": bundle.frame_id,
            "stats": self.dataset_stats(),
        }

    def commit_freeze(self, freeze_id: str, label: str, note: str, operator: str) -> dict[str, Any]:
        with self._freeze_lock:
            bundle = self._frozen.get(freeze_id)
        if bundle is None:
            raise KeyError("고정된 프레임을 찾을 수 없습니다. 다시 프레임 고정을 누르세요.")
        res = self._write_bundle_atomic(bundle, label, note, operator)
        with self._freeze_lock:
            self._frozen.pop(freeze_id, None)
            if freeze_id in self._freeze_order:
                self._freeze_order.remove(freeze_id)
        return res

    def capture_now(
        self,
        label: str,
        note: str,
        operator: str,
        robot_snapshot: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        bundle = self.get_latest_bundle()
        if bundle is None:
            raise RuntimeError("캡처할 프레임이 아직 없습니다.")
        if robot_snapshot is not None:
            bundle = FrameBundle(**{**bundle.__dict__, "robot_snapshot": robot_snapshot})
        return self._write_bundle_atomic(bundle, label, note, operator)

    def dataset_stats(self) -> dict[str, Any]:
        date_str = datetime.now(timezone.utc).strftime("%Y-%m-%d")
        day_dir = self.capture_root / date_str
        counts = {k: 0 for k in DATASET_LABELS}
        total = 0
        if day_dir.exists():
            for child in day_dir.iterdir():
                if not child.is_dir() or child.name.startswith(".tmp-"):
                    continue
                meta_file = child / "meta.json"
                if not meta_file.exists():
                    continue
                try:
                    raw_lbl = str(json.loads(meta_file.read_text(encoding="utf-8")).get("label", "unlabeled"))
                    lbl = LEGACY_LABEL_ALIASES.get(raw_lbl, raw_lbl)
                    counts[lbl if lbl in counts else "unlabeled"] += 1
                    total += 1
                except Exception:
                    continue
        return {"date": date_str, "total": total, "counts": counts}
