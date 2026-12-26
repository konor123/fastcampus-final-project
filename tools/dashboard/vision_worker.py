"""Decoupled D455F capture + YOLO inference + atomic FrameBundle dataset capture."""
from __future__ import annotations

import json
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
SPEC_DEPTH_SPARSE_INVALID_RATIO = 0.30
DIAGNOSTIC_CANDIDATE_CONF = 0.25
STALE_AFTER_S = 2.0
RS_SITE_FALLBACK = "/home/umm/.local/lib/python3.12/site-packages"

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
    depth_sparse_invalid_ratio: float = SPEC_DEPTH_SPARSE_INVALID_RATIO,
    min_z_m: float = SPEC_MIN_Z_M,
    overlap_iou_thresh: float = 0.50,
    display_conf: float = 0.05,
    thresholds_frozen: bool = False,
    model_names: dict[Any, Any] | list[Any] | None = None,
) -> list[dict[str, Any]]:
    """Evaluate raw YOLO detections with SPEC-300 HOLD priority.

    Uses exact model_names schema detection:
    - 3-class {0: 'pet', 1: 'can', 2: 'other'}: 'other' is valid bin-2 candidate (not unconditional HOLD).
    - Legacy 4-class {0: 'plastic', 1: 'can', 2: 'general', 3: 'other'}: 'other' always HOLDs ('class_other').
    - Unknown schema: every detection HOLDs ('unknown_model_schema').
    Never maps unknown/low-conf detections to 'other' or 'general'.
    Reports overlapping different-class score gaps honestly as 'overlap_gap'
    (not same-anchor logit margins).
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
        if depth_valid_ratio is None or (1.0 - depth_valid_ratio) >= depth_sparse_invalid_ratio:
            hard_reasons.append("depth_sparse")
        if depth_median_m is not None and depth_median_m < min_z_m:
            hard_reasons.append("below_min_z")

        hold_reasons = list(hard_reasons)
        if not thresholds_frozen:
            hold_reasons.append("unfrozen_thresholds_no_5frame_vote")

        results.append(
            {
                "cls_id": int(det.get("cls_id", -1)),
                "cls_name": cls_name,
                "schema": schema_id,
                "conf": round(conf, 4),
                "xyxy": [round(v, 1) for v in xyxy],
                "bbox_wh": [round(xyxy[2] - xyxy[0], 1), round(xyxy[3] - xyxy[1], 1)],
                "mask_area_px": int(mask_area) if mask_area is not None else None,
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
        self._k_mat, self._dist, self._cal_path = _load_camera_intrinsics(self.project_root)

        self._cfg_lock = threading.Lock()
        self._config = {
            "model_key": default_model if default_model in self.model_map else (self.models[0]["key"] if self.models else "mock"),
            "conf_thresh": 0.15,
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
        raw_dets = [
            {
                "cls_id": 0,
                "cls_name": "pet",
                "conf": 0.685,
                "xyxy": [400.0, 290.0, 690.0, 615.0],
                "mask_area_px": 44080,
                "mask_full": None,
            },
            {
                "cls_id": 2,
                "cls_name": "other",
                "conf": 0.442,
                "xyxy": [635.0, 430.0, 745.0, 540.0],
                "mask_area_px": 10100,
                "mask_full": None,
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
            )
            overlay_bgr = self._draw_overlay(frame.color_bgr, raw_dets, evaluated, markers, cfg)
            depth_vis, depth_stats = self._colorize_depth(frame.depth_u16, frame.depth_scale)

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
            )
            with self._bundle_cond:
                self._bundle = bundle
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
                }
            )
        st["config"] = self.get_config()
        st["models"] = [{"key": m["key"], "label": m["label"]} for m in self.models]
        return st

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
