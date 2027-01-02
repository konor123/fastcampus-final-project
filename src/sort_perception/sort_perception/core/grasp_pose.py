"""Which object on a crowded table to pick, and how far to turn the gripper for it.

Input is one camera picture: detections with full-size masks. Everything is in the base frame, in mm and degrees.
"""
from __future__ import annotations

import math
from typing import Any

import cv2
import numpy as np

from sort_perception.core.can_locator import (
    CLASS_NOMINAL_HEIGHT_MM,
    DEFAULT_Z_TABLE_MM,
    GRASP_ZONE_X_MM,
    GRASP_ZONE_Y_MM,
)
from sort_perception.core.geometry import project_pixel_to_z
from sort_perception.core.mask_geometry import analyze_mask_geometry

JAW_OPEN_MM = 106.0  # RH-P12-RN stroke
JAW_CLOSED_PULSE = 1150.0  # opening 0 mm; grasped bottles of known width fit a straight line down to pulse 0 = 106 mm
MAX_WIDTH_MM = 90.0  # leaves about 8 mm on each side
SIDE_GAP_MM = 9.0  # between object and finger on each side when there is no room to open fully
FINGER_LEN_MM = 20.0  # finger size along the jaws' opening direction
FINGER_WIDTH_MM = 35.0  # finger size across it, plus margin
SAME_OBJECT_IOU = 0.5
MIN_CONF = 0.60
MIN_FREE_MM = 5.0  # when choosing; the second, closer look only has to confirm that the fingers fit (0)
MIN_CLASS_GAP = 0.15


def wrap_half_turn(deg: float) -> float:
    """Jaws are symmetric, so a turn is only needed up to +-90."""
    return (deg + 90.0) % 180.0 - 90.0


def jaw_pulse(open_mm: float) -> int:
    """Gripper position for an opening in mm."""
    return int(round(JAW_CLOSED_PULSE * (1.0 - min(max(open_mm, 0.0), JAW_OPEN_MM) / JAW_OPEN_MM)))


def _iou(a: np.ndarray, b: np.ndarray) -> float:
    inter = int(np.count_nonzero(a & b))
    return inter / max(1, int(np.count_nonzero(a | b)))


def merge_same_object(dets: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """One entry per object. YOLO can report one object twice with two classes; class_gap tells how sure the class is."""
    out: list[dict[str, Any]] = []
    for d in sorted(dets, key=lambda d: -d["conf"]):
        m = d["mask"] > 0
        twin = next((o for o in out if _iou(o["mask"], m) >= SAME_OBJECT_IOU), None)
        if twin is None:
            out.append({**d, "mask": m, "class_gap": 1.0})
        elif twin["cls_name"] != d["cls_name"]:
            twin["class_gap"] = min(twin["class_gap"], twin["conf"] - d["conf"])
    return out


def plan_grasps(
    dets: list[dict[str, Any]],
    color_bgr: np.ndarray,
    K: np.ndarray,
    dist: np.ndarray,
    T_base_cam: np.ndarray,
    allowed: tuple[str, ...] = ("pet", "can"),
    nominal_heights_mm: dict[str, float] | None = None,
    min_free_mm: float = MIN_FREE_MM,
) -> list[dict[str, Any]]:
    """All objects, pickable ones first (most free space first). `reject` says why an object cannot be picked now.

    turn_deg: rotate the gripper about the base z axis by this much from the orientation the picture was taken in.
    cap_side: +1/-1 = the cap ends up towards the image bottom/top of the turned gripper, 0 = no cap seen.
    """
    heights = CLASS_NOMINAL_HEIGHT_MM if nominal_heights_mm is None else nominal_heights_mm
    objs = merge_same_object(dets)
    out = []
    for o in objs:
        r: dict[str, Any] = {"cls_name": o["cls_name"], "conf": round(float(o["conf"]), 3), "xyxy": o["xyxy"],
                             "obj": o, "class_gap": round(float(o["class_gap"]), 3), "reject": None, "free_mm": 0.0}
        out.append(r)
        g = analyze_mask_geometry(o["mask"].astype(np.uint8), color_bgr, o["cls_name"])
        if not g["mask_geom_valid"]:
            r["reject"] = "모양을 읽을 수 없음"
            continue
        z = (DEFAULT_Z_TABLE_MM + 0.5 * float(heights.get(o["cls_name"], 70.0))) / 1000.0

        def base(uv) -> np.ndarray:
            return project_pixel_to_z(float(uv[0]), float(uv[1]), z, K, dist, T_base_cam)[:2] * 1000.0

        c = base(g["mask_grasp_uv"])
        u0, v0 = g["mask_grasp_uv"]
        jaw0 = base((u0 + 20.0, v0)) - base((u0 - 20.0, v0))  # the jaws open along the image x axis
        down0 = base((u0, v0 + 20.0)) - base((u0, v0 - 20.0))
        p1, p2 = (base(p) for p in g["mask_chord_uv"])
        across = p2 - p1
        turn = 0.0
        if g["mask_yaw_informative"]:
            turn = wrap_half_turn(math.degrees(math.atan2(across[1], across[0]) - math.atan2(jaw0[1], jaw0[0])))
        a = math.radians(turn)
        rot = np.array([[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]])
        jaw = rot @ (jaw0 / np.linalg.norm(jaw0))
        side = rot @ (down0 / np.linalg.norm(down0))
        cap = 0
        if g["mask_cap_end_uv"] is not None and g["mask_yaw_informative"]:
            cap = 1 if float((base(g["mask_cap_end_uv"]) - c) @ side) > 0 else -1
        width = float(np.linalg.norm(across))
        r.update(X_mm=round(float(c[0]), 1), Y_mm=round(float(c[1]), 1), width_mm=round(width, 1),
                 width_px=g["mask_w_vis_px"],
                 turn_deg=round(turn, 1), cap_side=cap, grasp_uv=g["mask_grasp_uv"])
        for open_mm in (JAW_OPEN_MM, min(JAW_OPEN_MM, width + 2 * SIDE_GAP_MM)):  # open less if a neighbour is close
            r["open_mm"] = round(open_mm, 1)
            r["free_mm"] = round(_finger_room(o, objs, c, jaw, side, K, dist, T_base_cam, z, open_mm), 1)
            if r["free_mm"] > MIN_FREE_MM:
                break
        if o["cls_name"] not in allowed:
            r["reject"] = "대상 종류가 아님"
        elif o["conf"] < MIN_CONF or o["class_gap"] < MIN_CLASS_GAP:
            r["reject"] = "종류가 확실하지 않음"
        elif not (GRASP_ZONE_X_MM[0] <= c[0] <= GRASP_ZONE_X_MM[1] and GRASP_ZONE_Y_MM[0] <= c[1] <= GRASP_ZONE_Y_MM[1]):
            r["reject"] = "집을 수 있는 범위 밖"
        elif width > MAX_WIDTH_MM:
            r["reject"] = "그리퍼보다 넓음"
        elif r["free_mm"] <= min_free_mm:
            r["reject"] = "옆 물체 때문에 손가락이 들어갈 자리가 없음"
    return sorted(out, key=lambda r: (r["reject"] is not None, -r["free_mm"], -r["conf"]))


def _finger_room(o, objs, c, jaw, side, K, dist, T_base_cam, z, open_mm) -> float:
    """Distance from the open fingers to the nearest other object (0 = they touch), capped at 100 mm."""
    others = np.zeros(o["mask"].shape, np.uint8)
    for p in objs:
        if p is not o:
            others |= (p["mask"] & ~o["mask"]).astype(np.uint8)
    if not others.any():
        return 100.0
    R, t = np.linalg.inv(T_base_cam)[:3, :3], np.linalg.inv(T_base_cam)[:3, 3]
    far = cv2.distanceTransform(1 - others, cv2.DIST_L2, 5)
    px_per_mm = K[0, 0] / (1000.0 * float((R @ np.array([c[0] / 1000, c[1] / 1000, z]) + t)[2]))
    room = 100.0
    for s in (-1.0, 1.0):
        pts = [c + s * jaw * (open_mm / 2 + u) + side * v
               for u in np.linspace(0.0, FINGER_LEN_MM, 5) for v in np.linspace(-FINGER_WIDTH_MM / 2, FINGER_WIDTH_MM / 2, 5)]
        cam = np.array([R @ np.array([p[0] / 1000, p[1] / 1000, z]) + t for p in pts])
        uv = cv2.projectPoints(cam.reshape(-1, 1, 3), np.zeros(3), np.zeros(3), K, dist)[0].reshape(-1, 2)
        for u, v in uv:
            i, j = int(round(v)), int(round(u))
            if 0 <= i < far.shape[0] and 0 <= j < far.shape[1]:
                room = min(room, float(far[i, j]) / px_per_mm)
    return room


def add_grasp_plans(dets: list[dict[str, Any]], color_bgr: np.ndarray, cal: dict[str, Any], T_base_cam: np.ndarray,
                    allowed: tuple[str, ...], min_free_mm: float = MIN_FREE_MM) -> list[dict[str, Any]]:
    """Detections with their grasp plan under "grasp". Objects that cannot be picked get the class "blocked".

    Detections without masks (the dashboard) come back unchanged."""
    if not dets or any(d.get("mask") is None for d in dets):
        return dets
    out = []
    for r in plan_grasps(dets, color_bgr, cal["K"], cal["dist"], T_base_cam, allowed, min_free_mm=min_free_mm):
        d = {k: v for k, v in r.pop("obj").items() if k != "mask"}
        if r["reject"]:
            print(f"  제외: {r['cls_name']} {r['conf']:.2f} ({r['reject']})", flush=True)
            d["cls_name"] = "blocked"
        else:
            print(f"  후보: {r['cls_name']} {r['conf']:.2f}, 그리퍼 {r['turn_deg']:+.0f}°, 폭 {r['width_mm']:.0f} mm, 벌림 {r['open_mm']:.0f} mm, 여유 {r['free_mm']:.0f} mm", flush=True)
            d["grasp"] = r
        out.append(d)
    return out
