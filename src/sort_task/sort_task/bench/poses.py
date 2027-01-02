"""Predefined scan and verification poses for the tabletop throw bench."""
from __future__ import annotations

import math
from typing import Any, Sequence

from sort_motion.core.limits import validate_waypoints_deg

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

SCAN_PITCH_PRESETS: dict[str, tuple[float, float, float, float, float]] = {
    "high": (-25.0, 75.0, 0.0, 50.0, 90.0),
    "mid": (-15.0, 80.0, 0.0, 45.0, 90.0),
    "down": (-15.0, 75.0, 0.0, 65.0, 90.0),
}
SCAN_TRANSIT_POSTURE: tuple[float, float, float, float, float] = (-15.0, 75.0, 0.0, 55.0, 60.0)
SCAN_VALID_MODES = ("directional", "full360")
SCAN_VALID_TARGETS = ("all", "pet", "can", "other")
SCAN_MAX_POSES = 36

VERIFY_FLANGE_XYZ_MM = (480.0, 0.0, 485.0)


def _check_finite_number(raw: Any, name: str, lo: float, hi: float) -> float:
    if isinstance(raw, bool):
        raise ValueError(f"{name} 값이 bool일 수 없습니다.")
    try:
        val = float(raw)
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{name} 값이 숫자가 아닙니다: {raw!r}") from exc
    if not math.isfinite(val) or not (lo <= val <= hi):
        raise ValueError(f"{name}={val} 값이 허용 범위 [{lo}, {hi}] 밖입니다.")
    return val


def _wrap_j1_180(deg: float) -> float:
    val = ((float(deg) + 180.0) % 360.0) - 180.0
    if val == -180.0 and float(deg) > 0.0:
        return 180.0
    return round(val, 2)


def validate_scan_bins_spec(
    mode: str = "directional",
    yaw_deg: float = 90.0,
    span_deg: float = 44.0,
    step_deg: float = 30.0,
    pitches: Sequence[str] | str = ("mid", "down"),
    target_cls: str = "all",
) -> dict[str, Any]:
    """Validate directional or 360-degree multi-bin scan parameters."""
    mode_s = str(mode or "").strip().lower()
    if mode_s not in SCAN_VALID_MODES:
        raise ValueError(f"mode는 {SCAN_VALID_MODES} 중 하나여야 합니다: {mode!r}")

    target_s = str(target_cls or "all").strip().lower()
    if target_s not in SCAN_VALID_TARGETS:
        raise ValueError(f"target_cls는 {SCAN_VALID_TARGETS} 중 하나여야 합니다: {target_cls!r}")

    if isinstance(pitches, str):
        pitch_items = [p.strip().lower() for p in pitches.split(",") if p.strip()]
    elif isinstance(pitches, (list, tuple)):
        pitch_items = [str(p).strip().lower() for p in pitches if str(p).strip()]
    else:
        raise ValueError("pitches는 문자열 또는 배열이어야 합니다.")
    dedup_pitches: list[str] = []
    for p in pitch_items:
        if p not in SCAN_PITCH_PRESETS:
            raise ValueError(f"지원하지 않는 pitch 프리셋: {p!r}")
        if p not in dedup_pitches:
            dedup_pitches.append(p)
    if not dedup_pitches:
        raise ValueError("최소 1개 이상의 pitch 프리셋이 필요합니다.")

    yaw_v = _check_finite_number(yaw_deg, "yaw_deg", -180.0, 180.0)
    span_v = _check_finite_number(span_deg, "span_deg", 0.0, 160.0)
    step_lo = 15.0 if mode_s == "full360" else 10.0
    step_v = _check_finite_number(step_deg, "step_deg", step_lo, 60.0)

    if mode_s == "full360":
        test_poses = build_360_scan_poses(step_deg=step_v, pitches=dedup_pitches)
    else:
        test_poses = build_directional_scan_poses(
            yaw_deg=yaw_v,
            span_deg=span_v,
            pitches=dedup_pitches,
            step_deg=step_v,
        )
    scan_count = sum(1 for item in test_poses if not item["transit"])
    if scan_count > SCAN_MAX_POSES:
        raise ValueError(f"탐색 자세 수({scan_count})가 상한({SCAN_MAX_POSES})을 초과합니다. step을 늘리거나 pitch를 줄이세요.")

    return {
        "mode": mode_s,
        "yaw_deg": round(yaw_v, 2),
        "span_deg": round(span_v, 2),
        "step_deg": round(step_v, 2),
        "pitches": dedup_pitches,
        "target_cls": target_s,
        "scan_pose_count": scan_count,
    }


def build_safe_j1_transit_waypoints(
    from_j1_deg: float,
    to_j1_deg: float,
    max_step_deg: float = 60.0,
) -> list[list[float]]:
    """Build bounded J1 transit waypoints strictly within [-180, 180] deg (no cable wrap)."""
    j_start = max(-180.0, min(180.0, float(from_j1_deg)))
    j_end = max(-180.0, min(180.0, float(to_j1_deg)))
    diff = j_end - j_start
    if abs(diff) <= 1.0:
        return []
    step_lim = max(10.0, min(60.0, float(max_step_deg)))
    n_seg = max(1, int(math.ceil(abs(diff) / step_lim)))
    waypoints: list[list[float]] = []
    for k in range(1, n_seg + 1):
        j1 = round(j_start + diff * (k / n_seg), 2)
        waypoints.append([j1, *SCAN_TRANSIT_POSTURE])
    validate_waypoints_deg(waypoints)
    return waypoints


def _expand_sweep_with_transits(
    yaw_list: list[float],
    pitches: Sequence[str],
    prefix: str,
) -> list[dict[str, Any]]:
    seq: list[dict[str, Any]] = []
    prev_j1: float | None = None
    pitch_names = [str(p).strip().lower() for p in pitches]
    for idx_y, yaw in enumerate(yaw_list):
        yaw_c = max(-180.0, min(180.0, round(float(yaw), 2)))
        if prev_j1 is not None and abs(yaw_c - prev_j1) > 60.0:
            trans = build_safe_j1_transit_waypoints(prev_j1, yaw_c, max_step_deg=60.0)
            for idx_t, wp in enumerate(trans[:-1]):
                seq.append(
                    {
                        "name": f"{prefix}_TRANS_{idx_y}_{idx_t}",
                        "posj": wp,
                        "yaw_deg": float(wp[0]),
                        "pitch": "transit",
                        "transit": True,
                    }
                )
        for p_idx, pname in enumerate(pitch_names):
            # Serpentine pitch order reduces vertical wrist motion between adjacent yaw stops.
            ordered_p = pname if idx_y % 2 == 0 else pitch_names[len(pitch_names) - 1 - p_idx]
            rest = SCAN_PITCH_PRESETS[ordered_p]
            posj = [yaw_c, *rest]
            seq.append(
                {
                    "name": f"{prefix}_Y{int(round(yaw_c))}_{ordered_p.upper()}",
                    "posj": posj,
                    "yaw_deg": yaw_c,
                    "pitch": ordered_p,
                    "transit": False,
                }
            )
        prev_j1 = yaw_c
    validate_waypoints_deg([item["posj"] for item in seq])
    return seq


def build_directional_scan_poses(
    yaw_deg: float,
    span_deg: float = 44.0,
    pitches: Sequence[str] = ("mid", "down"),
    step_deg: float = 22.0,
) -> list[dict[str, Any]]:
    """Generate directional scan poses centered at yaw_deg within [-180, 180] deg."""
    center = _wrap_j1_180(_check_finite_number(yaw_deg, "yaw_deg", -180.0, 180.0))
    span = _check_finite_number(span_deg, "span_deg", 0.0, 160.0)
    step = _check_finite_number(step_deg, "step_deg", 10.0, 60.0)
    if span <= 0.5:
        yaw_vals = [center]
    else:
        half = 0.5 * span
        n_steps = max(2, int(math.ceil(span / step)) + 1)
        raw_yaws = [center - half + span * (i / (n_steps - 1)) for i in range(n_steps)]
        pos_arc: list[float] = []
        neg_arc: list[float] = []
        for y in raw_yaws:
            if y > 180.0:
                neg_arc.append(_wrap_j1_180(y))
            elif y < -180.0:
                pos_arc.append(_wrap_j1_180(y))
            else:
                (pos_arc if y >= 0.0 else neg_arc).append(round(y, 2))
        pos_arc = sorted(set(pos_arc))
        neg_arc = sorted(set(neg_arc), reverse=True)
        if center >= 0.0:
            yaw_vals = pos_arc + neg_arc
        else:
            yaw_vals = neg_arc + pos_arc
    return _expand_sweep_with_transits(yaw_vals, pitches, "SCAN_DIR")


def build_360_scan_poses(
    step_deg: float = 30.0,
    pitches: Sequence[str] = ("mid", "down"),
) -> list[dict[str, Any]]:
    """Generate full 360-degree sweep staying strictly in [-180, 180] deg via 0 deg unwind."""
    step = _check_finite_number(step_deg, "step_deg", 15.0, 60.0)
    # Sweep 0 -> +180, unwind safely back through 0, then -step -> -(180 - step).
    pos_yaws: list[float] = []
    cur = 0.0
    while cur < 180.0 - 1e-6:
        pos_yaws.append(round(cur, 2))
        cur += step
    pos_yaws.append(180.0)

    neg_yaws: list[float] = []
    cur = -step
    while cur > -180.0 + 1e-6:
        neg_yaws.append(round(cur, 2))
        cur -= step

    return _expand_sweep_with_transits(pos_yaws + neg_yaws, pitches, "SCAN_360")
