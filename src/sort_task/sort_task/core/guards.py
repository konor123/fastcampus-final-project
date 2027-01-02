"""Pure decision guards for preflight, marker selection, Stage A, and grasp verification."""
from __future__ import annotations

import math
from typing import Any

from sort_motion.core.limits import (
    MAX_FLANGE_SPEED_MPS,
    vel_scale_range,
)
from sort_motion.core.registers import DRL_IDLE_STATES, MARKER_OK, ROBOT_STATE_STANDBY


def evaluate_preflight_dashboard(
    d_state: dict[str, Any],
    allow_armed_job_id: str | None = None,
) -> dict[str, Any]:
    lock = d_state.get("lock", {})
    robot = d_state.get("robot", {})
    sort_job = robot.get("sort_job") or {}
    if lock.get("stop_latched", False) or robot.get("stop_latched", False):
        raise RuntimeError("대시보드 stop_latched == true: 정지 잠금 해제 전 실행 금지.")
    if allow_armed_job_id is None:
        if lock.get("armed", False):
            raise RuntimeError("대시보드 lock.armed == true: 제어기 충돌 방지를 위해 중단합니다.")
        if sort_job.get("running", False):
            raise RuntimeError("대시보드 sort_job 실행 중: 중복 실행 방지를 위해 중단합니다.")
    else:
        if not sort_job.get("running", False) or str(sort_job.get("job_id") or "") != str(allow_armed_job_id):
            raise RuntimeError("대시보드 작업 ID가 일치하지 않거나 활성 작업이 아닙니다.")
    if not d_state.get("vision", {}).get("connected", False):
        raise RuntimeError("D455F 카메라 미연결")
    if not d_state.get("vision", {}).get("serial_ok", False):
        raise RuntimeError("D455F 시리얼 불일치")
    return {
        "dashboard_lock": lock,
        "vision_frame_id": d_state["vision"].get("frame_id", 0),
    }


def validate_stage_a_doc(doc: Any, expected_tag_id: int | None = None) -> tuple[bool, str]:
    if not isinstance(doc, dict):
        return False, "JSON 객체 아님"
    if not doc.get("ok"):
        return False, "stage-a ok != true"
    if expected_tag_id is not None:
        try:
            doc_tid = int(doc.get("tag_id"))
        except (TypeError, ValueError):
            return False, "tag_id 누락"
        if doc_tid != int(expected_tag_id):
            return False, f"tag_id 불일치 ({doc_tid} != {expected_tag_id})"
    plan = doc.get("refined_plan")
    if not isinstance(plan, dict) or not plan.get("feasible"):
        return False, "refined_plan 불가"
    try:
        vs = float(plan["vel_scale"])
    except (KeyError, TypeError, ValueError):
        return False, "vel_scale 누락"
    if not math.isfinite(vs):
        return False, "vel_scale 비유한값"
    profile = str(plan.get("profile") or "c45")
    lo, hi = vel_scale_range(profile)
    if not (lo <= vs <= hi):
        return False, f"vel_scale 범위 오류 ({vs:.4f} not in [{lo}, {hi}])"
    return True, "ok"


def evaluate_preflight_robot_state(st: dict[str, Any]) -> None:
    if st["robot_state"] != ROBOT_STATE_STANDBY:
        raise RuntimeError(f"robot_state={st['robot_state']} (expected 1 STANDBY)")


def evaluate_preflight_robot_ready(st: dict[str, Any]) -> None:
    if st["drl_state"] not in DRL_IDLE_STATES:
        raise RuntimeError(f"다른 DRL 실행 중 (drl_state={st['drl_state']})")
    if st["alarm_level"] >= 3:
        raise RuntimeError(f"치명 알람 존재: {(st['alarm_level'], st['alarm_group'], st['alarm_index'])}")


def select_valid_scan_tag_id(
    per_id_counts: dict[int, int],
    target_tag_id: int | None = None,
    min_frames: int = 8,
) -> int | None:
    valid_ids = [mid for mid, count in per_id_counts.items() if count >= min_frames]
    if target_tag_id is not None:
        valid_ids = [mid for mid in valid_ids if mid == int(target_tag_id)]
    if not valid_ids:
        return None
    return 1 if 1 in valid_ids else sorted(valid_ids)[0]


def validate_stage_a_outcome(
    res: dict[str, Any],
    max_flange_speed_mps: float = MAX_FLANGE_SPEED_MPS,
) -> bool:
    return (
        res["marker"] == MARKER_OK
        and res["fired"] == 1
        and res["final_pos_pulse"] <= 25
        and res["v_flange_peak_mps"] < max_flange_speed_mps
        and res["v_flange_peak_mps"] < 2.45
    )


LIFT_DRIFT_PULSE = 45
LIFT_SETTLED_PULSE = 8
LIFT_DRIFT_MAX_PULSE = 100


def evaluate_grasp_verify(
    grasp: dict[str, Any],
    lift_read: dict[str, Any],
    detections_after: list[dict[str, Any]],
    ver_uv: tuple[float, float] | None,
    target_cls: str = "can",
    require_vision: bool = False,
    first_lift_read: dict[str, Any] | None = None,
) -> tuple[dict[str, Any], bool]:
    """first_lift_read: earlier reading after the lift, given when the fingers closed further than LIFT_DRIFT_PULSE.
    The hold is then accepted only if they have stopped since (LIFT_SETTLED_PULSE) and not closed too far in all."""
    pulse_ok = 150 <= grasp["pos_pulse"] <= 620
    cur_ok = abs(grasp["cur_ma"]) >= 80
    lift_hold_ok = (
        150 <= lift_read["pos_pulse"] <= 620
        and abs(lift_read["cur_ma"]) >= 70
        and (
            abs(lift_read["pos_pulse"] - grasp["pos_pulse"]) <= LIFT_DRIFT_PULSE
            if first_lift_read is None
            else abs(lift_read["pos_pulse"] - first_lift_read["pos_pulse"]) <= LIFT_SETTLED_PULSE
            and abs(lift_read["pos_pulse"] - grasp["pos_pulse"]) <= LIFT_DRIFT_MAX_PULSE
        )
    )
    vision_ok = None
    if ver_uv is not None:
        still_there = False
        for d in detections_after:
            if str(d.get("cls_name")) == target_cls and float(d.get("conf", 0.0)) >= 0.45:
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
    base_ok = bool(pulse_ok and cur_ok and lift_hold_ok)
    if require_vision:
        return gv, bool(base_ok and (vision_ok is not False))
    return gv, base_ok
