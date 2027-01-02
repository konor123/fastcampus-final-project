"""RH-P12-RN(A) gripper width mapping, active palpation metrics, and release timing."""
from __future__ import annotations

import math
from typing import Any, Sequence

import numpy as np

from sort_motion.core.limits import (
    DEFAULT_TCP_Z_OFFSET_M,
    LONG_J5_END,
    LONG_J5_START,
    WHIP_J5_GRID,
    WHIP_S_GRID,
    WHIP_U_GRID,
)

# 2026-12-24 RH-P12 open speed bench anchors: 300 mA -> 218.5 pps, 650 mA -> 596.0 pps.
_OPEN_RATE_I0_MA = 300.0
_OPEN_RATE_R0_PPS = 218.5
_OPEN_RATE_SLOPE_PPS_PER_MA = (596.0 - 218.5) / (650.0 - 300.0)


def _interp_cal_table(value: float, table: Sequence[tuple[float, float]]) -> float:
    pairs = sorted(((float(x), float(y)) for x, y in table), key=lambda p: p[0])
    xs = [p[0] for p in pairs]
    ys = [p[1] for p in pairs]
    return float(np.interp(float(value), xs, ys))


def pulse_to_width_mm(
    pulse: float,
    cal_table: Sequence[tuple[float, float]] | None = None,
    *,
    max_width_mm: float = 106.0,
    closed_pulse: float = 740.0,
) -> float:
    """Convert RH-P12 encoder pulse to jaw aperture width (mm)."""
    if cal_table is not None and len(cal_table) >= 2:
        return _interp_cal_table(float(pulse), cal_table)
    frac = max(0.0, min(1.0, 1.0 - float(pulse) / max(float(closed_pulse), 1.0)))
    return float(max_width_mm) * frac


def width_to_pulse(
    width_mm: float,
    cal_table: Sequence[tuple[float, float]] | None = None,
    *,
    max_width_mm: float = 106.0,
    closed_pulse: float = 740.0,
) -> int:
    """Convert jaw aperture width (mm) to RH-P12 encoder pulse."""
    if cal_table is not None and len(cal_table) >= 2:
        inv_pairs = sorted(((float(w), float(p)) for p, w in cal_table), key=lambda item: item[0])
        return int(round(_interp_cal_table(float(width_mm), inv_pairs)))
    frac = max(0.0, min(1.0, 1.0 - float(width_mm) / max(float(max_width_mm), 1e-6)))
    return int(round(float(closed_pulse) * frac))


def pulse_to_fingertip_z_offset_mm(
    pulse: float,
    cal_table: Sequence[tuple[float, float]] | None = None,
    *,
    base_offset_mm: float = DEFAULT_TCP_Z_OFFSET_M * 1000.0,
) -> float:
    """Return calibrated flange-to-fingertip Z offset (mm) accounting for 4-bar linkage height."""
    if cal_table is not None and len(cal_table) >= 2:
        return _interp_cal_table(float(pulse), cal_table)
    return float(base_offset_mm)


def estimate_open_rate_pps(open_current_ma: float) -> float:
    """Estimate RH-P12 opening speed (pulse/s) from Goal Current (mA)."""
    rate = _OPEN_RATE_R0_PPS + _OPEN_RATE_SLOPE_PPS_PER_MA * (float(open_current_ma) - _OPEN_RATE_I0_MA)
    return float(max(80.0, min(650.0, rate)))


def compute_release_lead_time_s(
    *,
    open_current_ma: float = 650.0,
    drl_lag_s: float = 0.050,
    tx_time_s: float = 27.0 * 10.0 / 57600.0,
    tau_act_delay_s: float = 0.220,
    delta_p_clear: float = 18.0,
    tau_rebound_s: float = 0.0,
    dt_lead_residual_s: float = 0.0,
    dt_lead_bias_s: float = 0.0,
) -> dict[str, float]:
    """Decompose total release lead time L = t* - t_cmd (positive dt_lead opens earlier)."""
    open_rate_pps = estimate_open_rate_pps(open_current_ma)
    tau_open_clear_s = max(0.0, float(delta_p_clear)) / open_rate_pps
    tau_grip_s = max(0.05, float(tau_act_delay_s) + tau_open_clear_s + float(tau_rebound_s))
    tau_lead_nominal_s = float(drl_lag_s) + float(tx_time_s) + tau_grip_s
    tau_lead_total_s = max(
        0.05,
        tau_lead_nominal_s + float(dt_lead_residual_s) + float(dt_lead_bias_s),
    )
    return {
        "open_current_ma": float(open_current_ma),
        "open_rate_pps": round(open_rate_pps, 2),
        "drl_lag_s": float(drl_lag_s),
        "tx_time_s": round(float(tx_time_s), 5),
        "tau_act_delay_s": float(tau_act_delay_s),
        "tau_open_clear_s": round(tau_open_clear_s, 5),
        "tau_rebound_s": float(tau_rebound_s),
        "tau_grip_s": round(tau_grip_s, 5),
        "tau_lead_nominal_s": round(tau_lead_nominal_s, 5),
        "tau_lead_total_s": round(tau_lead_total_s, 5),
    }


def compute_trigger_j5_deg(
    u_rel: float,
    T_s: float,
    tau_lead_s: float,
    *,
    profile: str = "long",
    u_fire_min: float = 0.04,
) -> dict[str, Any]:
    """Map release phase u_rel and total lead time tau_lead_s to J5 trigger angle (deg)."""
    if T_s <= 1e-6:
        return {"feasible": False, "reason": "invalid_duration", "u_fire": None, "trig_j5_deg": None}
    u_fire = float(u_rel) - float(tau_lead_s) / float(T_s)
    if u_fire < float(u_fire_min):
        return {
            "feasible": False,
            "reason": f"u_fire={u_fire:.4f} < {u_fire_min}",
            "u_fire": round(u_fire, 4),
            "trig_j5_deg": None,
        }
    if u_fire > 1.0:
        return {
            "feasible": False,
            "reason": f"u_fire={u_fire:.4f} > 1.0",
            "u_fire": round(u_fire, 4),
            "trig_j5_deg": None,
        }
    if profile == "long":
        s_val = float(np.interp(u_fire, WHIP_U_GRID, WHIP_S_GRID))
        trig_j5 = LONG_J5_START + s_val * (LONG_J5_END - LONG_J5_START)
        lo_j5, hi_j5 = -119.5, -20.0
    elif profile == "c45":
        trig_j5 = float(np.interp(u_fire, WHIP_U_GRID, WHIP_J5_GRID))
        lo_j5, hi_j5 = -94.7, -45.0
    else:
        raise ValueError(f"지원하지 않는 profile: {profile!r}")
    if not (lo_j5 <= trig_j5 <= hi_j5):
        return {
            "feasible": False,
            "reason": f"trig_j5_deg={trig_j5:.2f} out of [{lo_j5}, {hi_j5}]",
            "u_fire": round(u_fire, 4),
            "trig_j5_deg": round(float(trig_j5), 2),
        }
    return {
        "feasible": True,
        "reason": "OK",
        "u_fire": round(u_fire, 4),
        "trig_j5_deg": round(float(trig_j5), 2),
    }


def compute_palpation_metrics(
    p1: float,
    p2: float,
    p3: float,
    i1_ma: float,
    i2_ma: float,
    *,
    cur1_ma: float | None = None,
    cur2_ma: float | None = None,
    p_cap: float | None = None,
    p_lift: float | None = None,
    delta_mm: float = 1.2,
    lift_slip_max_pulse: int = 25,
    cal_table: Sequence[tuple[float, float]] | None = None,
    max_width_mm: float = 106.0,
    closed_pulse: float = 740.0,
) -> dict[str, Any]:
    """Compute JSON-safe 3-point palpation deformation, compliance, and recovery metrics."""
    di_ma = float(i2_ma) - float(i1_ma)
    if not math.isfinite(di_ma) or di_ma <= 0.0:
        raise ValueError(f"i2_ma must exceed i1_ma: i1={i1_ma}, i2={i2_ma}")

    w1 = pulse_to_width_mm(p1, cal_table=cal_table, max_width_mm=max_width_mm, closed_pulse=closed_pulse)
    w2 = pulse_to_width_mm(p2, cal_table=cal_table, max_width_mm=max_width_mm, closed_pulse=closed_pulse)
    w3 = pulse_to_width_mm(p3, cal_table=cal_table, max_width_mm=max_width_mm, closed_pulse=closed_pulse)

    c_mm = w1 - w2
    compliance = max(0.0, c_mm) / di_ma
    is_rigid = bool(c_mm < float(delta_mm))
    p2_saturated = bool(p_cap is not None and float(p2) >= float(p_cap) - 2.0)
    cur2_settled = True if cur2_ma is None else bool(abs(float(cur2_ma)) >= 0.80 * float(i2_ma))
    in_hand_slip = bool(w3 > w1 + float(delta_mm))
    lift_slip_pulse = None if p_lift is None else int(abs(round(float(p_lift)) - round(float(p3))))
    lift_ok = True if lift_slip_pulse is None else bool(lift_slip_pulse <= int(lift_slip_max_pulse))

    if is_rigid or in_hand_slip:
        recovery_ratio: float | None = None
    else:
        recovery_ratio = round(max(0.0, min(1.2, (w3 - w2) / c_mm)), 4)

    palp_valid = bool((not p2_saturated) and cur2_settled and (not in_hand_slip) and lift_ok)
    fallback_reasons: list[str] = []
    if p2_saturated:
        fallback_reasons.append("p2_saturated")
    if not cur2_settled:
        fallback_reasons.append("cur2_unsettled")
    if in_hand_slip:
        fallback_reasons.append("in_hand_slip")
    if not lift_ok:
        fallback_reasons.append("lift_slip")

    return {
        "p1": int(round(float(p1))),
        "p2": int(round(float(p2))),
        "p3": int(round(float(p3))),
        "i1_ma": float(i1_ma),
        "i2_ma": float(i2_ma),
        "cur1_ma": float(cur1_ma) if cur1_ma is not None else None,
        "cur2_ma": float(cur2_ma) if cur2_ma is not None else None,
        "w_touch_mm": round(w1, 2),
        "w1_mm": round(w1, 2),
        "w2_mm": round(w2, 2),
        "w3_mm": round(w3, 2),
        "c_mm": round(c_mm, 3),
        "compliance_mm_per_ma": round(compliance, 5),
        "recovery_ratio": recovery_ratio,
        "is_rigid": is_rigid,
        "p2_saturated": p2_saturated,
        "cur2_settled": cur2_settled,
        "in_hand_slip": in_hand_slip,
        "lift_slip_pulse": lift_slip_pulse,
        "lift_ok": lift_ok,
        "palp_valid": palp_valid,
        "fallback_reasons": fallback_reasons,
    }
