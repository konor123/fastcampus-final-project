"""Inverse-ballistics planners for WHIP-C45-E5 and WHIP-LONG-Y throws."""
from __future__ import annotations

import math
from typing import Any, Sequence

import numpy as np

from sort_motion.core.ballistics import (
    compute_ballistic_sensitivities,
    simulate_landing_r,
    solve_v0_for_target,
)
from sort_motion.core.gripper_control import (
    compute_release_lead_time_s,
    compute_trigger_j5_deg,
)
from sort_motion.core.limits import (
    DEFAULT_TCP_Z_OFFSET_M,
    J1_SECTOR_BOUNDS,
    LONG_COM_Z_OFFSET_M,
    LONG_J5_END,
    LONG_J5_START,
    LONG_MAX_VEL_SCALE,
    LONG_MIN_VEL_SCALE,
    LONG_T_REF_88_S,
    LONG_U_REL,
    MAX_VEL_SCALE,
    MIN_VEL_SCALE,
    WHIP_J5_GRID,
    WHIP_S_GRID,
    WHIP_T_REF_76_S,
    WHIP_U_GRID,
    validate_waypoints_deg,
)
from sort_motion.core.profiles import (
    build_whip_waypoints,
    long_state_at_u,
    long_vel_acc_for_scale,
    whip_state_at_u,
    whip_vel_acc_for_scale,
)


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
        st = long_state_at_u(u_rel, s, T_ref_88=T_ref_88, v_gain=v_gain, com_z_offset_m=com_z_offset_m)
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

    vel_dps, acc_dps2 = long_vel_acc_for_scale(vs)
    wps = build_whip_waypoints(j1_throw, profile="long")
    validate_waypoints_deg(list(wps.values()))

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


def plan_whip_c45_throw(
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

    u_nom = 0.453
    st_nom = whip_state_at_u(u_nom, MAX_VEL_SCALE, T_ref_76=T_ref_76, v_gain=v_gain)
    d_nom = R_bin - st_nom["r_m"]
    h_nom = st_nom["z_m"] - gz
    v0_req, vz_land, t_flight, status = solve_v0_for_target(d_nom, h_nom, st_nom["elev_deg"], k_drag=k_drag)

    chosen: dict[str, Any] | None = None
    if status == "ok" and v0_req is not None:
        vs = MAX_VEL_SCALE * ((v0_req / float(v_eff)) / st_nom["v_mps"])
        if vel_scale_min <= vs <= vel_scale_max:
            st_rel = whip_state_at_u(u_nom, vs, T_ref_76=T_ref_76, v_gain=v_gain)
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

    if chosen is None and (status != "ok" or (v0_req is not None and MAX_VEL_SCALE * ((v0_req / float(v_eff)) / st_nom["v_mps"]) > vel_scale_max)):
        T_max = float(T_ref_76)
        best_cand = None
        for u_cand in np.arange(0.525, 0.369, -0.005):
            st_c = whip_state_at_u(float(u_cand), vel_scale_max, T_ref_76=T_ref_76, v_gain=v_gain)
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
    vel_dps, acc_dps2 = whip_vel_acc_for_scale(vs_clamped)
    wps = build_whip_waypoints(j1_throw)
    validate_waypoints_deg(list(wps.values()))

    return {
        **base_info,
        "feasible": True,
        "reason": "OK",
        "mode": chosen["mode"],
        "profile": "c45",
        "com_z_offset_m": DEFAULT_TCP_Z_OFFSET_M,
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
    c45 = plan_whip_c45_throw(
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


def evaluate_k_drag_envelope(
    g_xyz_m: list[float] | tuple[float, float, float] | np.ndarray,
    k_drag_nom: float,
    k_drag_lo: float,
    k_drag_hi: float,
    *,
    bin_mouth_m: float = 0.250,
    max_spread_frac: float = 0.80,
    max_err_frac: float = 0.45,
    tau_lead_s: float = 0.305,
    profile: str = "auto",
    v_eff: float = 1.0,
) -> dict[str, Any]:
    """Check nominal feasibility and landing spread across [k_drag_lo, k_drag_hi]."""
    gx, gy, gz = [float(v) for v in g_xyz_m]
    R_bin = math.hypot(gx, gy)
    plan_nom = plan_whip_throw(
        g_xyz_m,
        k_drag=float(k_drag_nom),
        tau_lead_s=tau_lead_s,
        profile=profile,
        v_eff=v_eff,
    )
    if not plan_nom.get("feasible"):
        return {
            "feasible": False,
            "within_bin_envelope": False,
            "needs_palpation_narrowing": False,
            "worst_case_reachable": False,
            "reason": "NOMINAL_INFEASIBLE",
            "R_bin_m": round(R_bin, 4),
            "r_at_k_lo_m": None,
            "r_at_k_hi_m": None,
            "spread_mm": None,
            "max_abs_err_mm": None,
            "plan_nom": plan_nom,
        }

    r0 = float(plan_nom["rel_r_m"])
    z0 = float(plan_nom["rel_z_m"])
    v0 = float(plan_nom["rel_v_mps"]) * float(v_eff)
    th = math.radians(float(plan_nom["rel_elev_deg"]))

    r_lo_k, _, _ = simulate_landing_r(r0, z0, v0, th, float(k_drag_lo), gz)
    r_hi_k, _, _ = simulate_landing_r(r0, z0, v0, th, float(k_drag_hi), gz)

    if r_lo_k is None or r_hi_k is None:
        return {
            "feasible": True,
            "within_bin_envelope": False,
            "needs_palpation_narrowing": False,
            "worst_case_reachable": False,
            "reason": "SIMULATION_FAILED",
            "R_bin_m": round(R_bin, 4),
            "r_at_k_lo_m": round(r_lo_k, 4) if r_lo_k is not None else None,
            "r_at_k_hi_m": round(r_hi_k, 4) if r_hi_k is not None else None,
            "spread_mm": None,
            "max_abs_err_mm": None,
            "plan_nom": plan_nom,
        }

    spread_mm = abs(r_lo_k - r_hi_k) * 1000.0
    max_abs_err_mm = max(abs(r_lo_k - R_bin), abs(r_hi_k - R_bin)) * 1000.0
    mouth_mm = float(bin_mouth_m) * 1000.0
    within = (spread_mm <= float(max_spread_frac) * mouth_mm) and (
        max_abs_err_mm <= float(max_err_frac) * mouth_mm
    )

    plan_hi = plan_whip_throw(
        g_xyz_m,
        k_drag=float(k_drag_hi),
        tau_lead_s=tau_lead_s,
        profile=profile,
        v_eff=v_eff,
    )
    worst_reachable = bool(plan_hi.get("feasible"))
    # Nominal is feasible here, so palpation can distinguish throwable low-k items from unreachable high-k items.
    needs_narrowing = bool(not within)

    return {
        "feasible": True,
        "within_bin_envelope": bool(within),
        "needs_palpation_narrowing": needs_narrowing,
        "worst_case_reachable": worst_reachable,
        "reason": "OK" if within else ("NEEDS_PALPATION" if needs_narrowing else "OUT_OF_ENVELOPE"),
        "R_bin_m": round(R_bin, 4),
        "r_at_k_lo_m": round(r_lo_k, 4),
        "r_at_k_hi_m": round(r_hi_k, 4),
        "spread_mm": round(spread_mm, 1),
        "max_abs_err_mm": round(max_abs_err_mm, 1),
        "plan_nom": plan_nom,
    }


def _wrap_deg_180(angle_deg: float) -> float:
    return float((float(angle_deg) + 180.0) % 360.0 - 180.0)


def _apply_j6_override(waypoints: dict[str, list[float]], j6_deg: float) -> dict[str, list[float]]:
    out: dict[str, list[float]] = {k: list(v) for k, v in waypoints.items()}
    j6 = float(j6_deg)
    for key in ("p_pre_start", "p_start", "p_end"):
        if key in out:
            out[key][5] = round(j6, 3)
    return out


def evaluate_posterior_landing_envelope(
    g_xyz_m: list[float] | tuple[float, float, float] | np.ndarray,
    plan_nom: dict[str, Any],
    k_drag_lo: float,
    k_drag_nom: float,
    k_drag_hi: float,
    *,
    k_samples: Sequence[float] | None = None,
    k_weights: Sequence[float] | None = None,
    bin_mouth_m: float = 0.250,
    obj_half_width_mm: float = 0.0,
    max_spread_frac: float = 0.80,
    max_err_frac: float = 0.45,
    v_eff: float = 1.0,
    min_in_bin_prob: float = 0.80,
    has_palpation: bool = False,
) -> dict[str, Any]:
    """Evaluate RK4 landing spread, weighted in-bin probability, and local sensitivities."""
    gx, gy, gz = [float(v) for v in g_xyz_m]
    R_bin = math.hypot(gx, gy)
    if not plan_nom.get("feasible"):
        return {
            "feasible": False,
            "within_bin_envelope": False,
            "needs_palpation_narrowing": False,
            "reason": "NOMINAL_INFEASIBLE",
            "R_bin_m": round(R_bin, 4),
            "r_at_k_lo_m": None,
            "r_at_k_nom_m": None,
            "r_at_k_hi_m": None,
            "spread_mm": None,
            "max_abs_err_mm": None,
            "effective_half_width_mm": None,
            "in_bin_prob": 0.0,
            "sensitivities": None,
        }

    r0 = float(plan_nom["rel_r_m"])
    z0 = float(plan_nom["rel_z_m"])
    v0 = float(plan_nom["rel_v_mps"]) * float(v_eff)
    th = math.radians(float(plan_nom["rel_elev_deg"]))

    r_lo_k, _, _ = simulate_landing_r(r0, z0, v0, th, float(k_drag_lo), gz)
    r_nom_k, _, _ = simulate_landing_r(r0, z0, v0, th, float(k_drag_nom), gz)
    r_hi_k, _, _ = simulate_landing_r(r0, z0, v0, th, float(k_drag_hi), gz)
    if r_lo_k is None or r_nom_k is None or r_hi_k is None:
        return {
            "feasible": True,
            "within_bin_envelope": False,
            "needs_palpation_narrowing": bool(not has_palpation),
            "reason": "SIMULATION_FAILED",
            "R_bin_m": round(R_bin, 4),
            "r_at_k_lo_m": round(r_lo_k, 4) if r_lo_k is not None else None,
            "r_at_k_nom_m": round(r_nom_k, 4) if r_nom_k is not None else None,
            "r_at_k_hi_m": round(r_hi_k, 4) if r_hi_k is not None else None,
            "spread_mm": None,
            "max_abs_err_mm": None,
            "effective_half_width_mm": None,
            "in_bin_prob": 0.0,
            "sensitivities": None,
        }

    spread_mm = abs(r_lo_k - r_hi_k) * 1000.0
    max_abs_err_mm = max(abs(r_lo_k - R_bin), abs(r_hi_k - R_bin)) * 1000.0
    mouth_mm = float(bin_mouth_m) * 1000.0
    eff_half_mm = max(10.0, 0.5 * mouth_mm - max(0.0, float(obj_half_width_mm)))

    if k_samples is not None and len(k_samples) > 0:
        w_raw = (
            [float(w) for w in k_weights]
            if (k_weights is not None and len(k_weights) == len(k_samples))
            else [1.0 for _ in k_samples]
        )
        w_sum = sum(max(0.0, w) for w in w_raw)
        if w_sum > 0.0:
            p_in = 0.0
            for k_i, w_i in zip(k_samples, w_raw):
                wn = max(0.0, w_i) / w_sum
                r_i, _, _ = simulate_landing_r(r0, z0, v0, th, float(k_i), gz)
                if r_i is not None and abs(r_i - R_bin) * 1000.0 <= eff_half_mm:
                    p_in += wn
        else:
            p_in = 0.0
    else:
        hits = sum(
            1
            for r_val in (r_lo_k, r_nom_k, r_hi_k)
            if abs(r_val - R_bin) * 1000.0 <= eff_half_mm
        )
        p_in = hits / 3.0

    sens = compute_ballistic_sensitivities(r0, z0, v0, th, float(k_drag_nom), gz)
    within = (
        spread_mm <= float(max_spread_frac) * mouth_mm
        and max_abs_err_mm <= float(max_err_frac) * mouth_mm
        and p_in >= float(min_in_bin_prob)
    )
    if within:
        reason = "OK"
    elif not has_palpation:
        reason = "NEEDS_PALPATION"
    else:
        reason = "OUT_OF_ENVELOPE"

    return {
        "feasible": True,
        "within_bin_envelope": bool(within),
        "needs_palpation_narrowing": bool(not within and not has_palpation),
        "reason": reason,
        "R_bin_m": round(R_bin, 4),
        "r_at_k_lo_m": round(r_lo_k, 4),
        "r_at_k_nom_m": round(r_nom_k, 4),
        "r_at_k_hi_m": round(r_hi_k, 4),
        "spread_mm": round(spread_mm, 1),
        "max_abs_err_mm": round(max_abs_err_mm, 1),
        "effective_half_width_mm": round(eff_half_mm, 1),
        "in_bin_prob": round(float(p_in), 4),
        "sensitivities": sens,
    }


def project_throw_action_4dof(
    base_plan: dict[str, Any],
    g_xyz_m: list[float] | tuple[float, float, float] | np.ndarray,
    *,
    residual_raw: Sequence[float] = (0.0, 0.0, 0.0, 0.0),
    bias: Sequence[float] = (0.0, 0.0),
    k_drag: float | None = None,
    j6_deg_override: float | None = None,
    j1_bounds: tuple[float, float] = J1_SECTOR_BOUNDS,
    v_eff: float = 1.0,
) -> dict[str, Any]:
    """Jointly project 4-axis residual + 2-axis bias onto the feasible whip swing manifold."""
    if not base_plan.get("feasible"):
        return {**base_plan, "feasible": False, "reason": "NO_FEASIBLE_PLAN"}
    if len(residual_raw) != 4:
        raise ValueError(f"residual_raw must have 4 elements (dv, dtheta_deg, dphi_deg, dt_lead_s), got {len(residual_raw)}")
    if len(bias) != 2:
        raise ValueError(f"bias must have 2 elements (dv_bias, dt_lead_bias_s), got {len(bias)}")

    gx, gy, gz = [float(v) for v in g_xyz_m]
    R_bin = math.hypot(gx, gy)
    prof = str(base_plan.get("profile") or "c45")
    k_use = float(base_plan.get("k_drag", 0.18) if k_drag is None else k_drag)
    v_gain = float(base_plan.get("v_gain", 1.0))
    com_z_offset_m = float(
        base_plan.get("com_z_offset_m", LONG_COM_Z_OFFSET_M if prof == "long" else DEFAULT_TCP_Z_OFFSET_M)
    )
    T_ref = float(
        base_plan.get("T_ref_88_s", LONG_T_REF_88_S)
        if prof == "long"
        else base_plan.get("T_ref_76_s", WHIP_T_REF_76_S)
    )

    v0 = float(base_plan["rel_v_mps"])
    th0 = float(base_plan["rel_elev_deg"])
    phi0 = float(base_plan["j1_throw_deg"])
    L0 = float(base_plan["tau_lead_s"])

    dv_r, dth_r, dphi_r, dL_r = [float(x) for x in residual_raw]
    dv_b, dL_b = [float(x) for x in bias]

    v_des = v0 + dv_r + dv_b
    th_des = th0 + dth_r
    phi_des = phi0 + dphi_r
    L_des = L0 + dL_r + dL_b

    j1_app = float(max(j1_bounds[0], min(j1_bounds[1], phi_des)))

    if prof == "long":
        u_grid = np.linspace(0.37, 0.65, 57)
        vs_min, vs_max = LONG_MIN_VEL_SCALE, LONG_MAX_VEL_SCALE
        vs_ref = LONG_MAX_VEL_SCALE
    else:
        u_grid = np.linspace(0.37, 0.53, 33)
        vs_min, vs_max = MIN_VEL_SCALE, MAX_VEL_SCALE
        vs_ref = MAX_VEL_SCALE

    s_v, s_th, s_phi, s_L = 0.15, 4.0, 3.0, 0.015
    phi_err = _wrap_deg_180(j1_app - phi_des)

    best: dict[str, Any] | None = None
    for u_val in u_grid:
        u_f = float(u_val)
        if prof == "long":
            st_ref = long_state_at_u(u_f, vs_ref, T_ref_88=T_ref, v_gain=v_gain, com_z_offset_m=com_z_offset_m)
        else:
            st_ref = whip_state_at_u(u_f, vs_ref, T_ref_76=T_ref, v_gain=v_gain)
        if st_ref["v_mps"] <= 1e-6:
            continue
        vs_raw = vs_ref * (v_des / st_ref["v_mps"])
        vs_cand = float(max(vs_min, min(vs_max, vs_raw)))
        if prof == "long":
            st = long_state_at_u(u_f, vs_cand, T_ref_88=T_ref, v_gain=v_gain, com_z_offset_m=com_z_offset_m)
            if st["v_fl_peak_mps"] > 2.38:
                vs_cand = max(vs_min, vs_cand * (2.38 / st["v_fl_peak_mps"]))
                st = long_state_at_u(u_f, vs_cand, T_ref_88=T_ref, v_gain=v_gain, com_z_offset_m=com_z_offset_m)
            L_max = (u_f - 0.04) * st["T_s"]
        else:
            st = whip_state_at_u(u_f, vs_cand, T_ref_76=T_ref, v_gain=v_gain)
            L_max = (u_f - 0.04) * st["T_s"]
        if L_max < 0.05:
            continue

        # Couple L into the feasible trigger window [0.05, L_max] and J5 bounds.
        L_app = float(max(0.05, min(L_max, L_des)))
        trig = compute_trigger_j5_deg(u_f, st["T_s"], L_app, profile=prof)
        if not trig["feasible"]:
            continue

        ev = (st["v_mps"] - v_des) / s_v
        et = (st["elev_deg"] - th_des) / s_th
        ep = phi_err / s_phi
        el = (L_app - L_des) / s_L
        cost = math.sqrt(ev * ev + et * et + ep * ep + el * el)
        if best is None or cost < best["cost"]:
            best = {
                "cost": cost,
                "u_rel": u_f,
                "vel_scale": vs_cand,
                "L_app": L_app,
                "st": st,
                "trig": trig,
            }

    if best is None:
        return {
            **base_plan,
            "feasible": False,
            "reason": "NO_FEASIBLE_PLAN",
            "detail": "4-DOF joint projection found no feasible swing state",
            "nominal": [round(v0, 4), round(th0, 3), round(phi0, 3), round(L0, 5)],
            "residual_raw": [round(x, 5) for x in (dv_r, dth_r, dphi_r, dL_r)],
            "bias": [round(dv_b, 5), round(dL_b, 5)],
            "applied_action": None,
            "projection_error": None,
            "projection_norm": None,
        }

    st = best["st"]
    vs_app = float(best["vel_scale"])
    vel_dps, acc_dps2 = long_vel_acc_for_scale(vs_app) if prof == "long" else whip_vel_acc_for_scale(vs_app)
    wps = build_whip_waypoints(j1_app, profile=prof)
    if j6_deg_override is not None:
        wps = _apply_j6_override(wps, float(j6_deg_override))
    validate_waypoints_deg(list(wps.values()))

    r_pred, vz_pred, tf_pred = simulate_landing_r(
        st["r_m"], st["z_m"], st["v_mps"] * float(v_eff), math.radians(st["elev_deg"]), k_use, gz
    )
    proj_err = [
        round(float(st["v_mps"] - v_des), 5),
        round(float(st["elev_deg"] - th_des), 4),
        round(float(phi_err), 4),
        round(float(best["L_app"] - L_des), 5),
    ]
    return {
        **base_plan,
        "feasible": True,
        "reason": "OK",
        "j1_throw_deg": round(j1_app, 3),
        "k_drag": float(k_use),
        "tau_lead_s": round(float(best["L_app"]), 5),
        "vel_scale": round(vs_app, 4),
        "vel_dps": vel_dps,
        "acc_dps2": acc_dps2,
        "u_rel": round(float(best["u_rel"]), 4),
        "u_fire": best["trig"]["u_fire"],
        "T_est_s": round(float(st["T_s"]), 4),
        "trig_j5_deg": best["trig"]["trig_j5_deg"],
        "rel_r_m": round(float(st["r_m"]), 4),
        "rel_z_m": round(float(st["z_m"]), 4),
        "rel_v_mps": round(float(st["v_mps"]), 4),
        "rel_elev_deg": round(float(st["elev_deg"]), 3),
        "pred_R_land_m": round(r_pred, 4) if r_pred is not None else None,
        "pred_err_mm": round((r_pred - R_bin) * 1000.0, 1) if r_pred is not None else None,
        "pred_vz_land_mps": round(vz_pred, 3) if vz_pred is not None else None,
        "flight_time_s": round(tf_pred, 4) if tf_pred is not None else None,
        "waypoints": wps,
        "j6_deg_override": float(j6_deg_override) if j6_deg_override is not None else None,
        "nominal": [round(v0, 4), round(th0, 3), round(phi0, 3), round(L0, 5)],
        "residual_raw": [round(x, 5) for x in (dv_r, dth_r, dphi_r, dL_r)],
        "bias": [round(dv_b, 5), round(dL_b, 5)],
        "applied_action": [
            round(float(st["v_mps"]), 4),
            round(float(st["elev_deg"]), 3),
            round(j1_app, 3),
            round(float(best["L_app"]), 5),
        ],
        "projection_error": proj_err,
        "projection_norm": round(float(best["cost"]), 4),
    }


def plan_density_aware_throw(
    g_xyz_m: list[float] | tuple[float, float, float] | np.ndarray,
    density_drag: dict[str, Any],
    *,
    open_current_ma: float = 650.0,
    drl_lag_s: float = 0.050,
    tau_rebound_s: float = 0.0,
    j6_deg_override: float | None = None,
    com_z_offset_m: float | None = None,
    residual_raw: Sequence[float] | None = None,
    bias: Sequence[float] | None = None,
    profile: str = "auto",
    v_eff: float = 1.0,
    bin_mouth_m: float = 0.250,
    min_in_bin_prob: float = 0.80,
    has_palpation: bool = False,
) -> dict[str, Any]:
    """Plan whip throw from density/drag posterior with gripper lead timing and envelope gating."""
    k_lo = float(density_drag["k_drag_lo"])
    k_nom = float(density_drag["k_drag_est"])
    k_hi = float(density_drag["k_drag_hi"])
    k_samples = density_drag.get("k_quadrature_samples")
    k_weights = density_drag.get("k_quadrature_weights")
    obj_half_w_mm = float(density_drag.get("obj_half_width_mm", 0.0))

    lead_info = compute_release_lead_time_s(
        open_current_ma=float(open_current_ma),
        drl_lag_s=float(drl_lag_s),
        tau_rebound_s=float(tau_rebound_s),
    )
    com_z = LONG_COM_Z_OFFSET_M if com_z_offset_m is None else float(com_z_offset_m)
    base_plan = plan_whip_throw(
        g_xyz_m,
        k_drag=k_nom,
        tau_lead_s=lead_info["tau_lead_nominal_s"],
        profile=profile,
        com_z_offset_m=com_z,
        v_eff=v_eff,
    )

    if base_plan.get("feasible") and (
        residual_raw is not None or bias is not None or j6_deg_override is not None
    ):
        plan_final = project_throw_action_4dof(
            base_plan,
            g_xyz_m,
            residual_raw=(0.0, 0.0, 0.0, 0.0) if residual_raw is None else residual_raw,
            bias=(0.0, 0.0) if bias is None else bias,
            k_drag=k_nom,
            j6_deg_override=j6_deg_override,
            v_eff=v_eff,
        )
    else:
        plan_final = base_plan

    envelope = evaluate_posterior_landing_envelope(
        g_xyz_m,
        plan_final,
        k_lo,
        k_nom,
        k_hi,
        k_samples=k_samples,
        k_weights=k_weights,
        bin_mouth_m=bin_mouth_m,
        obj_half_width_mm=obj_half_w_mm,
        v_eff=v_eff,
        min_in_bin_prob=min_in_bin_prob,
        has_palpation=has_palpation,
    )

    if not plan_final.get("feasible"):
        action = "HOLD"
        reason = str(plan_final.get("reason") or "NO_FEASIBLE_PLAN")
    elif envelope["within_bin_envelope"]:
        action = "THROW"
        reason = "OK"
    elif envelope["needs_palpation_narrowing"]:
        action = "PALPATE_REQUIRED"
        reason = "NEEDS_PALPATION"
    else:
        action = "HOLD"
        reason = str(envelope["reason"])

    return {
        "feasible": bool(plan_final.get("feasible")),
        "action": action,
        "reason": reason,
        "lead_timing": lead_info,
        "plan": plan_final,
        "envelope": envelope,
    }
