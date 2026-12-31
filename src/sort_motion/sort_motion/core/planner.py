"""Inverse-ballistics planners for WHIP-C45-E5 and WHIP-LONG-Y throws."""
from __future__ import annotations

import math
from typing import Any

import numpy as np

from sort_motion.core.ballistics import simulate_landing_r, solve_v0_for_target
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
