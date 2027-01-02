"""Measured 100 Hz swing analysis and Stage A plan refinement."""
from __future__ import annotations

import math
from typing import Any

import numpy as np

from sort_motion.core.ballistics import simulate_landing_r
from sort_motion.core.kinematics import fk_e0509
from sort_motion.core.limits import (
    DEFAULT_TCP_Z_OFFSET_M,
    LONG_COM_Z_OFFSET_M,
    LONG_MAX_VEL_SCALE,
    LONG_MIN_VEL_SCALE,
    MAX_VEL_SCALE,
    WHIP_T_REF_76_S,
    is_long_profile,
    long_t_ref_88_s,
)
from sort_motion.core.planner import plan_whip_long_throw, plan_whip_throw
from sort_motion.core.profiles import long_state_at_u, whip_state_at_u


def analyze_whip_csv_run(
    times_s: list[float],
    posj_list: list[list[float]],
    trig_j5_cmd_deg: float,
    q_fire_j5_drl: int | None,
    tcp_z_offset_m: float = DEFAULT_TCP_Z_OFFSET_M,
) -> dict[str, Any]:
    ts = np.asarray(times_s, dtype=float)
    qs = np.asarray(posj_list, dtype=float)
    q0 = qs[0]
    q_end = qs[-1]
    idx0 = next((i for i in range(len(ts)) if np.max(np.abs(qs[i] - q0)) > 0.05), 0)
    idx1 = next((i for i in range(idx0, len(ts)) if np.max(np.abs(qs[i] - q_end)) < 0.15), len(ts) - 1)
    t_onset = float(ts[idx0])
    T_move = float(ts[idx1] - ts[idx0])

    pos_tcp = np.array([fk_e0509(q, tcp_z_offset_m)[0] for q in qs], dtype=float)
    pos_fl = np.array([fk_e0509(q, 0.0)[0] for q in qs], dtype=float)
    vel_tcp = np.gradient(pos_tcp, ts, axis=0)
    vel_fl = np.gradient(pos_fl, ts, axis=0)
    v_fl_peak = float(np.max(np.linalg.norm(vel_fl, axis=1)))
    v_tcp_peak = float(np.max(np.linalg.norm(vel_tcp, axis=1)))

    j1_rad = math.radians(float(np.median(qs[idx0 : idx1 + 1, 0])))
    r_hat = np.array([math.cos(j1_rad), math.sin(j1_rad), 0.0], dtype=float)

    pad = np.pad(pos_tcp, ((2, 2), (0, 0)), mode="edge")
    pos_s = sum(pad[k : k + len(pos_tcp)] for k in range(5)) / 5.0
    vel_s = np.gradient(pos_s, ts, axis=0)
    r_arr = pos_s @ r_hat
    z_arr = pos_s[:, 2]
    vr_arr = vel_s @ r_hat
    vz_arr = vel_s[:, 2]

    idx_cmd = next((i for i in range(idx0, len(ts)) if qs[i, 4] >= float(trig_j5_cmd_deg)), None)
    dt_j5_cmd = None if idx_cmd is None else float(ts[idx_cmd] - t_onset)
    dt_j5_drl = None
    if q_fire_j5_drl is not None:
        idx_drl = next((i for i in range(idx0, len(ts)) if qs[i, 4] >= float(q_fire_j5_drl)), None)
        if idx_drl is not None:
            dt_j5_drl = float(ts[idx_drl] - t_onset)

    return {
        "t_onset_s": t_onset,
        "T_move_s": T_move,
        "v_flange_peak_mps": v_fl_peak,
        "v_tcp_peak_mps": v_tcp_peak,
        "dt_j5_cmd_s": dt_j5_cmd,
        "dt_j5_drl_s": dt_j5_drl,
        "drl_lag_s": (dt_j5_drl - dt_j5_cmd) if (dt_j5_drl is not None and dt_j5_cmd is not None) else 0.050,
        "ts": ts,
        "qs": qs,
        "r_arr": r_arr,
        "z_arr": z_arr,
        "vr_arr": vr_arr,
        "vz_arr": vz_arr,
    }


def refine_plan_from_stage_a(
    plan: dict[str, Any],
    stage_a_times: list[float],
    stage_a_posj: list[list[float]],
    q_fire_j5_drl: int | None,
    g_xyz_m: list[float] | tuple[float, float, float] | np.ndarray,
    k_drag: float = 0.18,
    tau_gripper_s: float = 0.255,
    v_eff: float = 1.0,
) -> dict[str, Any]:
    """Use measured Stage A 100 Hz motion and DRL trigger lag to refine Stage B plan."""
    prof = str(plan.get("profile") or "c45")
    offset_m = float(plan.get("com_z_offset_m", LONG_COM_Z_OFFSET_M if is_long_profile(prof) else DEFAULT_TCP_Z_OFFSET_M))
    ana = analyze_whip_csv_run(
        stage_a_times, stage_a_posj, float(plan["trig_j5_deg"]), q_fire_j5_drl, tcp_z_offset_m=offset_m
    )
    vs_a = float(plan["vel_scale"])
    if is_long_profile(prof):
        T_ref_meas = ana["T_move_s"] * (vs_a / LONG_MAX_VEL_SCALE)
    else:
        T_ref_meas = ana["T_move_s"] * (vs_a / MAX_VEL_SCALE)
    dt_drl = ana["dt_j5_drl_s"] if ana["dt_j5_drl_s"] is not None else (ana["dt_j5_cmd_s"] or 0.15)
    t_rel_actual = ana["t_onset_s"] + dt_drl + float(tau_gripper_s)

    r_act = float(np.interp(t_rel_actual, ana["ts"], ana["r_arr"]))
    z_act = float(np.interp(t_rel_actual, ana["ts"], ana["z_arr"]))
    vr_act = float(np.interp(t_rel_actual, ana["ts"], ana["vr_arr"]))
    vz_act = float(np.interp(t_rel_actual, ana["ts"], ana["vz_arr"]))
    v_act = math.hypot(vr_act, vz_act)
    elev_act = math.degrees(math.atan2(vz_act, vr_act)) if v_act > 1e-6 else 0.0

    gx, gy, gz = [float(v) for v in g_xyz_m]
    R_bin = math.hypot(gx, gy)
    r_land_a, _, _ = simulate_landing_r(r_act, z_act, v_act * float(v_eff), math.radians(elev_act), k_drag, gz)

    u_act = (t_rel_actual - ana["t_onset_s"]) / max(ana["T_move_s"], 0.1)
    drl_lag_eff = float(np.clip(ana["drl_lag_s"], 0.0, 0.15))
    tau_lead_eff = drl_lag_eff + float(tau_gripper_s)

    if is_long_profile(prof):
        ref_at_u = long_state_at_u(
            u_act,
            vs_a,
            # The planner already scales speed with the measured time, so the new profiles compare at that time;
            # "long" keeps its original reference.
            T_ref_88=long_t_ref_88_s(prof) if prof == "long" else T_ref_meas,
            v_gain=1.0,
            com_z_offset_m=offset_m,
            profile=prof,
        )
        v_gain_meas = float(np.clip(v_act / max(ref_at_u["v_mps"], 0.1), 0.75, 1.30))
        refined = plan_whip_long_throw(
            g_xyz_m,
            k_drag=k_drag,
            tau_lead_s=tau_lead_eff,
            T_ref_88=T_ref_meas,
            v_gain=v_gain_meas,
            com_z_offset_m=offset_m,
            v_eff=v_eff,
            profile=prof,
        )
        if refined.get("feasible") and float(refined.get("v_flange_est_mps", 0.0)) >= 2.40:
            vs_lim = float(refined["vel_scale"]) * (2.39 / float(refined["v_flange_est_mps"]))
            refined = plan_whip_long_throw(
                g_xyz_m,
                k_drag=k_drag,
                tau_lead_s=tau_lead_eff,
                vel_scale_max=max(LONG_MIN_VEL_SCALE, min(LONG_MAX_VEL_SCALE, vs_lim)),
                T_ref_88=T_ref_meas,
                v_gain=v_gain_meas,
                com_z_offset_m=offset_m,
                v_eff=v_eff,
                profile=prof,
            )
    else:
        ref_at_u = whip_state_at_u(u_act, vs_a, T_ref_76=WHIP_T_REF_76_S, v_gain=1.0)
        v_gain_meas = float(np.clip(v_act / max(ref_at_u["v_mps"], 0.1), 0.75, 1.30))
        refined = plan_whip_throw(
            g_xyz_m,
            k_drag=k_drag,
            tau_lead_s=tau_lead_eff,
            T_ref_76=T_ref_meas,
            v_gain=v_gain_meas,
            v_eff=v_eff,
        )
    refined["stage_a_measured"] = {
        "T_move_s": round(ana["T_move_s"], 4),
        **({"T_ref_88_meas_s": round(T_ref_meas, 4)} if is_long_profile(prof) else {"T_ref_76_meas_s": round(T_ref_meas, 4)}),
        "v_flange_peak_mps": round(ana["v_flange_peak_mps"], 3),
        "v_tcp_peak_mps": round(ana["v_tcp_peak_mps"], 3),
        "q_fire_j5_drl": q_fire_j5_drl,
        "dt_j5_cmd_s": None if ana["dt_j5_cmd_s"] is None else round(ana["dt_j5_cmd_s"], 4),
        "dt_j5_drl_s": None if ana["dt_j5_drl_s"] is None else round(ana["dt_j5_drl_s"], 4),
        "drl_lag_s": round(drl_lag_eff, 4),
        "tau_lead_eff_s": round(tau_lead_eff, 4),
        "v_gain_meas": round(v_gain_meas, 4),
        "stage_a_u_rel": round(u_act, 4),
        "stage_a_r_rel_m": round(r_act, 4),
        "stage_a_z_rel_m": round(z_act, 4),
        "stage_a_v_rel_mps": round(v_act, 3),
        "stage_a_elev_deg": round(elev_act, 2),
        "stage_a_pred_R_land_m": None if r_land_a is None else round(r_land_a, 4),
        "stage_a_pred_err_mm": None if r_land_a is None else round((r_land_a - R_bin) * 1000.0, 1),
    }
    return refined
