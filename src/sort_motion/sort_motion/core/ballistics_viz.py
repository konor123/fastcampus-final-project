"""3D ballistic trajectory and landing probability distribution solver for visualization."""
from __future__ import annotations

import math
from typing import Any, Sequence

import numpy as np

from sort_motion.core.limits import (
    DEFAULT_TCP_Z_OFFSET_M,
    GRAVITY_MPS2,
    LONG_COM_Z_OFFSET_M,
    LONG_J5_END,
    LONG_J5_START,
    LONG_MAX_VEL_SCALE,
    LONG_MIN_VEL_SCALE,
    LONG_T_REF_88_S,
    MAX_VEL_SCALE,
    MIN_VEL_SCALE,
    WHIP_J5_GRID,
    WHIP_S_GRID,
    WHIP_T_REF_76_S,
    WHIP_U_GRID,
)
from sort_motion.core.planner import evaluate_posterior_landing_envelope
from sort_motion.core.profiles import long_state_at_u, whip_state_at_u

_LONG_J5_GRID = LONG_J5_START + WHIP_S_GRID * (LONG_J5_END - LONG_J5_START)


def _extract_mouth_frame(
    g_xyz_m: Sequence[float],
    T_base_mouth: Sequence[Sequence[float]] | np.ndarray | None,
    j1_throw_deg: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    gx, gy, gz = [float(v) for v in g_xyz_m]
    origin = np.array([gx, gy, gz], dtype=np.float64)
    if T_base_mouth is not None:
        try:
            T = np.asarray(T_base_mouth, dtype=np.float64)
            if T.shape == (4, 4) and np.all(np.isfinite(T)):
                origin = T[:3, 3].copy()
                x_ax = T[:3, 0].copy()
                y_ax = T[:3, 1].copy()
                n_ax = T[:3, 2].copy()
                x_n = float(np.linalg.norm(x_ax))
                y_n = float(np.linalg.norm(y_ax))
                n_n = float(np.linalg.norm(n_ax))
                if x_n > 1e-6 and y_n > 1e-6 and n_n > 1e-6:
                    x_ax /= x_n
                    y_ax /= y_n
                    n_ax /= n_n
                    if float(n_ax[2]) < 0.0:
                        n_ax = -n_ax
                        x_ax = -x_ax
                    return origin, x_ax, y_ax, n_ax
        except Exception:
            pass
    az = math.radians(float(j1_throw_deg))
    r_hat = np.array([math.cos(az), math.sin(az), 0.0], dtype=np.float64)
    t_hat = np.array([-math.sin(az), math.cos(az), 0.0], dtype=np.float64)
    z_hat = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    # Match mouth convention: +X right (tangential), +Y along throw ray, +Z up.
    return origin, t_hat, r_hat, z_hat


def _mouth_corners_3d(
    origin: np.ndarray,
    x_ax: np.ndarray,
    y_ax: np.ndarray,
    half_m: float,
) -> list[list[float]]:
    corners = [
        origin - half_m * x_ax - half_m * y_ax,
        origin + half_m * x_ax - half_m * y_ax,
        origin + half_m * x_ax + half_m * y_ax,
        origin - half_m * x_ax + half_m * y_ax,
    ]
    return [[round(float(v), 4) for v in c] for c in corners]


def _invert_j5_to_u(trig_j5_deg: float, profile: str) -> float | None:
    grid = _LONG_J5_GRID if profile == "long" else WHIP_J5_GRID
    j5_min, j5_max = float(grid[0]), float(grid[-1])
    val = float(trig_j5_deg)
    if not math.isfinite(val) or val < j5_min - 0.1 or val > j5_max + 0.1:
        return None
    val_c = max(j5_min, min(j5_max, val))
    return float(np.interp(val_c, grid, WHIP_U_GRID))


def _state_at_u(
    u: float,
    vel_scale: float,
    profile: str,
    T_ref: float,
    v_gain: float,
    com_z_offset_m: float,
) -> dict[str, float]:
    if profile == "long":
        return long_state_at_u(u, vel_scale, T_ref_88=T_ref, v_gain=v_gain, com_z_offset_m=com_z_offset_m)
    return whip_state_at_u(u, vel_scale, T_ref_76=T_ref, v_gain=v_gain)


def _rk4_batch_3d(
    p0: np.ndarray,
    v0: np.ndarray,
    k_drag: np.ndarray,
    origin: np.ndarray,
    normal: np.ndarray,
    *,
    dt: float = 0.002,
    t_max: float = 2.6,
    record_stride: int = 8,
    max_trace_count: int = 0,
    trace_points: int = 32,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[list[list[float]]]]:
    """Vectorized 3D quadratic-drag RK4 stopping each particle at descending mouth crossing."""
    n = int(p0.shape[0])
    p = p0.astype(np.float64, copy=True)
    v = v0.astype(np.float64, copy=True)
    k = k_drag.astype(np.float64, copy=False).reshape(n, 1)
    g_vec = np.array([0.0, 0.0, -GRAVITY_MPS2], dtype=np.float64)

    active = np.ones(n, dtype=bool)
    crossed = np.zeros(n, dtype=bool)
    land_pos = np.full((n, 3), np.nan, dtype=np.float64)
    land_t = np.full(n, np.nan, dtype=np.float64)

    s_prev = (p - origin) @ normal
    steps = max(1, int(float(t_max) / float(dt)))
    dt_f = float(dt)

    n_rec = min(n, max(0, int(max_trace_count)))
    raw_traces: list[list[np.ndarray]] = [[] for _ in range(n_rec)]
    for i in range(n_rec):
        raw_traces[i].append(p[i].copy())

    for step in range(steps):
        if not np.any(active):
            break
        idx = np.nonzero(active)[0]
        pi = p[idx]
        vi = v[idx]
        ki = k[idx]

        sp1 = np.linalg.norm(vi, axis=1, keepdims=True)
        a1 = g_vec - ki * sp1 * vi
        v2 = vi + 0.5 * dt_f * a1
        sp2 = np.linalg.norm(v2, axis=1, keepdims=True)
        a2 = g_vec - ki * sp2 * v2
        v3 = vi + 0.5 * dt_f * a2
        sp3 = np.linalg.norm(v3, axis=1, keepdims=True)
        a3 = g_vec - ki * sp3 * v3
        v4 = vi + dt_f * a3
        sp4 = np.linalg.norm(v4, axis=1, keepdims=True)
        a4 = g_vec - ki * sp4 * v4

        pn = pi + (dt_f / 6.0) * (vi + 2.0 * v2 + 2.0 * v3 + v4)
        vn = vi + (dt_f / 6.0) * (a1 + 2.0 * a2 + 2.0 * a3 + a4)

        s_prev_i = s_prev[idx]
        s_next_i = (pn - origin) @ normal
        ndotv = vn @ normal
        hit = (s_prev_i >= 0.0) & (s_next_i < 0.0) & (ndotv < 0.0)
        if np.any(hit):
            hit_local = np.nonzero(hit)[0]
            alpha = s_prev_i[hit_local] / (s_prev_i[hit_local] - s_next_i[hit_local])
            alpha_col = alpha[:, None]
            hit_pos = pi[hit_local] + alpha_col * (pn[hit_local] - pi[hit_local])
            hit_idx = idx[hit_local]
            crossed[hit_idx] = True
            active[hit_idx] = False
            land_pos[hit_idx] = hit_pos
            land_t[hit_idx] = (step + alpha) * dt_f

        # Stop particles that fell far below mouth plane without descending hit.
        fall_out = (~hit) & (pn[:, 2] < float(origin[2]) - 1.0)
        if np.any(fall_out):
            active[idx[fall_out]] = False

        p[idx] = pn
        v[idx] = vn
        s_prev[idx] = s_next_i

        if n_rec > 0 and ((step + 1) % record_stride == 0):
            for i in range(n_rec):
                if active[i]:
                    raw_traces[i].append(p[i].copy())

    traces_out: list[list[list[float]]] = []
    for i in range(n_rec):
        pts = raw_traces[i]
        if crossed[i]:
            pts.append(land_pos[i].copy())
        elif len(pts) == 1:
            pts.append(p[i].copy())
        arr = np.asarray(pts, dtype=np.float64)
        if arr.shape[0] > trace_points:
            sel = np.unique(np.linspace(0, arr.shape[0] - 1, trace_points, dtype=int))
            arr = arr[sel]
        traces_out.append([[round(float(x), 4) for x in row] for row in arr])

    return crossed, land_pos, land_t, traces_out


def _build_k_grid(
    k_lo: float,
    k_nom: float,
    k_hi: float,
    k_samples: Sequence[float] | None,
    k_weights: Sequence[float] | None,
) -> tuple[np.ndarray, np.ndarray]:
    if k_samples is not None and len(k_samples) > 0:
        ks = np.array([max(0.0, float(x)) for x in k_samples], dtype=np.float64)
        if k_weights is not None and len(k_weights) == len(k_samples):
            ws = np.array([max(0.0, float(w)) for w in k_weights], dtype=np.float64)
        else:
            ws = np.ones_like(ks)
        mask = np.isfinite(ks) & np.isfinite(ws) & (ws > 0.0)
        ks, ws = ks[mask], ws[mask]
        if ks.size > 0 and float(ws.sum()) > 0.0:
            ws /= float(ws.sum())
            order = np.argsort(ks)
            return ks[order], ws[order]

    lo = max(0.0, min(float(k_lo), float(k_nom), float(k_hi)))
    hi = max(lo, float(k_lo), float(k_nom), float(k_hi))
    nom = max(lo, min(hi, float(k_nom)))
    if hi - lo < 1e-4:
        return np.array([nom], dtype=np.float64), np.array([1.0], dtype=np.float64)
    ks = np.linspace(lo, hi, 15, dtype=np.float64)
    sigma = max(1e-3, 0.28 * (hi - lo))
    ws = np.exp(-0.5 * ((ks - nom) / sigma) ** 2)
    ws /= float(ws.sum())
    return ks, ws


def _weighted_kde_1d(
    vals_mm: np.ndarray,
    weights: np.ndarray,
    grid_mm: np.ndarray,
) -> list[float]:
    if vals_mm.size == 0 or float(weights.sum()) <= 0.0:
        return [0.0] * int(grid_mm.size)
    w = weights / float(weights.sum())
    mean = float(np.sum(w * vals_mm))
    var = float(np.sum(w * (vals_mm - mean) ** 2))
    bw = max(10.0, min(48.0, 0.75 * math.sqrt(max(var, 1.0))))
    diff = (grid_mm[:, None] - vals_mm[None, :]) / bw
    pdf = np.sum(w[None, :] * np.exp(-0.5 * diff * diff), axis=1)
    peak = float(np.max(pdf))
    if peak > 1e-9:
        pdf = pdf / peak
    return [round(float(v), 4) for v in pdf]


def _ellipse_polyline_3d(
    origin: np.ndarray,
    x_ax: np.ndarray,
    y_ax: np.ndarray,
    mean_xy_mm: np.ndarray,
    cov_xy_mm2: np.ndarray,
    nsigma: float,
    n_pts: int = 28,
) -> list[list[float]]:
    eigvals, eigvecs = np.linalg.eigh(cov_xy_mm2)
    eigvals = np.maximum(eigvals, 1.0)
    radii = nsigma * np.sqrt(eigvals)
    angles = np.linspace(0.0, 2.0 * math.pi, n_pts + 1, dtype=np.float64)
    unit = np.stack([np.cos(angles), np.sin(angles)], axis=0)
    local_mm = mean_xy_mm[:, None] + eigvecs @ (radii[:, None] * unit)
    pts_m = origin[:, None] + (local_mm[0:1, :] / 1000.0) * x_ax[:, None] + (local_mm[1:2, :] / 1000.0) * y_ax[:, None]
    return [[round(float(pts_m[0, i]), 4), round(float(pts_m[1, i]), 4), round(float(pts_m[2, i]), 4)] for i in range(pts_m.shape[1])]


def _downselect_indices(total: int, max_count: int) -> list[int]:
    if total <= max_count:
        return list(range(total))
    return sorted({int(x) for x in np.linspace(0, total - 1, max_count, dtype=int)})


def compute_ballistic_distribution(
    g_xyz_m: Sequence[float],
    plan: dict[str, Any] | None,
    *,
    T_base_mouth: Sequence[Sequence[float]] | np.ndarray | None = None,
    k_drag_lo: float | None = None,
    k_drag_nom: float | None = None,
    k_drag_hi: float | None = None,
    k_samples: Sequence[float] | None = None,
    k_weights: Sequence[float] | None = None,
    obj_half_width_mm: float = 0.0,
    bin_mouth_m: float = 0.250,
    min_in_bin_prob: float = 0.80,
    has_palpation: bool = False,
    vel_scale_override: float | None = None,
    trig_j5_override: float | None = None,
    k_drag_override: float | None = None,
    v_eff_override: float | None = None,
    include_jitter: bool = True,
    n_mc: int = 160,
    sigma_v_frac: float = 0.02,
    sigma_tau_s: float = 0.010,
    sigma_az_deg: float = 0.7,
    seed: int = 42,
) -> dict[str, Any]:
    """Compute exact drag posterior trajectories and optional 3D Monte Carlo landing cloud."""
    gx, gy, gz = [float(v) for v in g_xyz_m]
    R_bin = math.hypot(gx, gy)
    j1_default = math.degrees(math.atan2(gy, gx)) if R_bin > 1e-6 else 90.0
    origin, x_ax, y_ax, normal = _extract_mouth_frame((gx, gy, gz), T_base_mouth, j1_default)
    mouth_half_mm = 0.5 * float(bin_mouth_m) * 1000.0
    eff_half_mm = max(10.0, mouth_half_mm - max(0.0, float(obj_half_width_mm)))

    mouth_corners = _mouth_corners_3d(origin, x_ax, y_ax, mouth_half_mm / 1000.0)
    eff_corners = _mouth_corners_3d(origin, x_ax, y_ax, eff_half_mm / 1000.0)

    base_out: dict[str, Any] = {
        "feasible": False,
        "reason": "NO_PLAN",
        "detail": None,
        "R_bin_m": round(R_bin, 4),
        "j1_throw_deg": round(j1_default, 3),
        "g_xyz_m": [round(float(origin[0]), 4), round(float(origin[1]), 4), round(float(origin[2]), 4)],
        "mouth_normal": [round(float(v), 4) for v in normal],
        "mouth_corners_3d": mouth_corners,
        "eff_mouth_corners_3d": eff_corners,
        "mouth_half_mm": round(mouth_half_mm, 1),
        "effective_half_width_mm": round(eff_half_mm, 1),
        "obj_half_width_mm": round(max(0.0, float(obj_half_width_mm)), 1),
        "in_bin_prob_drag": 0.0,
        "in_bin_prob_3d": None,
        "within_bin_envelope": False,
        "needs_palpation_narrowing": False,
        "warnings": [],
    }

    if not isinstance(plan, dict) or not plan.get("feasible"):
        reason = str((plan or {}).get("reason") or "NO_PLAN")
        detail = (plan or {}).get("detail")
        return {**base_out, "reason": reason, "detail": str(detail) if detail else None}

    prof = str(plan.get("profile") or "c45")
    if prof not in ("c45", "long"):
        prof = "c45"
    vs_min, vs_max, vs_ref = (
        (LONG_MIN_VEL_SCALE, LONG_MAX_VEL_SCALE, LONG_MAX_VEL_SCALE)
        if prof == "long"
        else (MIN_VEL_SCALE, MAX_VEL_SCALE, MAX_VEL_SCALE)
    )
    sa_meas = plan.get("stage_a_measured") if isinstance(plan.get("stage_a_measured"), dict) else {}

    vel_scale = float(plan["vel_scale"] if vel_scale_override is None else vel_scale_override)
    if not math.isfinite(vel_scale) or not (vs_min <= vel_scale <= vs_max):
        return {
            **base_out,
            "reason": "OVERRIDE_OUT_OF_RANGE",
            "detail": f"vel_scale={vel_scale:.3f} outside [{vs_min}, {vs_max}] ({prof})",
        }

    trig_j5 = float(plan["trig_j5_deg"] if trig_j5_override is None else trig_j5_override)
    v_eff = float(plan.get("v_eff", 1.0) if v_eff_override is None else v_eff_override)
    if not math.isfinite(v_eff) or not (0.5 <= v_eff <= 1.5):
        return {**base_out, "reason": "OVERRIDE_OUT_OF_RANGE", "detail": f"v_eff={v_eff:.3f} outside [0.5, 1.5]"}

    j1_deg = float(plan.get("j1_throw_deg", j1_default))
    tau_lead_eff = float(sa_meas.get("tau_lead_eff_s") or plan.get("tau_lead_s") or 0.305)
    if prof == "long":
        T_ref = float(sa_meas.get("T_ref_88_meas_s") or plan.get("T_ref_88_s") or LONG_T_REF_88_S)
    else:
        T_ref = float(sa_meas.get("T_ref_76_meas_s") or plan.get("T_ref_76_s") or WHIP_T_REF_76_S)
    v_gain = float(sa_meas.get("v_gain_meas") or plan.get("v_gain") or 1.0)
    com_z_offset_m = float(
        plan.get("com_z_offset_m", LONG_COM_Z_OFFSET_M if prof == "long" else DEFAULT_TCP_Z_OFFSET_M)
    )
    T_s = T_ref * (vs_ref / vel_scale)

    warnings: list[str] = []
    has_timing_override = vel_scale_override is not None or trig_j5_override is not None
    if trig_j5_override is not None:
        u_fire = _invert_j5_to_u(trig_j5, prof)
        if u_fire is None or u_fire < 0.04:
            return {
                **base_out,
                "reason": "OVERRIDE_OUT_OF_PHASE",
                "detail": f"trig_j5={trig_j5:.1f} deg outside valid {prof} trigger curve",
            }
        u_rel = u_fire + tau_lead_eff / T_s
        if prof == "long" and not (-119.5 <= trig_j5 <= -20.0):
            warnings.append("trig_j5_outside_planner_band")
        elif prof == "c45" and not (-94.7 <= trig_j5 <= -45.0):
            warnings.append("trig_j5_outside_planner_band")
    elif has_timing_override:
        u_fire_raw = _invert_j5_to_u(trig_j5, prof)
        if u_fire_raw is None:
            u_fire_raw = float(plan.get("u_fire", 0.15))
        u_fire = u_fire_raw
        u_rel = u_fire + tau_lead_eff / T_s
    elif plan.get("u_rel") is not None:
        u_rel = float(plan["u_rel"])
        u_fire = float(plan.get("u_fire", max(0.04, u_rel - tau_lead_eff / T_s)))
    else:
        u_fire_raw = _invert_j5_to_u(trig_j5, prof)
        u_fire = 0.15 if u_fire_raw is None else u_fire_raw
        u_rel = u_fire + tau_lead_eff / T_s

    if not (0.04 <= u_rel <= 0.96):
        return {
            **base_out,
            "reason": "OVERRIDE_OUT_OF_PHASE",
            "detail": f"u_rel={u_rel:.3f} outside [0.04, 0.96]",
        }

    if (
        not has_timing_override
        and plan.get("rel_r_m") is not None
        and plan.get("rel_z_m") is not None
        and plan.get("rel_v_mps") is not None
        and plan.get("rel_elev_deg") is not None
    ):
        rel_r = float(plan["rel_r_m"])
        rel_z = float(plan["rel_z_m"])
        rel_v = float(plan["rel_v_mps"])
        rel_elev_deg = float(plan["rel_elev_deg"])
    else:
        st_rel = _state_at_u(u_rel, vel_scale, prof, T_ref, v_gain, com_z_offset_m)
        rel_r = float(st_rel["r_m"])
        rel_z = float(st_rel["z_m"])
        rel_v = float(st_rel["v_mps"])
        rel_elev_deg = float(st_rel["elev_deg"])

    k_plan = float(plan.get("k_drag", 0.25))
    k_nom_val = k_plan if k_drag_nom is None else float(k_drag_nom)
    k_lo_val = k_nom_val * 0.72 if k_drag_lo is None else float(k_drag_lo)
    k_hi_val = k_nom_val * 1.32 if k_drag_hi is None else float(k_drag_hi)
    ks_use: Sequence[float] | None = k_samples
    ws_use: Sequence[float] | None = k_weights

    if k_drag_override is not None:
        ko = max(0.0, float(k_drag_override))
        if k_nom_val > 1e-4:
            scale = ko / k_nom_val
            k_lo_val = max(0.0, k_lo_val * scale)
            k_hi_val = max(k_lo_val, k_hi_val * scale)
            if ks_use is not None:
                ks_use = [max(0.0, float(x) * scale) for x in ks_use]
        else:
            delta = ko - k_nom_val
            k_lo_val = max(0.0, k_lo_val + delta)
            k_hi_val = max(k_lo_val, k_hi_val + delta)
            ks_use = None
        k_nom_val = ko
        warnings.append("k_drag_assumption_override")

    if v_eff_override is not None:
        warnings.append("v_eff_assumption_override")

    k_grid, w_grid = _build_k_grid(k_lo_val, k_nom_val, k_hi_val, ks_use, ws_use)

    eff_plan = {
        **plan,
        "feasible": True,
        "vel_scale": round(vel_scale, 4),
        "trig_j5_deg": round(trig_j5, 2),
        "u_rel": round(u_rel, 4),
        "u_fire": round(u_fire, 4),
        "rel_r_m": round(rel_r, 4),
        "rel_z_m": round(rel_z, 4),
        "rel_v_mps": round(rel_v, 4),
        "rel_elev_deg": round(rel_elev_deg, 3),
        "k_drag": k_nom_val,
        "v_eff": v_eff,
    }
    env = evaluate_posterior_landing_envelope(
        (float(origin[0]), float(origin[1]), float(origin[2])),
        eff_plan,
        k_lo_val,
        k_nom_val,
        k_hi_val,
        k_samples=k_grid.tolist(),
        k_weights=w_grid.tolist(),
        bin_mouth_m=bin_mouth_m,
        obj_half_width_mm=obj_half_width_mm,
        v_eff=v_eff,
        min_in_bin_prob=min_in_bin_prob,
        has_palpation=has_palpation,
    )

    az = math.radians(j1_deg)
    ca, sa = math.cos(az), math.sin(az)
    th = math.radians(rel_elev_deg)
    v0_mag = rel_v * v_eff
    p0_nom = np.array([rel_r * ca, rel_r * sa, rel_z], dtype=np.float64)
    v0_nom = np.array([v0_mag * math.cos(th) * ca, v0_mag * math.cos(th) * sa, v0_mag * math.sin(th)], dtype=np.float64)

    # Batch integrate nominal, k_lo, k_hi, and quadrature samples for 3D fan.
    rep_idxs = _downselect_indices(int(k_grid.size), 15)
    k_batch = np.concatenate([[k_nom_val, k_lo_val, k_hi_val], k_grid[rep_idxs]])
    w_rep = w_grid[rep_idxs]
    w_rep_norm = (w_rep / float(w_rep.sum())) if float(w_rep.sum()) > 0 else np.full_like(w_rep, 1.0 / max(1, w_rep.size))

    m_batch = int(k_batch.size)
    p0_batch = np.repeat(p0_nom[None, :], m_batch, axis=0)
    v0_batch = np.repeat(v0_nom[None, :], m_batch, axis=0)
    crossed_q, land_q, t_q, traces_q = _rk4_batch_3d(
        p0_batch,
        v0_batch,
        k_batch,
        origin,
        normal,
        dt=0.002,
        t_max=2.6,
        record_stride=8,
        max_trace_count=m_batch,
        trace_points=32,
    )

    def _to_local_mm(pt: np.ndarray) -> tuple[float, float]:
        d = pt - origin
        return float(d @ x_ax) * 1000.0, float(d @ y_ax) * 1000.0

    def _is_in_mouth(pt: np.ndarray) -> bool:
        lx, ly = _to_local_mm(pt)
        return abs(lx) <= eff_half_mm and abs(ly) <= eff_half_mm

    quad_trajectories: list[dict[str, Any]] = []
    for i, k_idx in enumerate(rep_idxs):
        bi = 3 + i
        is_hit = bool(crossed_q[bi])
        in_m = is_hit and _is_in_mouth(land_q[bi])
        quad_trajectories.append(
            {
                "k_drag": round(float(k_grid[k_idx]), 5),
                "weight": round(float(w_rep_norm[i]), 5),
                "in_mouth": in_m,
                "points": traces_q[bi],
                "landing_3d": [round(float(x), 4) for x in land_q[bi]] if is_hit else None,
            }
        )

    # Full-grid radial density strip (1D weighted KDE along throw ray).
    p0_full = np.repeat(p0_nom[None, :], int(k_grid.size), axis=0)
    v0_full = np.repeat(v0_nom[None, :], int(k_grid.size), axis=0)
    crossed_full, land_full, _, _ = _rk4_batch_3d(p0_full, v0_full, k_grid, origin, normal, dt=0.002, t_max=2.6)
    r_ray_hat = np.array([ca, sa, 0.0], dtype=np.float64)
    valid_full = crossed_full & np.all(np.isfinite(land_full), axis=1)
    vals_mm = ((land_full[valid_full] - origin) @ r_ray_hat) * 1000.0
    ws_valid = w_grid[valid_full]
    grid_mm = np.linspace(-260.0, 260.0, 27, dtype=np.float64)
    pdf_vals = _weighted_kde_1d(vals_mm, ws_valid, grid_mm)

    r_lo_err = None if not crossed_q[1] else round(float(((land_q[1] - origin) @ r_ray_hat) * 1000.0), 1)
    r_nom_err = None if not crossed_q[0] else round(float(((land_q[0] - origin) @ r_ray_hat) * 1000.0), 1)
    r_hi_err = None if not crossed_q[2] else round(float(((land_q[2] - origin) @ r_ray_hat) * 1000.0), 1)

    radial_density = {
        "r_offsets_mm": [round(float(x), 1) for x in grid_mm],
        "pdf": pdf_vals,
        "mouth_half_mm": round(mouth_half_mm, 1),
        "eff_half_mm": round(eff_half_mm, 1),
        "r_lo_err_mm": r_lo_err,
        "r_nom_err_mm": r_nom_err,
        "r_hi_err_mm": r_hi_err,
    }

    out: dict[str, Any] = {
        **base_out,
        "feasible": True,
        "reason": env["reason"],
        "detail": None,
        "profile": prof,
        "j1_throw_deg": round(j1_deg, 3),
        "vel_scale": round(vel_scale, 4),
        "trig_j5_deg": round(trig_j5, 2),
        "u_fire": round(u_fire, 4),
        "u_rel": round(u_rel, 4),
        "rel_point_3d": [round(float(v), 4) for v in p0_nom],
        "k_drag_lo": round(k_lo_val, 5),
        "k_drag_nom": round(k_nom_val, 5),
        "k_drag_hi": round(k_hi_val, 5),
        "v_eff": round(v_eff, 4),
        "in_bin_prob_drag": float(env["in_bin_prob"]),
        "within_bin_envelope": bool(env["within_bin_envelope"]),
        "needs_palpation_narrowing": bool(env["needs_palpation_narrowing"]),
        "spread_mm": env["spread_mm"],
        "max_abs_err_mm": env["max_abs_err_mm"],
        "flight_time_s": round(float(t_q[0]), 4) if crossed_q[0] else None,
        "nominal_trajectory": traces_q[0],
        "k_lo_trajectory": traces_q[1],
        "k_hi_trajectory": traces_q[2],
        "nominal_landing_3d": [round(float(x), 4) for x in land_q[0]] if crossed_q[0] else None,
        "nominal_in_mouth": bool(crossed_q[0] and _is_in_mouth(land_q[0])),
        "quad_trajectories": quad_trajectories,
        "radial_density": radial_density,
        "landing_points_3d": [],
        "mc_sample_trajectories": [],
        "ellipse_1sigma_3d": [],
        "ellipse_2sigma_3d": [],
        "mean_local_mm": None,
        "std_r_mm": None,
        "std_lat_mm": None,
        "mean_err_mm": None,
        "warnings": warnings,
    }

    if include_jitter and int(n_mc) >= 10:
        n_sim = max(10, min(400, int(n_mc)))
        rng = np.random.default_rng(int(seed))
        k_draw = rng.choice(k_grid, size=n_sim, p=w_grid)
        dv_draw = np.clip(rng.normal(1.0, float(sigma_v_frac), size=n_sim), 0.75, 1.25)
        dtau_draw = rng.normal(0.0, float(sigma_tau_s), size=n_sim)
        dphi_draw = rng.normal(0.0, float(sigma_az_deg), size=n_sim)

        p0_mc = np.zeros((n_sim, 3), dtype=np.float64)
        v0_mc = np.zeros((n_sim, 3), dtype=np.float64)
        for i in range(n_sim):
            u_i = float(np.clip(u_rel + dtau_draw[i] / T_s, 0.04, 0.96))
            st_i = _state_at_u(u_i, vel_scale, prof, T_ref, v_gain, com_z_offset_m)
            az_i = math.radians(j1_deg + float(dphi_draw[i]))
            ci, si = math.cos(az_i), math.sin(az_i)
            v_i = float(st_i["v_mps"]) * v_eff * float(dv_draw[i])
            th_i = math.radians(float(st_i["elev_deg"]))
            p0_mc[i] = [float(st_i["r_m"]) * ci, float(st_i["r_m"]) * si, float(st_i["z_m"])]
            v0_mc[i] = [v_i * math.cos(th_i) * ci, v_i * math.cos(th_i) * si, v_i * math.sin(th_i)]

        crossed_mc, land_mc, _, traces_mc = _rk4_batch_3d(
            p0_mc,
            v0_mc,
            k_draw,
            origin,
            normal,
            dt=0.002,
            t_max=2.6,
            record_stride=12,
            max_trace_count=12,
            trace_points=24,
        )
        local_hits_mm: list[list[float]] = []
        pts_cloud: list[list[Any]] = []
        hits_in = 0
        for i in range(n_sim):
            if not crossed_mc[i] or not np.all(np.isfinite(land_mc[i])):
                continue
            lx, ly = _to_local_mm(land_mc[i])
            in_m = (abs(lx) <= eff_half_mm) and (abs(ly) <= eff_half_mm)
            if in_m:
                hits_in += 1
            local_hits_mm.append([lx, ly])
            pts_cloud.append(
                [round(float(land_mc[i, 0]), 4), round(float(land_mc[i, 1]), 4), round(float(land_mc[i, 2]), 4), in_m]
            )

        out["in_bin_prob_3d"] = round(hits_in / float(n_sim), 4)
        out["landing_points_3d"] = pts_cloud[:160]
        out["mc_sample_trajectories"] = traces_mc
        if len(local_hits_mm) >= 4:
            arr_mm = np.asarray(local_hits_mm, dtype=np.float64)
            mean_mm = np.mean(arr_mm, axis=0)
            cov_mm = np.cov(arr_mm, rowvar=False)
            out["mean_local_mm"] = [round(float(mean_mm[0]), 1), round(float(mean_mm[1]), 1)]
            out["std_lat_mm"] = round(float(np.std(arr_mm[:, 0])), 1)
            out["std_r_mm"] = round(float(np.std(arr_mm[:, 1])), 1)
            out["mean_err_mm"] = round(float(np.linalg.norm(mean_mm)), 1)
            out["ellipse_1sigma_3d"] = _ellipse_polyline_3d(origin, x_ax, y_ax, mean_mm, cov_mm, 1.0)
            out["ellipse_2sigma_3d"] = _ellipse_polyline_3d(origin, x_ax, y_ax, mean_mm, cov_mm, 2.0)

    return out
