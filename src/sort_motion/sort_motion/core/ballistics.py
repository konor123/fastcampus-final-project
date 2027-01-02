"""2D quadratic-drag ballistic RK4 integrator and inverse launch-speed solver."""
from __future__ import annotations

import math
from typing import Any

from sort_motion.core.limits import GRAVITY_MPS2


def simulate_flight(
    v0: float,
    theta_rad: float,
    k_drag: float,
    d_target: float,
    z0: float = 0.0,
    dt: float = 0.0005,
    t_max: float = 3.0,
) -> tuple[float | None, float | None, float | None]:
    """Integrate 2D quadratic-drag flight (RK4) and interpolate state at x = d_target."""
    if d_target <= 0.0 or v0 <= 0.0:
        return None, None, None
    x, z = 0.0, float(z0)
    vx = float(v0) * math.cos(theta_rad)
    vz = float(v0) * math.sin(theta_rad)
    if vx <= 1e-6:
        return None, None, None
    k = float(k_drag)
    t = 0.0
    steps = int(t_max / dt)
    for _ in range(steps):
        sp1 = math.hypot(vx, vz)
        ax1, az1 = -k * sp1 * vx, -GRAVITY_MPS2 - k * sp1 * vz
        vx2, vz2 = vx + 0.5 * dt * ax1, vz + 0.5 * dt * az1
        sp2 = math.hypot(vx2, vz2)
        ax2, az2 = -k * sp2 * vx2, -GRAVITY_MPS2 - k * sp2 * vz2
        vx3, vz3 = vx + 0.5 * dt * ax2, vz + 0.5 * dt * az2
        sp3 = math.hypot(vx3, vz3)
        ax3, az3 = -k * sp3 * vx3, -GRAVITY_MPS2 - k * sp3 * vz3
        vx4, vz4 = vx + dt * ax3, vz + dt * az3
        sp4 = math.hypot(vx4, vz4)
        ax4, az4 = -k * sp4 * vx4, -GRAVITY_MPS2 - k * sp4 * vz4

        nx = x + (dt / 6.0) * (vx + 2.0 * vx2 + 2.0 * vx3 + vx4)
        nz = z + (dt / 6.0) * (vz + 2.0 * vz2 + 2.0 * vz3 + vz4)
        nvx = vx + (dt / 6.0) * (ax1 + 2.0 * ax2 + 2.0 * ax3 + ax4)
        nvz = vz + (dt / 6.0) * (az1 + 2.0 * az2 + 2.0 * az3 + az4)
        if x < d_target <= nx:
            alpha = (d_target - x) / (nx - x)
            return z + alpha * (nz - z), vz + alpha * (nvz - vz), t + alpha * dt
        x, z, vx, vz, t = nx, nz, nvx, nvz, t + dt
    return None, None, None


def simulate_landing_r(
    r0: float,
    z0: float,
    v0: float,
    theta_rad: float,
    k_drag: float,
    z_target: float,
    dt: float = 0.0005,
    t_max: float = 3.0,
) -> tuple[float | None, float | None, float | None]:
    """Forward integrate from (r0, z0) until descending crossing at z = z_target."""
    r, z = float(r0), float(z0)
    vr = float(v0) * math.cos(theta_rad)
    vz = float(v0) * math.sin(theta_rad)
    k = float(k_drag)
    t = 0.0
    steps = int(t_max / dt)
    for _ in range(steps):
        sp1 = math.hypot(vr, vz)
        ar1, az1 = -k * sp1 * vr, -GRAVITY_MPS2 - k * sp1 * vz
        vr2, vz2 = vr + 0.5 * dt * ar1, vz + 0.5 * dt * az1
        sp2 = math.hypot(vr2, vz2)
        ar2, az2 = -k * sp2 * vr2, -GRAVITY_MPS2 - k * sp2 * vz2
        vr3, vz3 = vr + 0.5 * dt * ar2, vz + 0.5 * dt * az2
        sp3 = math.hypot(vr3, vz3)
        ar3, az3 = -k * sp3 * vr3, -GRAVITY_MPS2 - k * sp3 * vz3
        vr4, vz4 = vr + dt * ar3, vz + dt * az3
        sp4 = math.hypot(vr4, vz4)
        ar4, az4 = -k * sp4 * vr4, -GRAVITY_MPS2 - k * sp4 * vz4

        nr = r + (dt / 6.0) * (vr + 2.0 * vr2 + 2.0 * vr3 + vr4)
        nz = z + (dt / 6.0) * (vz + 2.0 * vz2 + 2.0 * vz3 + vz4)
        nvr = vr + (dt / 6.0) * (ar1 + 2.0 * ar2 + 2.0 * ar3 + ar4)
        nvz = vz + (dt / 6.0) * (az1 + 2.0 * az2 + 2.0 * az3 + az4)
        if z >= z_target > nz and nvz < 0.0:
            alpha = (z - z_target) / (z - nz)
            return r + alpha * (nr - r), nvz, t + alpha * dt
        r, z, vr, vz, t = nr, nz, nvr, nvz, t + dt
    return None, None, None


def solve_v0_for_target(
    d_target: float,
    h_drop: float,
    theta_deg: float,
    k_drag: float = 0.15,
    dt: float = 0.0005,
) -> tuple[float | None, float | None, float | None, str]:
    """Bisection solve for launch speed v0 crossing (d_target, -h_drop) while descending."""
    if d_target < 0.10:
        return None, None, None, "d_too_small"
    th = math.radians(float(theta_deg))
    z_tgt = -float(h_drop)
    z_hi, vz_hi, _ = simulate_flight(8.0, th, k_drag, d_target, dt=dt)
    if z_hi is None or z_hi < z_tgt:
        return None, None, None, "unreachable"
    lo, hi = 0.05, 8.0
    for _ in range(45):
        mid = 0.5 * (lo + hi)
        z_d, _, _ = simulate_flight(mid, th, k_drag, d_target, dt=dt)
        if z_d is None or z_d < z_tgt:
            lo = mid
        else:
            hi = mid
    v0 = 0.5 * (lo + hi)
    z_d, vz_d, t_d = simulate_flight(v0, th, k_drag, d_target, dt=dt)
    if z_d is None or abs(z_d - z_tgt) > 0.005:
        return None, None, None, "no_convergence"
    if vz_d is None or vz_d >= 0.0:
        return None, None, None, "ascending_crossing"
    return v0, vz_d, t_d, "ok"


def solve_v0_vacuum(
    d_target: float,
    h_drop: float,
    theta_deg: float,
) -> tuple[float | None, str]:
    """Closed-form zero-drag launch speed for descending target crossing."""
    d = float(d_target)
    if d <= 0.0:
        return None, "d_non_positive"
    th = math.radians(float(theta_deg))
    cos_th = math.cos(th)
    if cos_th <= 1e-6:
        return None, "invalid_elevation"
    denom = float(h_drop) + d * math.tan(th)
    if denom <= 1e-6:
        return None, "unreachable"
    v0 = (d / cos_th) * math.sqrt(GRAVITY_MPS2 / (2.0 * denom))
    return float(v0), "ok"


def simulate_flight_3d(
    p0: list[float] | tuple[float, float, float],
    v0_vec: list[float] | tuple[float, float, float],
    k_drag: float,
    target_pos: list[float] | tuple[float, float, float],
    *,
    mouth_normal: list[float] | tuple[float, float, float] = (0.0, 0.0, 1.0),
    v_air: list[float] | tuple[float, float, float] = (0.0, 0.0, 0.0),
    dt: float = 0.0005,
    t_max: float = 3.0,
) -> dict[str, Any]:
    """Integrate 3D quadratic-drag flight (RK4) to descending crossing of tilted mouth plane."""
    px, py, pz = [float(v) for v in p0]
    vx, vy, vz = [float(v) for v in v0_vec]
    gx, gy, gz = [float(v) for v in target_pos]
    ax_air, ay_air, az_air = [float(v) for v in v_air]
    nx_raw, ny_raw, nz_raw = [float(v) for v in mouth_normal]
    n_mag = math.sqrt(nx_raw * nx_raw + ny_raw * ny_raw + nz_raw * nz_raw)
    if n_mag <= 1e-9:
        raise ValueError("mouth_normal must be non-zero")
    nx_u, ny_u, nz_u = nx_raw / n_mag, ny_raw / n_mag, nz_raw / n_mag

    k = float(k_drag)

    def _accel(cvx: float, cvy: float, cvz: float) -> tuple[float, float, float]:
        rx = cvx - ax_air
        ry = cvy - ay_air
        rz = cvz - az_air
        sp = math.sqrt(rx * rx + ry * ry + rz * rz)
        fac = -k * sp
        return fac * rx, fac * ry, -GRAVITY_MPS2 + fac * rz

    def _signed_plane(cx: float, cy: float, cz: float) -> float:
        return nx_u * (cx - gx) + ny_u * (cy - gy) + nz_u * (cz - gz)

    s_prev = _signed_plane(px, py, pz)
    t = 0.0
    steps = max(1, int(float(t_max) / float(dt)))
    dt_f = float(dt)

    for _ in range(steps):
        a1x, a1y, a1z = _accel(vx, vy, vz)
        v2x, v2y, v2z = vx + 0.5 * dt_f * a1x, vy + 0.5 * dt_f * a1y, vz + 0.5 * dt_f * a1z
        a2x, a2y, a2z = _accel(v2x, v2y, v2z)
        v3x, v3y, v3z = vx + 0.5 * dt_f * a2x, vy + 0.5 * dt_f * a2y, vz + 0.5 * dt_f * a2z
        a3x, a3y, a3z = _accel(v3x, v3y, v3z)
        v4x, v4y, v4z = vx + dt_f * a3x, vy + dt_f * a3y, vz + dt_f * a3z
        a4x, a4y, a4z = _accel(v4x, v4y, v4z)

        npx = px + (dt_f / 6.0) * (vx + 2.0 * v2x + 2.0 * v3x + v4x)
        npy = py + (dt_f / 6.0) * (vy + 2.0 * v2y + 2.0 * v3y + v4y)
        npz = pz + (dt_f / 6.0) * (vz + 2.0 * v2z + 2.0 * v3z + v4z)
        nvx = vx + (dt_f / 6.0) * (a1x + 2.0 * a2x + 2.0 * a3x + a4x)
        nvy = vy + (dt_f / 6.0) * (a1y + 2.0 * a2y + 2.0 * a3y + a4y)
        nvz = vz + (dt_f / 6.0) * (a1z + 2.0 * a2z + 2.0 * a3z + a4z)

        s_next = _signed_plane(npx, npy, npz)
        ndotv_next = nx_u * nvx + ny_u * nvy + nz_u * nvz
        if s_prev >= 0.0 > s_next and ndotv_next < 0.0:
            alpha = s_prev / (s_prev - s_next)
            cx = px + alpha * (npx - px)
            cy = py + alpha * (npy - py)
            cz = pz + alpha * (npz - pz)
            cvx = vx + alpha * (nvx - vx)
            cvy = vy + alpha * (nvy - vy)
            cvz = vz + alpha * (nvz - vz)
            ex, ey, ez = cx - gx, cy - gy, cz - gz
            return {
                "crossed": True,
                "reason": "ok",
                "t_flight_s": float(t + alpha * dt_f),
                "pos_m": [float(cx), float(cy), float(cz)],
                "vel_mps": [float(cvx), float(cvy), float(cvz)],
                "plane_err_m": [float(ex), float(ey), float(ez)],
                "radial_err_m": float(math.sqrt(ex * ex + ey * ey + ez * ez)),
                "normal_speed_mps": float(nx_u * cvx + ny_u * cvy + nz_u * cvz),
            }
        px, py, pz, vx, vy, vz = npx, npy, npz, nvx, nvy, nvz
        s_prev = s_next
        t += dt_f

    return {
        "crossed": False,
        "reason": "no_descending_crossing",
        "t_flight_s": None,
        "pos_m": None,
        "vel_mps": None,
        "plane_err_m": None,
        "radial_err_m": None,
        "normal_speed_mps": None,
    }


def compute_ballistic_sensitivities(
    r0: float,
    z0: float,
    v0: float,
    theta_rad: float,
    k_drag: float,
    z_target: float,
    dt: float = 0.0005,
) -> dict[str, float | None]:
    """Compute local finite-difference sensitivities of landing range and flight time."""
    r_nom, vz_nom, t_nom = simulate_landing_r(r0, z0, v0, theta_rad, k_drag, z_target, dt=dt)
    if r_nom is None or t_nom is None:
        return {
            "r_land_m": None,
            "t_flight_s": None,
            "vz_land_mps": None,
            "dr_dv0": None,
            "dr_dtheta_rad": None,
            "dr_dk": None,
            "dt_dk": None,
            "dv0_dk": None,
        }

    dv = max(1e-3, 1e-3 * abs(float(v0)))
    r_vp, _, _ = simulate_landing_r(r0, z0, v0 + dv, theta_rad, k_drag, z_target, dt=dt)
    r_vm, _, _ = simulate_landing_r(r0, z0, max(1e-3, v0 - dv), theta_rad, k_drag, z_target, dt=dt)
    dr_dv0 = (
        (r_vp - r_vm) / ((v0 + dv) - max(1e-3, v0 - dv))
        if (r_vp is not None and r_vm is not None)
        else None
    )

    dth = 1e-3
    r_tp, _, _ = simulate_landing_r(r0, z0, v0, theta_rad + dth, k_drag, z_target, dt=dt)
    r_tm, _, _ = simulate_landing_r(r0, z0, v0, theta_rad - dth, k_drag, z_target, dt=dt)
    dr_dtheta = (r_tp - r_tm) / (2.0 * dth) if (r_tp is not None and r_tm is not None) else None

    dk = max(1e-4, 1e-2 * max(float(k_drag), 0.05))
    k_lo = float(k_drag) - dk
    r_kp, _, t_kp = simulate_landing_r(r0, z0, v0, theta_rad, float(k_drag) + dk, z_target, dt=dt)
    if k_lo >= 0.0:
        r_km, _, t_km = simulate_landing_r(r0, z0, v0, theta_rad, k_lo, z_target, dt=dt)
        if r_kp is not None and r_km is not None and t_kp is not None and t_km is not None:
            dr_dk = (r_kp - r_km) / (2.0 * dk)
            dt_dk = (t_kp - t_km) / (2.0 * dk)
        elif r_kp is not None and t_kp is not None:
            dr_dk = (r_kp - r_nom) / dk
            dt_dk = (t_kp - t_nom) / dk
        else:
            dr_dk = None
            dt_dk = None
    else:
        if r_kp is not None and t_kp is not None:
            dr_dk = (r_kp - r_nom) / dk
            dt_dk = (t_kp - t_nom) / dk
        else:
            dr_dk = None
            dt_dk = None

    dv0_dk = (-dr_dk / dr_dv0) if (dr_dk is not None and dr_dv0 is not None and abs(dr_dv0) > 1e-6) else None

    return {
        "r_land_m": float(r_nom),
        "t_flight_s": float(t_nom),
        "vz_land_mps": float(vz_nom) if vz_nom is not None else None,
        "dr_dv0": float(dr_dv0) if dr_dv0 is not None else None,
        "dr_dtheta_rad": float(dr_dtheta) if dr_dtheta is not None else None,
        "dr_dk": float(dr_dk) if dr_dk is not None else None,
        "dt_dk": float(dt_dk) if dt_dk is not None else None,
        "dv0_dk": float(dv0_dk) if dv0_dk is not None else None,
    }
