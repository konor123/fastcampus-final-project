"""2D quadratic-drag ballistic RK4 integrator and inverse launch-speed solver."""
from __future__ import annotations

import math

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
