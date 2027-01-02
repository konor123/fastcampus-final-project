"""Planar E0509 swing model: one point-to-point J2/J3/J5 move on the measured S-curve."""
from __future__ import annotations

import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src" / "sort_motion"))

from sort_motion.core.limits import (  # noqa: E402
    LONG_J2_END, LONG_J2_START, LONG_J3_END, LONG_J3_START, LONG_J5_END, LONG_J5_START,
    LONG_MAX_VEL_SCALE, LONG_T_REF_88_S, LONG_U_REL, WHIP_S_GRID, WHIP_U_GRID,
)

COM_Z_M = 0.188           # held-object COM along link_6 +z (same value as sort_motion)
V_EFF = 0.93              # object speed / hand speed at separation, fitted by the team for cans
VEL_LIMIT_DPS = np.array([120.0, 150.0, 225.0])  # J2, J3, J5
FLANGE_LIMIT_MPS = 2.38
LEAD_TIME_S = 0.31        # open command -> separation


def _fit_s_curve() -> np.ndarray:
    """Smooth S(u) through the measured grid with zero velocity/acceleration at both ends."""
    u, s = np.asarray(WHIP_U_GRID), np.asarray(WHIP_S_GRID)
    quintic = np.array([6.0, -15.0, 10.0, 0.0, 0.0, 0.0])
    bump = np.poly1d([1, 0, 0, 0]) * np.poly1d([-1, 1]) ** 3
    basis = [np.poly1d([1, -0.5]) ** k for k in range(5)]
    A = np.stack([np.polyval(bump, u) * b(u) for b in basis], axis=1)
    c, *_ = np.linalg.lstsq(A, s - np.polyval(quintic, u), rcond=None)
    poly = np.poly1d(quintic)
    for ci, b in zip(c, basis):
        poly = poly + float(ci) * bump * b
    return poly.coeffs


_S = np.poly1d(_fit_s_curve())
_DS, _DDS = _S.deriv(1), _S.deriv(2)
_U = np.linspace(0.0, 1.0, 201)
DS_MAX = float(np.abs(_DS(_U)).max())
DDS_MAX = float(np.abs(_DDS(_U)).max())


@dataclass(frozen=True)
class Swing:
    j2: tuple[float, float]
    j3: tuple[float, float]
    j5: tuple[float, float]
    T: float        # move duration [s]
    u_rel: float    # separation phase, 0..1

    def vector(self) -> np.ndarray:
        return np.array([*self.j2, *self.j3, *self.j5, self.T, self.u_rel], dtype=float)

    @staticmethod
    def from_vector(x) -> "Swing":
        a = [float(v) for v in x]
        return Swing((a[0], a[1]), (a[2], a[3]), (a[4], a[5]), a[6], a[7])


def lead_swing(vel_scale: float, u_rel: float = LONG_U_REL) -> Swing:
    """The repo's current WHIP-LONG-Y swing at a given vel_scale."""
    return Swing((LONG_J2_START, LONG_J2_END), (LONG_J3_START, LONG_J3_END), (LONG_J5_START, LONG_J5_END),
                 LONG_T_REF_88_S * LONG_MAX_VEL_SCALE / vel_scale, u_rel)


def states(X: np.ndarray, u: np.ndarray, tool: float = COM_Z_M):
    """Vectorised planar state. X: (N,8) swings, u: (N,) or (N,M) phases.

    Returns r, z, vr, vz [m, m/s] and pitch rate [rad/s] (sum of the three pitch joints)."""
    X = np.atleast_2d(X)
    u = np.clip(np.asarray(u, dtype=float), 0.0, 1.0)
    e = (slice(None),) + (None,) * (u.ndim - 1)
    s, ds = _S(u), _DS(u) / X[:, 6][e]
    q2, q3, q5 = (np.radians(X[:, i][e] + s * (X[:, i + 1] - X[:, i])[e]) for i in (0, 2, 4))
    w2, w3, w5 = (np.radians((X[:, i + 1] - X[:, i])[e]) * ds for i in (0, 2, 4))
    a, b, c = q2, q2 + q3, q2 + q3 + q5
    wa, wb, wc = w2, w2 + w3, w2 + w3 + w5
    L3 = 0.1725 + tool
    r = 0.373 * np.sin(a) + 0.373 * np.sin(b) + L3 * np.sin(c)
    z = 0.2045 + 0.373 * np.cos(a) + 0.373 * np.cos(b) + L3 * np.cos(c)
    vr = 0.373 * np.cos(a) * wa + 0.373 * np.cos(b) * wb + L3 * np.cos(c) * wc
    vz = -0.373 * np.sin(a) * wa - 0.373 * np.sin(b) * wb - L3 * np.sin(c) * wc
    return r, z, vr, vz, wc


def joint_peaks(X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    X = np.atleast_2d(X)
    amp = np.abs(X[:, [1, 3, 5]] - X[:, [0, 2, 4]])
    T = X[:, 6:7]
    return amp * DS_MAX / T, amp * DDS_MAX / T**2


def q_deg(sw: Swing, u: float, j1: float = 90.0, j6: float = -90.0) -> np.ndarray:
    s = float(_S(min(max(u, 0.0), 1.0)))
    f = lambda p: p[0] + s * (p[1] - p[0])
    return np.array([j1, f(sw.j2), f(sw.j3), 0.0, f(sw.j5), j6])


def landing_r(r, z, vr, vz, k, gz, dt: float = 0.004, t_max: float = 1.4):
    """Vectorised quadratic-drag flight; radius where the COM falls through height gz."""
    r, z, vr, vz, k = np.broadcast_arrays(*(np.asarray(a, dtype=float) for a in (r, z, vr, vz, k)))
    r, z, vr, vz = r.copy(), z.copy(), vr.copy(), vz.copy()
    out = np.full(r.shape, np.nan)
    for _ in range(int(t_max / dt)):
        sp = np.hypot(vr, vz)
        mr, mz = vr - 0.5 * dt * k * sp * vr, vz - 0.5 * dt * (9.81 + k * sp * vz)
        sm = np.hypot(mr, mz)
        r2, z2 = r + dt * mr, z + dt * mz
        hit = np.isnan(out) & (z >= gz) & (z2 < gz)
        if hit.any():
            out[hit] = (r + (z - gz) / (z - z2) * (r2 - r))[hit]
        vr, vz = vr - dt * k * sm * mr, vz - dt * (9.81 + k * sm * mz)
        r, z = r2, z2
        if not np.isnan(out).any():
            break
    return out
