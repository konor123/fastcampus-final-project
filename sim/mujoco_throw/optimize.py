"""Robust swing search (CEM) on the planar model, limited to the neighbourhood of the proven WHIP-LONG swing."""
from __future__ import annotations

import numpy as np

from swing import FLANGE_LIMIT_MPS, LEAD_TIME_S, V_EFF, VEL_LIMIT_DPS, Swing, joint_peaks, landing_r, lead_swing, states

LO = np.array([8, 45, -78, -5, -130, -5, 1.05, 0.50])
HI = np.array([32, 70, -45, 20, -100, 20, 2.60, 0.75])
T_ERR = np.array([-0.050, -0.025, 0.0, 0.025, 0.050])
# reference accelerations = current swing at vel_scale 0.88 (already executed range)
ACC_REF = joint_peaks(lead_swing(0.88).vector())[1][0]


def errors_mm(X, R, gz, k, t_err=T_ERR):
    X = np.atleast_2d(X)
    u = X[:, 7:8] + t_err[None] / X[:, 6:7]
    r, z, vr, vz, _ = states(X, u)
    return (landing_r(r, z, vr*V_EFF, vz*V_EFF, k, gz) - R) * 1000


def penalty(X):
    X = np.atleast_2d(X)
    v, a = joint_peaks(X)
    u = np.linspace(0, 1, 41)[None].repeat(len(X), 0)
    _, fz, fvr, fvz, _ = states(X, u, tool=0.0)
    _, oz, _, _, _ = states(X, u)
    over = lambda x, lim: np.clip(x/lim - 1, 0, None)
    vf = np.hypot(fvr, fvz).max(1)
    p = 3000*(over(v, 0.95*VEL_LIMIT_DPS).sum(1) + over(a, ACC_REF).sum(1)) + 5000*over(vf, FLANGE_LIMIT_MPS)
    p += 5000*np.clip(0.30-oz.min(1), 0, None) + 5000*np.clip(0.35-fz.min(1), 0, None)
    p += 3000*np.clip(LEAD_TIME_S/X[:, 6] + 0.04 - X[:, 7], 0, None)
    return p, vf


def cost(X, R, gz, k, smooth=4.0):
    E = errors_mm(X, R, gz, k)
    p, _ = penalty(X)
    a = joint_peaks(X)[1]
    return np.where(np.isnan(E).any(1), 1e4, np.nan_to_num(np.abs(E)).max(1)) + p + smooth*(a/ACC_REF).mean(1)


def solve_speed(R, gz, k, u_rel=0.55):
    """Current planner: fixed waypoints and phase, speed solved for the target. None if out of range."""
    vs = np.linspace(0.45, 0.88, 431)
    X = np.array([lead_swing(v, u_rel).vector() for v in vs])
    e = errors_mm(X, R, gz, k, np.array([0.0]))[:, 0]
    i = int(np.nanargmin(np.abs(e)))
    return Swing.from_vector(X[i]) if abs(e[i]) < 6 else None


def retime(R, gz, k):
    """Same waypoints, best speed and release phase."""
    X = np.array([lead_swing(v, u).vector() for v in np.linspace(0.45, 0.88, 87) for u in np.linspace(0.5, 0.72, 45)])
    c = cost(X, R, gz, k)
    return Swing.from_vector(X[int(np.argmin(c))])


def optimize(R, gz, k, seed=0, iters=35, pop=300, smooth=4.0):
    rng = np.random.default_rng(seed)
    m = np.clip(retime(R, gz, k).vector(), LO, HI); s = (HI-LO)/5; best = (np.inf, m)
    for _ in range(iters):
        X = np.clip(rng.normal(m, s, (pop, 8)), LO, HI); X[0] = m
        c = cost(X, R, gz, k, smooth); e = np.argsort(c)[:30]
        if c[e[0]] < best[0]: best = (float(c[e[0]]), X[e[0]].copy())
        m, s = X[e].mean(0), X[e].std(0) + (HI-LO)*0.003
    return Swing.from_vector(best[1])
