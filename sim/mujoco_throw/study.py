"""Batch comparison: current swing / retimed / optimized, over distance, height, release error and object drag.

Usage: python study.py OUT.json [workers]"""
from __future__ import annotations

import json
import sys
import time
from dataclasses import replace
from multiprocessing import Pool

import mujoco
import numpy as np

from env import CLASSES, rollout, sample_noise
from model import EFFORT_NM, build_xml
from optimize import ACC_REF, errors_mm, optimize, penalty, retime, solve_speed
from swing import Swing, joint_peaks, q_deg

METHODS = ("current", "retimed", "optimized")


def plan(method, R, gz, k):
    sw = {"current": solve_speed, "retimed": retime, "optimized": optimize}[method](R, gz, k)
    if sw is None:
        return None
    x = sw.vector()
    if method != "current" and (penalty(x)[0][0] > 60 or np.abs(errors_mm(x, R, gz, k, np.array([0.0]))[0, 0]) > 60
                                or np.isnan(errors_mm(x, R, gz, k)).any()):
        return None
    return sw


def cell(a):
    """a: dict(method,R,gz,cls,n,seed, t_sigma,t_bias, k_plan|None, k_true_scale)"""
    obj = CLASSES[a.get("cls", "can")]
    sw = Swing.from_vector(a["swing"]) if "swing" in a else plan(a["method"], a["R"], a["gz"], a.get("k_plan") or obj.k())
    out = {k: v for k, v in a.items() if k != "swing"}
    if sw is None:
        return {**out, "feasible": False}
    true = replace(obj, cd=obj.cd * a.get("k_true_scale", 1.0))
    rng = np.random.default_rng(a["seed"]); hits = wrong = 0; cr = []
    for _ in range(a["n"]):
        r = rollout(sw, a["R"], a["gz"], sample_noise(rng, true, a.get("t_sigma", 0.02), a.get("t_bias", 0.0)))
        hits += r["result"] == "IN"; cr.append(r["cross"] or (np.nan, np.nan))
    x = sw.vector(); cr = np.array(cr) * 1000
    return {**out, "feasible": True, "p_in": hits / a["n"], "r_mean_mm": float(np.nanmean(cr[:, 0])),
            "r_sd_mm": float(np.nanstd(cr[:, 0])), "x": x.round(3).tolist(), "acc": joint_peaks(x)[1][0].round().tolist(),
            "vf": float(penalty(x)[1][0])}


def torque_peaks(sw: Swing, obj_mass=0.012):
    """Inverse dynamics along the swing; peak |torque| / URDF effort limit for J1..J6."""
    m = mujoco.MjModel.from_xml_string(build_xml(arm=True)); d = mujoco.MjData(m); m.opt.disableflags |= mujoco.mjtDisableBit.mjDSBL_CONTACT
    pk = np.zeros(6); h = 2e-3
    for u in np.linspace(0, 1, 101):
        q = [np.radians(q_deg(sw, u + e*h)) for e in (-1, 0, 1)]
        d.qpos[:6] = q[1]; d.qvel[:6] = (q[2]-q[0])/(2*h*sw.T); d.qacc[:] = 0; d.qacc[:6] = (q[2]-2*q[1]+q[0])/(h*sw.T)**2
        mujoco.mj_inverse(m, d); pk = np.maximum(pk, np.abs(d.qfrc_inverse[:6]))
    return (pk / np.array(EFFORT_NM)).round(3).tolist()


if __name__ == "__main__":
    t0 = time.time(); jobs = []
    for m in METHODS:
        for R in (1.2, 1.355, 1.45, 1.57):
            jobs.append(dict(exp="distance", method=m, R=R, gz=-0.02, n=400, seed=1))
        for b in (-0.06, -0.045, -0.03, -0.015, 0.0, 0.015, 0.03, 0.045, 0.06):
            jobs.append(dict(exp="bias", method=m, R=1.45, gz=-0.02, n=200, seed=2, t_sigma=0.005, t_bias=b))
        for cls in CLASSES:
            jobs.append(dict(exp="class", method=m, R=1.45, gz=-0.02, cls=cls, n=300, seed=3))
    for m in ("current", "optimized"):
        for gz in (-0.40, -0.20, -0.02, 0.15, 0.354):
            for R in np.arange(0.8, 1.91, 0.1):
                jobs.append(dict(exp="map", method=m, R=round(float(R), 2), gz=gz, n=100, seed=4))
    for s in (0.25, 0.5, 0.75, 1.0, 1.25, 1.5, 2.0, 2.5, 3.0):
        k = CLASSES["can"].k()
        for R in (1.2, 1.45):
            jobs.append(dict(exp="drag", method="optimized", know="can", R=R, gz=-0.02, n=150, seed=5, k_plan=k, k_true_scale=s))
            jobs.append(dict(exp="drag", method="optimized", know="true", R=R, gz=-0.02, n=150, seed=5, k_plan=k*s, k_true_scale=s))
    with Pool(int(sys.argv[2]) if len(sys.argv) > 2 else 10) as p:
        res = p.map(cell, jobs, chunksize=1)
    tq = {m: {str(R): torque_peaks(Swing.from_vector(r["x"])) for r in res if r["exp"] == "distance" and r["method"] == m and r["feasible"]
              for R in [r["R"]]} for m in METHODS}
    json.dump({"results": res, "torque_ratio": tq, "acc_ref": ACC_REF.tolist()}, open(sys.argv[1], "w"), indent=0)
    print("wall", round(time.time()-t0, 1), "throws", sum(j["n"] for j in jobs))
