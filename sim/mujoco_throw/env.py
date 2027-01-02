"""One throw in MuJoCo: release state from the swing, 6-DOF flight with attitude-dependent drag, bin contact."""
from __future__ import annotations

from dataclasses import dataclass, field

import mujoco
import numpy as np

from model import BIN_DEPTH, BIN_HALF, build_xml
from swing import Swing, V_EFF, states

RHO = 1.225


@dataclass
class Obj:
    name: str
    shape: str
    r: float
    length: float
    mass: float
    cd: float

    @property
    def area_max(self) -> float:
        return np.pi * self.r**2 if self.shape == "sphere" else float(np.hypot(2*self.r*self.length, np.pi*self.r**2))

    def k(self, cos_axis: float | None = None) -> float:
        """Drag parameter [1/m]; cos_axis = |flow . cylinder axis|, None = mean over tumbling."""
        if self.shape == "sphere":
            A = np.pi * self.r**2
        else:
            side, end = 2 * self.r * self.length, np.pi * self.r**2
            if cos_axis is None:   # Cauchy: mean projected area = surface / 4 for a convex body
                A = (2 * np.pi * self.r * self.length + 2 * end) / 4
            else:
                A = side * np.sqrt(max(0.0, 1 - cos_axis**2)) + end * abs(cos_axis)
        return 0.5 * RHO * self.cd * A / self.mass


# nominal sizes/masses are assumptions within PLAN.md 1.1 ranges, not measurements
CLASSES = {
    "can": Obj("can", "cylinder", 0.0265, 0.090, 0.012, 0.85),
    "pet": Obj("pet", "cylinder", 0.0300, 0.100, 0.016, 0.85),
    "paper": Obj("paper", "sphere", 0.0400, 0.080, 0.012, 0.60),
}


@dataclass
class Noise:
    dt_rel: float = 0.0            # separation later than planned [s]
    v_mul: float = 1.0
    elev: float = 0.0              # [rad]
    azim: float = 0.0              # [rad]
    bin_xy: tuple = (0.0, 0.0)     # true bin minus measured bin [m]: radial, lateral
    spin: tuple = (0.0, 0.0, 0.0)  # extra angular velocity [rad/s]
    axis_yaw: float = 0.0          # cylinder axis direction in the hand [rad]; 0 = lateral
    obj: Obj = field(default_factory=lambda: CLASSES["can"])
    wall_zeta: float = 0.25
    floor_zeta: float = 0.45
    mu: float = 0.4


def sample_noise(rng, obj: Obj, t_sigma=0.020, t_bias=0.0, size=0.10, mass=0.15) -> Noise:
    o = Obj(obj.name, obj.shape, obj.r*rng.uniform(1-size, 1+size), obj.length*rng.uniform(1-size, 1+size),
            obj.mass*rng.uniform(1-mass, 1+mass), obj.cd*rng.uniform(0.85, 1.15))
    return Noise(
        dt_rel=t_bias + float(np.clip(rng.normal(0, t_sigma), -3*t_sigma, 3*t_sigma)),
        v_mul=rng.normal(1, 0.02), elev=np.radians(rng.normal(0, 1.0)), azim=np.radians(rng.normal(0, 0.7)),
        bin_xy=tuple(rng.normal(0, 0.005, 2)), spin=tuple(rng.normal(0, 5, 3)),
        axis_yaw=rng.choice([0.0, np.pi/2]) + rng.normal(0, 0.15), obj=o,
        wall_zeta=rng.uniform(0.12, 0.6), floor_zeta=rng.uniform(0.2, 0.8), mu=rng.uniform(0.15, 0.65))


def release_state(sw: Swing, nz: Noise):
    u = sw.u_rel + nz.dt_rel / sw.T
    r, z, vr, vz, w = (float(a[0]) for a in states(sw.vector(), np.array([u])))
    sp, el = np.hypot(vr, vz) * V_EFF * nz.v_mul, np.arctan2(vz, vr) + nz.elev
    vh = sp * np.cos(el)
    pos = np.array([r, 0.0, z])
    vel = np.array([vh * np.cos(nz.azim), vh * np.sin(nz.azim), sp * np.sin(el)])
    return pos, vel, np.array([0.0, w, 0.0]) + np.array(nz.spin)   # +y rotation tips +z toward +x


def rollout(sw: Swing, R: float, gz: float, nz: Noise, dt: float = 0.0005, drag_every: int = 2,
            others: tuple = (), record: bool = False, t_max: float = 2.5) -> dict:
    """Throw toward +x in the swing plane. others: (radial, lateral) offsets of extra bins."""
    o = nz.obj
    m = mujoco.MjModel.from_xml_string(build_xml(
        o.shape, o.r, o.length, o.mass, n_bins=1+len(others), arm=False, ground_z=min(gz-BIN_DEPTH, 0)-0.004,
        wall_zeta=nz.wall_zeta, floor_zeta=nz.floor_zeta, mu=nz.mu, dt=dt))
    d = mujoco.MjData(m)
    centers = [np.array([R + nz.bin_xy[0], nz.bin_xy[1], gz])]
    centers += [centers[0] + np.array([a, b, 0.0]) for a, b in others]
    for i, c in enumerate(centers):
        d.mocap_pos[i] = c
    pos, vel, om = release_state(sw, nz)
    ax = np.array([np.sin(nz.axis_yaw), np.cos(nz.axis_yaw), 0.0])
    xa = np.array([0.0, 0.0, 1.0]); R0 = np.column_stack([xa, np.cross(ax, xa), ax])
    q = np.zeros(4); mujoco.mju_mat2Quat(q, R0.ravel())
    d.qpos[:3], d.qpos[3:7] = pos, q
    d.qvel[:3], d.qvel[3:6] = vel, R0.T @ om
    b = m.body("obj").id
    r_cross = None; rim = False; still = 0; traj = []
    prev = pos.copy()
    c0 = centers[0]
    for i in range(int(t_max / dt)):
        if i % drag_every == 0:
            v = d.qvel[:3]; s = float(np.linalg.norm(v))
            cosa = abs(float(v @ d.xmat[b].reshape(3, 3)[:, 2])) / s if s > 1e-6 and i else 0.0
            d.xfrc_applied[b, :3] = -o.mass * o.k(cosa) * s * v
            if record: traj.append(np.r_[i*dt, d.qpos[:7]])
        mujoco.mj_step(m, d)
        p = d.qpos[:3]
        if r_cross is None:
            if d.ncon and p[2] > gz - 0.03: rim = True
            if prev[2] >= gz > p[2]: r_cross = (float(p[0]-c0[0]), float(p[1]-c0[1]))
        prev = p.copy()
        if np.linalg.norm(d.qvel[:3]) < 0.03 and np.linalg.norm(d.qvel[3:6]) < 1.0 and d.ncon:
            still += 1
            if still * dt >= 0.1: break
        else:
            still = 0
        if p[2] < gz - BIN_DEPTH + 0.15 and i*dt > 1.0: break   # deep inside or on the ground: decided
    inside = [bool(np.all(np.abs(d.qpos[:2]-c[:2]) < BIN_HALF+0.001) and gz-BIN_DEPTH-0.01 < d.qpos[2] < gz) for c in centers]
    res = "IN" if inside[0] else ("WRONG_BIN" if any(inside) else "MISS")
    return {"result": res, "cross": r_cross, "rim": rim, "t": i*dt, "traj": np.array(traj) if record else None}
