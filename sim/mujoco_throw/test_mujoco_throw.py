import mujoco
import numpy as np
import pytest

import env
from env import CLASSES, Noise, Obj, rollout
from model import build_xml
from optimize import errors_mm, solve_speed
from swing import _S, lead_swing, q_deg, states
from sort_motion.core.ballistics import simulate_landing_r
from sort_motion.core.kinematics import fk_e0509
from sort_motion.core.limits import WHIP_R_GRID, WHIP_S_GRID, WHIP_U_GRID, WHIP_VY_GRID, WHIP_VZ_GRID, WHIP_Z_GRID


def test_s_curve_matches_measured_grid():
    assert np.abs(_S(WHIP_U_GRID) - WHIP_S_GRID).max() < 0.01


def test_mujoco_arm_matches_repo_fk_and_planar_velocity():
    m = mujoco.MjModel.from_xml_string(build_xml()); d = mujoco.MjData(m)
    sw = lead_swing(0.78)
    for u in np.linspace(0.05, 0.95, 7):
        h = 1e-5
        d.qpos[:6] = np.radians(q_deg(sw, u, j1=0.0))
        d.qvel[:6] = np.radians(q_deg(sw, u+h, j1=0.0) - q_deg(sw, u-h, j1=0.0)) / (2*h*sw.T)
        mujoco.mj_forward(m, d)
        p = d.site("com").xpos
        assert np.allclose(p, fk_e0509(q_deg(sw, u, j1=0.0), 0.188)[0], atol=1e-4)
        J = np.zeros((3, m.nv)); mujoco.mj_jacSite(m, d, J, None, d.site("com").id)
        r, z, vr, vz, _ = (float(a[0]) for a in states(sw.vector(), np.array([u])))
        assert np.allclose((J @ d.qvel), (vr, 0, vz), atol=1e-3) and np.allclose((p[0], p[2]), (r, z), atol=1e-4)


def test_c45_measured_speed_is_reproduced():
    """Real 100 Hz log (12-24, 76 %) vs the model driven with the same joint path."""
    X = np.array([[-45, 5, 45, 85, -95, -10, 0.95, 0.5]], float)
    r, z, vr, vz, _ = states(X, np.asarray(WHIP_U_GRID)[None], tool=0.1656)
    assert np.sqrt(np.mean((r[0]-WHIP_R_GRID)**2 + (z[0]-WHIP_Z_GRID)**2)) < 0.015
    assert np.sqrt(np.mean((vr[0]-WHIP_VY_GRID)**2 + (vz[0]-WHIP_VZ_GRID)**2)) < 0.15


def test_flight_matches_repo_rk4_without_contact():
    ball = Obj("b", "sphere", 0.03, 0.06, 0.012, 0.6)
    sw = solve_speed(1.45, -0.02, ball.k())
    res = rollout(sw, 1.45, -0.02, Noise(obj=ball))
    r, z, vr, vz, _ = (float(a[0]) for a in states(sw.vector(), np.array([sw.u_rel])))
    ref = simulate_landing_r(r, z, 0.93*np.hypot(vr, vz), np.arctan2(vz, vr), ball.k(), -0.02)[0]
    assert abs(res["cross"][0] + 1.45 - ref) < 0.003
    assert abs(errors_mm(sw.vector(), 1.45, -0.02, ball.k(), np.array([0.]))[0, 0]/1000 + 1.45 - ref) < 0.003


def test_centre_throw_is_in_and_far_throw_misses():
    sw = solve_speed(1.45, -0.02, CLASSES["can"].k())
    assert rollout(sw, 1.45, -0.02, Noise())["result"] == "IN"
    assert rollout(sw, 1.80, -0.02, Noise())["result"] == "MISS"
    assert rollout(sw, 1.45, -0.02, Noise(bin_xy=(0.0, 0.26)), others=((0.0, -0.26),))["result"] == "WRONG_BIN"


@pytest.mark.parametrize("dt", [0.00025, 0.000125])
def test_no_wall_tunnelling(dt):
    """Same verdict at finer steps for a throw that hits the far wall from inside."""
    sw = solve_speed(1.45, -0.02, CLASSES["can"].k())
    nz = Noise(bin_xy=(-0.06, 0.0))
    assert rollout(sw, 1.45, -0.02, nz)["result"] == rollout(sw, 1.45, -0.02, nz, dt=dt)["result"] == "IN"


@pytest.mark.parametrize("R,gz", [(1.2, -0.02), (1.57, -0.02), (1.1, 0.354)])
def test_optimized_swing_is_robust_and_within_limits(R, gz):
    from optimize import HI, LO, optimize, penalty
    k = CLASSES["can"].k(); x = optimize(R, gz, k).vector()
    assert penalty(x)[0][0] < 60 and penalty(x)[1][0] < 2.40
    assert np.all(x >= LO) and np.all(x <= HI)
    assert np.abs(errors_mm(x, R, gz, k)).max() < 50
