"""Tests for quaternions, aerodynamic drag/torque, and 3-point ODE regression (REQ-SIM-001)."""
from __future__ import annotations

import math

import numpy as np
import pytest

from sim.mujoco_throw.aero import AeroParams, compute_aero_wrench_np
from sim.mujoco_throw.constants import (
    GRAVITY_MPS2,
    ODE_REF_POINTS,
    quat_wxyz_to_rotmat_np,
    quat_wxyz_to_xyzw,
    quat_xyzw_to_wxyz,
    yaw_to_quat_wxyz_np,
)
from sim.mujoco_throw.env import ThrowSimCPU, ThrowSimMJX
from sim.mujoco_throw.scene import SpecimenGeometry


def test_quaternion_conversions_and_rotations():
    rng = np.random.default_rng(7)
    q_raw = rng.normal(size=(10, 4))
    q_raw /= np.linalg.norm(q_raw, axis=1, keepdims=True)
    np.testing.assert_allclose(quat_xyzw_to_wxyz(quat_wxyz_to_xyzw(q_raw)), q_raw, atol=1e-12)

    # 90 deg rotation around +Z sends +X to +Y.
    R_z = quat_wxyz_to_rotmat_np(yaw_to_quat_wxyz_np(math.pi / 2.0))
    np.testing.assert_allclose(R_z @ np.array([1.0, 0.0, 0.0]), np.array([0.0, 1.0, 0.0]), atol=1e-12)
    # 90 deg rotation around +X sends +Y to +Z.
    q_x = np.array([math.cos(math.pi / 4.0), math.sin(math.pi / 4.0), 0.0, 0.0])
    np.testing.assert_allclose(quat_wxyz_to_rotmat_np(q_x) @ np.array([0.0, 1.0, 0.0]), np.array([0.0, 0.0, 1.0]), atol=1e-12)
    # 90 deg rotation around +Y sends +Z to +X.
    q_y = np.array([math.cos(math.pi / 4.0), 0.0, math.sin(math.pi / 4.0), 0.0])
    np.testing.assert_allclose(quat_wxyz_to_rotmat_np(q_y) @ np.array([0.0, 0.0, 1.0]), np.array([1.0, 0.0, 0.0]), atol=1e-12)


def test_fluid_drag_off_and_single_gravity():
    sim = ThrowSimCPU(specimen=SpecimenGeometry(shape="sphere", mass_kg=0.020), include_ground=False)
    assert float(sim.model.opt.density) == 0.0
    assert float(sim.model.opt.viscosity) == 0.0
    np.testing.assert_allclose(sim.model.opt.gravity, np.array([0.0, 0.0, -GRAVITY_MPS2]), atol=1e-12)

    qpos0 = np.array([0.0, 0.0, 1.0, 1.0, 0.0, 0.0, 0.0])
    qvel0 = np.zeros(6)
    aero_zero = AeroParams.isotropic(0.020, k_nom=0.0)
    out = sim.reset_and_rollout(qpos0, qvel0, aero=aero_zero, duration_s=0.30)
    t = out["times"][-1]
    z_expected = 1.0 - 0.5 * GRAVITY_MPS2 * t * t
    assert abs(out["positions"][-1, 2] - z_expected) < 1e-4

    # Ballistic parabola check at k = 0 using first ODE point.
    d_ref, h_ref, th_deg, _, v0_free, _, _ = ODE_REF_POINTS[1]
    th = math.radians(th_deg)
    qpos_b = np.array([0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0])
    qvel_b = np.array([v0_free * math.cos(th), 0.0, v0_free * math.sin(th), 0.0, 0.0, 0.0])
    out_b = sim.reset_and_rollout(qpos_b, qvel_b, aero=aero_zero, duration_s=0.50)
    cross = sim.find_plane_crossing(out_b, -h_ref)
    assert cross["x"] is not None
    assert abs(cross["x"] - d_ref) < 5e-4


@pytest.mark.parametrize("point", ODE_REF_POINTS)
def test_ode_3point_regression_cpu_and_mjx(point):
    d_ref, h_ref, th_deg, k_nom, _, v0_drag, t_ref = point
    th = math.radians(th_deg)
    far_bins = np.array([[5.0, -1.0, -5.0], [5.0, 0.0, -5.0], [5.0, 1.0, -5.0]])
    bin_quat = np.tile(np.array([[1.0, 0.0, 0.0, 0.0]]), (3, 1))
    spec = SpecimenGeometry(shape="sphere", mass_kg=0.020)
    aero = AeroParams.isotropic(0.020, k_nom=k_nom)

    qpos0 = np.array([0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0])
    qvel0 = np.array([v0_drag * math.cos(th), 0.0, v0_drag * math.sin(th), 0.0, 0.0, 0.0])

    cpu = ThrowSimCPU(specimen=spec, include_ground=False, dt_s=0.0005, integrator="RK4")
    out_cpu = cpu.reset_and_rollout(
        qpos0, qvel0, bin_pos=far_bins, bin_quat_wxyz=bin_quat, aero=aero, duration_s=0.45
    )
    cross_cpu = cpu.find_plane_crossing(out_cpu, -h_ref)
    assert cross_cpu["x"] is not None
    err_cpu_mm = abs(cross_cpu["x"] - d_ref) * 1000.0
    assert err_cpu_mm <= 1.0, f"CPU landing error {err_cpu_mm:.4f} mm > 1.0 mm"
    assert abs(cross_cpu["t"] - t_ref) < 1e-3

    mjx_sim = ThrowSimMJX(specimen=spec, include_ground=False, dt_s=0.0005, integrator="RK4", duration_s=0.45)
    out_mjx = mjx_sim.rollout_single_with_trajectory(
        qpos0, qvel0, bin_pos=far_bins, bin_quat_wxyz=bin_quat, aero=aero
    )
    cross_mjx = cpu.find_plane_crossing(out_mjx, -h_ref)
    assert cross_mjx["x"] is not None
    err_mjx_mm = abs(cross_mjx["x"] - d_ref) * 1000.0
    assert err_mjx_mm <= 1.0, f"MJX landing error {err_mjx_mm:.4f} mm > 1.0 mm"
    diff_mm = abs(cross_mjx["x"] - cross_cpu["x"]) * 1000.0
    assert diff_mm <= 0.5, f"CPU vs MJX landing diff {diff_mm:.4f} mm > 0.5 mm"


def test_attitude_dependent_drag_cp_torque_and_damping():
    params = AeroParams(
        mass_kg=0.020,
        k_max=0.25,
        a_side_m2=0.0040,
        a_end_m2=0.0020,
        a_max_m2=0.0040,
        a_min_ratio=0.50,
        r_cp_body_m=(0.0, 0.0, 0.003),
        c_omega_nms_per_rad=1e-4,
        area_mode="axisymmetric",
    )
    # Identity quat: body +Z aligns with world +Z.
    qpos = np.array([0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0])
    w_broad = compute_aero_wrench_np(qpos, np.array([2.0, 0.0, 0.0, 0.0, 0.0, 0.0]), params)
    w_end = compute_aero_wrench_np(qpos, np.array([0.0, 0.0, 2.0, 0.0, 0.0, 0.0]), params)
    assert np.linalg.norm(w_broad[:3]) > np.linalg.norm(w_end[:3])
    assert pytest.approx(np.linalg.norm(w_end[:3]) / np.linalg.norm(w_broad[:3]), rel=1e-6) == 0.50
    # CP at +Z, force along -X -> torque r x F = (0, 0, +0.003) x (-Fx, 0, 0) = (0, -0.003*Fx, 0).
    expected_ty = 0.003 * w_broad[0]
    assert pytest.approx(w_broad[4], rel=1e-6) == expected_ty
    assert abs(w_broad[3]) < 1e-12 and abs(w_broad[5]) < 1e-12

    # Body angular velocity must be rotated into world frame for damping.
    q_y90 = np.array([math.cos(math.pi / 4.0), 0.0, math.sin(math.pi / 4.0), 0.0])
    qpos_rot = np.concatenate([[0.0, 0.0, 0.0], q_y90])
    w_damp = compute_aero_wrench_np(qpos_rot, np.array([0.0, 0.0, 0.0, 0.0, 0.0, 10.0]), params)
    # Body +Z rotated +90 deg about Y is world +X, so damping torque opposes +X.
    assert w_damp[3] < 0.0
    assert abs(w_damp[4]) < 1e-12 and abs(w_damp[5]) < 1e-12
    np.testing.assert_allclose(w_damp[3:], np.array([-1e-3, 0.0, 0.0]), atol=1e-12)
