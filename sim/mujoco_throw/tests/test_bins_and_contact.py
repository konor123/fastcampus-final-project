"""Tests for open 3-bin geometry, mass integrity, settling, restitution, and tunneling (REQ-SIM-002 / 003)."""
from __future__ import annotations

import math

import numpy as np
import pytest

from sim.mujoco_throw.aero import AeroParams
from sim.mujoco_throw.constants import (
    BIN_DEPTH_M,
    OUTCOME_ENTER_THEN_EXIT,
    OUTCOME_IN,
    OUTCOME_MISS,
    OUTCOME_WRONG_BIN,
    default_bin_layout,
)
from sim.mujoco_throw.env import ThrowSimCPU, ThrowSimMJX, classify_rollout_np
from sim.mujoco_throw.scene import ContactParams, SpecimenGeometry


def test_compound_pet_mass_no_double_counting():
    spec = SpecimenGeometry(shape="compound_pet", mass_kg=0.023, radius_m=0.026, half_length_m=0.020)
    sim = ThrowSimCPU(specimen=spec)
    assert abs(float(sim.model.body_mass[sim.ids.specimen_body_id]) - 0.023) < 1e-9
    assert len(sim.ids.specimen_geom_ids) == 2


def test_open_bin_drop_and_settlement_classes():
    bin_pos, bin_quat = default_bin_layout()
    spec = SpecimenGeometry(shape="sphere", mass_kg=0.020, radius_m=0.025)
    sim = ThrowSimCPU(specimen=spec, dt_s=0.0005, integrator="RK4")
    aero = AeroParams.isotropic(0.020, k_nom=0.10)

    # Drop directly over bin 1 -> IN_sim.
    p1 = bin_pos[1] + np.array([0.0, 0.0, 0.20])
    out_in = sim.reset_and_rollout(
        np.concatenate([p1, [1.0, 0.0, 0.0, 0.0]]),
        np.zeros(6),
        bin_pos=bin_pos,
        bin_quat_wxyz=bin_quat,
        target_id=1,
        aero=aero,
        duration_s=1.2,
    )
    assert out_in["outcome"] == OUTCOME_IN
    assert out_in["settled_bin_id"] == 1
    assert out_in["wall_tunnel_count"] == 0
    expected_rest_z = float(bin_pos[1, 2]) - BIN_DEPTH_M + spec.radius_m
    assert abs(float(out_in["final_qpos"][2]) - expected_rest_z) < 0.005

    # Same drop labeled target_id=0 -> WRONG_BIN_sim (settled in bin 1).
    out_wrong = sim.reset_and_rollout(
        np.concatenate([p1, [1.0, 0.0, 0.0, 0.0]]),
        np.zeros(6),
        bin_pos=bin_pos,
        bin_quat_wxyz=bin_quat,
        target_id=0,
        aero=aero,
        duration_s=1.2,
    )
    assert out_wrong["outcome"] == OUTCOME_WRONG_BIN
    assert out_wrong["settled_bin_id"] == 1

    # Drop outside all bins -> MISS_sim.
    p_out = np.array([0.10, -0.75, 0.20])
    out_miss = sim.reset_and_rollout(
        np.concatenate([p_out, [1.0, 0.0, 0.0, 0.0]]),
        np.zeros(6),
        bin_pos=bin_pos,
        bin_quat_wxyz=bin_quat,
        target_id=1,
        aero=aero,
        duration_s=1.0,
    )
    assert out_miss["outcome"] == OUTCOME_MISS
    assert out_miss["settled_bin_id"] == -1

    # Synthetic enter-then-exit trajectory -> ENTER_THEN_EXIT.
    n = 100
    pos = np.tile(bin_pos[1] + np.array([0.0, 0.0, 0.10]), (n, 1))
    pos[10:25, 2] = bin_pos[1, 2] - 0.10
    pos[25:, 0] = bin_pos[1, 0] + 0.30
    cls_exit = classify_rollout_np(
        pos, np.zeros((n, 3)), np.zeros((n, 3)), bin_pos, bin_quat, target_id=1, dt_s=0.005
    )
    assert cls_exit["outcome"] == OUTCOME_ENTER_THEN_EXIT
    assert cls_exit["entered_target"] is True


def test_virtual_drop_restitution_in_spec_range():
    cp = ContactParams()
    assert cp.wall_solref[0] >= 2.0 * 0.0005
    assert cp.floor_solref[0] >= 2.0 * 0.0005

    spec = SpecimenGeometry(shape="sphere", mass_kg=0.020, radius_m=0.025)
    sim = ThrowSimCPU(specimen=spec, contact=cp, dt_s=0.0005, integrator="RK4")
    bin_pos, bin_quat = default_bin_layout()
    floor_z = float(bin_pos[1, 2]) - BIN_DEPTH_M + spec.radius_m
    h_drop = 0.25
    qpos0 = np.array([bin_pos[1, 0], bin_pos[1, 1], floor_z + h_drop, 1.0, 0.0, 0.0, 0.0])
    out = sim.reset_and_rollout(
        qpos0, np.zeros(6), bin_pos=bin_pos, bin_quat_wxyz=bin_quat, target_id=1,
        aero=AeroParams.isotropic(0.020, k_nom=0.0), duration_s=0.70
    )
    z = out["positions"][:, 2]
    # Find first minimum (impact) then subsequent peak.
    min_idx = int(np.argmin(z[:600]))
    h_bounce = float(np.max(z[min_idx:]) - floor_z)
    e_eff = math.sqrt(max(h_bounce, 0.0) / h_drop)
    assert 0.05 <= e_eff <= 0.45, f"Floor effective restitution {e_eff:.3f} outside [0.05, 0.45]"

    # Wall bounce test: horizontal impact onto bin 1 -X wall.
    wall_x = float(bin_pos[1, 0]) - 0.125
    qpos_w = np.array([wall_x - 0.12, bin_pos[1, 1], bin_pos[1, 2] - 0.15, 1.0, 0.0, 0.0, 0.0])
    qvel_w = np.array([2.0, 0.0, 0.0, 0.0, 0.0, 0.0])
    out_w = sim.reset_and_rollout(
        qpos_w, qvel_w, bin_pos=bin_pos, bin_quat_wxyz=bin_quat, target_id=1,
        aero=AeroParams.isotropic(0.020, k_nom=0.0), duration_s=0.20
    )
    assert out_w["wall_tunnel_count"] == 0
    vx_after = float(out_w["lin_vels"][-1, 0])
    assert vx_after < 0.0, f"Expected rebound off wall, got vx_after={vx_after}"
    e_wall = abs(vx_after) / 2.0
    assert 0.10 <= e_wall <= 0.65, f"Wall effective restitution {e_wall:.3f} outside [0.10, 0.65]"


@pytest.mark.parametrize("dt_s", [0.0005, 0.00025, 0.000125])
def test_thin_wall_tunneling_audit(dt_s):
    bin_pos, bin_quat = default_bin_layout()
    spec = SpecimenGeometry(shape="capsule", mass_kg=0.020, radius_m=0.024, half_length_m=0.018)
    sim = ThrowSimCPU(specimen=spec, dt_s=dt_s, integrator="RK4")
    aero = AeroParams.isotropic(0.020, k_nom=0.10)
    wall_x = float(bin_pos[1, 0]) - 0.125
    wall_y = float(bin_pos[1, 1])

    for z_off in (-0.10, -0.20, -0.30):
        for y_off in (-0.06, 0.0, 0.06):
            qpos0 = np.array([wall_x - 0.12, wall_y + y_off, float(bin_pos[1, 2]) + z_off, 1.0, 0.0, 0.0, 0.0])
            qvel0 = np.array([3.5, 0.0, 0.0, 0.0, 0.0, 0.0])
            out = sim.reset_and_rollout(
                qpos0, qvel0, bin_pos=bin_pos, bin_quat_wxyz=bin_quat, target_id=1, aero=aero, duration_s=0.12
            )
            assert out["wall_tunnel_count"] == 0, f"Tunneling detected at dt={dt_s}, z_off={z_off}, y_off={y_off}"
            # Specimen must remain outside (-X side) of the bin inner wall.
            assert float(np.max(out["positions"][:, 0])) < wall_x + 0.005


def test_cpu_vs_mjx_bin_settlement_consistency():
    bin_pos, bin_quat = default_bin_layout()
    spec = SpecimenGeometry(shape="capsule", mass_kg=0.020, radius_m=0.025, half_length_m=0.020)
    aero = AeroParams.isotropic(0.020, k_nom=0.15)
    qpos0 = np.array([0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0])
    th = math.radians(20.0)
    v0 = 1.65870
    qvel0 = np.array([v0 * math.cos(th), 0.0, v0 * math.sin(th), 0.0, 0.0, 0.0])

    cpu = ThrowSimCPU(specimen=spec, dt_s=0.0005, integrator="RK4")
    out_cpu = cpu.reset_and_rollout(
        qpos0, qvel0, bin_pos=bin_pos, bin_quat_wxyz=bin_quat, target_id=1, aero=aero, duration_s=1.2
    )
    mjx_sim = ThrowSimMJX(specimen=spec, dt_s=0.0005, integrator="RK4", duration_s=1.2)
    out_mjx = mjx_sim.rollout_single_with_trajectory(
        qpos0, qvel0, bin_pos=bin_pos, bin_quat_wxyz=bin_quat, target_id=1, aero=aero
    )
    assert out_cpu["outcome"] == OUTCOME_IN
    assert int(out_mjx["outcome"]) == OUTCOME_IN
    assert int(out_mjx["settled_bin_id"]) == out_cpu["settled_bin_id"]
    assert int(out_mjx["wall_tunnel_count"]) == 0


def test_collision_bitmask_and_gpu_cpu_drop_agreement():
    bin_pos, bin_quat = default_bin_layout()
    spec = SpecimenGeometry(shape="sphere", mass_kg=0.020, radius_m=0.025)
    cpu = ThrowSimCPU(specimen=spec, dt_s=0.0005, integrator="Euler")
    spec_set = set(cpu.ids.specimen_geom_ids)
    for g in range(cpu.model.ngeom):
        if g in spec_set:
            assert int(cpu.model.geom_contype[g]) == 1
            assert int(cpu.model.geom_conaffinity[g]) == 2
        else:
            assert int(cpu.model.geom_contype[g]) == 2
            assert int(cpu.model.geom_conaffinity[g]) == 1

    p1 = bin_pos[1] + np.array([0.0, 0.0, 0.15])
    qpos0 = np.concatenate([p1, [1.0, 0.0, 0.0, 0.0]])
    qvel0 = np.zeros(6)
    aero = AeroParams.isotropic(0.020, k_nom=0.10)

    out_cpu = cpu.reset_and_rollout(
        qpos0, qvel0, bin_pos=bin_pos, bin_quat_wxyz=bin_quat, target_id=1, aero=aero, duration_s=0.8
    )
    mjx_sim = ThrowSimMJX(specimen=spec, dt_s=0.0005, integrator="Euler", duration_s=0.8)
    out_mjx = mjx_sim.rollout_single_with_trajectory(
        qpos0, qvel0, bin_pos=bin_pos, bin_quat_wxyz=bin_quat, target_id=1, aero=aero
    )
    assert out_cpu["outcome"] == OUTCOME_IN
    assert int(out_mjx["outcome"]) == OUTCOME_IN
    max_diff_mm = float(np.max(np.abs(out_cpu["positions"][:, 2] - out_mjx["positions"][:, 2]))) * 1000.0
    assert max_diff_mm <= 0.1, f"CPU vs MJX vertical drop z diff {max_diff_mm:.4f} mm > 0.1 mm"
