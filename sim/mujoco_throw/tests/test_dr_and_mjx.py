"""Tests for DR coupling constraints, determinism, and batched MJX execution (REQ-SIM-004)."""
from __future__ import annotations

import numpy as np

from sim.mujoco_throw.constants import OUTCOME_IN, OUTCOME_MISS
from sim.mujoco_throw.dr import sample_dr_params, validate_dr_constraints
from sim.mujoco_throw.env import ThrowSimMJX
from sim.mujoco_throw.scene import SpecimenGeometry


def test_dr_coupled_constraints_500_samples():
    sample = sample_dr_params(seed=1234, n=500)
    errors = validate_dr_constraints(sample)
    assert errors == [], f"DR constraint violations: {errors}"


def test_dr_determinism():
    a = sample_dr_params(seed=99, n=32)
    b = sample_dr_params(seed=99, n=32)
    for k in a:
        np.testing.assert_array_equal(a[k], b[k])


def test_mjx_batched_rollout_and_zero_recompile():
    sim = ThrowSimMJX(specimen=SpecimenGeometry(shape="capsule"), dt_s=0.0005, integrator="RK4", duration_s=1.0)
    batch = sim.make_batch_inputs(16, seed=7)
    out1 = sim.rollout_batch(batch)
    c1 = sim.recompile_count
    assert c1 == 1

    batch2 = sim.make_batch_inputs(16, seed=8)
    out2 = sim.rollout_batch(batch2)
    assert sim.recompile_count == c1, "Unexpected JIT recompile on same batch shape"

    q1 = np.asarray(out1["final_qpos"])
    q2 = np.asarray(out2["final_qpos"])
    assert np.all(np.isfinite(q1)) and np.all(np.isfinite(q2))
    assert int(np.sum(np.asarray(out1["wall_tunnel_count"]))) == 0
    assert int(np.sum(np.asarray(out2["wall_tunnel_count"]))) == 0

    # Determinism check across repeat call.
    out1_rep = sim.rollout_batch(batch)
    np.testing.assert_allclose(np.asarray(out1_rep["final_qpos"]), q1, atol=1e-6)
    np.testing.assert_array_equal(np.asarray(out1_rep["outcome"]), np.asarray(out1["outcome"]))

    outcomes = np.asarray(out1["outcome"])
    assert np.all((outcomes >= OUTCOME_IN) & (outcomes <= OUTCOME_MISS))
