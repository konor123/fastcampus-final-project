#!/usr/bin/env python3
"""Offline unit tests for 3D ballistics, E0509 Jacobian, gripper control, palpation DRL, and 4-DOF projection."""
from __future__ import annotations

import ast
import json
import math
import sys
import unittest
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[3]
SRC_MOTION = REPO_ROOT / "src" / "sort_motion"
if str(SRC_MOTION) not in sys.path:
    sys.path.insert(0, str(SRC_MOTION))

from sort_motion.core import ballistics, drl, gripper_control, kinematics, planner, registers  # noqa: E402


class _RegAddrVisitor(ast.NodeVisitor):
    def __init__(self) -> None:
        self.addrs: list[int] = []

    def visit_Call(self, node: ast.Call) -> None:
        if isinstance(node.func, ast.Name) and node.func.id in (
            "get_output_register_int",
            "set_output_register_int",
        ):
            arg = node.args[0]
            if isinstance(arg, ast.Constant) and isinstance(arg.value, int):
                self.addrs.append(arg.value)
        self.generic_visit(node)


class TestBallisticsAndControl(unittest.TestCase):
    def test_vacuum_3d_flight_and_sensitivities(self) -> None:
        for d, h, ref in ((0.32, 0.28, 1.19778), (0.51, 0.37, 1.61255), (0.72, 0.14, 2.67622)):
            v0, st = ballistics.solve_v0_vacuum(d, h, 20.0)
            self.assertEqual(st, "ok")
            self.assertAlmostEqual(v0, ref, delta=1e-4)

        self.assertEqual(ballistics.solve_v0_vacuum(-0.1, 0.2, 20.0)[1], "d_non_positive")
        self.assertEqual(ballistics.solve_v0_vacuum(0.5, -1.0, 20.0)[1], "unreachable")

        # 3D RK4 matches 2D solver on flat target plane
        v0_2d, vz_2d, t_2d, st = ballistics.solve_v0_for_target(0.51, 0.37, 20.0, k_drag=0.15)
        self.assertEqual(st, "ok")
        th = math.radians(20.0)
        res_flat = ballistics.simulate_flight_3d(
            (0.0, 0.0, 0.0),
            (0.0, v0_2d * math.cos(th), v0_2d * math.sin(th)),
            0.15,
            (0.0, 0.51, -0.37),
            mouth_normal=(0.0, 0.0, 1.0),
        )
        self.assertTrue(res_flat["crossed"])
        self.assertLess(res_flat["radial_err_m"], 0.002)
        self.assertAlmostEqual(res_flat["t_flight_s"], t_2d, delta=1e-3)
        self.assertAlmostEqual(res_flat["vel_mps"][2], vz_2d, delta=5e-3)

        # Tilted mouth plane crossing satisfies n . (p - g) == 0 and n . v < 0
        n_tilt = (0.0, -math.sin(math.radians(15.0)), math.cos(math.radians(15.0)))
        res_tilt = ballistics.simulate_flight_3d(
            (0.0, 0.0, 0.0),
            (0.0, v0_2d * math.cos(th), v0_2d * math.sin(th)),
            0.15,
            (0.0, 0.51, -0.37),
            mouth_normal=n_tilt,
        )
        self.assertTrue(res_tilt["crossed"])
        n_u = np.array(n_tilt) / np.linalg.norm(n_tilt)
        self.assertAlmostEqual(float(np.dot(n_u, res_tilt["plane_err_m"])), 0.0, places=9)
        self.assertLess(res_tilt["normal_speed_mps"], 0.0)

        # Local sensitivities have expected physical signs
        sens = ballistics.compute_ballistic_sensitivities(0.0, 0.0, v0_2d, th, 0.15, -0.37)
        self.assertGreater(sens["dr_dv0"], 0.0)
        self.assertLess(sens["dr_dk"], 0.0)
        self.assertGreater(sens["dv0_dk"], 0.0)

    def test_jacobian_vs_finite_diff_and_release_kinematics(self) -> None:
        configs = [
            [0.0, -0.3, 1.1, 0.0, -0.9, 1.5],
            [1.2, 0.4, -0.5, 0.3, -0.7, -1.2],
        ]
        eps = 1e-6
        for q_list in configs:
            q = np.array(q_list, dtype=np.float64)
            jac = kinematics.jacobian_e0509_rad(q, tcp_z_offset_m=0.1656)
            p0, r0 = kinematics.fk_e0509_rad(q, tcp_z_offset_m=0.1656)
            j_num = np.zeros((6, 6), dtype=np.float64)
            for i in range(6):
                dq = np.zeros(6, dtype=np.float64)
                dq[i] = eps
                pp, rp = kinematics.fk_e0509_rad(q + dq, tcp_z_offset_m=0.1656)
                pm, rm = kinematics.fk_e0509_rad(q - dq, tcp_z_offset_m=0.1656)
                j_num[:3, i] = (pp - pm) / (2.0 * eps)
                dr = (rp - rm) / (2.0 * eps)
                skew_w = dr @ r0.T
                j_num[3:, i] = np.array([skew_w[2, 1], skew_w[0, 2], skew_w[1, 0]])
            np.testing.assert_allclose(jac, j_num, atol=1e-6)

        q = np.radians([90.0, 35.0, -25.0, 0.0, -55.0, 90.0])
        qdot = np.radians([0.0, 80.0, 90.0, 0.0, 140.0, 0.0])
        rel = kinematics.compute_release_kinematics(q, qdot, r_com_tcp_m=(0.0, 0.0, 0.022))
        self.assertGreater(rel["v_mag_mps"], 0.5)
        self.assertLessEqual(rel["max_joint_vel_ratio"], 1.0)

        inv = kinematics.solve_joint_vel_for_release_v(q, rel["v_r_mps"], r_com_tcp_m=(0.0, 0.0, 0.022))
        self.assertTrue(inv["feasible"])
        self.assertLess(inv["v_err_mps"], 1e-3)

    def test_gripper_control_and_lead_time_sign(self) -> None:
        self.assertAlmostEqual(gripper_control.pulse_to_width_mm(0.0), 106.0, places=3)
        self.assertAlmostEqual(gripper_control.pulse_to_width_mm(740.0), 0.0, places=3)
        cal = [(0.0, 106.0), (370.0, 58.0), (740.0, 0.0)]
        self.assertAlmostEqual(gripper_control.pulse_to_width_mm(185.0, cal_table=cal), 82.0, places=3)
        self.assertEqual(gripper_control.width_to_pulse(58.0, cal_table=cal), 370)
        self.assertAlmostEqual(gripper_control.pulse_to_fingertip_z_offset_mm(300.0), 165.6, places=2)

        self.assertAlmostEqual(gripper_control.estimate_open_rate_pps(300.0), 218.5, places=2)
        self.assertAlmostEqual(gripper_control.estimate_open_rate_pps(650.0), 596.0, places=2)

        # Positive dt_lead_bias opens earlier (larger lead time, lower/earlier J5 trigger angle)
        l_nom = gripper_control.compute_release_lead_time_s(open_current_ma=650.0, dt_lead_bias_s=0.0)
        l_early = gripper_control.compute_release_lead_time_s(open_current_ma=650.0, dt_lead_bias_s=0.015)
        self.assertGreater(l_early["tau_lead_total_s"], l_nom["tau_lead_total_s"])

        t_nom = gripper_control.compute_trigger_j5_deg(0.55, 1.25, l_nom["tau_lead_total_s"], profile="long")
        t_early = gripper_control.compute_trigger_j5_deg(0.55, 1.25, l_early["tau_lead_total_s"], profile="long")
        self.assertTrue(t_nom["feasible"] and t_early["feasible"])
        self.assertLess(t_early["u_fire"], t_nom["u_fire"])
        self.assertLess(t_early["trig_j5_deg"], t_nom["trig_j5_deg"])

        # Rigid palpation avoids 0/0 singularity and returns JSON-safe None
        m_rig = gripper_control.compute_palpation_metrics(300, 304, 301, 100, 150, cur2_ma=148)
        self.assertTrue(m_rig["is_rigid"])
        self.assertIsNone(m_rig["recovery_ratio"])
        self.assertTrue(m_rig["palp_valid"])
        json.dumps(m_rig)

        # Elastic recovery & fault flags
        m_el = gripper_control.compute_palpation_metrics(300, 370, 308, 100, 150, cur2_ma=149, p_cap=560, p_lift=312)
        self.assertFalse(m_el["is_rigid"])
        self.assertGreater(m_el["recovery_ratio"], 0.80)
        self.assertTrue(m_el["palp_valid"])

        m_sat = gripper_control.compute_palpation_metrics(300, 560, 400, 100, 150, cur2_ma=149, p_cap=560)
        self.assertFalse(m_sat["palp_valid"])
        self.assertIn("p2_saturated", m_sat["fallback_reasons"])

        m_slip = gripper_control.compute_palpation_metrics(300, 360, 270, 100, 150, cur2_ma=149)
        self.assertFalse(m_slip["palp_valid"])
        self.assertTrue(m_slip["in_hand_slip"])
        self.assertIsNone(m_slip["recovery_ratio"])

    def test_palpate_registers_and_drl_guards(self) -> None:
        regs = registers.encode_palpate_registers(
            p1=312,
            p2=487,
            p3=329,
            cur2_ma=-145,
            cur1_ma=96,
            p2_saturated=False,
            vel_restored=True,
            retract_ok=True,
            cur2_settled=True,
        )
        for addr, val in regs.items():
            self.assertTrue(16 <= addr <= 23)
            self.assertTrue(0 <= val <= 255)
        dec = registers.decode_palpate_registers(regs)
        self.assertEqual(dec["p1"], 312)
        self.assertEqual(dec["p2"], 487)
        self.assertEqual(dec["p3"], 329)
        self.assertEqual(dec["cur2_ma"], -145)
        self.assertFalse(dec["p2_saturated"])
        self.assertTrue(dec["vel_restored"])
        self.assertTrue(dec["retract_ok"])
        self.assertTrue(dec["cur2_settled"])

        code = drl.render_palpate_drl(
            target_pulse=680,
            i1_ma=100,
            i2_ma=150,
            palpate_profile_vel=60,
            final_hold_ma=160,
        )
        self.assertNotIn("exit(", code)
        self.assertIn("write_u32_checked(280, orig_vel)", code)
        self.assertIn("make_atomic_open_frame(", code)
        tree = ast.parse(code)
        visitor = _RegAddrVisitor()
        visitor.visit(tree)
        for addr in visitor.addrs:
            self.assertLessEqual(addr, 23)

        with self.assertRaises(ValueError):
            drl.render_palpate_drl(680, 150, 120)

    def test_4dof_projection_and_density_aware_planner(self) -> None:
        g_bin = (0.0, 1.35, 0.38)
        base_plan = planner.plan_whip_throw(g_bin, k_drag=0.28, tau_lead_s=0.305, profile="long")
        self.assertTrue(base_plan["feasible"])

        proj = planner.project_throw_action_4dof(
            base_plan,
            g_bin,
            residual_raw=(0.04, 1.0, 1.5, 0.010),
            bias=(0.02, 0.005),
            k_drag=0.28,
            j6_deg_override=90.0,
        )
        self.assertTrue(proj["feasible"])
        self.assertEqual(len(proj["applied_action"]), 4)
        self.assertEqual(len(proj["projection_error"]), 4)
        self.assertEqual(proj["waypoints"]["p_start"][5], 90.0)
        self.assertEqual(proj["waypoints"]["p_end"][5], 90.0)

        tight_bundle = planner.plan_density_aware_throw(
            g_bin,
            {"k_drag_lo": 0.24, "k_drag_est": 0.29, "k_drag_hi": 0.34, "obj_half_width_mm": 30.0},
            open_current_ma=550.0,
            profile="long",
            has_palpation=True,
        )
        self.assertEqual(tight_bundle["action"], "THROW")
        self.assertGreaterEqual(tight_bundle["envelope"]["in_bin_prob"], 0.80)

        wide_bundle = planner.plan_density_aware_throw(
            g_bin,
            {"k_drag_lo": 0.14, "k_drag_est": 0.31, "k_drag_hi": 0.90, "obj_half_width_mm": 35.0},
            open_current_ma=550.0,
            profile="long",
            has_palpation=False,
        )
        self.assertEqual(wide_bundle["action"], "PALPATE_REQUIRED")


if __name__ == "__main__":
    unittest.main()
