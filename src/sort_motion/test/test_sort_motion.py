#!/usr/bin/env python3
"""Offline unit and throw_bench parity tests for sort_motion."""
from __future__ import annotations

import ast
import math
import sys
import unittest
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[3]
SRC_MOTION = REPO_ROOT / "src" / "sort_motion"
THROW_BENCH = REPO_ROOT / "tools" / "throw_bench"
for _p in (str(SRC_MOTION), str(THROW_BENCH)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import common as bench_common  # noqa: E402
import marker_can_throw as mct  # noqa: E402
from sort_motion.core import ballistics, drl, kinematics, limits, modbus, planner, profiles, refine, registers  # noqa: E402
from sort_motion import motion_adapter  # noqa: E402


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


def _synth_c45_trajectory(j1: float, T_s: float = 0.95) -> tuple[list[float], list[list[float]]]:
    dt = 0.01
    t_pre = 0.5
    n_move = int(round(T_s / dt))
    ts: list[float] = []
    qs: list[list[float]] = []
    q0 = [j1, -45.0, 45.0, 0.0, -95.0, 90.0]
    for i in range(int(t_pre / dt)):
        ts.append(i * dt)
        qs.append(list(q0))
    for i in range(n_move + 1):
        u = min(1.0, i * dt / T_s)
        s = float(np.interp(u, limits.WHIP_U_GRID, limits.WHIP_S_GRID))
        j5 = float(np.interp(u, limits.WHIP_U_GRID, limits.WHIP_J5_GRID))
        ts.append(t_pre + i * dt)
        qs.append([j1, -45.0 + 50.0 * s, 45.0 + 40.0 * s, 0.0, j5, 90.0])
    for i in range(1, 51):
        ts.append(t_pre + T_s + i * dt)
        qs.append(list(qs[-1]))
    return ts, qs


class TestSortMotion(unittest.TestCase):
    def test_immutable_reference_arrays(self) -> None:
        for arr in (
            limits.WHIP_U_GRID,
            limits.WHIP_J5_GRID,
            limits.WHIP_R_GRID,
            limits.WHIP_Z_GRID,
            limits.WHIP_VY_GRID,
            limits.WHIP_VZ_GRID,
            limits.WHIP_S_GRID,
        ):
            self.assertFalse(arr.flags.writeable)
        self.assertEqual(limits.WHIP_S_GRID[0], 0.0)
        self.assertEqual(limits.WHIP_S_GRID[-1], 1.0)
        np.testing.assert_array_equal(limits.WHIP_S_GRID, mct.WHIP_S_GRID)

    def test_crc16_and_registers(self) -> None:
        frame = modbus.modbus_frame(modbus.pdu_read_holding(0, 1))
        self.assertEqual(frame, bytes([0x01, 0x03, 0x00, 0x00, 0x00, 0x01, 0x84, 0x0A]))
        self.assertEqual(frame, bench_common.modbus_frame(bench_common.pdu_read_holding(0, 1)))
        self.assertEqual(
            modbus.pdu_write_u32_le_words(282, 0x12345678),
            bench_common.pdu_write_u32_le_words(282, 0x12345678),
        )
        for val in (0, 1, 5, 127):
            enc = registers.encode_reg_byte(val)
            self.assertEqual(enc, val << 24)
            self.assertEqual(registers.decode_reg_byte(enc), val)
        self.assertEqual(registers.decode_i16(0xFFFF), -1)
        self.assertEqual(registers.decode_i16(0x012C), 300)
        with self.assertRaises(ValueError):
            registers.encode_reg_byte(128)
        with self.assertRaises(ValueError):
            registers.validate_reg_addr(24)

    def test_fk_si_deg_and_motion_adapter(self) -> None:
        q_deg = [0.0, 0.004, 90.006, -0.003, 89.999, 0.0]
        q_rad = [math.radians(v) for v in q_deg]
        p_rad, r_rad = kinematics.fk_e0509_rad(q_rad, tcp_z_offset_m=0.0)
        p_deg, r_deg = kinematics.fk_e0509(q_deg, tcp_z_offset_m=0.0)
        p_ref, r_ref = bench_common.fk_e0509(q_deg, tcp_z_offset_m=0.0)
        np.testing.assert_allclose(p_rad, p_deg, atol=1e-12)
        np.testing.assert_allclose(r_rad, r_deg, atol=1e-12)
        np.testing.assert_allclose(p_deg, p_ref, atol=1e-12)
        np.testing.assert_allclose(r_deg, r_ref, atol=1e-12)

        px = [373.0, -0.01, 404.94, 17.59, -179.99, 17.59]
        np.testing.assert_allclose(motion_adapter.posx_to_T(px), mct.posx_to_T(px), atol=1e-12)
        pos_err, rot_err = motion_adapter.check_posx_vs_fk(px, q_deg)
        self.assertLess(pos_err, 0.5)
        self.assertLess(rot_err, 0.1)
        self.assertEqual(motion_adapter.parse_posj("0, 0, 90, 0, 90, 0"), [0.0, 0.0, 90.0, 0.0, 90.0, 0.0])

    def test_swing_metrics_and_waypoints(self) -> None:
        dt = 0.01
        omega = 120.0
        times = [i * dt for i in range(51)]
        posj = [[omega * t, 0.0, 90.0, 0.0, 90.0, 0.0] for t in times]
        m = kinematics.compute_swing_metrics(times, posj, tcp_z_offset_m=0.0)
        m_ref = bench_common.compute_swing_metrics(times, posj, tcp_z_offset_m=0.0)
        self.assertAlmostEqual(m["v_tcp_peak_mps"], math.radians(omega) * 0.373, delta=1e-3)
        self.assertEqual(m, m_ref)

        wp = kinematics.build_swing_waypoints([0, 0, 90, 0, 90, 0], "whip", 20.0)
        self.assertEqual(wp, bench_common.build_swing_waypoints([0, 0, 90, 0, 90, 0], "whip", 20.0))
        with self.assertRaises(ValueError):
            kinematics.build_swing_waypoints([0, 0, 145, 0, 90, 0], "whip", 20.0)

    def test_ode_spec400_benchmarks_and_parity(self) -> None:
        cases = [
            (0.32, 0.28, 0.00, 1.19778),
            (0.51, 0.37, 0.00, 1.61255),
            (0.72, 0.14, 0.00, 2.67622),
            (0.32, 0.28, 0.15, 1.21968),
            (0.51, 0.37, 0.15, 1.65870),
            (0.72, 0.14, 0.15, 2.77894),
        ]
        for d, h, k, ref in cases:
            got = ballistics.solve_v0_for_target(d, h, 20.0, k_drag=k, dt=0.0005)
            orig = mct.solve_v0_for_target(d, h, 20.0, k_drag=k, dt=0.0005)
            self.assertEqual(got, orig)
            self.assertEqual(got[3], "ok")
            self.assertLessEqual(abs(got[0] - ref), 1e-3)

    def test_planner_and_refine_parity(self) -> None:
        targets = [
            ((0.0, 0.45, 0.35), "auto", 0.18, 1.0),
            ((0.0, 1.05, 0.35), "auto", 0.18, 0.92),
            ((0.3403, 1.8369, -0.3916), "auto", 0.18, 1.0),
            ((0.4073, 1.2926, -0.3883), "long", 0.18, 1.0),
            ((0.2126, 1.3591, -0.3846), "c45", 0.32, 0.93),
            ((0.0, 2.50, 0.35), "auto", 0.18, 1.0),
            ((0.0, -1.0, 0.35), "auto", 0.18, 1.0),
        ]
        for g, prof, k_drag, v_eff in targets:
            p_new = planner.plan_whip_throw(g, k_drag=k_drag, tau_lead_s=0.305, profile=prof, v_eff=v_eff)
            p_old = mct.plan_whip_throw(g, k_drag=k_drag, tau_lead_s=0.305, profile=prof, v_eff=v_eff)
            self.assertEqual(p_new, p_old)

        plan_c45 = planner.plan_whip_throw((0.0, 1.05, 0.35), k_drag=0.18, tau_lead_s=0.305)
        ts_c, qs_c = _synth_c45_trajectory(float(plan_c45["j1_throw_deg"]), T_s=0.95)
        self.assertEqual(
            refine.refine_plan_from_stage_a(plan_c45, ts_c, qs_c, -85, (0.0, 1.05, 0.35)),
            mct.refine_plan_from_stage_a(plan_c45, ts_c, qs_c, -85, (0.0, 1.05, 0.35)),
        )

        g_long = (0.3403, 1.8369, -0.3916)
        plan_l = planner.plan_whip_throw(g_long, k_drag=0.18, tau_lead_s=0.305)
        vs = float(plan_l["vel_scale"])
        T_s = limits.LONG_T_REF_88_S * (limits.LONG_MAX_VEL_SCALE / vs)
        j1 = float(plan_l["j1_throw_deg"])
        dt = 0.01
        t_pre = 0.5
        n_move = int(round(T_s / dt))
        times: list[float] = []
        qs: list[list[float]] = []
        q0 = [j1, limits.LONG_J2_START, limits.LONG_J3_START, 0.0, limits.LONG_J5_START, limits.LONG_J6_DEG]
        for i in range(int(t_pre / dt)):
            times.append(i * dt)
            qs.append(list(q0))
        for i in range(n_move + 1):
            u = min(1.0, i * dt / T_s)
            s = float(np.interp(u, limits.WHIP_U_GRID, limits.WHIP_S_GRID))
            times.append(t_pre + i * dt)
            qs.append([
                j1,
                limits.LONG_J2_START + s * (limits.LONG_J2_END - limits.LONG_J2_START),
                limits.LONG_J3_START + s * (limits.LONG_J3_END - limits.LONG_J3_START),
                0.0,
                limits.LONG_J5_START + s * (limits.LONG_J5_END - limits.LONG_J5_START),
                limits.LONG_J6_DEG,
            ])
        for i in range(1, 51):
            times.append(t_pre + T_s + i * dt)
            qs.append(list(qs[-1]))
        q_fire = next(int(round(q[4])) for t, q in zip(times, qs) if t >= t_pre and q[4] >= float(plan_l["trig_j5_deg"]))
        self.assertEqual(
            refine.refine_plan_from_stage_a(plan_l, times, qs, q_fire, g_long, k_drag=0.18, tau_gripper_s=0.255),
            mct.refine_plan_from_stage_a(plan_l, times, qs, q_fire, g_long, k_drag=0.18, tau_gripper_s=0.255),
        )

    def _synth_long_run(self, plan: dict, time_scale: float = 1.0) -> tuple[list[float], list[list[float]], int]:
        """Measured-looking 100 Hz run of a WHIP-LONG family plan, optionally slower than planned."""
        a, b = np.array(plan["waypoints"]["p_start"]), np.array(plan["waypoints"]["p_end"])
        T_s = float(plan["T_est_s"]) * time_scale
        t = np.arange(0.0, 0.5 + T_s + 0.5, 0.01)
        s = np.interp(np.clip((t - 0.5) / T_s, 0.0, 1.0), limits.WHIP_U_GRID, limits.WHIP_S_GRID)
        qs = (a + s[:, None] * (b - a)).tolist()
        q_fire = next(int(round(q[4])) for ti, q in zip(t, qs) if ti >= 0.5 and q[4] >= plan["trig_j5_deg"])
        return t.tolist(), qs, q_fire

    def _worst_mm(self, plan: dict, R: float, gz: float, k: float, v_eff: float) -> float:
        errs = []
        for e in (-0.05, -0.025, 0.0, 0.025, 0.05):
            st = profiles.long_state_at_u(
                plan["u_rel"] + e / plan["T_est_s"], plan["vel_scale"], T_ref_88=plan["T_ref_88_s"],
                v_gain=plan["v_gain"], profile=plan["profile"],
            )
            r = ballistics.simulate_landing_r(
                st["r_m"], st["z_m"], st["v_mps"] * v_eff, math.radians(st["elev_deg"]), k, gz
            )[0]
            errs.append(abs(r - R) * 1000.0)
        return max(errs)

    def test_robust_long_profiles_plan(self) -> None:
        for R, gz in ((1.2, -0.02), (1.355, -0.02), (1.45, -0.02), (1.57, -0.02), (1.6, -0.4), (1.2, 0.354)):
            base = planner.plan_whip_throw((0.0, R, gz), k_drag=0.32, tau_lead_s=0.31, profile="long", v_eff=0.93)
            self.assertTrue(base["feasible"])
            for prof in ("long_late", "long_opt"):
                with self.subTest(R=R, gz=gz, profile=prof):
                    p = planner.plan_whip_throw((0.0, R, gz), k_drag=0.32, tau_lead_s=0.31, profile=prof, v_eff=0.93)
                    self.assertTrue(p["feasible"], p)
                    self.assertEqual(p["profile"], prof)
                    self.assertLessEqual(abs(p["pred_err_mm"]), 5.0)
                    self.assertLessEqual(p["v_flange_est_mps"], 2.38)
                    self.assertTrue(limits.LONG_MIN_VEL_SCALE <= p["vel_scale"] <= limits.LONG_MAX_VEL_SCALE)
                    for v, lim in zip(p["vel_dps"], limits.E0509_MAX_VEL_DPS):
                        self.assertLessEqual(v, lim)
                    self.assertGreaterEqual(p["trig_j5_deg"], p["waypoints"]["p_start"][4] + 0.5)
                    worst = self._worst_mm(p, R, gz, 0.32, 0.93)
                    self.assertLess(worst, 75.0)
                    self.assertLess(worst, 0.7 * self._worst_mm(base, R, gz, 0.32, 0.93))
                    self.assertAlmostEqual(worst, p["release_err_50ms_worst_mm"], delta=6.0)
                    drl.render_whip_throw_drl(p["waypoints"]["p_end"], p["vel_dps"], p["acc_dps2"], p["trig_j5_deg"])

        late = planner.plan_whip_throw((0.0, 1.45, -0.02), k_drag=0.32, profile="long_late", v_eff=0.93)
        ref = planner.plan_whip_throw((0.0, 1.45, -0.02), k_drag=0.32, profile="long", v_eff=0.93)
        self.assertEqual(late["waypoints"], ref["waypoints"])
        self.assertGreater(late["u_rel"], ref["u_rel"])
        self.assertFalse(planner.plan_whip_throw((0.0, 2.5, -0.02), profile="long_opt")["feasible"])
        with self.assertRaises(ValueError):
            planner.plan_whip_throw((0.0, 1.45, -0.02), profile="long_typo")

    def test_robust_long_profiles_refine_with_slower_swing(self) -> None:
        g = (0.0, 1.45, -0.02)
        for prof in ("long_late", "long_opt"):
            for slow in (0.95, 1.0, 1.05):
                with self.subTest(profile=prof, slow=slow):
                    p = planner.plan_whip_throw(g, k_drag=0.32, tau_lead_s=0.31, profile=prof, v_eff=0.93)
                    t, qs, q_fire = self._synth_long_run(p, slow)
                    r = refine.refine_plan_from_stage_a(p, t, qs, q_fire, g, k_drag=0.32, tau_gripper_s=0.28, v_eff=0.93)
                    self.assertTrue(r["feasible"], r)
                    self.assertEqual(r["profile"], prof)
                    self.assertAlmostEqual(r["v_gain"], 1.0, delta=0.06)
                    # a 5 % slower arm needs a 5 % higher vel_scale for the same throw
                    self.assertAlmostEqual(r["vel_scale"] / p["vel_scale"], slow, delta=0.06)

    def test_timed_open_replaces_joint_polling(self):
        args = ([90.0, 55.0, 10.0, 0.0, 10.0, 90.0], [120.0] * 6, [240.0] * 6, -65.0)
        code = drl.render_whip_throw_drl(*args, open_delay_s=0.95)
        ast.parse(code)
        move, wait, send, poll = (code.index(s) for s in ("amovej(", "wait(0.950)", "flange_serial_write(open_frame)", "elapsed = 4.5\n"))
        self.assertTrue(move < wait < send < poll)
        self.assertIn("while elapsed < 4.5", code[poll:])  # skipped: elapsed is already 4.5
        self.assertNotIn("wait(0.950)", drl.render_whip_throw_drl(*args))
        with self.assertRaises(ValueError):
            drl.render_whip_throw_drl(*args, open_delay_s=5.0)

    def test_drl_generators_exact_parity_and_guards(self) -> None:
        self.assertEqual(drl.DRL_MODBUS_HELPER, bench_common._DRL_MODBUS_HELPER)
        self.assertEqual(drl.render_read_config_drl(), bench_common.render_read_config_drl())
        self.assertEqual(drl.render_open_bench_drl(profile_vel=1000), bench_common.render_open_bench_drl(profile_vel=1000))
        self.assertEqual(drl.render_open_bench_drl(fire_only=True), bench_common.render_open_bench_drl(fire_only=True))
        self.assertEqual(drl.render_resident_throw_drl(), bench_common.render_resident_throw_drl())
        self.assertEqual(
            drl.render_single_drl_throw(
                p_mid=[0, 0, 90, 0, 90, 0],
                p_end=[25, 0, 90, 0, 90, 0],
                vel_dps=[60, 60, 75, 100, 100, 100],
                acc_dps2=[120, 120, 150, 200, 200, 200],
                duration_s=0.0,
                trigger_joint_idx=0,
                trigger_deg=-5.0,
                trigger_dir=1,
                profile_vel=1000,
            ),
            bench_common.render_single_drl_throw(
                p_mid=[0, 0, 90, 0, 90, 0],
                p_end=[25, 0, 90, 0, 90, 0],
                vel_dps=[60, 60, 75, 100, 100, 100],
                acc_dps2=[120, 120, 150, 200, 200, 200],
                duration_s=0.0,
                trigger_joint_idx=0,
                trigger_deg=-5.0,
                trigger_dir=1,
                profile_vel=1000,
            ),
        )

        g_new = drl.render_gripper_cmd_drl(680, 220)
        g_old = mct.render_gripper_cmd_drl(680, 220)
        self.assertEqual(g_new, g_old)

        w_new = drl.render_whip_throw_drl(
            [90.0, 5.0, 85.0, 0.0, -10.0, 90.0],
            [120, 91, 114, 225, 171, 225],
            [240, 182, 228, 450, 342, 450],
            -92.5,
            open_current_ma=300,
            pre_close_pulse=380,
        )
        w_old = mct.render_whip_throw_drl(
            [90.0, 5.0, 85.0, 0.0, -10.0, 90.0],
            [120, 91, 114, 225, 171, 225],
            [240, 182, 228, 450, 342, 450],
            -92.5,
            open_current_ma=300,
            pre_close_pulse=380,
        )
        self.assertEqual(w_new, w_old)
        self.assertIn("wait(1.25)", w_new)
        self.assertNotIn("exit(", g_new)
        self.assertNotIn("exit(", w_new)

        w_live = drl.render_whip_throw_drl(
            [90.0, 5.0, 85.0, 0.0, -10.0, 90.0],
            [120, 91, 114, 225, 171, 225],
            [240, 182, 228, 450, 342, 450],
            -92.5,
            open_current_ma=650,
            pre_close_pulse=None,
        )
        body_live = w_live.split("set_output_register_int(15, 0)")[1]
        self.assertNotIn("write_current_checked(", body_live)
        self.assertIn("read_words(276, 6)", body_live)
        self.assertIn("make_atomic_open_frame(650, mid_ram, 0)", body_live)
        with self.assertRaises(ValueError):
            drl.validate_drl_code("exit()", forbid_exit=True)

        for code in (g_new, w_new, drl.render_read_config_drl(), drl.render_resident_throw_drl()):
            tree = ast.parse(code)
            visitor = _RegAddrVisitor()
            visitor.visit(tree)
            for addr in visitor.addrs:
                self.assertLessEqual(addr, 23)


if __name__ == "__main__":
    unittest.main()
