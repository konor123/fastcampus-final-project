#!/usr/bin/env python3
"""Offline unit tests for marker_can_throw.py."""
from __future__ import annotations

import ast
import math
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import cv2
import numpy as np

THIS_DIR = Path(__file__).resolve().parent
REPO_ROOT = THIS_DIR.parents[1]
sys.path.insert(0, str(THIS_DIR))
sys.path.insert(0, str(REPO_ROOT / "tools"))

import generate_markers  # noqa: E402
import marker_can_throw as mct  # noqa: E402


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
        s = float(np.interp(u, mct.WHIP_U_GRID, mct.WHIP_S_GRID))
        j5 = float(np.interp(u, mct.WHIP_U_GRID, mct.WHIP_J5_GRID))
        ts.append(t_pre + i * dt)
        qs.append([j1, -45.0 + 50.0 * s, 45.0 + 40.0 * s, 0.0, j5, 90.0])
    for i in range(1, 51):
        ts.append(t_pre + T_s + i * dt)
        qs.append(list(qs[-1]))
    return ts, qs


class TestMarkerCanThrow(unittest.TestCase):
    def test_ode_spec400_benchmarks(self) -> None:
        cases = [
            (0.32, 0.28, 0.00, 1.19778),
            (0.51, 0.37, 0.00, 1.61255),
            (0.72, 0.14, 0.00, 2.67622),
            (0.32, 0.28, 0.15, 1.21968),
            (0.51, 0.37, 0.15, 1.65870),
            (0.72, 0.14, 0.15, 2.77894),
        ]
        for d, h, k, ref in cases:
            v, vz, td, status = mct.solve_v0_for_target(d, h, 20.0, k_drag=k, dt=0.0005)
            self.assertEqual(status, "ok")
            self.assertIsNotNone(v)
            self.assertLess(vz, 0.0)
            self.assertLessEqual(abs(v - ref), 1e-3, f"d={d}, h={h}, k={k}: {v} vs {ref}")

    def test_calibration_and_posx_fk_match(self) -> None:
        cal = mct.load_verified_calibration()
        self.assertEqual(cal["serial"], "341522302478")
        self.assertEqual(cal["K"].shape, (3, 3))
        self.assertEqual(cal["T_ee_cam"].shape, (4, 4))
        pos_err, rot_err = mct.check_posx_vs_fk([373.0, -0.01, 404.94, 17.59, -179.99, 17.59], [0.0, 0.004, 90.006, -0.003, 89.999, 0.0])
        self.assertLess(pos_err, 0.5)
        self.assertLess(rot_err, 0.1)

    def test_apriltag_36h11_id1_corner_reorder_and_mouth_frame(self) -> None:
        mat = generate_markers.TAGS[1][4]
        cell, pad = 20, 60
        H = len(mat) * cell + 2 * pad
        img = np.full((H, H), 255, dtype=np.uint8)
        for r, row in enumerate(mat):
            for c, ch in enumerate(row):
                if ch == "#":
                    img[pad + r * cell : pad + (r + 1) * cell, pad + c * cell : pad + (c + 1) * cell] = 0
        K = np.array([[645.0, 0.0, H / 2.0], [0.0, 645.0, H / 2.0], [0.0, 0.0, 1.0]], dtype=np.float64)
        dets = mct.detect_apriltag_36h11(img, K, np.zeros(5), tag_size_m=0.160)
        self.assertEqual(len(dets), 1)
        d = dets[0]
        self.assertEqual(d["id"], 1)
        self.assertLess(d["reproj_px"], 1.0)
        # Camera facing upright marker head-on: R_cam_marker ~ diag([1, -1, -1])
        np.testing.assert_allclose(d["T_cam_marker"][:3, :3], np.diag([1.0, -1.0, -1.0]), atol=0.02)

        # Bin at (0, 1.10, 0.32) facing -Y -> marker at (0, 0.975, 0.20)
        T_bm = np.eye(4)
        T_bm[:3, :3] = np.column_stack([[1, 0, 0], [0, 0, 1], [0, -1, 0]]).astype(float)
        T_bm[:3, 3] = [0.0, 0.975, 0.200]
        T_mouth = T_bm @ mct.marker_to_mouth_T(0.120, -0.125)
        np.testing.assert_allclose(T_mouth[:3, 3], [0.0, 1.100, 0.320], atol=1e-9)
        np.testing.assert_allclose(T_mouth[:3, :3], np.eye(3), atol=1e-9)

    def test_planner_feasibility_and_rejections(self) -> None:
        for r_bin, gz in ((0.45, 0.35), (0.70, 0.35), (0.95, 0.35), (1.15, 0.35), (1.35, -0.35), (1.50, -0.35)):
            p = mct.plan_whip_throw((0.0, r_bin, gz), k_drag=0.18, tau_lead_s=0.305)
            self.assertTrue(p["feasible"], f"Expected feasible at R={r_bin}, gz={gz}: {p}")
            self.assertLessEqual(p["vel_scale"], 0.76)
            self.assertLessEqual(abs(p["pred_err_mm"]), 25.0)
            self.assertGreaterEqual(p["trig_j5_deg"], -94.7)
            self.assertLessEqual(p["trig_j5_deg"], -45.0)

        p_far = mct.plan_whip_throw((0.0, 2.50, 0.35))
        self.assertFalse(p_far["feasible"])
        self.assertEqual(p_far["reason"], "NO_FEASIBLE_PLAN")

        p_wrong_dir = mct.plan_whip_throw((0.0, -1.0, 0.35))
        self.assertFalse(p_wrong_dir["feasible"])
        self.assertEqual(p_wrong_dir["reason"], "NO_FEASIBLE_PLAN")

        p_near = mct.plan_whip_throw((0.0, 0.20, 0.35))
        self.assertFalse(p_near["feasible"])

    def test_refine_plan_from_c45_trajectory(self) -> None:
        plan0 = mct.plan_whip_throw((0.0, 1.05, 0.35), k_drag=0.18, tau_lead_s=0.305)
        ts, qs = _synth_c45_trajectory(float(plan0["j1_throw_deg"]), T_s=0.95)
        ref = mct.refine_plan_from_stage_a(plan0, ts, qs, q_fire_j5_drl=-85, g_xyz_m=(0.0, 1.05, 0.35))
        self.assertTrue(ref["feasible"], ref)
        self.assertLessEqual(ref["vel_scale"], 0.76)
        self.assertIn("stage_a_measured", ref)
        self.assertAlmostEqual(ref["stage_a_measured"]["T_move_s"], 0.95, delta=0.05)

    def test_drl_generators_no_exit_and_signed_offset(self) -> None:
        g_code = mct.render_gripper_cmd_drl(680, 180)
        self.assertNotIn("exit(", g_code)
        self.assertIn("set_output_register_int(15, status_code)", g_code)

        t_a = mct.render_whip_throw_drl([90.0, 5.0, 85.0, 0.0, -10.0, 90.0], [120, 91, 114, 225, 171, 225], [240, 182, 228, 450, 342, 450], -92.5, pre_close_pulse=380)
        self.assertNotIn("exit(", t_a)
        self.assertIn("q_enc = int(round(q[4])) + 120", t_a)
        self.assertIn("set_output_register_int(15, 10)", t_a)
        self.assertLess(t_a.index("set_output_register_int(15, 10)"), t_a.index("amovej("))
        # Ensure check_motion() only appears in Loop 2 after break
        loop1_body = t_a.split("while elapsed < 4.5:")[1].split("break")[0]
        self.assertNotIn("check_motion", loop1_body)
        self.assertIn("write_pos_checked(380)", t_a)

        t_b = mct.render_whip_throw_drl([90.0, 5.0, 85.0, 0.0, -10.0, 90.0], [120, 91, 114, 225, 171, 225], [240, 182, 228, 450, 342, 450], -92.5, pre_close_pulse=None)
        self.assertNotIn("exit(", t_b)
        ast.parse(t_b)
        body_b = t_b.split("set_output_register_int(15, 0)")[1]
        self.assertNotIn("write_pos_checked(", body_b)

        t_c = mct.render_whip_throw_drl([90.0, 5.0, 85.0, 0.0, -10.0, 90.0], [120, 91, 114, 225, 171, 225], [240, 182, 228, 450, 342, 450], -92.5, open_current_ma=300, pre_close_pulse=None)
        self.assertNotIn("exit(", t_c)
        ast.parse(t_c)
        body_c = t_c.split("set_output_register_int(15, 0)")[1]
        self.assertNotIn("write_current_checked(", body_c)
        self.assertIn("read_words(276, 6)", body_c)
        self.assertIn("make_atomic_open_frame(300, mid_ram, 0)", body_c)
        self.assertIn("wait(1.25)", t_c)

    def test_drl_torque_enable_and_hw_error_guard(self) -> None:
        g_code = mct.render_gripper_cmd_drl(680, 220)
        w_code = mct.render_whip_throw_drl(
            [90.0, 5.0, 85.0, 0.0, -10.0, 90.0],
            [120, 91, 114, 225, 171, 225],
            [240, 182, 228, 450, 342, 450],
            -92.5,
            pre_close_pulse=380,
        )
        for code in (g_code, w_code):
            self.assertIn("read_words(256, 4)", code)
            self.assertIn("[1, 6, 1, 0, 0, 1]", code)
            self.assertIn("status_code = 240", code)
            self.assertIn("status_code = 245", code)
            self.assertNotIn("exit(", code)

    def test_stereo_triangulation_and_grasp_z_clamp(self) -> None:
        target = np.array([0.40, 0.12, 0.09])
        o1 = np.array([0.39, 0.04, 0.37])
        o2 = np.array([0.40, 0.12, 0.42])
        p, skew = mct.triangulate_rays(o1, target - o1, o2, target - o2)
        np.testing.assert_allclose(p, target, atol=1e-9)
        self.assertLess(skew, 1e-9)
        self.assertEqual(mct.clamp_grasp_z_flange_mm(0.0), 140.0)
        self.assertEqual(mct.clamp_grasp_z_flange_mm(10.0), 140.0)
        self.assertEqual(mct.clamp_grasp_z_flange_mm(90.0), 220.0)
        self.assertEqual(mct.clamp_grasp_z_flange_mm(180.0), 260.0)

    def test_make_aruco_detector_fallback(self) -> None:
        class _FakeParams:
            cornerRefinementMethod = None

        class _FakeAruco:
            CORNER_REFINE_SUBPIX = 7

            def __init__(self) -> None:
                self.create_count = 0
                self.new_params_calls = 0
                self.dict_id_seen = None

            def getPredefinedDictionary(self, dict_id: int):
                self.dict_id_seen = int(dict_id)
                return "fake-dict"

            def DetectorParameters(self):
                self.new_params_calls += 1
                raise AssertionError("DetectorParameters() must not be called without ArucoDetector")

            def DetectorParameters_create(self):
                self.create_count += 1
                return _FakeParams()

        fake = _FakeAruco()
        self.assertFalse(hasattr(fake, "ArucoDetector"))
        with mock.patch.object(mct.cv2, "aruco", fake):
            adict, params = mct._make_aruco_detector(11, subpix=True)
        self.assertEqual(adict, "fake-dict")
        self.assertIsInstance(params, _FakeParams)
        self.assertEqual(fake.dict_id_seen, 11)
        self.assertEqual(fake.create_count, 1)
        self.assertEqual(fake.new_params_calls, 0)
        self.assertEqual(params.cornerRefinementMethod, 7)

    def test_whip_long_y_planner_for_measured_can_bin(self) -> None:
        p = mct.plan_whip_throw((0.3403, 1.8369, -0.3916), k_drag=0.18, tau_lead_s=0.305)
        self.assertTrue(p["feasible"], p)
        self.assertEqual(p["profile"], "long")
        self.assertLessEqual(p["vel_scale"], 0.88)
        self.assertLessEqual(p["v_flange_est_mps"], 2.38)
        self.assertLessEqual(abs(p["pred_err_mm"]), 10.0)
        self.assertLess(abs(p["j1_throw_deg"] - 79.503), 0.05)
        self.assertGreaterEqual(p["trig_j5_deg"], -119.5)
        self.assertLessEqual(p["trig_j5_deg"], -20.0)

    def test_drl_whip_long_y_negative_trigger(self) -> None:
        code = mct.render_whip_throw_drl(
            [79.5, 55.0, 10.0, 0.0, 10.0, -90.0],
            [120.0, 99.0, 123.0, 225.0, 185.0, 225.0],
            [240.0, 185.0, 231.0, 450.0, 346.0, 450.0],
            -98.0,
        )
        self.assertNotIn("exit(", code)
        ast.parse(code)
        self.assertIn("q_enc = int(round(q[4])) + 120", code)
        self.assertIn("TRIG_J5 = -98.0", code)

    def test_refine_plan_from_synthetic_whip_long_y(self) -> None:
        g = (0.3403, 1.8369, -0.3916)
        plan = mct.plan_whip_throw(g, k_drag=0.18, tau_lead_s=0.305)
        self.assertTrue(plan["feasible"], plan)
        self.assertEqual(plan["profile"], "long")
        vs = float(plan["vel_scale"])
        T_s = mct.LONG_T_REF_88_S * (mct.LONG_MAX_VEL_SCALE / vs)
        j1 = float(plan["j1_throw_deg"])
        dt = 0.01
        t_pre = 0.5
        n_move = int(round(T_s / dt))
        times: list[float] = []
        qs: list[list[float]] = []
        q0 = [j1, mct.LONG_J2_START, mct.LONG_J3_START, 0.0, mct.LONG_J5_START, mct.LONG_J6_DEG]
        for i in range(int(t_pre / dt)):
            times.append(i * dt)
            qs.append(list(q0))
        for i in range(n_move + 1):
            u = min(1.0, i * dt / T_s)
            s = float(np.interp(u, mct.WHIP_U_GRID, mct.WHIP_S_GRID))
            times.append(t_pre + i * dt)
            qs.append([
                j1,
                mct.LONG_J2_START + s * (mct.LONG_J2_END - mct.LONG_J2_START),
                mct.LONG_J3_START + s * (mct.LONG_J3_END - mct.LONG_J3_START),
                0.0,
                mct.LONG_J5_START + s * (mct.LONG_J5_END - mct.LONG_J5_START),
                mct.LONG_J6_DEG,
            ])
        for i in range(1, 51):
            times.append(t_pre + T_s + i * dt)
            qs.append(list(qs[-1]))
        trig = float(plan["trig_j5_deg"])
        q_fire = None
        for t, q in zip(times, qs):
            if t >= t_pre and q[4] >= trig:
                q_fire = int(round(q[4]))
                break
        self.assertIsNotNone(q_fire)
        ref = mct.refine_plan_from_stage_a(plan, times, qs, q_fire, g, k_drag=0.18, tau_gripper_s=0.255)
        self.assertTrue(ref["feasible"], ref)
        self.assertEqual(ref["profile"], "long")
        self.assertLessEqual(ref["vel_scale"], 0.88)
        self.assertLessEqual(abs(ref["pred_err_mm"]), 15.0)
        self.assertIn("stage_a_measured", ref)

    def test_v_eff_scaling_and_refine(self) -> None:
        g_c45 = (0.0, 1.05, 0.35)
        p_base = mct.plan_whip_throw(g_c45, k_drag=0.18, v_eff=1.0)
        p_eff = mct.plan_whip_throw(g_c45, k_drag=0.18, v_eff=0.92)
        self.assertGreater(p_eff["vel_scale"], p_base["vel_scale"])
        self.assertEqual(p_eff["v_eff"], 0.92)

        g_long = (0.3403, 1.8369, -0.3916)
        pl_base = mct.plan_whip_long_throw(g_long, k_drag=0.18, v_eff=1.0, vel_scale_max=0.95)
        pl_eff = mct.plan_whip_long_throw(g_long, k_drag=0.18, v_eff=0.92, vel_scale_max=0.95)
        self.assertTrue(pl_base["feasible"], pl_base)
        self.assertTrue(pl_eff["feasible"], pl_eff)
        self.assertGreater(pl_eff["vel_scale"], pl_base["vel_scale"])
        self.assertEqual(pl_eff["v_eff"], 0.92)

        p_loft = mct.plan_whip_throw(
            (0.2126, 1.3591, -0.3846), k_drag=0.32, v_eff=0.93, profile="c45"
        )
        self.assertTrue(p_loft["feasible"], p_loft)
        self.assertLessEqual(p_loft["vel_scale"], 0.76)

        plan0 = mct.plan_whip_throw(g_c45, k_drag=0.18, tau_lead_s=0.305, v_eff=0.92)
        T_s = mct.WHIP_T_REF_76_S * (mct.MAX_VEL_SCALE / float(plan0["vel_scale"]))
        ts, qs = _synth_c45_trajectory(float(plan0["j1_throw_deg"]), T_s=T_s)
        q_fire = None
        trig = float(plan0["trig_j5_deg"])
        for t_v, q_v in zip(ts, qs):
            if t_v >= 0.5 and q_v[4] >= trig:
                q_fire = int(round(q_v[4]))
                break
        self.assertIsNotNone(q_fire)
        ref = mct.refine_plan_from_stage_a(
            plan0,
            ts,
            qs,
            q_fire_j5_drl=q_fire,
            g_xyz_m=g_c45,
            k_drag=0.18,
            v_eff=0.92,
        )
        self.assertTrue(ref["feasible"], ref)
        self.assertEqual(ref["v_eff"], 0.92)

    def test_rotate_frame_and_motion_contact_sheet(self) -> None:
        arr = np.zeros((4, 6, 3), dtype=np.uint8)
        arr[0, 0] = (255, 0, 0)
        arr[0, 5] = (0, 255, 0)
        arr[3, 0] = (0, 0, 255)
        arr[3, 5] = (10, 20, 30)
        r0 = mct.rotate_frame(arr, 0)
        self.assertEqual(r0.shape, (4, 6, 3))
        self.assertEqual(tuple(r0[0, 0]), (255, 0, 0))
        r90 = mct.rotate_frame(arr, 90)
        self.assertEqual(r90.shape, (6, 4, 3))
        self.assertEqual(tuple(r90[0, 3]), (255, 0, 0))
        self.assertEqual(tuple(r90[5, 3]), (0, 255, 0))
        r180 = mct.rotate_frame(arr, 180)
        self.assertEqual(r180.shape, (4, 6, 3))
        self.assertEqual(tuple(r180[3, 5]), (255, 0, 0))
        self.assertEqual(tuple(r180[0, 0]), (10, 20, 30))
        r270 = mct.rotate_frame(arr, 270)
        self.assertEqual(r270.shape, (6, 4, 3))
        self.assertEqual(tuple(r270[5, 0]), (255, 0, 0))
        self.assertEqual(tuple(r270[0, 0]), (0, 255, 0))
        with self.assertRaises(ValueError):
            mct.rotate_frame(arr, 45)

        frames: list[tuple[float, np.ndarray]] = []
        for i in range(20):
            fr = np.zeros((720, 1280, 3), dtype=np.uint8)
            if 8 <= i <= 13:
                cv2.circle(fr, (640, 360), 40, (255, 255, 255), -1)
            frames.append((i / 30.0, fr))
        pre = np.zeros((720, 1280, 3), dtype=np.uint8)
        with tempfile.TemporaryDirectory() as td:
            out_path = Path(td) / "contact.jpg"
            stats = mct.build_motion_contact_sheet(frames, pre, out_path)
            self.assertTrue(out_path.is_file())
            loaded = cv2.imread(str(out_path))
            self.assertIsNotNone(loaded)
            self.assertEqual(loaded.shape, (540, 1280, 3))
            self.assertEqual(stats["num_frames"], 20)
            self.assertGreaterEqual(stats["peak_idx"], 8)
            self.assertLessEqual(stats["peak_idx"], 13)
            self.assertEqual(len(stats["selected_indices"]), 12)


if __name__ == "__main__":
    unittest.main()
