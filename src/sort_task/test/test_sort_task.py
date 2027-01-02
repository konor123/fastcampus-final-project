#!/usr/bin/env python3
"""Offline unit, boundary, and CLI tests for sort_task."""
from __future__ import annotations

import ast
import sys
import tempfile
import unittest
from pathlib import Path

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[3]
for _p in (
    str(REPO_ROOT / "src" / "sort_motion"),
    str(REPO_ROOT / "src" / "sort_perception"),
    str(REPO_ROOT / "src" / "sort_task"),
):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from sort_task import cli  # noqa: E402
from sort_task.bench import landing_cam, poses  # noqa: E402
from sort_task.core import guards, records  # noqa: E402


def _collected_imports(pkg_root: Path) -> set[str]:
    found: set[str] = set()
    for py_file in pkg_root.rglob("*.py"):
        if "test" in py_file.relative_to(pkg_root).parts:
            continue
        tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    found.add(alias.name.split(".")[0])
            elif isinstance(node, ast.ImportFrom) and node.module:
                found.add(node.module.split(".")[0])
    return found


class TestSortTask(unittest.TestCase):
    def test_acyclic_package_boundaries(self) -> None:
        motion_imports = _collected_imports(REPO_ROOT / "src" / "sort_motion" / "sort_motion")
        perception_imports = _collected_imports(REPO_ROOT / "src" / "sort_perception" / "sort_perception")
        task_imports = _collected_imports(REPO_ROOT / "src" / "sort_task" / "sort_task")

        self.assertTrue(motion_imports.isdisjoint({"sort_perception", "sort_task", "tools"}), motion_imports)
        self.assertTrue(perception_imports.isdisjoint({"sort_motion", "sort_task", "tools"}), perception_imports)
        self.assertNotIn("tools", task_imports)
        self.assertIn("sort_motion", task_imports)
        self.assertIn("sort_perception", task_imports)

    def test_preflight_and_tag_guards(self) -> None:
        good_dash = {"lock": {"armed": False, "stop_latched": False}, "vision": {"connected": True, "serial_ok": True, "frame_id": 42}}
        self.assertEqual(guards.evaluate_preflight_dashboard(good_dash)["vision_frame_id"], 42)
        with self.assertRaises(RuntimeError):
            guards.evaluate_preflight_dashboard({"lock": {"armed": True}, "vision": {"connected": True, "serial_ok": True}})
        with self.assertRaises(RuntimeError):
            guards.evaluate_preflight_dashboard({
                "lock": {"armed": False},
                "robot": {"sort_job": {"running": True, "job_id": "job123"}},
                "vision": {"connected": True, "serial_ok": True},
            })
        # Managed job_id permits armed only when matching active sort_job
        managed = {
            "lock": {"armed": True, "stop_latched": False},
            "robot": {"sort_job": {"running": True, "job_id": "job123"}, "stop_latched": False},
            "vision": {"connected": True, "serial_ok": True, "frame_id": 99},
        }
        self.assertEqual(guards.evaluate_preflight_dashboard(managed, allow_armed_job_id="job123")["vision_frame_id"], 99)
        with self.assertRaises(RuntimeError):
            guards.evaluate_preflight_dashboard(managed, allow_armed_job_id="other-job")
        with self.assertRaises(RuntimeError):
            guards.evaluate_preflight_dashboard(
                {**managed, "lock": {"armed": True, "stop_latched": True}},
                allow_armed_job_id="job123",
            )
        with self.assertRaises(RuntimeError):
            guards.evaluate_preflight_dashboard({"lock": {}, "vision": {"connected": True, "serial_ok": False}})

        guards.evaluate_preflight_robot_state({"robot_state": 1})
        guards.evaluate_preflight_robot_ready({"drl_state": 1, "alarm_level": 1, "alarm_group": 1, "alarm_index": 2007})
        with self.assertRaises(RuntimeError):
            guards.evaluate_preflight_robot_state({"robot_state": 2})
        with self.assertRaises(RuntimeError):
            guards.evaluate_preflight_robot_ready({"drl_state": 0, "alarm_level": 1, "alarm_group": 1, "alarm_index": 0})
        with self.assertRaises(RuntimeError):
            guards.evaluate_preflight_robot_ready({"drl_state": 1, "alarm_level": 3, "alarm_group": 1, "alarm_index": 9014})

        # Exact Stage 1 tag selection behavior (prefer ID 1, fallback to lowest valid if target_tag_id is None)
        self.assertEqual(guards.select_valid_scan_tag_id({0: 10, 1: 9}), 1)
        self.assertEqual(guards.select_valid_scan_tag_id({0: 10, 1: 7}), 0)
        self.assertIsNone(guards.select_valid_scan_tag_id({0: 10, 1: 7}, target_tag_id=1))
        self.assertIsNone(guards.select_valid_scan_tag_id({1: 7}))

    def test_stage_a_and_grasp_verify_guards(self) -> None:
        self.assertTrue(guards.validate_stage_a_outcome({"marker": 250, "fired": 1, "final_pos_pulse": 1, "v_flange_peak_mps": 1.64}))
        self.assertFalse(guards.validate_stage_a_outcome({"marker": 250, "fired": 1, "final_pos_pulse": 1, "v_flange_peak_mps": 2.46}))
        self.assertFalse(guards.validate_stage_a_outcome({"marker": 244, "fired": 1, "final_pos_pulse": 1, "v_flange_peak_mps": 1.64}))

        gv, passed = guards.evaluate_grasp_verify(
            {"pos_pulse": 405, "cur_ma": 299},
            {"pos_pulse": 405, "cur_ma": 299},
            [],
            (640.0, 400.0),
        )
        self.assertTrue(passed)
        self.assertTrue(gv["vision_ok"])

        # Stage 1 behavior-preserving check: vision_ok=False does not block gate yet
        gv_still, passed_still = guards.evaluate_grasp_verify(
            {"pos_pulse": 405, "cur_ma": 299},
            {"pos_pulse": 405, "cur_ma": 299},
            [{"cls_name": "can", "conf": 0.80, "xyxy": [620, 380, 660, 420]}],
            (640.0, 400.0),
        )
        self.assertFalse(gv_still["vision_ok"])
        self.assertTrue(passed_still)

        _, failed_hold = guards.evaluate_grasp_verify(
            {"pos_pulse": 405, "cur_ma": 299},
            {"pos_pulse": 670, "cur_ma": 5},
            [],
            (640.0, 400.0),
        )
        self.assertFalse(failed_hold)

        gv_pet, passed_pet = guards.evaluate_grasp_verify(
            {"pos_pulse": 405, "cur_ma": 299},
            {"pos_pulse": 405, "cur_ma": 299},
            [{"cls_name": "pet", "conf": 0.90, "xyxy": [620, 380, 660, 420]}],
            (640.0, 400.0),
            target_cls="pet",
        )
        self.assertFalse(gv_pet["vision_ok"])
        self.assertTrue(passed_pet)

        # require_vision=True gates on vision_ok
        _, failed_vision = guards.evaluate_grasp_verify(
            {"pos_pulse": 405, "cur_ma": 299},
            {"pos_pulse": 405, "cur_ma": 299},
            [{"cls_name": "can", "conf": 0.90, "xyxy": [620, 380, 660, 420]}],
            (640.0, 400.0),
            target_cls="can",
            require_vision=True,
        )
        self.assertFalse(failed_vision)
        _, ok_vision = guards.evaluate_grasp_verify(
            {"pos_pulse": 405, "cur_ma": 299},
            {"pos_pulse": 405, "cur_ma": 299},
            [],
            (640.0, 400.0),
            target_cls="can",
            require_vision=True,
        )
        self.assertTrue(ok_vision)

        # validate_stage_a_doc
        ok_doc, _ = guards.validate_stage_a_doc(
            {"ok": True, "tag_id": 1, "refined_plan": {"feasible": True, "profile": "long", "vel_scale": 0.65}},
            expected_tag_id=1,
        )
        self.assertTrue(ok_doc)
        bad_tag, _ = guards.validate_stage_a_doc(
            {"ok": True, "tag_id": 0, "refined_plan": {"feasible": True, "profile": "long", "vel_scale": 0.65}},
            expected_tag_id=1,
        )
        self.assertFalse(bad_tag)
        bad_vs, _ = guards.validate_stage_a_doc(
            {"ok": True, "tag_id": 1, "refined_plan": {"feasible": True, "profile": "long", "vel_scale": 0.99}},
            expected_tag_id=1,
        )
        self.assertFalse(bad_vs)

    def test_records_landing_cam_and_poses(self) -> None:
        self.assertEqual(len(poses.SCAN_Y_POSES), 10)
        self.assertEqual(poses.VERIFY_FLANGE_XYZ_MM, (480.0, 0.0, 485.0))
        with tempfile.TemporaryDirectory() as td:
            csv_path = Path(td) / "nested" / "run.csv"
            records.write_joint_csv(csv_path, [0.0, 0.01], [[0, 0, 90, 0, 90, 0], [1, 0, 90, 0, 89, 0]])
            lines = csv_path.read_text(encoding="utf-8").splitlines()
            self.assertEqual(lines[0], "t_s,j1,j2,j3,j4,j5,j6")
            self.assertEqual(len(lines), 3)

            out_path = Path(td) / "contact.jpg"
            frames = []
            for i in range(20):
                fr = np.zeros((720, 1280, 3), dtype=np.uint8)
                if 8 <= i <= 13:
                    cv2.circle(fr, (640, 360), 40, (255, 255, 255), -1)
                frames.append((i / 30.0, fr))
            stats = landing_cam.build_motion_contact_sheet(frames, np.zeros((720, 1280, 3), dtype=np.uint8), out_path)
            self.assertTrue(out_path.is_file())
            self.assertEqual(stats["num_frames"], 20)
            self.assertEqual(len(stats["selected_indices"]), 12)

        rec = landing_cam.LandingCamRecorder(device="/dev/nonexistent_landing_cam_test")
        self.assertFalse(rec.start())
        self.assertEqual(rec.error, "device_missing")
        self.assertFalse(rec.stop_and_save(Path("/tmp"), "unused")["active"])

        arr = np.zeros((4, 6, 3), dtype=np.uint8)
        arr[0, 0] = (255, 0, 0)
        self.assertEqual(tuple(landing_cam.rotate_frame(arr, 180)[3, 5]), (255, 0, 0))
        with self.assertRaises(ValueError):
            landing_cam.rotate_frame(arr, 45)

    def test_cli_parser_defaults(self) -> None:
        parser = cli.build_parser()
        a_scan = parser.parse_args(["scan-bin", "--target-tag-id", "1"])
        self.assertEqual(a_scan.cmd, "scan-bin")
        self.assertEqual(a_scan.target_tag_id, 1)
        self.assertEqual(a_scan.profile, "auto")
        self.assertEqual(a_scan.tag_size_m, 0.160)

        a_sa = parser.parse_args(["stage-a"])
        self.assertEqual(a_sa.cmd, "stage-a")
        self.assertEqual(a_sa.tau_gripper_s, 0.255)

        a_pt = parser.parse_args(["pick-and-throw"])
        self.assertEqual(a_pt.cmd, "pick-and-throw")
        self.assertEqual(a_pt.grasp_current_ma, 280)
        self.assertEqual(a_pt.open_current_ma, 650)
        self.assertEqual(a_pt.landing_cam_rotate, 180)
        self.assertEqual(a_pt.target_cls, "can")
        self.assertEqual(a_pt.nominal_height_mm, 105.0)
        self.assertIsNone(a_pt.grasp_z_override)

        a_pet = parser.parse_args(
            ["pick-and-throw", "--target-cls", "pet", "--nominal-height-mm", "68.0", "--grasp-z-override", "158.0"]
        )
        self.assertEqual(a_pet.target_cls, "pet")
        self.assertEqual(a_pet.nominal_height_mm, 68.0)
        self.assertEqual(a_pet.grasp_z_override, 158.0)

        a_auto = parser.parse_args(
            [
                "--dashboard-job-id", "job-abc",
                "pick-and-throw",
                "--target-cls", "auto",
                "--require-vision-verify",
                "--no-landing-cam",
                "--target-match-radius-mm", "110.0",
            ]
        )
        self.assertEqual(a_auto.dashboard_job_id, "job-abc")
        self.assertEqual(a_auto.target_cls, "auto")
        self.assertTrue(a_auto.require_vision_verify)
        self.assertTrue(a_auto.no_landing_cam)
        self.assertEqual(a_auto.target_match_radius_mm, 110.0)

        a_xy = parser.parse_args(
            ["pick-and-throw", "--target-cls", "other", "--target-xy-mm", "410.5", "-20.0"]
        )
        self.assertEqual(a_xy.target_cls, "other")
        self.assertEqual(a_xy.target_xy_mm, [410.5, -20.0])

        a_sb = parser.parse_args(
            ["scan-bins", "--mode", "full360", "--step-deg", "30", "--pitches", "mid,down", "--target-cls", "all"]
        )
        self.assertEqual(a_sb.cmd, "scan-bins")
        self.assertEqual(a_sb.mode, "full360")
        self.assertEqual(a_sb.step_deg, 30.0)
        self.assertEqual(a_sb.pitches, "mid,down")
        self.assertEqual(a_sb.target_cls, "all")

    def test_directional_and_360_scan_poses_and_validation(self) -> None:
        dir_spec = poses.validate_scan_bins_spec(
            mode="directional", yaw_deg=90.0, span_deg=44.0, step_deg=22.0, pitches=("mid", "down"), target_cls="all"
        )
        self.assertEqual(dir_spec["mode"], "directional")
        dir_seq = poses.build_directional_scan_poses(90.0, span_deg=44.0, pitches=("mid", "down"), step_deg=22.0)
        self.assertTrue(all(-180.0 <= p["posj"][0] <= 180.0 for p in dir_seq))

        # Wrap around +/-180 stays bounded in [-180, 180] with safe step transits through 0
        rear_seq = poses.build_directional_scan_poses(178.0, span_deg=40.0, pitches=("mid",), step_deg=20.0)
        for i in range(len(rear_seq)):
            self.assertGreaterEqual(rear_seq[i]["posj"][0], -180.0)
            self.assertLessEqual(rear_seq[i]["posj"][0], 180.0)
            if i > 0:
                self.assertLessEqual(abs(rear_seq[i]["posj"][0] - rear_seq[i - 1]["posj"][0]), 65.0)

        full_seq = poses.build_360_scan_poses(step_deg=30.0, pitches=("mid",))
        scan_only = [p for p in full_seq if not p["transit"]]
        self.assertGreaterEqual(len(scan_only), 12)
        for i in range(len(full_seq)):
            self.assertGreaterEqual(full_seq[i]["posj"][0], -180.0)
            self.assertLessEqual(full_seq[i]["posj"][0], 180.0)
            if i > 0:
                self.assertLessEqual(abs(full_seq[i]["posj"][0] - full_seq[i - 1]["posj"][0]), 65.0)

        # Reject bools, NaNs, bad modes, oversized sweep counts
        for bad_kwargs in (
            {"mode": "invalid"},
            {"mode": "directional", "yaw_deg": True},
            {"mode": "directional", "yaw_deg": float("nan")},
            {"mode": "directional", "span_deg": 200.0},
            {"mode": "full360", "step_deg": 15.0, "pitches": ("high", "mid", "down")},
            {"mode": "directional", "pitches": ()},
        ):
            with self.assertRaises(ValueError):
                poses.validate_scan_bins_spec(**bad_kwargs)


if __name__ == "__main__":
    unittest.main()
