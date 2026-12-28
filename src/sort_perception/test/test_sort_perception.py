#!/usr/bin/env python3
"""Offline unit and throw_bench parity tests for sort_perception."""
from __future__ import annotations

import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[3]
SRC_PERCEPTION = REPO_ROOT / "src" / "sort_perception"
THROW_BENCH = REPO_ROOT / "tools" / "throw_bench"
for _p in (str(SRC_PERCEPTION), str(THROW_BENCH)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import marker_can_throw as mct  # noqa: E402
from sort_perception.core import apriltag, calibration, can_locator, geometry  # noqa: E402

_APRILTAG_36H11_ID1_GRID = (
    "########",
    "#..#..##",
    "##.#...#",
    "#....###",
    "##..####",
    "#.#..#.#",
    "###.##.#",
    "########",
)


class TestSortPerception(unittest.TestCase):
    def test_calibration_loader_valid_and_rejects(self) -> None:
        cal = calibration.load_verified_calibration()
        cal_ref = mct.load_verified_calibration()
        self.assertEqual(cal["serial"], "341522302478")
        np.testing.assert_array_equal(cal["K"], cal_ref["K"])
        np.testing.assert_array_equal(cal["dist"], cal_ref["dist"])
        np.testing.assert_array_equal(cal["T_ee_cam"], cal_ref["T_ee_cam"])

        src_dir = Path(cal["cal_dir"])
        with tempfile.TemporaryDirectory() as td:
            dst = Path(td)
            for name in ("SHA256SUMS", "camera.json", "T_ee_cam.json"):
                shutil.copy2(src_dir / name, dst / name)
            self.assertEqual(calibration.load_verified_calibration(dst)["serial"], "341522302478")

            # Tampered hash must fail
            (dst / "camera.json").write_text((dst / "camera.json").read_text(encoding="utf-8") + " ", encoding="utf-8")
            with self.assertRaises(RuntimeError):
                calibration.load_verified_calibration(dst)

            # Blocked legacy serial must fail even with matching SHA256SUMS
            cam_obj = json.loads((src_dir / "camera.json").read_text(encoding="utf-8"))
            cam_obj["serial"] = calibration.BLOCKED_SERIAL
            (dst / "camera.json").write_text(json.dumps(cam_obj), encoding="utf-8")
            sums = (
                f"{calibration.sha256_file(dst / 'camera.json')}  camera.json\n"
                f"{calibration.sha256_file(dst / 'T_ee_cam.json')}  T_ee_cam.json\n"
            )
            (dst / "SHA256SUMS").write_text(sums, encoding="utf-8")
            with self.assertRaises(RuntimeError):
                calibration.load_verified_calibration(dst)

            # Missing file must fail
            (dst / "T_ee_cam.json").unlink()
            with self.assertRaises(RuntimeError):
                calibration.load_verified_calibration(dst)

    def test_apriltag_36h11_id1_and_mouth_frame_parity(self) -> None:
        mat = _APRILTAG_36H11_ID1_GRID
        cell, pad = 20, 60
        H = len(mat) * cell + 2 * pad
        img = np.full((H, H), 255, dtype=np.uint8)
        for r, row in enumerate(mat):
            for c, ch in enumerate(row):
                if ch == "#":
                    img[pad + r * cell : pad + (r + 1) * cell, pad + c * cell : pad + (c + 1) * cell] = 0
        K = np.array([[645.0, 0.0, H / 2.0], [0.0, 645.0, H / 2.0], [0.0, 0.0, 1.0]], dtype=np.float64)
        dets = apriltag.detect_apriltag_36h11(img, K, np.zeros(5), tag_size_m=0.160)
        dets_ref = mct.detect_apriltag_36h11(img, K, np.zeros(5), tag_size_m=0.160)
        self.assertEqual(len(dets), 1)
        self.assertEqual(dets[0]["id"], 1)
        self.assertLess(dets[0]["reproj_px"], 1.0)
        np.testing.assert_allclose(dets[0]["T_cam_marker"], dets_ref[0]["T_cam_marker"], atol=1e-9)

        T_bm = np.eye(4)
        T_bm[:3, :3] = np.column_stack([[1, 0, 0], [0, 0, 1], [0, -1, 0]]).astype(float)
        T_bm[:3, 3] = [0.0, 0.975, 0.200]
        T_mouth = T_bm @ geometry.marker_to_mouth_T(0.120, -0.125)
        np.testing.assert_allclose(T_mouth[:3, 3], [0.0, 1.100, 0.320], atol=1e-9)
        np.testing.assert_allclose(T_mouth[:3, :3], np.eye(3), atol=1e-9)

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
        with mock.patch.object(apriltag.cv2, "aruco", fake):
            adict, params = apriltag.make_aruco_detector(11, subpix=True)
        self.assertEqual(adict, "fake-dict")
        self.assertIsInstance(params, _FakeParams)
        self.assertEqual(fake.dict_id_seen, 11)
        self.assertEqual(fake.create_count, 1)
        self.assertEqual(fake.new_params_calls, 0)
        self.assertEqual(params.cornerRefinementMethod, 7)

    def test_fuse_poses_mad_rejection(self) -> None:
        poses = []
        for dx in (0.0, 0.001, -0.001, 0.002, -0.002, 0.0, 0.001, -0.001, 0.25):
            T = np.eye(4, dtype=np.float64)
            T[:3, 3] = [0.4 + dx, 1.2, 0.1]
            poses.append(T)
        fused, stats = geometry.fuse_poses(poses)
        fused_ref, stats_ref = mct.fuse_poses(poses)
        self.assertEqual(stats["rejected"], 1)
        self.assertEqual(stats["kept"], 8)
        self.assertEqual(stats, stats_ref)
        np.testing.assert_allclose(fused, fused_ref, atol=1e-12)

    def test_triangulation_projection_and_can_locator_parity(self) -> None:
        target = np.array([0.40, 0.12, 0.09])
        o1 = np.array([0.39, 0.04, 0.37])
        o2 = np.array([0.40, 0.12, 0.42])
        p, skew = geometry.triangulate_rays(o1, target - o1, o2, target - o2)
        np.testing.assert_allclose(p, target, atol=1e-9)
        self.assertLess(skew, 1e-9)

        # Behavior-preserving Stage 1 check for clamp & <85mm *1.35 stereo compensation
        self.assertEqual(can_locator.clamp_grasp_z_flange_mm(0.0), 140.0)
        self.assertEqual(can_locator.clamp_grasp_z_flange_mm(90.0), 220.0)
        self.assertEqual(can_locator.clamp_grasp_z_flange_mm(180.0), 260.0)

        low_target = np.array([0.40, 0.12, (-25.7 + 70.0) / 1000.0])
        z_top, src, h_est, skew_mm = can_locator.estimate_can_stereo_z_top_mm(
            o1, low_target - o1, o2, low_target - o2, "VERIFY"
        )
        self.assertEqual(src, "stereo_VERIFY")
        self.assertAlmostEqual(h_est, 70.0, delta=0.05)
        self.assertAlmostEqual(z_top, -25.7 + 70.0 * 1.35, delta=0.05)
        self.assertAlmostEqual(skew_mm, 0.0, delta=1e-3)

        K = np.array([[645.0, 0.0, 640.0], [0.0, 645.0, 400.0], [0.0, 0.0, 1.0]], dtype=np.float64)
        dist = np.zeros(5, dtype=np.float64)
        T_bc = np.eye(4, dtype=np.float64)
        T_bc[:3, :3] = np.diag([1.0, -1.0, -1.0])
        T_bc[:3, 3] = [0.40, 0.0, 0.485]
        dets = [
            {"cls_name": "can", "conf": 0.90, "xyxy": [610, 370, 670, 430], "overlap_gap": 0.40},
            {"cls_name": "pet", "conf": 0.85, "xyxy": [850, 350, 930, 460]},
        ]
        sel = can_locator.select_isolated_can(dets, K, dist, T_bc)
        sel_ref = mct.select_isolated_can(dets, K, dist, T_bc)
        self.assertEqual(sel, sel_ref)
        m = can_locator.pick_matching_can(dets, (sel["X_est_mm"], sel["Y_est_mm"]), 0.0793, K, dist, T_bc)
        m_ref = mct._pick_matching_can(dets, (sel["X_est_mm"], sel["Y_est_mm"]), 0.0793, K, dist, T_bc)
        self.assertEqual(m, m_ref)

        # PET target filtering and disabled sidewall boost
        z_top_pet, src_pet, h_est_pet, _ = can_locator.estimate_can_stereo_z_top_mm(
            o1, low_target - o1, o2, low_target - o2, "VERIFY", nominal_height_mm=68.0, apply_sidewall_boost=False
        )
        self.assertEqual(src_pet, "stereo_VERIFY")
        self.assertAlmostEqual(h_est_pet, 70.0, delta=0.05)
        self.assertAlmostEqual(z_top_pet, -25.7 + 70.0, delta=0.05)

        pet_dets = [
            {"cls_name": "pet", "conf": 0.95, "xyxy": [610, 350, 670, 460], "overlap_gap": 0.40},
            {"cls_name": "can", "conf": 0.90, "xyxy": [850, 350, 910, 430]},
        ]
        sel_pet = can_locator.select_isolated_can(pet_dets, K, dist, T_bc, z_est_mm=-25.7 + 68.0, target_cls="pet")
        self.assertEqual(sel_pet["det"]["cls_name"], "pet")
        m_pet = can_locator.pick_matching_can(
            pet_dets, (sel_pet["X_est_mm"], sel_pet["Y_est_mm"]), (-25.7 + 68.0) / 1000.0, K, dist, T_bc, target_cls="pet"
        )
        self.assertIsNotNone(m_pet)
        self.assertEqual(m_pet["det"]["cls_name"], "pet")
        self.assertIsNone(
            can_locator.pick_matching_can(
                pet_dets, (sel_pet["X_est_mm"], sel_pet["Y_est_mm"]), (-25.7 + 68.0) / 1000.0, K, dist, T_bc, target_cls="can"
            )
        )

    def test_multi_class_and_xy_target_selection(self) -> None:
        K = np.array([[645.0, 0.0, 640.0], [0.0, 645.0, 400.0], [0.0, 0.0, 1.0]], dtype=np.float64)
        dist = np.zeros(5, dtype=np.float64)
        T_bc = np.eye(4, dtype=np.float64)
        T_bc[:3, :3] = np.diag([1.0, -1.0, -1.0])
        T_bc[:3, 3] = [0.40, 0.0, 0.485]

        # Multi-class auto selection picks most isolated allowed candidate
        dets = [
            {"cls_name": "pet", "conf": 0.90, "xyxy": [610, 350, 670, 450], "overlap_gap": 0.40},
            {"cls_name": "can", "conf": 0.88, "xyxy": [675, 360, 735, 440], "overlap_gap": 0.40},
            {"cls_name": "other", "conf": 0.92, "xyxy": [420, 360, 480, 440], "overlap_gap": 0.50},
        ]
        sel_cp = can_locator.select_isolated_target(dets, K, dist, T_bc, allowed_classes=("can", "pet"))
        self.assertIn(sel_cp["cls_name"], ("can", "pet"))
        sel_all = can_locator.select_isolated_target(dets, K, dist, T_bc, allowed_classes=("can", "pet", "other"))
        self.assertEqual(sel_all["cls_name"], "other")

        with self.assertRaises(can_locator.NoTargetFoundError):
            can_locator.select_isolated_target(
                [{"cls_name": "other", "conf": 0.95, "xyxy": [610, 370, 670, 430]}],
                K,
                dist,
                T_bc,
                allowed_classes=("can", "pet"),
            )

        # XY selection matches unique target inside grasp zone
        z_est_mm = -25.7 + 105.0
        can_sel = can_locator.select_target_near_xy(
            [{"cls_name": "can", "conf": 0.91, "xyxy": [610, 370, 670, 430]}],
            (400.0, 0.0),
            K,
            dist,
            T_bc,
            z_est_mm=z_est_mm,
            target_cls="can",
        )
        self.assertEqual(can_sel["cls_name"], "can")
        self.assertLess(can_sel["err_mm"], 5.0)

        # Out-of-grasp-zone target rejected
        with self.assertRaises(can_locator.NoTargetFoundError):
            can_locator.select_target_near_xy(
                [{"cls_name": "can", "conf": 0.91, "xyxy": [50, 370, 110, 430]}],
                (50.0, 0.0),
                K,
                dist,
                T_bc,
                z_est_mm=z_est_mm,
                target_cls="can",
            )

        # Two close same-class candidates rejected as ambiguous
        amb_dets = [
            {"cls_name": "can", "conf": 0.91, "xyxy": [610, 370, 670, 430]},
            {"cls_name": "can", "conf": 0.89, "xyxy": [630, 370, 690, 430]},
        ]
        with self.assertRaises(can_locator.AmbiguousTargetError):
            can_locator.select_target_near_xy(
                amb_dets,
                (406.0, 0.0),
                K,
                dist,
                T_bc,
                z_est_mm=z_est_mm,
                target_cls="can",
            )
        with self.assertRaises(can_locator.AmbiguousTargetError):
            can_locator.pick_matching_can(
                amb_dets,
                (406.0, 0.0),
                z_est_mm / 1000.0,
                K,
                dist,
                T_bc,
                target_cls="can",
                require_unique=True,
            )
        # Default require_unique=False preserves legacy matching behavior
        legacy_pick = can_locator.pick_matching_can(
            amb_dets,
            (406.0, 0.0),
            z_est_mm / 1000.0,
            K,
            dist,
            T_bc,
            target_cls="can",
            require_unique=False,
        )
        self.assertIsNotNone(legacy_pick)


if __name__ == "__main__":
    unittest.main()
