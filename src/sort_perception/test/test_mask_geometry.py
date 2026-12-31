#!/usr/bin/env python3
"""Offline unit tests for sort_perception.core.mask_geometry."""
from __future__ import annotations

import json
import math
import sys
import unittest
from pathlib import Path

import cv2
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[3]
SRC_PERCEPTION = REPO_ROOT / "src" / "sort_perception"
if str(SRC_PERCEPTION) not in sys.path:
    sys.path.insert(0, str(SRC_PERCEPTION))

from sort_perception.core import mask_geometry as mg  # noqa: E402


def _make_rotated_rect_mask(h: int, w: int, center: tuple[float, float], size: tuple[float, float], angle_deg: float) -> np.ndarray:
    mask = np.zeros((h, w), dtype=np.uint8)
    box = cv2.boxPoints((center, size, angle_deg)).astype(np.int32)
    cv2.fillPoly(mask, [box], 1)
    return mask > 0


def _make_bottle_mask_and_img(top_wide: bool = True) -> tuple[np.ndarray, np.ndarray]:
    h, w = 800, 1280
    mask = np.zeros((h, w), dtype=np.uint8)
    img = np.full((h, w, 3), (180, 182, 185), dtype=np.uint8)

    # Bottle spans y in [220, 580], x centered at 640
    if top_wide:
        # Wide shoulder at TOP (smaller y), tapered base at BOTTOM (larger y), cap at TOP
        pts = np.array(
            [
                [622, 220], [658, 220],
                [662, 265], [696, 290], [696, 380],
                [676, 510], [670, 580], [610, 580],
                [604, 510], [584, 380], [584, 290],
                [618, 265],
            ],
            dtype=np.int32,
        )
        cap_box = (618, 218, 662, 268)
    else:
        pts = np.array(
            [
                [610, 220], [670, 220],
                [676, 290], [696, 420], [696, 510],
                [662, 535], [658, 580], [622, 580],
                [618, 535], [584, 510], [584, 420],
                [604, 290],
            ],
            dtype=np.int32,
        )
        cap_box = (618, 532, 662, 582)

    cv2.fillPoly(mask, [pts], 1)
    cv2.fillPoly(img, [pts], (195, 198, 200))
    cv2.rectangle(img, (cap_box[0], cap_box[1]), (cap_box[2], cap_box[3]), (20, 25, 175), -1)
    return mask > 0, img


class TestMaskGeometry(unittest.TestCase):
    def test_circular_upright_can(self) -> None:
        mask = np.zeros((800, 1280), dtype=np.uint8)
        cv2.circle(mask, (640, 400), 65, 1, -1)
        # Printed texture on an intact circular can must not misclassify as dented
        rng = np.random.default_rng(11)
        printed = np.full((800, 1280, 3), 120, dtype=np.uint8)
        printed[335:465, 575:705] = rng.integers(20, 240, size=(130, 130, 3), dtype=np.uint8)
        geom = mg.analyze_mask_geometry(mask > 0, color_bgr=printed, cls_name="can")
        self.assertTrue(geom["mask_geom_valid"])
        self.assertGreater(geom["mask_solidity"], 0.96)
        self.assertGreater(geom["mask_compactness"], 0.80)
        self.assertGreater(geom["mask_wrinkle_density"], mg.WRINKLE_HIGH_THRESH)
        self.assertFalse(geom["mask_yaw_informative"])
        self.assertEqual(geom["mask_j6_mode_hint"], "keep")
        self.assertAlmostEqual(geom["mask_w_vis_px"], 130.0, delta=4.0)
        self.assertEqual(geom["mask_visual_prior"]["candidate"], "RIGID_CAN_CANDIDATE")

    def test_rotated_cylinder_and_metric_projection(self) -> None:
        K = np.array([[645.0, 0.0, 640.0], [0.0, 645.0, 400.0], [0.0, 0.0, 1.0]], dtype=np.float64)
        dist = np.zeros(5, dtype=np.float64)
        T_bc = np.eye(4, dtype=np.float64)
        T_bc[:3, :3] = np.diag([1.0, -1.0, -1.0])
        T_bc[:3, 3] = [0.40, 0.10, 0.50]

        for angle_deg in (35.0, -50.0):
            mask = _make_rotated_rect_mask(800, 1280, (640.0, 400.0), (80.0, 240.0), angle_deg)
            geom = mg.analyze_mask_geometry(
                mask, cls_name="pet", K=K, dist=dist, T_base_cam=T_bc, z_plane_mm=0.0
            )
            self.assertTrue(geom["mask_geom_valid"])
            self.assertTrue(geom["mask_yaw_informative"])
            self.assertAlmostEqual(geom["mask_w_vis_px"], 80.0, delta=3.0)
            expected_mm = 80.0 * 0.50 / 645.0 * 1000.0
            self.assertAlmostEqual(geom["mask_w_vis_mm"], expected_mm, delta=3.0)
            expected_area_mm2 = (80.0 * 240.0) * (0.50 / 645.0) ** 2 * 1e6
            self.assertAlmostEqual(geom["mask_area_proj_mm2"], expected_area_mm2, delta=expected_area_mm2 * 0.08)
            self.assertIsNotNone(geom["mask_yaw_rad"])
            self.assertIsNotNone(geom["mask_grasp_base_xy_mm"])
            # Short axis angle matches image rectangle short axis modulo pi
            exp_img_rad = math.radians(angle_deg)
            diff = abs((geom["mask_yaw_img_rad"] - exp_img_rad + 0.5 * math.pi) % math.pi - 0.5 * math.pi)
            self.assertLess(math.degrees(diff), 4.0)
            json.dumps(geom)

    def test_asymmetric_bottle_j6_and_cap_hint(self) -> None:
        m_top, img_top = _make_bottle_mask_and_img(top_wide=True)
        g_top = mg.analyze_mask_geometry(m_top, color_bgr=img_top, cls_name="pet")
        self.assertTrue(g_top["mask_geom_valid"])
        self.assertEqual(g_top["mask_j6_mode_hint"], "neg90")
        self.assertEqual(g_top["mask_wide_end"], "top")
        self.assertTrue(g_top["mask_cap_blob_hint"])
        self.assertEqual(g_top["mask_cap_end"], "top")
        self.assertEqual(g_top["mask_visual_prior"]["candidate"], "PET_SEALED_CANDIDATE")
        self.assertGreater(g_top["mask_grasp_uv"][1], 270.0)
        self.assertLess(g_top["mask_grasp_uv"][1], 530.0)

        m_bot, img_bot = _make_bottle_mask_and_img(top_wide=False)
        g_bot = mg.analyze_mask_geometry(m_bot, color_bgr=img_bot, cls_name="pet")
        self.assertEqual(g_bot["mask_j6_mode_hint"], "pos90")
        self.assertEqual(g_bot["mask_wide_end"], "bottom")
        self.assertTrue(g_bot["mask_cap_blob_hint"])
        self.assertEqual(g_bot["mask_cap_end"], "bottom")

        # Non-pet classes suppress cap_blob_hint while retaining diagnostic cap_score.
        for non_pet in ("can", "other"):
            g_np = mg.analyze_mask_geometry(m_top, color_bgr=img_top, cls_name=non_pet)
            self.assertFalse(g_np["mask_cap_blob_hint"])
            self.assertIsNone(g_np["mask_cap_end"])
            self.assertIsNone(g_np["mask_cap_end_uv"])
            self.assertIsNotNone(g_np["mask_cap_score"])

    def test_concave_crushed_uses_dt_waist_inside_mask(self) -> None:
        # C-shaped concave polygon whose bounding-box center lies outside the mask
        mask = np.zeros((800, 1280), dtype=np.uint8)
        pts = np.array(
            [
                [560, 260], [680, 260], [680, 320], [620, 320],
                [620, 480], [680, 480], [680, 540], [560, 540],
            ],
            dtype=np.int32,
        )
        cv2.fillPoly(mask, [pts], 1)
        geom = mg.analyze_mask_geometry(mask > 0, cls_name="pet")
        self.assertTrue(geom["mask_geom_valid"])
        self.assertLess(geom["mask_solidity"], mg.SOLIDITY_CONCAVE_THRESH)
        self.assertEqual(geom["mask_grasp_method"], "dt_waist_hybrid")
        self.assertEqual(geom["mask_visual_prior"]["candidate"], "CRUSHED_PET_CANDIDATE")
        gu, gv = int(round(geom["mask_grasp_uv"][0])), int(round(geom["mask_grasp_uv"][1]))
        self.assertEqual(mask[gv, gu], 1)

    def test_wrinkle_erosion_and_brightness_invariance(self) -> None:
        mask = np.zeros((400, 400), dtype=np.uint8)
        cv2.rectangle(mask, (120, 100), (280, 300), 1, -1)

        smooth = np.full((400, 400, 3), 120, dtype=np.uint8)
        # Put harsh background contrast right outside mask border to verify erosion rejects edge bleed
        smooth[mask == 0] = 250
        wrinkled = smooth.copy()
        rng = np.random.default_rng(7)
        noise = rng.integers(-40, 40, size=(200, 160, 1), dtype=np.int16)
        wrinkled[100:300, 120:280] = np.clip(120 + noise, 0, 255).astype(np.uint8)

        g_sm = mg.analyze_mask_geometry(mask > 0, color_bgr=smooth, cls_name="other")
        g_wr = mg.analyze_mask_geometry(mask > 0, color_bgr=wrinkled, cls_name="other")
        g_dark = mg.analyze_mask_geometry(mask > 0, color_bgr=np.clip(wrinkled * 0.6, 0, 255).astype(np.uint8), cls_name="other")
        g_bright = mg.analyze_mask_geometry(mask > 0, color_bgr=np.clip(wrinkled * 1.4, 0, 255).astype(np.uint8), cls_name="other")

        self.assertLess(g_sm["mask_wrinkle_density"], 0.05)
        self.assertGreater(g_wr["mask_wrinkle_density"], 0.40)
        self.assertAlmostEqual(g_dark["mask_wrinkle_density"], g_wr["mask_wrinkle_density"], delta=0.08)
        self.assertAlmostEqual(g_bright["mask_wrinkle_density"], g_wr["mask_wrinkle_density"], delta=0.08)
        self.assertEqual(g_wr["mask_visual_prior"]["candidate"], "CRUMPLED_OTHER_CANDIDATE")

    def test_w_vis_validity_and_degenerate_inputs(self) -> None:
        self.assertEqual(mg.check_w_vis_validity(65.0, 60.0), (True, 5.0))
        self.assertEqual(mg.check_w_vis_validity(35.0, 62.0), (False, -27.0))
        self.assertEqual(mg.check_w_vis_validity(None, 50.0), (False, None))
        self.assertEqual(mg.check_w_vis_validity(65.0, None), (True, None))

        for bad in (None, np.zeros((10, 10), dtype=bool), np.ones((5, 5), dtype=bool)):
            g = mg.analyze_mask_geometry(bad)
            self.assertFalse(g["mask_geom_valid"])
            self.assertIsNone(g["mask_grasp_uv"])
            json.dumps(g)

        # Stray speckle is ignored in favor of main component
        m_sp = np.zeros((400, 400), dtype=np.uint8)
        cv2.circle(m_sp, (200, 200), 40, 1, -1)
        m_sp[10:25, 10:25] = 1
        g_sp = mg.analyze_mask_geometry(m_sp > 0, cls_name="can")
        self.assertTrue(g_sp["mask_geom_valid"])
        self.assertAlmostEqual(g_sp["mask_grasp_uv"][0], 200.0, delta=3.0)
        self.assertAlmostEqual(g_sp["mask_grasp_uv"][1], 200.0, delta=3.0)

        # Mask with interior hole still returns grasp_uv inside original mask_full
        m_hole = np.zeros((400, 400), dtype=np.uint8)
        cv2.circle(m_hole, (200, 200), 70, 1, -1)
        cv2.circle(m_hole, (200, 200), 30, 0, -1)
        g_hole = mg.analyze_mask_geometry(m_hole > 0, cls_name="other")
        self.assertTrue(g_hole["mask_geom_valid"])
        gu, gv = int(round(g_hole["mask_grasp_uv"][0])), int(round(g_hole["mask_grasp_uv"][1]))
        self.assertEqual(m_hole[gv, gu], 1)


if __name__ == "__main__":
    unittest.main()
