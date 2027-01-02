#!/usr/bin/env python3
"""Offline end-to-end tests for sort_task.core.palpation."""
from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
for _p in (
    str(REPO_ROOT / "src" / "sort_motion"),
    str(REPO_ROOT / "src" / "sort_perception"),
    str(REPO_ROOT / "src" / "sort_task"),
):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from sort_task.core import palpation  # noqa: E402


def _geom(
    *,
    w_mm: float,
    l_mm: float,
    solidity: float = 0.96,
    compactness: float = 0.65,
    rectangularity: float = 0.80,
    width_asym_ratio: float = 1.05,
    wrinkle_density: float = 0.25,
    chroma: float = 8.0,
    lab_std: float = 12.0,
    cap_blob_hint: bool = False,
    j6_mode_hint: str = "keep",
) -> dict:
    return {
        "mask_geom_valid": True,
        "mask_w_vis_mm": w_mm,
        "mask_major_len_mm": l_mm,
        "mask_solidity": solidity,
        "mask_compactness": compactness,
        "mask_rectangularity": rectangularity,
        "mask_aspect_ratio": max(l_mm / max(w_mm, 1e-6), 1.0),
        "mask_width_asym_ratio": width_asym_ratio,
        "mask_wrinkle_density": wrinkle_density,
        "mask_color_chroma_med": chroma,
        "mask_color_lab_std": lab_std,
        "mask_cap_blob_hint": cap_blob_hint,
        "mask_j6_mode_hint": j6_mode_hint,
    }


class TestPalpationOrchestrator(unittest.TestCase):
    def test_end_to_end_archetypes(self) -> None:
        g_bin = (0.0, 1.35, 0.38)

        # Rigid aluminum can passes without palpation
        can_res = palpation.plan_vision_tactile_throw(
            g_bin, _geom(w_mm=66.0, l_mm=123.0, solidity=0.98), "can", profile="long"
        )
        self.assertEqual(can_res["archetype"]["archetype"], "RIGID_CAN")
        self.assertEqual(can_res["action"], "THROW")
        json.dumps(can_res)

        # Vision-only PET triggers PALPATE_REQUIRED
        g_pet_cap = _geom(w_mm=70.0, l_mm=215.0, solidity=0.93, cap_blob_hint=True)
        pet_vis = palpation.plan_vision_tactile_throw(g_bin, g_pet_cap, "pet", profile="long")
        self.assertEqual(pet_vis["action"], "PALPATE_REQUIRED")

        # Palpated thick uncapped PET -> RIGID_PET, narrower uncertainty, J6 +90
        g_pet_open = _geom(w_mm=70.0, l_mm=215.0, solidity=0.93, cap_blob_hint=False)
        pet_thick = palpation.plan_vision_tactile_throw(
            g_bin,
            g_pet_open,
            "pet",
            raw_palpation={"p1": 252, "p2": 255, "p3": 253, "i1_ma": 100, "i2_ma": 150, "cur2_ma": 148, "p_cap": 510, "p_lift": 254},
            profile="long",
        )
        self.assertEqual(pet_thick["archetype"]["archetype"], "RIGID_PET")
        self.assertEqual(pet_thick["gripper_params"]["j6_deg_override"], 90.0)
        self.assertLess(
            pet_thick["density_posterior"]["k_drag"]["uncertainty_ratio"],
            pet_vis["density_posterior"]["k_drag"]["uncertainty_ratio"],
        )

        # Sealed thin PET with high elastic recovery -> PET_SEALED_AIR_SPRING
        pet_sealed = palpation.plan_vision_tactile_throw(
            g_bin,
            g_pet_cap,
            "pet",
            raw_palpation={"p1": 252, "p2": 261, "p3": 253, "i1_ma": 100, "i2_ma": 150, "cur2_ma": 149, "p_cap": 510, "p_lift": 254},
            profile="long",
        )
        self.assertEqual(pet_sealed["archetype"]["archetype"], "PET_SEALED_AIR_SPRING")
        self.assertEqual(pet_sealed["gripper_params"]["hold_current_ma"], 200)

        # Thin uncapped PET -> PET_THIN_PLASTIC
        pet_thin = palpation.plan_vision_tactile_throw(
            g_bin,
            g_pet_open,
            "pet",
            raw_palpation={"p1": 286, "p2": 348, "p3": 338, "i1_ma": 100, "i2_ma": 150, "cur2_ma": 149, "p_cap": 550, "p_lift": 340},
            profile="long",
        )
        self.assertEqual(pet_thin["archetype"]["archetype"], "PET_THIN_PLASTIC")
        self.assertEqual(pet_thin["gripper_params"]["hold_current_ma"], 150)

        # Tight vs loose crumpled paper
        g_paper = _geom(w_mm=72.0, l_mm=80.0, solidity=0.79, rectangularity=0.68, wrinkle_density=0.65, chroma=5.0)
        paper_tight = palpation.plan_vision_tactile_throw(
            g_bin,
            g_paper,
            "other",
            raw_palpation={"p1": 238, "p2": 245, "p3": 244, "i1_ma": 100, "i2_ma": 150, "cur2_ma": 149, "p_cap": 500, "p_lift": 245},
            profile="long",
        )
        paper_loose = palpation.plan_vision_tactile_throw(
            g_bin,
            g_paper,
            "other",
            raw_palpation={"p1": 238, "p2": 286, "p3": 278, "i1_ma": 100, "i2_ma": 150, "cur2_ma": 149, "p_cap": 500, "p_lift": 280},
            profile="long",
        )
        self.assertEqual(paper_tight["archetype"]["archetype"], "CRUMPLED_PAPER")
        self.assertLess(
            paper_tight["density_posterior"]["k_drag"]["med"],
            paper_loose["density_posterior"]["k_drag"]["med"],
        )

        # High-drag dry PU sponge -> HOLD at long range
        g_sponge = _geom(w_mm=65.0, l_mm=100.0, solidity=0.96, rectangularity=0.91, wrinkle_density=0.18, chroma=42.0, lab_std=9.0)
        sponge = palpation.plan_vision_tactile_throw(
            g_bin,
            g_sponge,
            "other",
            raw_palpation={"p1": 286, "p2": 360, "p3": 292, "i1_ma": 100, "i2_ma": 150, "cur2_ma": 149, "p_cap": 550, "p_lift": 294},
            profile="long",
        )
        self.assertEqual(sponge["archetype"]["archetype"], "ELASTIC_SPONGE")
        self.assertEqual(sponge["action"], "HOLD")

    def test_tactile_fault_guards_and_label_only_recovery(self) -> None:
        g_bin = (0.0, 1.35, 0.38)
        g_pet = _geom(w_mm=70.0, l_mm=215.0, solidity=0.93, cap_blob_hint=True)

        sat = palpation.plan_vision_tactile_throw(
            g_bin,
            g_pet,
            "pet",
            raw_palpation={"p1": 250, "p2": 510, "p3": 400, "i1_ma": 100, "i2_ma": 150, "cur2_ma": 149, "p_cap": 510},
            profile="long",
        )
        self.assertEqual(sat["archetype"]["archetype"], "AMBIGUOUS")
        self.assertEqual(sat["action"], "HOLD")
        self.assertIn("PALPATION_INVALID", sat["reason"])

        slip = palpation.plan_vision_tactile_throw(
            g_bin,
            g_pet,
            "pet",
            raw_palpation={"p1": 280, "p2": 320, "p3": 240, "i1_ma": 100, "i2_ma": 150, "cur2_ma": 149, "p_cap": 540},
            profile="long",
        )
        self.assertEqual(slip["archetype"]["archetype"], "AMBIGUOUS")
        self.assertEqual(slip["action"], "HOLD")

        # Label-only transparent PET mask (w_vis=28 mm, w_touch=66 mm)
        g_label = _geom(w_mm=28.0, l_mm=205.0, solidity=0.95)
        rec = palpation.plan_vision_tactile_throw(
            g_bin,
            g_label,
            "pet",
            raw_palpation={"p1": 280, "p2": 300, "p3": 282, "i1_ma": 100, "i2_ma": 150, "cur2_ma": 149, "p_cap": 540, "p_lift": 284},
            profile="long",
        )
        self.assertFalse(rec["density_posterior"]["w_vis_valid"])
        json.dumps(rec)


if __name__ == "__main__":
    unittest.main()
