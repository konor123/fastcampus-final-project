#!/usr/bin/env python3
"""Offline unit tests for sort_perception.core.physical_prior and planner drag-envelope integration."""
from __future__ import annotations

import json
import sys
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
SRC_PERCEPTION = REPO_ROOT / "src" / "sort_perception"
SRC_MOTION = REPO_ROOT / "src" / "sort_motion"
for p in (SRC_PERCEPTION, SRC_MOTION):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from sort_motion.core.planner import evaluate_k_drag_envelope  # noqa: E402
from sort_perception.core import physical_prior as pp  # noqa: E402


def _geom(
    *,
    w_mm: float,
    l_mm: float,
    solidity: float = 0.96,
    compactness: float = 0.65,
    rectangularity: float = 0.80,
    aspect_ratio: float | None = None,
    width_asym_ratio: float = 1.05,
    wrinkle_density: float | None = 0.25,
    chroma: float | None = 8.0,
    lab_std: float | None = 12.0,
    cap_blob_hint: bool = False,
    area_proj_mm2: float | None = None,
) -> dict:
    ar = aspect_ratio if aspect_ratio is not None else max(l_mm / max(w_mm, 1e-6), 1.0)
    return {
        "mask_geom_valid": True,
        "mask_w_vis_mm": w_mm,
        "mask_major_len_mm": l_mm,
        "mask_area_proj_mm2": area_proj_mm2,
        "mask_solidity": solidity,
        "mask_compactness": compactness,
        "mask_rectangularity": rectangularity,
        "mask_aspect_ratio": ar,
        "mask_width_asym_ratio": width_asym_ratio,
        "mask_wrinkle_density": wrinkle_density,
        "mask_color_chroma_med": chroma,
        "mask_color_lab_std": lab_std,
        "mask_cap_blob_hint": cap_blob_hint,
    }


class TestPhysicalPrior(unittest.TestCase):
    def test_published_aluminum_can_sizes(self) -> None:
        cases = [
            ("250ml_slim", 53.0, 134.0, 9.0, 11.5),
            ("355ml_std", 66.0, 123.0, 11.5, 15.5),
            ("500ml_tall", 66.0, 168.0, 15.0, 19.5),
        ]
        for label, d_mm, l_mm, m_min, m_max in cases:
            with self.subTest(can=label):
                est = pp.estimate_physical_properties(_geom(w_mm=d_mm, l_mm=l_mm, solidity=0.98), cls_name="can")
                self.assertTrue(est["valid"])
                self.assertEqual(est["material_profile"], "can_aluminum_std")
                self.assertEqual(est["mass_model"], "shell")
                self.assertGreaterEqual(est["mass_est_g"], m_min)
                self.assertLessEqual(est["mass_est_g"], m_max)
                self.assertGreaterEqual(est["k_drag_est"], 0.24)
                self.assertLessEqual(est["k_drag_est"], 0.38)
                self.assertLessEqual(est["k_drag_lo"], est["k_drag_est"])
                self.assertLessEqual(est["k_drag_est"], est["k_drag_hi"])

        # Upright can infers nominal height from diameter prior
        upright = pp.estimate_physical_properties(
            _geom(w_mm=66.0, l_mm=70.0, aspect_ratio=1.06, solidity=0.98, compactness=0.86),
            cls_name="can",
        )
        self.assertEqual(upright["height_source"], "prior_upright_can")
        self.assertAlmostEqual(upright["dims_mm"]["H"], 123.0, delta=0.5)
        self.assertGreaterEqual(upright["mass_est_g"], 11.5)
        self.assertLessEqual(upright["mass_est_g"], 15.5)

        # Dented can (lower solidity) keeps mass via compaction factor while reducing convex A_eff / k_drag
        intact = pp.estimate_physical_properties(_geom(w_mm=66.0, l_mm=123.0, solidity=0.98), cls_name="can")
        dented = pp.estimate_physical_properties(_geom(w_mm=66.0, l_mm=123.0, solidity=0.78), cls_name="can")
        self.assertEqual(dented["material_profile"], "can_dented")
        self.assertLess(dented["k_drag_est"], intact["k_drag_est"])

    def test_pet_vision_wide_and_palpation_narrowing(self) -> None:
        g_pet = _geom(w_mm=70.0, l_mm=215.0, solidity=0.93, cap_blob_hint=True)
        vis = pp.estimate_physical_properties(g_pet, cls_name="pet")
        self.assertTrue(vis["valid"])
        self.assertEqual(vis["material_profile"], "pet_unknown_wall")
        self.assertGreater(vis["k_uncertainty_ratio"], 2.5)
        self.assertTrue(vis["needs_palpation_for_throw"])

        # Stiff + uncapped -> thick sports / hot-fill wall (matches Powerade range)
        g_uncapped = _geom(w_mm=70.0, l_mm=215.0, solidity=0.93, cap_blob_hint=False)
        thick = pp.refine_physical_prior_with_palpation(
            vis, g_uncapped, "pet", {"palp_valid": True, "compliance_mm_per_ma": 0.015, "recovery_ratio": 0.2}
        )
        self.assertEqual(thick["material_profile"], "pet_thick_sports")
        self.assertGreaterEqual(thick["mass_est_g"], 22.0)
        self.assertLessEqual(thick["mass_est_g"], 34.0)
        self.assertGreaterEqual(thick["k_drag_est"], 0.19)
        self.assertLessEqual(thick["k_drag_est"], 0.30)
        self.assertGreater(thick["k_uncertainty_reduction"], 1.5)

        # Soft + low recovery -> thin water bottle
        thin = pp.refine_physical_prior_with_palpation(
            vis, _geom(w_mm=65.0, l_mm=205.0, solidity=0.93), "pet",
            {"palp_valid": True, "compliance_mm_per_ma": 0.18, "recovery_ratio": 0.25},
        )
        self.assertEqual(thin["material_profile"], "pet_thin_water")
        self.assertGreaterEqual(thin["mass_est_g"], 8.0)
        self.assertLessEqual(thin["mass_est_g"], 12.0)
        self.assertGreaterEqual(thin["k_drag_est"], 0.45)
        self.assertLessEqual(thin["k_drag_est"], 0.75)

        # Stiff + cap hint + high recovery -> sealed air-spring (not misclassified as thick wall)
        sealed = pp.refine_physical_prior_with_palpation(
            vis, g_pet, "pet", {"palp_valid": True, "compliance_mm_per_ma": 0.015, "recovery_ratio": 0.90}
        )
        self.assertEqual(sealed["material_profile"], "pet_sealed_air_spring")
        self.assertLess(sealed["mass_est_g"], thick["mass_est_g"])

        # Label-only transparent PET mask recovery via w_touch_mm
        g_label = _geom(w_mm=28.0, l_mm=205.0, solidity=0.95)
        rec = pp.estimate_physical_properties(
            g_label, cls_name="pet", palpation={"palp_valid": True, "w_touch_mm": 66.0, "compliance_mm_per_ma": 0.08, "recovery_ratio": 0.30}
        )
        self.assertFalse(rec["w_vis_valid"])
        self.assertAlmostEqual(rec["dims_mm"]["D"], 66.0, delta=0.1)

    def test_other_visual_subtypes_and_palpation_refinement(self) -> None:
        g_paper = _geom(w_mm=72.0, l_mm=80.0, solidity=0.79, rectangularity=0.68, wrinkle_density=0.65, chroma=5.0)
        g_sponge = _geom(w_mm=65.0, l_mm=100.0, solidity=0.96, rectangularity=0.91, wrinkle_density=0.18, chroma=42.0, lab_std=9.0)
        g_cup = _geom(w_mm=65.0, l_mm=92.0, solidity=0.95, rectangularity=0.78, aspect_ratio=1.42, width_asym_ratio=1.28, wrinkle_density=0.20)
        g_box = _geom(w_mm=80.0, l_mm=100.0, solidity=0.97, rectangularity=0.92, wrinkle_density=0.55, chroma=10.0, lab_std=22.0)

        self.assertEqual(pp.classify_other_visual_subtype(g_paper)[0], "other_crumpled_paper")
        self.assertEqual(pp.classify_other_visual_subtype(g_sponge)[0], "other_pu_sponge")
        self.assertEqual(pp.classify_other_visual_subtype(g_cup)[0], "other_paper_cup")
        self.assertEqual(pp.classify_other_visual_subtype(g_box)[0], "other_folded_box")

        # Palpation locks PU sponge
        sp_ref = pp.estimate_physical_properties(
            g_sponge, cls_name="other", palpation={"palp_valid": True, "compliance_mm_per_ma": 0.20, "recovery_ratio": 0.90}
        )
        self.assertEqual(sp_ref["material_profile"], "other_pu_sponge")
        self.assertGreaterEqual(sp_ref["mass_est_g"], 4.0)
        self.assertLessEqual(sp_ref["mass_est_g"], 9.0)
        self.assertGreater(sp_ref["k_drag_est"], 0.45)

        # Crumpled paper bulk density decreases monotonically with compliance
        p_tight = pp.estimate_physical_properties(
            g_paper, cls_name="other", palpation={"palp_valid": True, "compliance_mm_per_ma": 0.02, "recovery_ratio": 0.20}
        )
        p_loose = pp.estimate_physical_properties(
            g_paper, cls_name="other", palpation={"palp_valid": True, "compliance_mm_per_ma": 0.14, "recovery_ratio": 0.20}
        )
        self.assertGreater(p_tight["bulk_density_g_cm3"], p_loose["bulk_density_g_cm3"])
        self.assertLess(p_tight["k_drag_est"], p_loose["k_drag_est"])

    def test_throw_envelope_integration_with_sort_motion(self) -> None:
        g_bin = (0.0, 1.35, 0.38)

        # Vision-only 500 mL PET has wide [k_lo, k_hi] -> large spread, needs palpation
        g_pet_vis = _geom(w_mm=66.0, l_mm=210.0, solidity=0.94, cap_blob_hint=True)
        pet_vis = pp.estimate_physical_properties(g_pet_vis, cls_name="pet")
        env_pet_vis = evaluate_k_drag_envelope(
            g_bin, pet_vis["k_drag_est"], pet_vis["k_drag_lo"], pet_vis["k_drag_hi"], profile="long"
        )
        self.assertTrue(env_pet_vis["feasible"])
        self.assertFalse(env_pet_vis["within_bin_envelope"])
        self.assertTrue(env_pet_vis["needs_palpation_narrowing"])

        # Palpation-refined thick 600 mL PET passes envelope
        pet_thick = pp.estimate_physical_properties(
            _geom(w_mm=70.0, l_mm=215.0, solidity=0.94, cap_blob_hint=False),
            cls_name="pet",
            palpation={"palp_valid": True, "compliance_mm_per_ma": 0.015, "recovery_ratio": 0.2},
        )
        env_pet_thick = evaluate_k_drag_envelope(
            g_bin, pet_thick["k_drag_est"], pet_thick["k_drag_lo"], pet_thick["k_drag_hi"], profile="long"
        )
        self.assertTrue(env_pet_thick["feasible"])
        self.assertTrue(env_pet_thick["within_bin_envelope"])

        # Intact 355 mL aluminum can passes envelope
        can_est = pp.estimate_physical_properties(_geom(w_mm=66.0, l_mm=123.0, solidity=0.98), cls_name="can")
        env_can = evaluate_k_drag_envelope(
            g_bin, can_est["k_drag_est"], can_est["k_drag_lo"], can_est["k_drag_hi"], profile="long"
        )
        self.assertTrue(env_can["feasible"])
        self.assertTrue(env_can["within_bin_envelope"])

        # High-drag dry PU sponge fails bin envelope at long range
        sp_est = pp.estimate_physical_properties(
            _geom(w_mm=65.0, l_mm=100.0, solidity=0.96, rectangularity=0.91, wrinkle_density=0.18, chroma=42.0, lab_std=9.0),
            cls_name="other",
            palpation={"palp_valid": True, "compliance_mm_per_ma": 0.20, "recovery_ratio": 0.90},
        )
        env_sp = evaluate_k_drag_envelope(
            g_bin, sp_est["k_drag_est"], sp_est["k_drag_lo"], sp_est["k_drag_hi"], profile="long"
        )
        self.assertFalse(env_sp["within_bin_envelope"])

    def test_invalid_and_json_serializable(self) -> None:
        bad1 = pp.estimate_physical_properties({"mask_geom_valid": False}, cls_name="can")
        self.assertFalse(bad1["valid"])
        bad2 = pp.estimate_physical_properties({"mask_geom_valid": True, "mask_w_vis_mm": None}, cls_name="pet")
        self.assertFalse(bad2["valid"])
        good = pp.estimate_physical_properties(_geom(w_mm=66.0, l_mm=123.0, solidity=0.98), cls_name="can")
        json.dumps(bad1)
        json.dumps(bad2)
        json.dumps(good)

    def test_bayesian_density_posterior_and_palpation_update(self) -> None:
        g_pet_cap = _geom(w_mm=70.0, l_mm=215.0, solidity=0.93, cap_blob_hint=True)
        g_pet_open = _geom(w_mm=70.0, l_mm=215.0, solidity=0.93, cap_blob_hint=False)

        vis_post = pp.estimate_density_posterior(g_pet_cap, cls_name="pet")
        self.assertTrue(vis_post["valid"])
        self.assertFalse(vis_post["has_tactile"])
        self.assertAlmostEqual(sum(v["posterior"] for v in vis_post["regime_posteriors"].values()), 1.0, places=3)
        self.assertAlmostEqual(sum(vis_post["k_quadrature_weights"]), 1.0, places=5)
        self.assertEqual(len(vis_post["k_quadrature_samples"]), 25)
        self.assertLessEqual(vis_post["k_drag"]["lo"], vis_post["k_drag"]["med"])
        self.assertLessEqual(vis_post["k_drag"]["med"], vis_post["k_drag"]["hi"])
        self.assertLessEqual(vis_post["mass_g"]["lo"], vis_post["mass_g"]["med"])
        self.assertLessEqual(vis_post["mass_g"]["med"], vis_post["mass_g"]["hi"])
        self.assertLessEqual(vis_post["bulk_density_kg_m3"]["lo"], vis_post["bulk_density_kg_m3"]["med"])
        self.assertLessEqual(vis_post["bulk_density_kg_m3"]["med"], vis_post["bulk_density_kg_m3"]["hi"])

        # Palpation narrows PET uncertainty and disambiguates thick vs thin vs sealed air-spring
        thick_post = pp.estimate_density_posterior(
            g_pet_open,
            cls_name="pet",
            palpation={"palp_valid": True, "compliance_mm_per_ma": 0.014, "recovery_ratio": None, "is_rigid": True},
        )
        thin_post = pp.estimate_density_posterior(
            g_pet_open,
            cls_name="pet",
            palpation={"palp_valid": True, "compliance_mm_per_ma": 0.175, "recovery_ratio": 0.22, "is_rigid": False},
        )
        sealed_post = pp.estimate_density_posterior(
            g_pet_cap,
            cls_name="pet",
            palpation={"palp_valid": True, "compliance_mm_per_ma": 0.025, "recovery_ratio": 0.90, "is_rigid": False},
        )
        self.assertTrue(thick_post["has_tactile"])
        self.assertEqual(thick_post["map_profile"], "pet_thick_sports")
        self.assertEqual(thin_post["map_profile"], "pet_thin_water")
        self.assertEqual(sealed_post["map_profile"], "pet_sealed_air_spring")
        self.assertLess(thick_post["k_drag"]["uncertainty_ratio"], vis_post["k_drag"]["uncertainty_ratio"])
        self.assertLess(thin_post["k_drag"]["uncertainty_ratio"], vis_post["k_drag"]["uncertainty_ratio"])
        self.assertLess(thick_post["k_drag"]["med"], thin_post["k_drag"]["med"])
        self.assertLess(sealed_post["mass_g"]["med"], thick_post["mass_g"]["med"])

        # Compliance vs density monotonicity for crumpled paper
        g_paper = _geom(w_mm=72.0, l_mm=80.0, solidity=0.79, rectangularity=0.68, wrinkle_density=0.65, chroma=5.0)
        p_stiff = pp.estimate_density_posterior(
            g_paper,
            cls_name="other",
            palpation={"palp_valid": True, "compliance_mm_per_ma": 0.020, "recovery_ratio": 0.20, "is_rigid": False},
        )
        p_soft = pp.estimate_density_posterior(
            g_paper,
            cls_name="other",
            palpation={"palp_valid": True, "compliance_mm_per_ma": 0.140, "recovery_ratio": 0.20, "is_rigid": False},
        )
        self.assertGreater(p_stiff["bulk_density_kg_m3"]["med"], p_soft["bulk_density_kg_m3"]["med"])
        self.assertLess(p_stiff["k_drag"]["med"], p_soft["k_drag"]["med"])

        # Label-only mask recovery via w_touch_mm
        g_label = _geom(w_mm=28.0, l_mm=205.0, solidity=0.95)
        rec_post = pp.estimate_density_posterior(
            g_label,
            cls_name="pet",
            palpation={"palp_valid": True, "w_touch_mm": 66.0, "compliance_mm_per_ma": 0.05, "recovery_ratio": 0.35},
        )
        self.assertFalse(rec_post["w_vis_valid"])

        # Zero compliance / rigid boundary must remain finite and JSON-serializable
        zero_post = pp.estimate_density_posterior(
            _geom(w_mm=66.0, l_mm=123.0, solidity=0.98),
            cls_name="can",
            palpation={"palp_valid": True, "compliance_mm_per_ma": 0.0, "recovery_ratio": None, "is_rigid": True},
        )
        self.assertTrue(zero_post["valid"])
        self.assertEqual(zero_post["map_profile"], "can_aluminum_std")
        est_with_post = pp.estimate_physical_properties(_geom(w_mm=66.0, l_mm=123.0, solidity=0.98), cls_name="can")
        self.assertIn("density_posterior", est_with_post)
        json.dumps(zero_post)
        json.dumps(est_with_post)
        json.dumps(vis_post)
        json.dumps(sealed_post)


if __name__ == "__main__":
    unittest.main()
