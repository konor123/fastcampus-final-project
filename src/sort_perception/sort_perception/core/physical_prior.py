"""Published material/container priors linking 2D/3D geometry and palpation to throwing drag."""
from __future__ import annotations

import math
from typing import Any

from sort_perception.core.mask_geometry import check_w_vis_validity

RHO_AIR_KGM3 = 1.225
PALPATION_RIGID_COMPLIANCE_MM_PER_MA = 0.025
PALPATION_SOFT_COMPLIANCE_MM_PER_MA = 0.12
PALPATION_HIGH_RECOVERY = 0.75
PALPATION_LOW_RECOVERY = 0.45

MATERIAL_PRIORS: dict[str, dict[str, Any]] = {
    "can_aluminum_std": {
        "mass_model": "shell",
        "geometry_model": "cylinder",
        "sigma_g_m2": (350.0, 405.0, 465.0),
        "cd": (0.68, 0.80, 0.95),
    },
    "can_dented": {
        "mass_model": "shell",
        "geometry_model": "cylinder",
        "sigma_g_m2": (350.0, 405.0, 465.0),
        "cd": (0.70, 0.82, 0.98),
    },
    "pet_thin_water": {
        "mass_model": "shell",
        "geometry_model": "cylinder",
        "sigma_g_m2": (180.0, 215.0, 255.0),
        "cd": (0.70, 0.82, 0.95),
    },
    "pet_csd_medium": {
        "mass_model": "shell",
        "geometry_model": "cylinder",
        "sigma_g_m2": (385.0, 445.0, 505.0),
        "cd": (0.70, 0.82, 0.95),
    },
    "pet_thick_sports": {
        "mass_model": "shell",
        "geometry_model": "cylinder",
        "sigma_g_m2": (450.0, 540.0, 640.0),
        "cd": (0.68, 0.80, 0.92),
    },
    "pet_unknown_wall": {
        "mass_model": "shell",
        "geometry_model": "cylinder",
        "sigma_g_m2": (185.0, 400.0, 620.0),
        "cd": (0.68, 0.82, 0.95),
    },
    "pet_crushed": {
        "mass_model": "shell",
        "geometry_model": "cylinder",
        "sigma_g_m2": (190.0, 320.0, 480.0),
        "cd": (0.70, 0.85, 0.98),
    },
    "other_paper_cup": {
        "mass_model": "shell",
        "geometry_model": "frustum",
        "sigma_g_m2": (260.0, 360.0, 480.0),
        "cd": (0.78, 0.90, 1.05),
    },
    "other_folded_box": {
        "mass_model": "shell",
        "geometry_model": "box",
        "sigma_g_m2": (350.0, 650.0, 1150.0),
        "cd": (0.80, 0.95, 1.10),
    },
    "other_crumpled_paper": {
        "mass_model": "bulk",
        "geometry_model": "ellipsoid",
        "rho_bulk_kg_m3": (40.0, 95.0, 200.0),
        "cd": (0.45, 0.55, 0.65),
    },
    "other_pu_sponge": {
        "mass_model": "bulk",
        "geometry_model": "box",
        "rho_bulk_kg_m3": (16.0, 24.0, 38.0),
        "cd": (0.82, 0.95, 1.08),
    },
    "other_general_unknown": {
        "mass_model": "bulk",
        "geometry_model": "ellipsoid",
        "rho_bulk_kg_m3": (24.0, 80.0, 190.0),
        "cd": (0.50, 0.75, 1.00),
    },
}


def _finite_float(val: Any) -> float | None:
    if val is None:
        return None
    try:
        out = float(val)
    except (TypeError, ValueError):
        return None
    return out if math.isfinite(out) else None


def _clip(val: float, lo: float, hi: float) -> float:
    return float(max(lo, min(hi, val)))


def _ellipse_perimeter(semi_a: float, semi_b: float) -> float:
    a = max(semi_a, 1e-9)
    b = max(semi_b, 1e-9)
    return math.pi * (3.0 * (a + b) - math.sqrt(max((3.0 * a + b) * (a + 3.0 * b), 0.0)))


def _ellipsoid_surface_area(a: float, b: float, c: float) -> float:
    p = 1.6075
    ab = (a * b) ** p
    ac = (a * c) ** p
    bc = (b * c) ** p
    return 4.0 * math.pi * (((ab + ac + bc) / 3.0) ** (1.0 / p))


def _invalid_estimate(reason: str, *, cls_name: str = "") -> dict[str, Any]:
    return {
        "valid": False,
        "reason": reason,
        "cls_name": cls_name,
        "stage": "invalid",
        "material_profile": None,
        "visual_subtype": None,
        "subtype_confidence": "low",
        "subtype_cues": [],
        "mass_model": None,
        "geometry_model": None,
        "w_vis_valid": False,
        "volume_cm3": None,
        "surface_area_cm2": None,
        "shell_area_cm2": None,
        "a_eff_m2": None,
        "a_min_m2": None,
        "a_max_m2": None,
        "dims_mm": None,
        "height_source": None,
        "mass_lo_g": None,
        "mass_est_g": None,
        "mass_hi_g": None,
        "bulk_density_g_cm3": None,
        "areal_density_g_m2": None,
        "k_drag_lo": None,
        "k_drag_est": None,
        "k_drag_hi": None,
        "k_uncertainty_ratio": None,
        "needs_palpation_for_throw": True,
        "density_posterior": None,
    }


def classify_other_visual_subtype(geom: dict[str, Any]) -> tuple[str, str, list[str]]:
    """Classify general-waste (`other`) into a visual material archetype with low/medium confidence."""
    sol = _finite_float(geom.get("mask_solidity"))
    rect = _finite_float(geom.get("mask_rectangularity"))
    comp = _finite_float(geom.get("mask_compactness"))
    ar = _finite_float(geom.get("mask_aspect_ratio"))
    asym = _finite_float(geom.get("mask_width_asym_ratio"))
    wr = _finite_float(geom.get("mask_wrinkle_density"))
    chroma = _finite_float(geom.get("mask_color_chroma_med"))
    lab_std = _finite_float(geom.get("mask_color_lab_std"))
    w_mm = _finite_float(geom.get("mask_w_vis_mm"))

    if sol is None:
        return "other_general_unknown", "low", ["missing_solidity"]

    cues: list[str] = []

    crumple_hits = 0
    if sol < 0.85:
        crumple_hits += 1
        cues.append("low_solidity")
    if rect is not None and rect < 0.76 and sol < 0.92 and (wr is None or wr >= 0.40):
        crumple_hits += 1
        cues.append("irregular_outline")
    if ar is not None and ar < 1.45 and rect is not None and rect < 0.78 and wr is not None and wr >= 0.50:
        crumple_hits += 1
        cues.append("compact_wrinkled")
    if crumple_hits > 0:
        return "other_crumpled_paper", ("medium" if crumple_hits >= 2 else "low"), cues

    if (
        sol >= 0.90
        and rect is not None
        and rect >= 0.82
        and wr is not None
        and wr < 0.32
        and (lab_std is None or lab_std < 18.0)
        and (chroma is not None and chroma >= 14.0)
    ):
        return "other_pu_sponge", "medium", ["rectangular", "smooth_uniform", "chromatic"]

    tapered_cup = (
        sol >= 0.88
        and asym is not None
        and asym >= 1.12
        and ar is not None
        and 1.15 <= ar <= 2.10
        and (rect is None or rect < 0.86)
    )
    upright_cup = (
        sol >= 0.93
        and comp is not None
        and comp >= 0.82
        and ar is not None
        and ar < 1.20
        and (w_mm is None or 55.0 <= w_mm <= 95.0)
    )
    if tapered_cup:
        return "other_paper_cup", "medium", ["tapered_side_profile"]
    if upright_cup:
        return "other_paper_cup", "low", ["circular_cup_opening"]

    if sol >= 0.88 and rect is not None and rect >= 0.82:
        conf = "medium" if rect >= 0.86 else "low"
        return "other_folded_box", conf, ["rectangular_box"]

    return "other_general_unknown", "low", ["ambiguous_geometry"]


def estimate_3d_geometry(
    geom: dict[str, Any],
    cls_name: str,
    *,
    geometry_model: str = "cylinder",
    height_mm: float | None = None,
    w_touch_mm: float | None = None,
) -> dict[str, Any]:
    """Lift 2D/metric mask dimensions and optional stereo height into 3D V, S, and projected areas."""
    w_vis_mm = _finite_float(geom.get("mask_w_vis_mm"))
    major_len_mm = _finite_float(geom.get("mask_major_len_mm"))
    area_proj_mm2 = _finite_float(geom.get("mask_area_proj_mm2"))
    solidity = _clip(_finite_float(geom.get("mask_solidity")) or 0.95, 0.25, 1.0)
    aspect_ratio = max(_finite_float(geom.get("mask_aspect_ratio")) or 1.0, 1.0)
    cls = str(cls_name or "").strip().lower()

    w_vis_valid, _ = check_w_vis_validity(w_vis_mm, w_touch_mm)
    w_touch = _finite_float(w_touch_mm)

    if w_vis_valid and w_vis_mm is not None and w_vis_mm > 0.0:
        d_mm = float(w_vis_mm)
        l_mm = max(float(major_len_mm), d_mm) if (major_len_mm is not None and major_len_mm > 0.0) else d_mm * aspect_ratio
    elif w_touch is not None and w_touch > 5.0:
        d_mm = float(w_touch)
        l_mm = max(float(major_len_mm), d_mm) if (major_len_mm is not None and major_len_mm > 0.0) else d_mm * aspect_ratio
    else:
        return {"valid": False, "w_vis_valid": False}

    h_in = _finite_float(height_mm)
    if h_in is not None and 10.0 <= h_in <= 260.0:
        h_mm = float(h_in)
        height_source = "measured"
    elif geometry_model == "cylinder" and cls == "can" and aspect_ratio < 1.25:
        h_mm = 130.0 if d_mm < 58.0 else 123.0
        height_source = "prior_upright_can"
    elif geometry_model == "cylinder" and cls == "pet" and aspect_ratio < 1.25:
        h_mm = 190.0
        height_source = "prior_upright_pet"
    elif geometry_model == "cylinder":
        h_mm = d_mm * _clip(solidity, 0.55, 1.0)
        height_source = "inferred_cylinder_diam"
    elif geometry_model == "frustum":
        if aspect_ratio < 1.20:
            h_mm = 90.0
        else:
            h_mm = 0.90 * d_mm
        height_source = "inferred_cup"
    elif geometry_model == "box":
        h_mm = _clip(0.55 * d_mm, 20.0, 80.0)
        height_source = "inferred_prism_ratio"
    else:
        h_mm = max(20.0, 0.85 * d_mm)
        height_source = "inferred_ellipsoid"

    d_m = d_mm / 1000.0
    l_m = l_mm / 1000.0
    h_m = h_mm / 1000.0
    upright = aspect_ratio < 1.25 and h_m > 1.1 * d_m

    if geometry_model in ("cylinder", "frustum"):
        if upright:
            v_m3 = 0.25 * math.pi * d_m * d_m * h_m
            s_convex_m2 = math.pi * d_m * h_m + 0.5 * math.pi * d_m * d_m
            a_min_m2 = 0.25 * math.pi * d_m * d_m
            a_max_m2 = d_m * h_m
        else:
            perim = _ellipse_perimeter(0.5 * d_m, 0.5 * h_m)
            v_m3 = 0.25 * math.pi * d_m * h_m * l_m
            s_convex_m2 = perim * l_m + 0.5 * math.pi * d_m * h_m
            a_min_m2 = 0.25 * math.pi * d_m * h_m
            a_max_m2 = max(d_m * l_m, h_m * l_m)

        if cls == "pet":
            v_m3 *= 0.88
            s_convex_m2 *= 0.92

        compaction = (1.0 / max(solidity, 0.65)) if solidity < 0.88 else 1.0
        if geometry_model == "frustum":
            s_open = max(s_convex_m2 - 0.25 * math.pi * d_m * d_m, 0.5 * s_convex_m2)
            s_shell_m2 = s_open * compaction
        else:
            s_shell_m2 = s_convex_m2 * compaction
    elif geometry_model == "box":
        v_raw = d_m * l_m * h_m
        if area_proj_mm2 is not None and area_proj_mm2 > 0.0:
            v_m3 = min(v_raw, (area_proj_mm2 * 1e-6) * h_m * 1.15)
        else:
            v_m3 = v_raw
        s_convex_m2 = 2.0 * (d_m * l_m + d_m * h_m + l_m * h_m)
        s_shell_m2 = 1.35 * s_convex_m2
        faces = (d_m * h_m, d_m * l_m, l_m * h_m)
        a_min_m2 = min(faces)
        a_max_m2 = max(faces)
    else:
        a, b, c = 0.5 * l_m, 0.5 * d_m, 0.5 * h_m
        v_m3 = (4.0 / 3.0) * math.pi * a * b * c
        s_convex_m2 = _ellipsoid_surface_area(a, b, c)
        s_shell_m2 = s_convex_m2
        a_min_m2 = math.pi * min(a * b, a * c, b * c)
        a_max_m2 = math.pi * max(a * b, a * c, b * c)

    a_eff_m2 = s_convex_m2 / 4.0
    a_min_m2 = max(min(a_min_m2, a_eff_m2), 1e-9)
    a_max_m2 = max(a_max_m2, a_eff_m2)

    return {
        "valid": True,
        "w_vis_valid": w_vis_valid,
        "geometry_model": geometry_model,
        "dims_mm": {"D": round(d_mm, 2), "L": round(l_mm, 2), "H": round(h_mm, 2)},
        "height_source": height_source,
        "volume_m3": v_m3,
        "s_convex_m2": s_convex_m2,
        "s_shell_m2": s_shell_m2,
        "a_eff_m2": a_eff_m2,
        "a_min_m2": a_min_m2,
        "a_max_m2": a_max_m2,
    }


def _select_vision_profile(geom: dict[str, Any], cls: str) -> tuple[str, str | None, str, list[str]]:
    sol = _finite_float(geom.get("mask_solidity")) or 1.0
    if cls == "can":
        if sol < 0.85:
            return "can_dented", "can_dented", "medium", ["low_solidity"]
        return "can_aluminum_std", "can_aluminum_std", "medium", ["intact_can_outline"]
    if cls == "pet":
        if sol < 0.85:
            return "pet_crushed", "pet_crushed", "low", ["low_solidity"]
        cues = ["cap_blob_hint"] if geom.get("mask_cap_blob_hint") else ["no_cap_hint"]
        return "pet_unknown_wall", "pet_unknown_wall", "low", cues
    if cls in ("other", "general"):
        subtype, conf, cues = classify_other_visual_subtype(geom)
        return subtype, subtype, conf, cues
    return "other_general_unknown", "other_general_unknown", "low", ["unknown_class"]


def _apply_palpation_override(
    cls: str,
    geom: dict[str, Any],
    base_profile: str,
    visual_subtype: str | None,
    dims_mm: dict[str, float],
    palpation: dict[str, Any],
) -> tuple[str, str, str, tuple[float, float, float], tuple[float, float, float], str]:
    c_val = _finite_float(palpation.get("compliance_mm_per_ma"))
    rho_val = _finite_float(palpation.get("recovery_ratio"))
    cap_hint = bool(geom.get("mask_cap_blob_hint", False))
    rect = _finite_float(geom.get("mask_rectangularity"))
    spec = MATERIAL_PRIORS[base_profile]

    if c_val is None or c_val < 0.0:
        prop = spec["sigma_g_m2"] if spec["mass_model"] == "shell" else spec["rho_bulk_kg_m3"]
        return base_profile, spec["mass_model"], spec["geometry_model"], prop, spec["cd"], "vision_only"

    if cls == "pet":
        if c_val <= PALPATION_RIGID_COMPLIANCE_MM_PER_MA:
            if cap_hint and rho_val is not None and rho_val >= PALPATION_HIGH_RECOVERY:
                return (
                    "pet_sealed_air_spring",
                    "shell",
                    "cylinder",
                    (215.0, 340.0, 480.0),
                    (0.70, 0.82, 0.95),
                    "palpation_refined",
                )
            if dims_mm["D"] >= 67.0 or dims_mm["L"] >= 205.0:
                return (
                    "pet_thick_sports",
                    "shell",
                    "cylinder",
                    (385.0, 500.0, 620.0),
                    (0.68, 0.80, 0.92),
                    "palpation_refined",
                )
            return (
                "pet_csd_medium",
                "shell",
                "cylinder",
                (385.0, 500.0, 620.0),
                (0.70, 0.82, 0.95),
                "palpation_refined",
            )
        if c_val >= PALPATION_SOFT_COMPLIANCE_MM_PER_MA and (rho_val is None or rho_val < PALPATION_LOW_RECOVERY):
            return (
                "pet_thin_water",
                "shell",
                "cylinder",
                (180.0, 215.0, 260.0),
                (0.70, 0.82, 0.95),
                "palpation_refined",
            )
        if rho_val is not None and rho_val >= PALPATION_HIGH_RECOVERY:
            return (
                "pet_sealed_air_spring",
                "shell",
                "cylinder",
                (210.0, 330.0, 460.0),
                (0.70, 0.82, 0.95),
                "palpation_refined",
            )
        return (
            "pet_csd_medium",
            "shell",
            "cylinder",
            (300.0, 400.0, 500.0),
            (0.70, 0.82, 0.95),
            "palpation_refined",
        )

    if cls == "can":
        if c_val <= PALPATION_RIGID_COMPLIANCE_MM_PER_MA:
            return (
                "can_aluminum_std",
                "shell",
                "cylinder",
                (360.0, 405.0, 455.0),
                (0.68, 0.80, 0.95),
                "palpation_refined",
            )
        if c_val > PALPATION_SOFT_COMPLIANCE_MM_PER_MA and rho_val is not None and rho_val < PALPATION_LOW_RECOVERY:
            sp = MATERIAL_PRIORS["can_dented"]
            return "can_dented", "shell", "cylinder", sp["sigma_g_m2"], sp["cd"], "palpation_refined"
        return base_profile, spec["mass_model"], spec["geometry_model"], spec["sigma_g_m2"], spec["cd"], "palpation_refined"

    if cls in ("other", "general"):
        if c_val >= PALPATION_SOFT_COMPLIANCE_MM_PER_MA and rho_val is not None and rho_val >= PALPATION_HIGH_RECOVERY:
            return (
                "other_pu_sponge",
                "bulk",
                "box",
                (16.0, 24.0, 36.0),
                (0.82, 0.95, 1.08),
                "palpation_refined",
            )
        if c_val <= PALPATION_RIGID_COMPLIANCE_MM_PER_MA:
            if visual_subtype == "other_folded_box" or (rect is not None and rect >= 0.82):
                return (
                    "other_folded_box",
                    "shell",
                    "box",
                    (450.0, 750.0, 1150.0),
                    (0.80, 0.95, 1.10),
                    "palpation_refined",
                )
            return (
                "other_crumpled_paper",
                "bulk",
                "ellipsoid",
                (110.0, 165.0, 230.0),
                (0.45, 0.55, 0.65),
                "palpation_refined",
            )
        if rho_val is None or rho_val < PALPATION_LOW_RECOVERY:
            if visual_subtype == "other_paper_cup":
                if c_val >= 0.07:
                    sigma = (260.0, 330.0, 420.0)
                else:
                    sigma = (320.0, 400.0, 480.0)
                return (
                    "other_paper_cup",
                    "shell",
                    "frustum",
                    sigma,
                    (0.78, 0.90, 1.05),
                    "palpation_refined",
                )
            t = _clip((c_val - 0.025) / (0.14 - 0.025), 0.0, 1.0)
            rho_nom = 160.0 * (1.0 - t) + 48.0 * t
            rho_lo = max(35.0, 0.72 * rho_nom)
            rho_hi = min(240.0, 1.32 * rho_nom)
            return (
                "other_crumpled_paper",
                "bulk",
                "ellipsoid",
                (rho_lo, rho_nom, rho_hi),
                (0.45, 0.55, 0.65),
                "palpation_refined",
            )

    prop = spec["sigma_g_m2"] if spec["mass_model"] == "shell" else spec["rho_bulk_kg_m3"]
    return base_profile, spec["mass_model"], spec["geometry_model"], prop, spec["cd"], "palpation_refined"


def estimate_physical_properties(
    geom: dict[str, Any],
    cls_name: str | None = None,
    *,
    height_mm: float | None = None,
    palpation: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Estimate 3D size, mass/density interval, and quadratic-drag parameter k_drag [lo, nom, hi]."""
    cls = str(cls_name or "").strip().lower()
    if not geom or not geom.get("mask_geom_valid"):
        return _invalid_estimate("invalid_mask_geometry", cls_name=cls)

    profile_key, visual_subtype, subtype_conf, subtype_cues = _select_vision_profile(geom, cls)
    spec = MATERIAL_PRIORS[profile_key]
    mass_model = spec["mass_model"]
    geom_model = spec["geometry_model"]
    prop_range: tuple[float, float, float] = (
        spec["sigma_g_m2"] if mass_model == "shell" else spec["rho_bulk_kg_m3"]
    )
    cd_range: tuple[float, float, float] = spec["cd"]
    stage = "vision_only"

    w_touch_mm = None
    palp_valid = bool(palpation and palpation.get("palp_valid", True))
    if palp_valid and palpation is not None:
        w_touch_mm = _finite_float(palpation.get("w_touch_mm"))

    g3d_init = estimate_3d_geometry(
        geom,
        cls,
        geometry_model=geom_model,
        height_mm=height_mm,
        w_touch_mm=w_touch_mm,
    )
    if not g3d_init.get("valid"):
        return _invalid_estimate("missing_metric_width", cls_name=cls)

    if palp_valid and palpation is not None:
        profile_key, mass_model, geom_model, prop_range, cd_range, stage = _apply_palpation_override(
            cls,
            geom,
            profile_key,
            visual_subtype,
            g3d_init["dims_mm"],
            palpation,
        )

    if geom_model != g3d_init["geometry_model"]:
        g3d = estimate_3d_geometry(
            geom,
            cls,
            geometry_model=geom_model,
            height_mm=height_mm,
            w_touch_mm=w_touch_mm,
        )
    else:
        g3d = g3d_init

    prop_lo, prop_nom, prop_hi = prop_range
    if stage == "vision_only" and cls in ("other", "general") and profile_key != "other_general_unknown":
        if subtype_conf == "medium":
            prop_lo *= 0.85
            prop_hi *= 1.15
        else:
            prop_lo *= 0.80
            prop_hi *= 1.30

    v_m3 = float(g3d["volume_m3"])
    s_convex_m2 = float(g3d["s_convex_m2"])
    s_shell_m2 = float(g3d["s_shell_m2"])
    a_eff_m2 = float(g3d["a_eff_m2"])
    a_min_m2 = float(g3d["a_min_m2"])
    a_max_m2 = float(g3d["a_max_m2"])

    if mass_model == "shell":
        mass_lo_g = prop_lo * s_shell_m2
        mass_est_g = prop_nom * s_shell_m2
        mass_hi_g = prop_hi * s_shell_m2
        areal_density_g_m2: float | None = round(float(prop_nom), 1)
    else:
        mass_lo_g = prop_lo * v_m3 * 1000.0
        mass_est_g = prop_nom * v_m3 * 1000.0
        mass_hi_g = prop_hi * v_m3 * 1000.0
        areal_density_g_m2 = None

    mass_lo_g = max(mass_lo_g, 0.5)
    mass_est_g = max(mass_est_g, mass_lo_g)
    mass_hi_g = max(mass_hi_g, mass_est_g)

    vol_cm3 = v_m3 * 1e6
    bulk_density_g_cm3 = mass_est_g / max(vol_cm3, 1e-6)

    cd_lo, cd_nom, cd_hi = cd_range
    a_lo_eff = max(a_min_m2, 0.85 * a_eff_m2)
    a_hi_eff = min(a_max_m2, 1.15 * a_eff_m2)

    k_est = 0.5 * RHO_AIR_KGM3 * cd_nom * a_eff_m2 / (mass_est_g / 1000.0)
    k_lo = 0.5 * RHO_AIR_KGM3 * cd_lo * a_lo_eff / (mass_hi_g / 1000.0)
    k_hi = 0.5 * RHO_AIR_KGM3 * cd_hi * a_hi_eff / (mass_lo_g / 1000.0)
    k_lo = min(k_lo, k_est)
    k_hi = max(k_hi, k_est)
    k_unc_ratio = round(k_hi / max(k_lo, 1e-6), 3)

    needs_palp = bool(stage == "vision_only" and (k_unc_ratio > 1.85 or cls in ("pet", "other", "general")))

    return {
        "valid": True,
        "reason": "ok",
        "cls_name": cls,
        "stage": stage,
        "material_profile": profile_key,
        "visual_subtype": visual_subtype,
        "subtype_confidence": subtype_conf,
        "subtype_cues": subtype_cues,
        "mass_model": mass_model,
        "geometry_model": geom_model,
        "w_vis_valid": bool(g3d["w_vis_valid"]),
        "volume_cm3": round(vol_cm3, 1),
        "surface_area_cm2": round(s_convex_m2 * 1e4, 1),
        "shell_area_cm2": round(s_shell_m2 * 1e4, 1),
        "a_eff_m2": round(a_eff_m2, 6),
        "a_min_m2": round(a_min_m2, 6),
        "a_max_m2": round(a_max_m2, 6),
        "dims_mm": g3d["dims_mm"],
        "height_source": g3d["height_source"],
        "mass_lo_g": round(mass_lo_g, 2),
        "mass_est_g": round(mass_est_g, 2),
        "mass_hi_g": round(mass_hi_g, 2),
        "bulk_density_g_cm3": round(bulk_density_g_cm3, 4),
        "areal_density_g_m2": areal_density_g_m2,
        "k_drag_lo": round(k_lo, 4),
        "k_drag_est": round(k_est, 4),
        "k_drag_hi": round(k_hi, 4),
        "k_uncertainty_ratio": k_unc_ratio,
        "needs_palpation_for_throw": needs_palp,
        "density_posterior": estimate_density_posterior(
            geom,
            cls_name=cls,
            height_mm=height_mm,
            palpation=palpation,
        ),
    }


def refine_physical_prior_with_palpation(
    vision_est: dict[str, Any] | None,
    geom: dict[str, Any],
    cls_name: str | None,
    palpation: dict[str, Any],
    *,
    height_mm: float | None = None,
) -> dict[str, Any]:
    """Refine a vision-only physical estimate using gripper palpation measurements."""
    refined = estimate_physical_properties(
        geom,
        cls_name=cls_name,
        height_mm=height_mm,
        palpation=palpation,
    )
    if (
        vision_est
        and vision_est.get("valid")
        and refined.get("valid")
        and _finite_float(vision_est.get("k_uncertainty_ratio")) is not None
        and _finite_float(refined.get("k_uncertainty_ratio")) is not None
    ):
        refined["k_uncertainty_reduction"] = round(
            float(vision_est["k_uncertainty_ratio"]) / max(float(refined["k_uncertainty_ratio"]), 1e-6),
            2,
        )
    return refined


# Initial engineering likelihood parameters pending Step 2 tactile kit calibration.
_Z_95 = 1.6448536269514722

BAYESIAN_REGIME_SPECS: dict[str, dict[str, Any]] = {
    "can_aluminum_std": {
        "mass_model": "shell",
        "geometry_model": "cylinder",
        "prop_range": (350.0, 405.0, 465.0),
        "cd": (0.68, 0.80, 0.95),
        "c0_mm_per_ma": 0.012,
        "beta_density": 1.0,
        "tau_ln_c": 0.50,
        "rho_rec_mean": 0.35,
        "rho_rec_std": 0.25,
    },
    "can_dented": {
        "mass_model": "shell",
        "geometry_model": "cylinder",
        "prop_range": (350.0, 405.0, 465.0),
        "cd": (0.70, 0.82, 0.98),
        "c0_mm_per_ma": 0.025,
        "beta_density": 1.0,
        "tau_ln_c": 0.55,
        "rho_rec_mean": 0.25,
        "rho_rec_std": 0.20,
    },
    "pet_thin_water": {
        "mass_model": "shell",
        "geometry_model": "cylinder",
        "prop_range": (180.0, 215.0, 255.0),
        "cd": (0.70, 0.82, 0.95),
        "c0_mm_per_ma": 0.160,
        "beta_density": 1.5,
        "tau_ln_c": 0.45,
        "rho_rec_mean": 0.25,
        "rho_rec_std": 0.18,
    },
    "pet_csd_medium": {
        "mass_model": "shell",
        "geometry_model": "cylinder",
        "prop_range": (385.0, 445.0, 505.0),
        "cd": (0.70, 0.82, 0.95),
        "c0_mm_per_ma": 0.045,
        "beta_density": 1.5,
        "tau_ln_c": 0.45,
        "rho_rec_mean": 0.45,
        "rho_rec_std": 0.20,
    },
    "pet_thick_sports": {
        "mass_model": "shell",
        "geometry_model": "cylinder",
        "prop_range": (450.0, 540.0, 640.0),
        "cd": (0.68, 0.80, 0.92),
        "c0_mm_per_ma": 0.015,
        "beta_density": 1.5,
        "tau_ln_c": 0.45,
        "rho_rec_mean": 0.30,
        "rho_rec_std": 0.25,
    },
    "pet_sealed_air_spring": {
        "mass_model": "shell",
        "geometry_model": "cylinder",
        "prop_range": (210.0, 330.0, 460.0),
        "cd": (0.70, 0.82, 0.95),
        "c0_mm_per_ma": 0.030,
        "beta_density": 0.35,
        "tau_ln_c": 0.55,
        "rho_rec_mean": 0.88,
        "rho_rec_std": 0.12,
    },
    "pet_crushed": {
        "mass_model": "shell",
        "geometry_model": "cylinder",
        "prop_range": (190.0, 320.0, 480.0),
        "cd": (0.70, 0.85, 0.98),
        "c0_mm_per_ma": 0.080,
        "beta_density": 1.4,
        "tau_ln_c": 0.50,
        "rho_rec_mean": 0.35,
        "rho_rec_std": 0.20,
    },
    "other_paper_cup": {
        "mass_model": "shell",
        "geometry_model": "frustum",
        "prop_range": (260.0, 360.0, 480.0),
        "cd": (0.78, 0.90, 1.05),
        "c0_mm_per_ma": 0.065,
        "beta_density": 1.4,
        "tau_ln_c": 0.45,
        "rho_rec_mean": 0.30,
        "rho_rec_std": 0.18,
    },
    "other_folded_box": {
        "mass_model": "shell",
        "geometry_model": "box",
        "prop_range": (350.0, 650.0, 1150.0),
        "cd": (0.80, 0.95, 1.10),
        "c0_mm_per_ma": 0.018,
        "beta_density": 1.3,
        "tau_ln_c": 0.50,
        "rho_rec_mean": 0.30,
        "rho_rec_std": 0.20,
    },
    "other_crumpled_paper": {
        "mass_model": "bulk",
        "geometry_model": "ellipsoid",
        "prop_range": (40.0, 95.0, 200.0),
        "cd": (0.45, 0.55, 0.65),
        "c0_mm_per_ma": 0.060,
        "beta_density": 1.6,
        "tau_ln_c": 0.35,
        "rho_rec_mean": 0.25,
        "rho_rec_std": 0.18,
    },
    "other_pu_sponge": {
        "mass_model": "bulk",
        "geometry_model": "box",
        "prop_range": (16.0, 24.0, 38.0),
        "cd": (0.82, 0.95, 1.08),
        "c0_mm_per_ma": 0.200,
        "beta_density": 1.2,
        "tau_ln_c": 0.40,
        "rho_rec_mean": 0.90,
        "rho_rec_std": 0.10,
    },
    "other_general_unknown": {
        "mass_model": "bulk",
        "geometry_model": "ellipsoid",
        "prop_range": (24.0, 80.0, 190.0),
        "cd": (0.50, 0.75, 1.00),
        "c0_mm_per_ma": 0.070,
        "beta_density": 1.2,
        "tau_ln_c": 0.70,
        "rho_rec_mean": 0.45,
        "rho_rec_std": 0.30,
    },
}


def _norm_cdf(x: float) -> float:
    return 0.5 * (1.0 + math.erf(float(x) / math.sqrt(2.0)))


def _log_norm_pdf(x: float, mu: float, sigma: float) -> float:
    s = max(float(sigma), 1e-9)
    z = (float(x) - float(mu)) / s
    return -0.5 * math.log(2.0 * math.pi) - math.log(s) - 0.5 * z * z


def _mixture_lognormal_quantiles(
    weights: list[float],
    mus: list[float],
    sigmas: list[float],
    probs: tuple[float, ...],
) -> list[float]:
    if not weights:
        return [0.0 for _ in probs]
    lo_x = min(m - 8.0 * max(s, 1e-6) for m, s in zip(mus, sigmas))
    hi_x = max(m + 8.0 * max(s, 1e-6) for m, s in zip(mus, sigmas))
    out: list[float] = []
    for p in probs:
        target = _clip(float(p), 1e-9, 1.0 - 1e-9)
        lo, hi = lo_x, hi_x
        for _ in range(55):
            mid = 0.5 * (lo + hi)
            cdf = 0.0
            for w_i, m_i, s_i in zip(weights, mus, sigmas):
                cdf += w_i * _norm_cdf((mid - m_i) / max(s_i, 1e-9))
            if cdf < target:
                lo = mid
            else:
                hi = mid
        out.append(math.exp(_clip(0.5 * (lo + hi), -30.0, 30.0)))
    return out


def _mixture_lognormal_moments(
    weights: list[float],
    mus: list[float],
    sigmas: list[float],
) -> tuple[float, float]:
    if not weights:
        return 0.0, 0.0
    m1 = 0.0
    m2 = 0.0
    for w_i, mu_i, s_i in zip(weights, mus, sigmas):
        s2 = max(s_i, 1e-9) ** 2
        m1 += w_i * math.exp(_clip(mu_i + 0.5 * s2, -30.0, 30.0))
        m2 += w_i * math.exp(_clip(2.0 * mu_i + 2.0 * s2, -60.0, 60.0))
    var = max(0.0, m2 - m1 * m1)
    return m1, math.sqrt(var)


def _mixture_lognormal_quadrature(
    weights: list[float],
    mus: list[float],
    sigmas: list[float],
    n_points: int = 25,
) -> tuple[list[float], list[float]]:
    n = max(1, int(n_points))
    probs = tuple((j + 0.5) / n for j in range(n))
    samples = _mixture_lognormal_quantiles(weights, mus, sigmas, probs)
    w_q = [1.0 / n for _ in range(n)]
    return samples, w_q


def _normalize_weights(raw: dict[str, float]) -> dict[str, float]:
    total = sum(max(0.0, float(v)) for v in raw.values())
    if total <= 0.0:
        return {"other_general_unknown": 1.0}
    return {k: max(0.0, float(v)) / total for k, v in raw.items() if float(v) > 0.0}


def _vision_regime_prior_weights(
    geom: dict[str, Any],
    cls: str,
    dims_mm: dict[str, float],
) -> dict[str, float]:
    sol = _finite_float(geom.get("mask_solidity"))
    if sol is None:
        sol = 1.0
    cap_hint = bool(geom.get("mask_cap_blob_hint", False))
    d_mm = float(dims_mm.get("D", 0.0))
    l_mm = float(dims_mm.get("L", 0.0))

    if cls == "can":
        if sol < 0.85:
            return {"can_dented": 0.80, "can_aluminum_std": 0.20}
        return {"can_aluminum_std": 0.90, "can_dented": 0.10}

    if cls == "pet":
        if sol < 0.85:
            return {"pet_crushed": 0.70, "pet_thin_water": 0.20, "pet_csd_medium": 0.10}
        if cap_hint:
            raw = {
                "pet_thin_water": 0.25,
                "pet_csd_medium": 0.28,
                "pet_thick_sports": 0.17,
                "pet_sealed_air_spring": 0.30,
            }
        else:
            raw = {
                "pet_thin_water": 0.34,
                "pet_csd_medium": 0.34,
                "pet_thick_sports": 0.30,
                "pet_sealed_air_spring": 0.02,
            }
        if d_mm >= 67.0 or l_mm >= 205.0:
            raw["pet_thick_sports"] *= 1.35
        return _normalize_weights(raw)

    if cls in ("other", "general"):
        subtype, conf, _ = classify_other_visual_subtype(geom)
        core = (
            "other_crumpled_paper",
            "other_pu_sponge",
            "other_paper_cup",
            "other_folded_box",
        )
        if subtype == "other_general_unknown":
            return _normalize_weights({k: 0.22 for k in core} | {"other_general_unknown": 0.12})
        primary_w = 0.60 if conf == "medium" else 0.45
        rem = 1.0 - primary_w
        others = [k for k in core if k != subtype]
        raw = {subtype: primary_w}
        for k in others:
            raw[k] = rem / len(others)
        return _normalize_weights(raw)

    return {"other_general_unknown": 1.0}


def estimate_density_posterior(
    geom: dict[str, Any],
    cls_name: str | None = None,
    *,
    height_mm: float | None = None,
    palpation: dict[str, Any] | None = None,
    credible_level: float = 0.90,
    n_quadrature: int = 25,
) -> dict[str, Any]:
    """Compute continuous Bayesian dual-density (shell sigma / bulk rho) mixture posterior."""
    cls = str(cls_name or "").strip().lower()
    if not geom or not geom.get("mask_geom_valid"):
        return {"valid": False, "reason": "invalid_mask_geometry", "cls_name": cls}

    cred = _clip(float(credible_level), 0.50, 0.99)
    alpha_tail = 0.5 * (1.0 - cred)
    q_probs = (alpha_tail, 0.5, 1.0 - alpha_tail)

    palp_valid = bool(palpation and palpation.get("palp_valid", True))
    w_touch_mm = _finite_float(palpation.get("w_touch_mm")) if (palp_valid and palpation is not None) else None

    _, base_prof_geom = None, "cylinder"
    if cls in ("other", "general"):
        st_init, _, _ = classify_other_visual_subtype(geom)
        base_prof_geom = BAYESIAN_REGIME_SPECS[st_init]["geometry_model"]
    g3d_init = estimate_3d_geometry(
        geom,
        cls,
        geometry_model=base_prof_geom,
        height_mm=height_mm,
        w_touch_mm=w_touch_mm,
    )
    if not g3d_init.get("valid"):
        return {"valid": False, "reason": "missing_metric_width", "cls_name": cls}

    prior_weights = _vision_regime_prior_weights(geom, cls, g3d_init["dims_mm"])

    c_obs: float | None = None
    rho_obs: float | None = None
    is_rigid_obs = False
    if palp_valid and palpation is not None:
        c_raw = _finite_float(palpation.get("compliance_mm_per_ma"))
        if c_raw is not None and c_raw >= 0.0:
            c_obs = float(c_raw)
        is_rigid_obs = bool(palpation.get("is_rigid", False))
        rho_raw = _finite_float(palpation.get("recovery_ratio"))
        if (not is_rigid_obs) and rho_raw is not None:
            rho_obs = _clip(float(rho_raw), 0.0, 1.0)

    has_tactile = c_obs is not None or rho_obs is not None
    y_c = math.log(max(c_obs, 0.005)) if c_obs is not None else None

    entries: list[dict[str, Any]] = []
    for reg_key, pi_z in prior_weights.items():
        if pi_z <= 0.0:
            continue
        spec = BAYESIAN_REGIME_SPECS[reg_key]
        mass_model = spec["mass_model"]
        geom_model = spec["geometry_model"]
        g3d_z = estimate_3d_geometry(
            geom,
            cls,
            geometry_model=geom_model,
            height_mm=height_mm,
            w_touch_mm=w_touch_mm,
        )
        if not g3d_z.get("valid"):
            continue

        prop_lo, prop_nom, prop_hi = spec["prop_range"]
        mu0 = math.log(max(float(prop_nom), 1e-6))
        s0 = max((math.log(max(float(prop_hi), 1e-6)) - math.log(max(float(prop_lo), 1e-6))) / (2.0 * _Z_95), 1e-4)

        ln_c0 = math.log(max(float(spec["c0_mm_per_ma"]), 1e-6))
        beta = float(spec["beta_density"])
        tau_c = max(float(spec["tau_ln_c"]), 1e-4)

        log_lik = 0.0
        if y_c is not None:
            prec = (1.0 / (s0 * s0)) + ((beta * beta) / (tau_c * tau_c))
            s_post = 1.0 / math.sqrt(prec)
            mu_post = mu0 - (s_post * s_post) * (beta / (tau_c * tau_c)) * (y_c - ln_c0)
            marg_std = math.sqrt(tau_c * tau_c + (beta * beta) * (s0 * s0))
            log_lik += _log_norm_pdf(y_c, ln_c0, marg_std)
        else:
            mu_post = mu0
            s_post = s0

        if rho_obs is not None:
            log_lik += _log_norm_pdf(rho_obs, float(spec["rho_rec_mean"]), float(spec["rho_rec_std"]))

        v_m3 = max(float(g3d_z["volume_m3"]), 1e-9)
        s_shell_m2 = max(float(g3d_z["s_shell_m2"]), 1e-9)
        a_eff_m2 = max(float(g3d_z["a_eff_m2"]), 1e-9)
        a_min_m2 = max(float(g3d_z["a_min_m2"]), 1e-9)
        a_max_m2 = max(float(g3d_z["a_max_m2"]), a_eff_m2)

        if mass_model == "shell":
            mu_ln_m_g = mu_post + math.log(s_shell_m2)
            mu_ln_rho_eq = mu_ln_m_g - math.log(1000.0 * v_m3)
            k_geom = (RHO_AIR_KGM3 * a_eff_m2) / (2.0 * 1e-3 * s_shell_m2)
        else:
            mu_ln_m_g = mu_post + math.log(1000.0 * v_m3)
            mu_ln_rho_eq = mu_post
            k_geom = (RHO_AIR_KGM3 * a_eff_m2) / (2.0 * v_m3)

        cd_lo, cd_nom, cd_hi = spec["cd"]
        mu_ln_cd = math.log(max(float(cd_nom), 1e-6))
        s_ln_cd = max((math.log(max(float(cd_hi), 1e-6)) - math.log(max(float(cd_lo), 1e-6))) / (2.0 * _Z_95), 1e-4)

        eta_lo = max(a_min_m2 / a_eff_m2, 0.85)
        eta_hi = min(a_max_m2 / a_eff_m2, 1.15)
        if eta_hi < eta_lo:
            eta_lo = eta_hi = 1.0
        mu_ln_eta = 0.5 * (math.log(eta_lo) + math.log(eta_hi))
        s_ln_eta = max((math.log(eta_hi) - math.log(eta_lo)) / (2.0 * _Z_95), 1e-4)

        mu_ln_k = math.log(max(k_geom, 1e-9)) + mu_ln_cd + mu_ln_eta - mu_post
        s_ln_k = math.sqrt(s_post * s_post + s_ln_cd * s_ln_cd + s_ln_eta * s_ln_eta)

        entries.append(
            {
                "regime": reg_key,
                "mass_model": mass_model,
                "geometry_model": geom_model,
                "prior_weight": float(pi_z),
                "log_unnorm": math.log(max(float(pi_z), 1e-18)) + log_lik,
                "log_lik": float(log_lik),
                "mu_post": float(mu_post),
                "s_post": float(s_post),
                "mu_ln_m_g": float(mu_ln_m_g),
                "mu_ln_rho_eq": float(mu_ln_rho_eq),
                "mu_ln_k": float(mu_ln_k),
                "s_ln_k": float(s_ln_k),
            }
        )

    if not entries:
        return {"valid": False, "reason": "no_valid_regimes", "cls_name": cls}

    max_lu = max(e["log_unnorm"] for e in entries)
    exps = [math.exp(_clip(e["log_unnorm"] - max_lu, -700.0, 0.0)) for e in entries]
    z_sum = sum(exps)
    weights = [v / z_sum for v in exps]
    for e, w_i in zip(entries, weights):
        e["post_weight"] = float(w_i)

    map_entry = max(entries, key=lambda e: e["post_weight"])
    entropy = -sum(w_i * math.log(max(w_i, 1e-18)) for w_i in weights if w_i > 0.0)

    k_mus = [e["mu_ln_k"] for e in entries]
    k_sigmas = [e["s_ln_k"] for e in entries]
    k_lo, k_med, k_hi = _mixture_lognormal_quantiles(weights, k_mus, k_sigmas, q_probs)
    k_mean, k_std = _mixture_lognormal_moments(weights, k_mus, k_sigmas)
    k_samples, k_weights = _mixture_lognormal_quadrature(weights, k_mus, k_sigmas, n_points=n_quadrature)

    m_mus = [e["mu_ln_m_g"] for e in entries]
    m_sigmas = [e["s_post"] for e in entries]
    m_lo, m_med, m_hi = _mixture_lognormal_quantiles(weights, m_mus, m_sigmas, q_probs)
    m_mean, m_std = _mixture_lognormal_moments(weights, m_mus, m_sigmas)

    r_mus = [e["mu_ln_rho_eq"] for e in entries]
    r_sigmas = [e["s_post"] for e in entries]
    r_lo, r_med, r_hi = _mixture_lognormal_quantiles(weights, r_mus, r_sigmas, q_probs)
    r_mean, r_std = _mixture_lognormal_moments(weights, r_mus, r_sigmas)

    areal_summary: dict[str, float] | None = None
    shell_entries = [e for e in entries if e["mass_model"] == "shell"]
    if map_entry["mass_model"] == "shell" and shell_entries:
        sw_sum = sum(e["post_weight"] for e in shell_entries)
        sw = [e["post_weight"] / max(sw_sum, 1e-12) for e in shell_entries]
        s_mus = [e["mu_post"] for e in shell_entries]
        s_sigmas = [e["s_post"] for e in shell_entries]
        a_lo, a_med, a_hi = _mixture_lognormal_quantiles(sw, s_mus, s_sigmas, q_probs)
        a_mean, a_std = _mixture_lognormal_moments(sw, s_mus, s_sigmas)
        areal_summary = {
            "lo": round(a_lo, 2),
            "med": round(a_med, 2),
            "hi": round(a_hi, 2),
            "mean": round(a_mean, 2),
            "std": round(a_std, 2),
        }

    regime_posteriors = {
        e["regime"]: {
            "prior": round(e["prior_weight"], 4),
            "posterior": round(e["post_weight"], 4),
            "mass_model": e["mass_model"],
            "prop_med": round(math.exp(_clip(e["mu_post"], -30.0, 30.0)), 2),
            "prop_ln_std": round(e["s_post"], 4),
            "k_med": round(math.exp(_clip(e["mu_ln_k"], -30.0, 30.0)), 4),
        }
        for e in sorted(entries, key=lambda item: item["post_weight"], reverse=True)
    }

    return {
        "valid": True,
        "reason": "ok",
        "cls_name": cls,
        "stage": "vision_plus_tactile" if has_tactile else "vision_only",
        "credible_level": round(cred, 3),
        "map_profile": map_entry["regime"],
        "map_mass_model": map_entry["mass_model"],
        "map_geometry_model": map_entry["geometry_model"],
        "w_vis_valid": bool(g3d_init["w_vis_valid"]),
        "entropy_nats": round(entropy, 4),
        "has_tactile": has_tactile,
        "tactile_used": {
            "compliance_mm_per_ma": round(c_obs, 5) if c_obs is not None else None,
            "recovery_ratio": round(rho_obs, 4) if rho_obs is not None else None,
            "is_rigid": is_rigid_obs,
        },
        "mass_g": {
            "lo": round(m_lo, 2),
            "med": round(m_med, 2),
            "hi": round(m_hi, 2),
            "mean": round(m_mean, 2),
            "std": round(m_std, 2),
        },
        "bulk_density_kg_m3": {
            "lo": round(r_lo, 2),
            "med": round(r_med, 2),
            "hi": round(r_hi, 2),
            "mean": round(r_mean, 2),
            "std": round(r_std, 2),
        },
        "areal_density_g_m2": areal_summary,
        "k_drag": {
            "lo": round(k_lo, 4),
            "med": round(k_med, 4),
            "hi": round(k_hi, 4),
            "mean": round(k_mean, 4),
            "std": round(k_std, 4),
            "uncertainty_ratio": round(k_hi / max(k_lo, 1e-6), 3),
        },
        "k_quadrature_samples": [round(float(x), 5) for x in k_samples],
        "k_quadrature_weights": [round(float(w), 6) for w in k_weights],
        "regime_posteriors": regime_posteriors,
    }
