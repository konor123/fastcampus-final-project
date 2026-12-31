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
