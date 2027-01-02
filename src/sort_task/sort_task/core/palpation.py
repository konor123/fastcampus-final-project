"""Vision + active palpation archetype classification and density-aware throw orchestration."""
from __future__ import annotations

from typing import Any, Sequence

from sort_motion.core.gripper_control import compute_palpation_metrics
from sort_motion.core.limits import DEFAULT_TCP_Z_OFFSET_M
from sort_motion.core.planner import plan_density_aware_throw
from sort_perception.core.physical_prior import estimate_density_posterior

# Initial engineering gripper policies per canonical archetype (pending Step 2 bench calibration).
ARCHETYPE_GRIPPER_POLICY: dict[str, dict[str, Any]] = {
    "RIGID_CAN": {
        "hold_current_ma": 300,
        "open_current_ma": 300,
        "pulse_ok_min": 180,
        "pulse_ok_max": 600,
        "tau_rebound_s": 0.0,
        "com_z_extra_m": 0.0224,
    },
    "DENTED_CAN": {
        "hold_current_ma": 260,
        "open_current_ma": 450,
        "pulse_ok_min": 150,
        "pulse_ok_max": 660,
        "tau_rebound_s": 0.004,
        "com_z_extra_m": 0.020,
    },
    "RIGID_PET": {
        "hold_current_ma": 280,
        "open_current_ma": 550,
        "pulse_ok_min": 150,
        "pulse_ok_max": 620,
        "tau_rebound_s": 0.004,
        "com_z_extra_m": 0.022,
    },
    "PET_SEALED_AIR_SPRING": {
        "hold_current_ma": 200,
        "open_current_ma": 550,
        "pulse_ok_min": 150,
        "pulse_ok_max": 620,
        "tau_rebound_s": 0.012,
        "com_z_extra_m": 0.022,
    },
    "PET_THIN_PLASTIC": {
        "hold_current_ma": 150,
        "open_current_ma": 500,
        "pulse_ok_min": 150,
        "pulse_ok_max": 660,
        "tau_rebound_s": 0.006,
        "com_z_extra_m": 0.022,
    },
    "PET_CRUSHED": {
        "hold_current_ma": 180,
        "open_current_ma": 550,
        "pulse_ok_min": 150,
        "pulse_ok_max": 700,
        "tau_rebound_s": 0.006,
        "com_z_extra_m": 0.018,
    },
    "PAPER_CUP": {
        "hold_current_ma": 160,
        "open_current_ma": 500,
        "pulse_ok_min": 120,
        "pulse_ok_max": 660,
        "tau_rebound_s": 0.005,
        "com_z_extra_m": 0.020,
    },
    "FOLDED_BOX": {
        "hold_current_ma": 220,
        "open_current_ma": 500,
        "pulse_ok_min": 120,
        "pulse_ok_max": 680,
        "tau_rebound_s": 0.004,
        "com_z_extra_m": 0.020,
    },
    "CRUMPLED_PAPER": {
        "hold_current_ma": 140,
        "open_current_ma": 500,
        "pulse_ok_min": 150,
        "pulse_ok_max": 700,
        "tau_rebound_s": 0.008,
        "com_z_extra_m": 0.020,
    },
    "ELASTIC_SPONGE": {
        "hold_current_ma": 110,
        "open_current_ma": 450,
        "pulse_ok_min": 120,
        "pulse_ok_max": 680,
        "tau_rebound_s": 0.016,
        "com_z_extra_m": 0.020,
    },
    "AMBIGUOUS": {
        "hold_current_ma": 180,
        "open_current_ma": 500,
        "pulse_ok_min": 150,
        "pulse_ok_max": 660,
        "tau_rebound_s": 0.008,
        "com_z_extra_m": 0.020,
    },
}

_MAP_PROFILE_TO_ARCHETYPE: dict[str, str] = {
    "can_aluminum_std": "RIGID_CAN",
    "can_dented": "DENTED_CAN",
    "pet_thick_sports": "RIGID_PET",
    "pet_csd_medium": "RIGID_PET",
    "pet_sealed_air_spring": "PET_SEALED_AIR_SPRING",
    "pet_thin_water": "PET_THIN_PLASTIC",
    "pet_crushed": "PET_CRUSHED",
    "other_paper_cup": "PAPER_CUP",
    "other_folded_box": "FOLDED_BOX",
    "other_crumpled_paper": "CRUMPLED_PAPER",
    "other_pu_sponge": "ELASTIC_SPONGE",
    "other_general_unknown": "AMBIGUOUS",
}


def classify_tactile_archetype(
    cls_name: str,
    geom: dict[str, Any],
    palp_metrics: dict[str, Any] | None,
    density_posterior: dict[str, Any],
) -> dict[str, Any]:
    """Map vision cues, palpation flags, and Bayesian MAP regime to a canonical archetype."""
    cls = str(cls_name or "").strip().lower()
    cap_hint = bool(geom.get("mask_cap_blob_hint", False))
    flags: list[str] = []

    if palp_metrics is not None and not bool(palp_metrics.get("palp_valid", False)):
        reasons = list(palp_metrics.get("fallback_reasons") or ["invalid_palpation"])
        return {
            "archetype": "AMBIGUOUS",
            "source": "palpation_fallback",
            "fallback_reason": ",".join(reasons),
            "flags": reasons,
            "cap_recovery_mismatch": False,
        }

    if not density_posterior or not density_posterior.get("valid"):
        return {
            "archetype": "AMBIGUOUS",
            "source": "posterior_invalid",
            "fallback_reason": str((density_posterior or {}).get("reason") or "invalid_posterior"),
            "flags": ["invalid_posterior"],
            "cap_recovery_mismatch": False,
        }

    map_profile = str(density_posterior.get("map_profile") or "other_general_unknown")
    cap_mismatch = False
    if palp_metrics is not None:
        is_rigid = bool(palp_metrics.get("is_rigid", False))
        rho_rec = palp_metrics.get("recovery_ratio")
        comp = float(palp_metrics.get("compliance_mm_per_ma") or 0.0)
        if cls == "pet" and cap_hint and (not is_rigid) and rho_rec is not None and float(rho_rec) < 0.35 and comp <= 0.04:
            cap_mismatch = True
            flags.append("cap_recovery_mismatch")
        if is_rigid:
            flags.append("rigid_no_recovery_ratio")
        if cls == "pet" and cap_hint and (not is_rigid) and rho_rec is not None and float(rho_rec) >= 0.70:
            archetype = "PET_SEALED_AIR_SPRING"
        else:
            archetype = _MAP_PROFILE_TO_ARCHETYPE.get(map_profile, "AMBIGUOUS")
        source = "vision_plus_tactile"
    else:
        archetype = _MAP_PROFILE_TO_ARCHETYPE.get(map_profile, "AMBIGUOUS")
        source = "vision_only"

    return {
        "archetype": archetype,
        "map_profile": map_profile,
        "source": source,
        "fallback_reason": None,
        "flags": flags,
        "cap_recovery_mismatch": cap_mismatch,
    }


def select_gripper_control_params(
    archetype: str,
    geom: dict[str, Any],
    palp_metrics: dict[str, Any] | None = None,
    *,
    cls_name: str | None = None,
    profile: str = "long",
) -> dict[str, Any]:
    """Select Mode 5 hold/open currents, pulse window, J6 clearance yaw, and COM Z offset."""
    key = archetype if archetype in ARCHETYPE_GRIPPER_POLICY else "AMBIGUOUS"
    policy = ARCHETYPE_GRIPPER_POLICY[key]
    cls = str(cls_name or "").strip().lower()
    j6_hint = str(geom.get("mask_j6_mode_hint") or "keep")

    if j6_hint == "pos90":
        j6_deg: float | None = 90.0
    elif j6_hint == "neg90":
        j6_deg = -90.0
    elif cls == "pet" or key.startswith("PET_"):
        j6_deg = 90.0
    elif profile == "c45":
        j6_deg = 90.0
    else:
        j6_deg = None

    p_lo = int(policy["pulse_ok_min"])
    p_hi = int(policy["pulse_ok_max"])
    if palp_metrics is not None and palp_metrics.get("p3") is not None:
        p3 = int(palp_metrics["p3"])
        if key in ("PET_CRUSHED", "CRUMPLED_PAPER") and p3 > p_hi:
            p_hi = min(720, p3 + 30)

    return {
        "archetype": key,
        "hold_current_ma": int(policy["hold_current_ma"]),
        "open_current_ma": int(policy["open_current_ma"]),
        "pulse_ok_range": [p_lo, p_hi],
        "tau_rebound_s": float(policy["tau_rebound_s"]),
        "com_z_offset_m": round(DEFAULT_TCP_Z_OFFSET_M + float(policy["com_z_extra_m"]), 4),
        "j6_deg_override": j6_deg,
    }


def plan_vision_tactile_throw(
    g_xyz_m: list[float] | tuple[float, float, float],
    geom: dict[str, Any],
    cls_name: str,
    *,
    height_mm: float | None = None,
    raw_palpation: dict[str, Any] | None = None,
    palpation_metrics: dict[str, Any] | None = None,
    residual_raw: Sequence[float] | None = None,
    bias: Sequence[float] | None = None,
    profile: str = "auto",
    cal_table: Sequence[tuple[float, float]] | None = None,
    drl_lag_s: float = 0.050,
    v_eff: float = 1.0,
    bin_mouth_m: float = 0.250,
    min_in_bin_prob: float = 0.80,
) -> dict[str, Any]:
    """End-to-end decision: vision+tactile Bayesian density -> gripper policy -> throw plan."""
    if raw_palpation is not None and palpation_metrics is None:
        palp = compute_palpation_metrics(
            p1=raw_palpation["p1"],
            p2=raw_palpation["p2"],
            p3=raw_palpation["p3"],
            i1_ma=raw_palpation["i1_ma"],
            i2_ma=raw_palpation["i2_ma"],
            cur1_ma=raw_palpation.get("cur1_ma"),
            cur2_ma=raw_palpation.get("cur2_ma"),
            p_cap=raw_palpation.get("p_cap"),
            p_lift=raw_palpation.get("p_lift"),
            cal_table=cal_table,
        )
    else:
        palp = palpation_metrics

    posterior = estimate_density_posterior(
        geom,
        cls_name=cls_name,
        height_mm=height_mm,
        palpation=palp,
    )
    if not posterior.get("valid"):
        return {
            "action": "HOLD",
            "reason": str(posterior.get("reason") or "INVALID_POSTERIOR"),
            "archetype": {"archetype": "AMBIGUOUS", "source": "invalid", "flags": ["invalid_posterior"]},
            "palpation_metrics": palp,
            "density_posterior": posterior,
            "gripper_params": None,
            "throw_plan": None,
        }

    arch_info = classify_tactile_archetype(cls_name, geom, palp, posterior)
    eff_profile = "long" if profile in ("auto", "long") else "c45"
    grip_params = select_gripper_control_params(
        arch_info["archetype"],
        geom,
        palp_metrics=palp,
        cls_name=cls_name,
        profile=eff_profile,
    )

    k_info = posterior["k_drag"]
    obj_width_mm = (
        float(palp["w_touch_mm"])
        if (palp is not None and palp.get("palp_valid") and palp.get("w_touch_mm") is not None)
        else float(geom.get("mask_w_vis_mm") or 0.0)
    )
    density_drag = {
        "k_drag_lo": k_info["lo"],
        "k_drag_est": k_info["med"],
        "k_drag_hi": k_info["hi"],
        "k_quadrature_samples": posterior["k_quadrature_samples"],
        "k_quadrature_weights": posterior["k_quadrature_weights"],
        "obj_half_width_mm": 0.5 * obj_width_mm,
    }

    has_valid_palp = bool(palp is not None and palp.get("palp_valid", False))
    throw_bundle = plan_density_aware_throw(
        g_xyz_m,
        density_drag,
        open_current_ma=grip_params["open_current_ma"],
        drl_lag_s=drl_lag_s,
        tau_rebound_s=grip_params["tau_rebound_s"],
        j6_deg_override=grip_params["j6_deg_override"],
        com_z_offset_m=grip_params["com_z_offset_m"],
        residual_raw=residual_raw,
        bias=bias,
        profile=profile,
        v_eff=v_eff,
        bin_mouth_m=bin_mouth_m,
        min_in_bin_prob=min_in_bin_prob,
        has_palpation=has_valid_palp,
    )

    action = str(throw_bundle["action"])
    reason = str(throw_bundle["reason"])
    if arch_info["archetype"] == "AMBIGUOUS" and palp is not None and not has_valid_palp:
        action = "HOLD"
        reason = f"PALPATION_INVALID:{arch_info['fallback_reason']}"

    return {
        "action": action,
        "reason": reason,
        "archetype": arch_info,
        "palpation_metrics": palp,
        "density_posterior": posterior,
        "gripper_params": grip_params,
        "throw_plan": throw_bundle,
    }
