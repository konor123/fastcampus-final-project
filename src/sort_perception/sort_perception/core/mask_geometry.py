"""Mask-based pre-palpation geometry, grasp alignment, and visual material cues."""
from __future__ import annotations

import math
from typing import Any

import cv2
import numpy as np

from sort_perception.core.geometry import project_pixel_to_z

SOLIDITY_CONCAVE_THRESH = 0.85
ASYM_WIDTH_RATIO_THRESH = 1.15
ASYM_MIN_ASPECT_RATIO = 1.25
YAW_INFORMATIVE_ASPECT_THRESH = 1.15
AVOID_END_FRAC = 0.12
CAP_TIP_FRAC = 0.15
CAP_SCORE_THRESH = 0.60
WRINKLE_HIGH_THRESH = 0.50
W_VIS_LABEL_ONLY_MARGIN_MM = 10.0
MIN_MASK_AREA_PX = 100


def _wrap_half_pi(rad: float) -> float:
    a = (float(rad) + 0.5 * math.pi) % math.pi - 0.5 * math.pi
    if a >= 0.5 * math.pi:
        a -= math.pi
    return float(a)


def _empty_result() -> dict[str, Any]:
    return {
        "mask_geom_valid": False,
        "mask_area_px": None,
        "mask_perimeter_px": None,
        "mask_solidity": None,
        "mask_compactness": None,
        "mask_rectangularity": None,
        "mask_aspect_ratio": None,
        "mask_major_len_px": None,
        "mask_minor_span_px": None,
        "mask_wrinkle_density": None,
        "mask_color_chroma_med": None,
        "mask_color_lab_std": None,
        "mask_grasp_uv": None,
        "mask_chord_uv": None,
        "mask_w_vis_px": None,
        "mask_yaw_img_rad": None,
        "mask_yaw_informative": False,
        "mask_grasp_method": None,
        "mask_j6_mode_hint": "keep",
        "mask_wide_end": "symmetric",
        "mask_wide_end_uv": None,
        "mask_width_asym_ratio": None,
        "mask_cap_blob_hint": False,
        "mask_cap_end": None,
        "mask_cap_end_uv": None,
        "mask_cap_score": None,
        "mask_major_endpoints_uv": None,
        "mask_grasp_base_xy_mm": None,
        "mask_w_vis_mm": None,
        "mask_yaw_rad": None,
        "mask_area_proj_mm2": None,
        "mask_major_len_mm": None,
        "mask_visual_prior": {
            "candidate": "UNCERTAIN",
            "recommended_grasp_strategy": "gentle_probe_first",
            "needs_tactile_disambiguation": True,
        },
    }


def _point_in_mask(mask_u8: np.ndarray, uv: tuple[float, float] | np.ndarray) -> bool:
    h, w = mask_u8.shape
    ix = int(round(float(uv[0])))
    iy = int(round(float(uv[1])))
    return 0 <= ix < w and 0 <= iy < h and bool(mask_u8[iy, ix] > 0)


def _snap_to_mask(mask_u8: np.ndarray, uv: np.ndarray, ys: np.ndarray, xs: np.ndarray) -> np.ndarray:
    if _point_in_mask(mask_u8, (float(uv[0]), float(uv[1]))):
        return uv.astype(np.float64)
    d2 = (xs - float(uv[0])) ** 2 + (ys - float(uv[1])) ** 2
    idx = int(np.argmin(d2))
    return np.array([float(xs[idx]), float(ys[idx])], dtype=np.float64)


def _ray_chord(mask_u8: np.ndarray, origin: np.ndarray, direction: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    h, w = mask_u8.shape
    step = 0.5
    max_steps = int((math.hypot(w, h) + 2.0) / step)

    def _march(sign: float) -> np.ndarray:
        last_ok = origin.copy()
        for k in range(1, max_steps):
            p = origin + sign * k * step * direction
            ix = int(round(float(p[0])))
            iy = int(round(float(p[1])))
            if not (0 <= ix < w and 0 <= iy < h) or mask_u8[iy, ix] == 0:
                break
            last_ok = p
        return last_ok

    p_neg = _march(-1.0)
    p_pos = _march(1.0)
    return p_neg, p_pos


def check_w_vis_validity(
    w_vis_mm: float | None,
    w_touch_mm: float | None,
    margin_mm: float = W_VIS_LABEL_ONLY_MARGIN_MM,
) -> tuple[bool, float | None]:
    """Validate visual width against tactile first-touch width to catch label-only masks."""
    if w_vis_mm is None or not math.isfinite(float(w_vis_mm)) or float(w_vis_mm) <= 0.0:
        return False, None
    if w_touch_mm is None or not math.isfinite(float(w_touch_mm)):
        return True, None
    delta_w = float(w_vis_mm) - float(w_touch_mm)
    if float(w_touch_mm) > float(w_vis_mm) + float(margin_mm):
        return False, round(delta_w, 2)
    return True, round(delta_w, 2)


def estimate_visual_material_prior(geom: dict[str, Any], cls_name: str | None = None) -> dict[str, Any]:
    """Zero-training pre-palpation material regime prior."""
    if not geom.get("mask_geom_valid"):
        return {
            "candidate": "UNCERTAIN",
            "recommended_grasp_strategy": "gentle_probe_first",
            "needs_tactile_disambiguation": True,
        }

    cls = str(cls_name or "").strip().lower()
    solidity = float(geom.get("mask_solidity") or 0.0)
    wrinkle = geom.get("mask_wrinkle_density")
    wrinkle_high = wrinkle is not None and float(wrinkle) >= WRINKLE_HIGH_THRESH
    cap_hint = bool(geom.get("mask_cap_blob_hint", False))

    if cls == "can":
        if solidity < SOLIDITY_CONCAVE_THRESH:
            return {
                "candidate": "DENTED_CAN_CANDIDATE",
                "recommended_grasp_strategy": "gentle_probe_first",
                "needs_tactile_disambiguation": True,
            }
        return {
            "candidate": "RIGID_CAN_CANDIDATE",
            "recommended_grasp_strategy": "standard_rigid",
            "needs_tactile_disambiguation": True,
        }

    if cls == "pet":
        if solidity < SOLIDITY_CONCAVE_THRESH:
            return {
                "candidate": "CRUSHED_PET_CANDIDATE",
                "recommended_grasp_strategy": "gentle_probe_first",
                "needs_tactile_disambiguation": True,
            }
        if cap_hint:
            return {
                "candidate": "PET_SEALED_CANDIDATE",
                "recommended_grasp_strategy": "gentle_probe_first",
                "needs_tactile_disambiguation": True,
            }
        return {
            "candidate": "PET_OPEN_OR_RIGID_CANDIDATE",
            "recommended_grasp_strategy": "gentle_probe_first",
            "needs_tactile_disambiguation": True,
        }

    if cls in ("other", "general"):
        if solidity < SOLIDITY_CONCAVE_THRESH or wrinkle_high:
            return {
                "candidate": "CRUMPLED_OTHER_CANDIDATE",
                "recommended_grasp_strategy": "gentle_probe_first",
                "needs_tactile_disambiguation": True,
            }
        return {
            "candidate": "COMPACT_OTHER_CANDIDATE",
            "recommended_grasp_strategy": "gentle_probe_first",
            "needs_tactile_disambiguation": True,
        }

    return {
        "candidate": "UNCERTAIN",
        "recommended_grasp_strategy": "gentle_probe_first",
        "needs_tactile_disambiguation": True,
    }


def project_mask_geometry_to_base(
    geom: dict[str, Any],
    K: np.ndarray,
    dist: np.ndarray,
    T_base_cam: np.ndarray,
    z_plane_mm: float,
) -> dict[str, Any]:
    """Project image-space mask grasp geometry onto a horizontal plane in base frame."""
    empty = {
        "mask_grasp_base_xy_mm": None,
        "mask_w_vis_mm": None,
        "mask_yaw_rad": None,
        "mask_area_proj_mm2": None,
        "mask_major_len_mm": None,
    }
    if not geom.get("mask_geom_valid"):
        return empty
    g_uv = geom.get("mask_grasp_uv")
    chord = geom.get("mask_chord_uv")
    if g_uv is None or chord is None:
        return empty

    z_m = float(z_plane_mm) / 1000.0
    try:
        p_g = project_pixel_to_z(g_uv[0], g_uv[1], z_m, K, dist, T_base_cam)
        p1 = project_pixel_to_z(chord[0][0], chord[0][1], z_m, K, dist, T_base_cam)
        p2 = project_pixel_to_z(chord[1][0], chord[1][1], z_m, K, dist, T_base_cam)

        delta_vec = p2 - p1
        w_vis_mm = float(np.linalg.norm(delta_vec[:2]) * 1000.0)
        yaw_rad = _wrap_half_pi(math.atan2(float(delta_vec[1]), float(delta_vec[0])))

        area_proj_mm2 = None
        area_px = geom.get("mask_area_px")
        if area_px is not None and float(area_px) > 0.0:
            step = 10.0
            pu_p = project_pixel_to_z(g_uv[0] + step, g_uv[1], z_m, K, dist, T_base_cam)
            pu_m = project_pixel_to_z(g_uv[0] - step, g_uv[1], z_m, K, dist, T_base_cam)
            pv_p = project_pixel_to_z(g_uv[0], g_uv[1] + step, z_m, K, dist, T_base_cam)
            pv_m = project_pixel_to_z(g_uv[0], g_uv[1] - step, z_m, K, dist, T_base_cam)
            du = (pu_p[:2] - pu_m[:2]) / (2.0 * step)
            dv = (pv_p[:2] - pv_m[:2]) / (2.0 * step)
            jac_det_m2 = abs(float(du[0] * dv[1] - du[1] * dv[0]))
            area_proj_mm2 = round(float(area_px) * jac_det_m2 * 1e6, 1)

        major_len_mm = None
        ends = geom.get("mask_major_endpoints_uv")
        if ends is not None and len(ends) == 2:
            e0 = project_pixel_to_z(ends[0][0], ends[0][1], z_m, K, dist, T_base_cam)
            e1 = project_pixel_to_z(ends[1][0], ends[1][1], z_m, K, dist, T_base_cam)
            major_len_mm = round(float(np.linalg.norm(e1[:2] - e0[:2]) * 1000.0), 2)

        return {
            "mask_grasp_base_xy_mm": [round(float(p_g[0] * 1000.0), 2), round(float(p_g[1] * 1000.0), 2)],
            "mask_w_vis_mm": round(w_vis_mm, 2),
            "mask_yaw_rad": round(yaw_rad, 4),
            "mask_area_proj_mm2": area_proj_mm2,
            "mask_major_len_mm": major_len_mm,
        }
    except Exception:
        return empty


def _compute_appearance_cues(
    bin_mask: np.ndarray,
    color_bgr: np.ndarray | None,
    w_vis_px: float,
    aspect_ratio: float,
    s_norm_fg: np.ndarray,
    ys_fg: np.ndarray,
    xs_fg: np.ndarray,
    body_median_w: float,
    proj_min_fg: np.ndarray,
) -> tuple[float | None, bool, str | None, list[float] | None, float | None, float | None, float | None]:
    if color_bgr is None or color_bgr.ndim != 3 or color_bgr.shape[:2] != bin_mask.shape:
        return None, False, None, None, None, None, None

    k = max(3, min(7, int(round(0.06 * max(w_vis_px, 1.0)))))
    if k % 2 == 0:
        k += 1
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k))
    eroded = cv2.erode(bin_mask, kernel) > 0
    lab = cv2.cvtColor(color_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)

    wrinkle_density = None
    color_chroma_med = None
    color_lab_std = None
    if int(eroded.sum()) >= 25:
        gray = cv2.cvtColor(color_bgr, cv2.COLOR_BGR2GRAY).astype(np.float32)
        mean_val = max(float(gray[eroded].mean()), 15.0)
        norm_gray = gray / mean_val
        gx = cv2.Sobel(norm_gray, cv2.CV_32F, 1, 0, ksize=3)
        gy = cv2.Sobel(norm_gray, cv2.CV_32F, 0, 1, ksize=3)
        grad_mag = np.sqrt(gx * gx + gy * gy)
        wrinkle_density = round(float(grad_mag[eroded].mean()), 4)

        eroded_lab = lab[eroded]
        chroma = np.hypot(eroded_lab[:, 1] - 128.0, eroded_lab[:, 2] - 128.0)
        color_chroma_med = round(float(np.median(chroma)), 2)
        color_lab_std = round(float(np.mean(np.std(eroded_lab, axis=0))), 2)

    cap_hint = False
    cap_end: str | None = None
    cap_end_uv: list[float] | None = None
    cap_score: float | None = None

    if aspect_ratio >= 1.35:
        body_sel = (s_norm_fg >= 0.25) & (s_norm_fg <= 0.75)
        if int(body_sel.sum()) >= 30:
            body_lab_med = np.median(lab[ys_fg[body_sel], xs_fg[body_sel]], axis=0)
            best_score = -1.0
            best_end: str | None = None
            best_uv: list[float] | None = None
            best_ratio = 1.0
            for end_name, sel in (
                ("top", s_norm_fg >= (1.0 - CAP_TIP_FRAC)),
                ("bottom", s_norm_fg <= CAP_TIP_FRAC),
            ):
                if int(sel.sum()) < 15:
                    continue
                tip_lo, tip_hi = np.percentile(proj_min_fg[sel], [2, 98])
                tip_w = float(tip_hi - tip_lo)
                tip_ratio = tip_w / max(body_median_w, 1.0)
                tip_lab = lab[ys_fg[sel], xs_fg[sel]]
                tip_lab_med = np.median(tip_lab, axis=0)
                delta_e = float(np.linalg.norm(tip_lab_med - body_lab_med))
                tip_std = float(np.mean(np.std(tip_lab, axis=0)))

                narrow_score = float(np.clip((0.90 - tip_ratio) / 0.35, 0.0, 1.0))
                contrast_score = float(np.clip((delta_e - 8.0) / 35.0, 0.0, 1.0))
                homog_score = float(np.clip((32.0 - tip_std) / 22.0, 0.0, 1.0))
                score = 0.45 * narrow_score + 0.40 * contrast_score + 0.15 * homog_score
                if score > best_score:
                    best_score = score
                    best_end = end_name
                    best_ratio = tip_ratio
                    best_uv = [
                        round(float(np.mean(xs_fg[sel])), 1),
                        round(float(np.mean(ys_fg[sel])), 1),
                    ]
            if best_end is not None:
                cap_score = round(best_score, 4)
                if best_ratio < 0.85 and best_score >= CAP_SCORE_THRESH:
                    cap_hint = True
                    cap_end = best_end
                    cap_end_uv = best_uv

    return wrinkle_density, cap_hint, cap_end, cap_end_uv, cap_score, color_chroma_med, color_lab_std


def analyze_mask_geometry(
    mask_full: np.ndarray | None,
    color_bgr: np.ndarray | None = None,
    cls_name: str | None = None,
    *,
    K: np.ndarray | None = None,
    dist: np.ndarray | None = None,
    T_base_cam: np.ndarray | None = None,
    z_plane_mm: float | None = None,
) -> dict[str, Any]:
    """Extract grasp pose, cross-section asymmetry, and pre-palpation visual cues from mask_full."""
    if mask_full is None or not isinstance(mask_full, np.ndarray) or mask_full.ndim != 2 or mask_full.size == 0:
        return _empty_result()

    img_h, img_w = mask_full.shape
    ys_all, xs_all = np.nonzero(mask_full)
    if ys_all.size < MIN_MASK_AREA_PX:
        return _empty_result()

    pad = 10
    x0 = max(0, int(xs_all.min()) - pad)
    y0 = max(0, int(ys_all.min()) - pad)
    x1 = min(img_w, int(xs_all.max()) + pad + 1)
    y1 = min(img_h, int(ys_all.max()) + pad + 1)

    raw_u8 = (mask_full[y0:y1, x0:x1] > 0).astype(np.uint8)
    roi_bgr = (
        color_bgr[y0:y1, x0:x1]
        if (color_bgr is not None and color_bgr.ndim == 3 and color_bgr.shape[:2] == (img_h, img_w))
        else None
    )

    contours, _ = cv2.findContours(raw_u8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return _empty_result()

    main_cnt = max(contours, key=cv2.contourArea)
    area_px = float(cv2.contourArea(main_cnt))
    if area_px < MIN_MASK_AREA_PX:
        return _empty_result()

    bin_mask = np.zeros_like(raw_u8)
    cv2.drawContours(bin_mask, [main_cnt], -1, 1, thickness=cv2.FILLED)
    fg_area = float(bin_mask.sum())
    if fg_area < MIN_MASK_AREA_PX:
        return _empty_result()

    perimeter_px = float(cv2.arcLength(main_cnt, True))
    hull = cv2.convexHull(main_cnt)
    hull_area_px = max(float(cv2.contourArea(hull)), 1.0)
    solidity = float(np.clip(area_px / hull_area_px, 0.0, 1.0))
    compactness = float(np.clip(4.0 * math.pi * area_px / max(perimeter_px * perimeter_px, 1.0), 0.0, 1.0))
    (_, (rect_w, rect_h), _) = cv2.minAreaRect(main_cnt)
    rectangularity = float(np.clip(area_px / max(float(rect_w) * float(rect_h), 1.0), 0.0, 1.0))

    ys_fg, xs_fg = np.nonzero(bin_mask)
    pts = np.column_stack((xs_fg.astype(np.float64), ys_fg.astype(np.float64)))
    mean_uv = pts.mean(axis=0)
    centered = pts - mean_uv
    cov = (centered.T @ centered) / max(len(pts), 1)
    _, evecs = np.linalg.eigh(cov)
    major_vec = evecs[:, 1].astype(np.float64)
    major_norm = float(np.linalg.norm(major_vec))
    if major_norm < 1e-9:
        major_vec = np.array([0.0, -1.0], dtype=np.float64)
    else:
        major_vec /= major_norm
    if major_vec[1] > 1e-6 or (abs(major_vec[1]) <= 1e-6 and major_vec[0] < 0.0):
        major_vec = -major_vec
    minor_vec = np.array([-major_vec[1], major_vec[0]], dtype=np.float64)

    proj_maj = centered @ major_vec
    proj_min = centered @ minor_vec
    s_min = float(proj_maj.min())
    s_max = float(proj_maj.max())
    major_len_px = max(s_max - s_min, 1.0)
    s_norm = (proj_maj - s_min) / major_len_px
    minor_span_px = float(np.percentile(proj_min, 98) - np.percentile(proj_min, 2))
    aspect_ratio = major_len_px / max(minor_span_px, 1.0)
    yaw_informative = bool(aspect_ratio >= YAW_INFORMATIVE_ASPECT_THRESH)

    p_bot_end = mean_uv + s_min * major_vec
    p_top_end = mean_uv + s_max * major_vec
    major_endpoints_uv = [
        [round(float(p_bot_end[0]) + x0, 1), round(float(p_bot_end[1]) + y0, 1)],
        [round(float(p_top_end[0]) + x0, 1), round(float(p_top_end[1]) + y0, 1)],
    ]

    n_bins = 20
    bins: list[dict[str, float]] = []
    for k in range(n_bins):
        lo = k / n_bins
        hi = (k + 1) / n_bins
        sel = (s_norm >= lo) & (s_norm <= hi if k == n_bins - 1 else s_norm < hi)
        if int(sel.sum()) < 3:
            continue
        t_lo, t_hi = np.percentile(proj_min[sel], [2, 98])
        w_k = float(t_hi - t_lo)
        mid_t = 0.5 * float(t_lo + t_hi)
        mid_s = float(np.median(proj_maj[sel]))
        uv_k = mean_uv + mid_s * major_vec + mid_t * minor_vec
        bins.append(
            {
                "s_norm": 0.5 * (lo + hi),
                "w": w_k,
                "u": float(uv_k[0]),
                "v": float(uv_k[1]),
            }
        )

    body_bins = [b for b in bins if 0.20 <= b["s_norm"] <= 0.80]
    body_median_w = float(np.median([b["w"] for b in (body_bins or bins)])) if bins else minor_span_px

    upper_widths = [b["w"] for b in bins if 0.65 <= b["s_norm"] <= 0.92]
    lower_widths = [b["w"] for b in bins if 0.08 <= b["s_norm"] <= 0.35]
    if not upper_widths:
        sel_u = (s_norm >= 0.65) & (s_norm <= 0.92)
        if int(sel_u.sum()) >= 3:
            upper_widths = [float(np.percentile(proj_min[sel_u], 98) - np.percentile(proj_min[sel_u], 2))]
    if not lower_widths:
        sel_l = (s_norm >= 0.08) & (s_norm <= 0.35)
        if int(sel_l.sum()) >= 3:
            lower_widths = [float(np.percentile(proj_min[sel_l], 98) - np.percentile(proj_min[sel_l], 2))]

    w_pos_end = float(np.median(upper_widths)) if upper_widths else body_median_w
    w_neg_end = float(np.median(lower_widths)) if lower_widths else body_median_w
    width_asym_ratio = max(w_pos_end, w_neg_end) / max(min(w_pos_end, w_neg_end), 1.0)

    j6_mode_hint = "keep"
    wide_end = "symmetric"
    wide_end_uv: list[float] | None = None
    if aspect_ratio >= ASYM_MIN_ASPECT_RATIO and width_asym_ratio >= ASYM_WIDTH_RATIO_THRESH:
        if w_pos_end > w_neg_end:
            j6_mode_hint = "neg90"
            wide_end = "top"
            end_bins = [b for b in bins if 0.65 <= b["s_norm"] <= 0.92]
            if end_bins:
                best_b = max(end_bins, key=lambda b: b["w"])
                wide_end_uv = [round(best_b["u"] + x0, 1), round(best_b["v"] + y0, 1)]
        else:
            j6_mode_hint = "pos90"
            wide_end = "bottom"
            end_bins = [b for b in bins if 0.08 <= b["s_norm"] <= 0.35]
            if end_bins:
                best_b = max(end_bins, key=lambda b: b["w"])
                wide_end_uv = [round(best_b["u"] + x0, 1), round(best_b["v"] + y0, 1)]

    body_mask = np.zeros_like(bin_mask)
    in_body_s = (s_norm >= AVOID_END_FRAC) & (s_norm <= (1.0 - AVOID_END_FRAC))
    if int(in_body_s.sum()) >= 20:
        body_mask[ys_fg[in_body_s], xs_fg[in_body_s]] = 1
    else:
        body_mask = bin_mask.copy()

    # Mask out narrow neck/rim bins from DT peak eligibility when possible.
    for b in bins:
        if b["w"] < 0.65 * body_median_w:
            lo = b["s_norm"] - 0.5 / n_bins
            hi = b["s_norm"] + 0.5 / n_bins
            narrow_sel = (s_norm >= lo) & (s_norm < hi)
            if int(narrow_sel.sum()) > 0:
                body_mask[ys_fg[narrow_sel], xs_fg[narrow_sel]] = 0
    if int(body_mask.sum()) < 20:
        body_mask = bin_mask.copy()

    dt = cv2.distanceTransform(bin_mask, cv2.DIST_L2, 5)
    dt_body = np.where(body_mask > 0, dt, 0.0)
    max_dt = float(dt_body.max())
    if max_dt > 0.0:
        pk_y, pk_x = np.nonzero(dt_body >= 0.98 * max_dt)
        dt_uv = np.array([float(pk_x.mean()), float(pk_y.mean())], dtype=np.float64)
    else:
        dt_uv = mean_uv.copy()
    dt_uv = _snap_to_mask(bin_mask, dt_uv, ys_fg, xs_fg)

    interior_bins = [b for b in bins if 0.18 <= b["s_norm"] <= 0.82 and b["w"] >= 0.55 * body_median_w]
    waist_uv: np.ndarray | None = None
    pca_body_uv: np.ndarray | None = None
    if interior_bins:
        w_best = min(interior_bins, key=lambda b: b["w"] * (1.0 + 0.15 * abs(b["s_norm"] - 0.5)))
        waist_uv = np.array([w_best["u"], w_best["v"]], dtype=np.float64)

        best_flat = float("inf")
        best_fb = None
        for idx_b, b in enumerate(interior_bins):
            slope = 0.0
            if idx_b > 0:
                slope = max(slope, abs(b["w"] - interior_bins[idx_b - 1]["w"]))
            if idx_b + 1 < len(interior_bins):
                slope = max(slope, abs(interior_bins[idx_b + 1]["w"] - b["w"]))
            cost = abs(b["w"] - body_median_w) + 0.25 * slope + 0.15 * body_median_w * abs(b["s_norm"] - 0.5)
            if cost < best_flat:
                best_flat = cost
                best_fb = b
        if best_fb is not None:
            pca_body_uv = np.array([best_fb["u"], best_fb["v"]], dtype=np.float64)

    if not yaw_informative:
        grasp_method = "dt_center"
        grasp_uv = dt_uv
    elif solidity < SOLIDITY_CONCAVE_THRESH:
        grasp_method = "dt_waist_hybrid"
        grasp_uv = dt_uv
        if waist_uv is not None and math.hypot(dt_uv[0] - waist_uv[0], dt_uv[1] - waist_uv[1]) <= 0.12 * major_len_px:
            mid_uv = 0.5 * (dt_uv + waist_uv)
            if _point_in_mask(bin_mask, (float(mid_uv[0]), float(mid_uv[1]))):
                grasp_uv = mid_uv
    else:
        grasp_method = "pca_profile"
        if pca_body_uv is not None and _point_in_mask(bin_mask, (float(pca_body_uv[0]), float(pca_body_uv[1]))):
            grasp_uv = pca_body_uv
        else:
            grasp_uv = dt_uv

    safe_fg = ((raw_u8 > 0) & (bin_mask > 0)).astype(np.uint8)
    if int(safe_fg.sum()) >= MIN_MASK_AREA_PX:
        ys_safe, xs_safe = np.nonzero(safe_fg)
    else:
        safe_fg = bin_mask
        ys_safe, xs_safe = ys_fg, xs_fg

    grasp_uv = _snap_to_mask(safe_fg, grasp_uv, ys_safe, xs_safe)
    p1_uv, p2_uv = _ray_chord(bin_mask, grasp_uv, minor_vec)
    mid_chord = 0.5 * (p1_uv + p2_uv)
    if _point_in_mask(safe_fg, (float(mid_chord[0]), float(mid_chord[1]))):
        grasp_uv = mid_chord
    w_vis_px = float(np.linalg.norm(p2_uv - p1_uv))
    yaw_img_rad = _wrap_half_pi(math.atan2(float(minor_vec[1]), float(minor_vec[0])))

    out_gu = round(float(grasp_uv[0]) + x0, 1)
    out_gv = round(float(grasp_uv[1]) + y0, 1)
    if not _point_in_mask(safe_fg, (out_gu - x0, out_gv - y0)):
        snapped = _snap_to_mask(safe_fg, np.array([out_gu - x0, out_gv - y0], dtype=np.float64), ys_safe, xs_safe)
        out_gu = float(int(round(float(snapped[0]))) + x0)
        out_gv = float(int(round(float(snapped[1]))) + y0)

    wrinkle_density, cap_hint, cap_end, cap_end_uv, cap_score, color_chroma_med, color_lab_std = _compute_appearance_cues(
        bin_mask,
        roi_bgr,
        w_vis_px,
        aspect_ratio,
        s_norm,
        ys_fg,
        xs_fg,
        body_median_w,
        proj_min,
    )
    cls_norm = str(cls_name or "").strip().lower()
    if cls_norm not in ("", "pet"):
        cap_hint = False
        cap_end = None
        cap_end_uv = None
    if cap_end_uv is not None:
        cap_end_uv = [round(cap_end_uv[0] + x0, 1), round(cap_end_uv[1] + y0, 1)]

    result: dict[str, Any] = {
        "mask_geom_valid": True,
        "mask_area_px": int(round(fg_area)),
        "mask_perimeter_px": round(perimeter_px, 1),
        "mask_solidity": round(solidity, 4),
        "mask_compactness": round(compactness, 4),
        "mask_rectangularity": round(rectangularity, 4),
        "mask_aspect_ratio": round(aspect_ratio, 3),
        "mask_major_len_px": round(major_len_px, 1),
        "mask_minor_span_px": round(minor_span_px, 1),
        "mask_wrinkle_density": wrinkle_density,
        "mask_color_chroma_med": color_chroma_med,
        "mask_color_lab_std": color_lab_std,
        "mask_grasp_uv": [out_gu, out_gv],
        "mask_chord_uv": [
            [round(float(p1_uv[0]) + x0, 1), round(float(p1_uv[1]) + y0, 1)],
            [round(float(p2_uv[0]) + x0, 1), round(float(p2_uv[1]) + y0, 1)],
        ],
        "mask_w_vis_px": round(w_vis_px, 1),
        "mask_yaw_img_rad": round(yaw_img_rad, 4),
        "mask_yaw_informative": yaw_informative,
        "mask_grasp_method": grasp_method,
        "mask_j6_mode_hint": j6_mode_hint,
        "mask_wide_end": wide_end,
        "mask_wide_end_uv": wide_end_uv,
        "mask_width_asym_ratio": round(width_asym_ratio, 3),
        "mask_cap_blob_hint": cap_hint,
        "mask_cap_end": cap_end,
        "mask_cap_end_uv": cap_end_uv,
        "mask_cap_score": cap_score,
        "mask_major_endpoints_uv": major_endpoints_uv,
        "mask_grasp_base_xy_mm": None,
        "mask_w_vis_mm": None,
        "mask_yaw_rad": None,
        "mask_area_proj_mm2": None,
        "mask_major_len_mm": None,
    }

    if K is not None and dist is not None and T_base_cam is not None and z_plane_mm is not None:
        result.update(project_mask_geometry_to_base(result, K, dist, T_base_cam, z_plane_mm))

    result["mask_visual_prior"] = estimate_visual_material_prior(result, cls_name=cls_name)
    return result


def draw_mask_geometry_overlay(img_bgr: np.ndarray, geom: dict[str, Any], cls_name: str = "") -> np.ndarray:
    """Render grasp center, short-axis chord, wide-end J6 cue, and cap marker."""
    canvas = img_bgr.copy()
    if not geom.get("mask_geom_valid"):
        return canvas

    g_uv = geom["mask_grasp_uv"]
    c1, c2 = geom["mask_chord_uv"]
    p1 = (int(round(c1[0])), int(round(c1[1])))
    p2 = (int(round(c2[0])), int(round(c2[1])))
    pg = (int(round(g_uv[0])), int(round(g_uv[1])))

    cv2.line(canvas, p1, p2, (0, 255, 255), 3)
    cv2.circle(canvas, p1, 5, (0, 220, 255), -1)
    cv2.circle(canvas, p2, 5, (0, 220, 255), -1)
    cv2.drawMarker(canvas, pg, (0, 255, 80), cv2.MARKER_CROSS, 18, 2)

    ends = geom.get("mask_major_endpoints_uv")
    if ends and len(ends) == 2:
        e0 = (int(round(ends[0][0])), int(round(ends[0][1])))
        e1 = (int(round(ends[1][0])), int(round(ends[1][1])))
        cv2.line(canvas, e0, e1, (255, 160, 40), 1)

    wide_uv = geom.get("mask_wide_end_uv")
    if wide_uv is not None:
        pw = (int(round(wide_uv[0])), int(round(wide_uv[1])))
        cv2.arrowedLine(canvas, pg, pw, (80, 255, 120), 2, tipLength=0.25)

    cap_uv = geom.get("mask_cap_end_uv")
    if geom.get("mask_cap_blob_hint") and cap_uv is not None:
        pc = (int(round(cap_uv[0])), int(round(cap_uv[1])))
        cv2.circle(canvas, pc, 9, (255, 80, 255), 2)

    prior = (geom.get("mask_visual_prior") or {}).get("candidate", "?")
    wr = geom.get("mask_wrinkle_density")
    wr_txt = f"{wr:.2f}" if wr is not None else "n/a"
    label = (
        f"{cls_name} sol={geom['mask_solidity']:.2f} ar={geom['mask_aspect_ratio']:.2f} "
        f"w={geom['mask_w_vis_px']:.0f}px j6={geom['mask_j6_mode_hint']} "
        f"cap={int(bool(geom['mask_cap_blob_hint']))} wr={wr_txt}"
    )
    tx = max(8, pg[0] - 120)
    ty = max(24, pg[1] - 24)
    cv2.putText(canvas, label, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (0, 0, 0), 3)
    cv2.putText(canvas, label, (tx, ty), cv2.FONT_HERSHEY_SIMPLEX, 0.48, (180, 255, 220), 1)
    ty2 = min(canvas.shape[0] - 10, ty + 18)
    cv2.putText(canvas, f"{prior} ({geom['mask_grasp_method']})", (tx, ty2), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 3)
    cv2.putText(canvas, f"{prior} ({geom['mask_grasp_method']})", (tx, ty2), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 235, 160), 1)
    return canvas
