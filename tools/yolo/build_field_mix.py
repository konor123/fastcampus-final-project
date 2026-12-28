#!/usr/bin/env python3
"""Build leak-free Stage-2 field fine-tuning mix: field_train + empty_workbench paste + Stage-1 replay."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import shutil
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
from bbox_to_sam2_seg import box_iou_xyxy, make_contact_sheet, mask_to_polygon_checked  # noqa: E402
from build_shared_bg_paste import extract_cutouts_from_train, rotate_cutout  # noqa: E402

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
TARGET_3CLASS: dict[int, str] = {0: "pet", 1: "can", 2: "other"}
CLASS_COLORS_BGR = {0: (235, 190, 40), 1: (70, 210, 120), 2: (210, 140, 240)}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def link_or_copy(src: Path, dst: Path, mode: str = "hardlink") -> None:
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    if mode == "hardlink":
        os.link(src.resolve(), dst)
    elif mode == "symlink":
        os.symlink(src.resolve(), dst)
    else:
        shutil.copy2(src, dst)


def apply_gain_bias_wb(img: np.ndarray, gain: float, bias: float, rng: random.Random) -> np.ndarray:
    out = img.astype(np.float32) * gain + bias
    # Subtle white-balance channel drift
    wb = np.array([rng.uniform(0.96, 1.04), rng.uniform(0.98, 1.02), rng.uniform(0.96, 1.04)], dtype=np.float32)
    out *= wb[None, None, :]
    return np.clip(out, 0, 255).astype(np.uint8)


def jitter_image(img: np.ndarray, rng: random.Random, gain_lo: float = 0.88, gain_hi: float = 1.12) -> np.ndarray:
    gain = rng.uniform(gain_lo, gain_hi)
    bias = rng.uniform(-10.0, 10.0)
    return apply_gain_bias_wb(img, gain, bias, rng)


def roi_median_gray(img: np.ndarray, roi_xyxy: tuple[int, int, int, int] = (160, 0, 1200, 680)) -> float:
    h, w = img.shape[:2]
    x1, y1, x2, y2 = max(0, roi_xyxy[0]), max(0, roi_xyxy[1]), min(w, roi_xyxy[2]), min(h, roi_xyxy[3])
    crop = img[y1:y2, x1:x2] if (x2 > x1 and y2 > y1) else img
    return float(np.median(cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)))


def exposure_jitter_for_field(img: np.ndarray, rng: random.Random, repeat_idx: int, total_repeats: int) -> np.ndarray:
    """Bidirectional exposure augmentation to break dark (Dec-26) vs bright (Dec-28) confounders."""
    if repeat_idx <= 0:
        return img.copy()
    p50 = float(np.median(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)))
    if p50 < 135.0:
        if repeat_idx == 1:
            gain = rng.uniform(1.30, 1.58)
            bias = rng.uniform(-5.0, 8.0)
        else:
            gain = rng.uniform(0.85, 1.45)
            bias = rng.uniform(-8.0, 8.0)
    else:
        if repeat_idx == 1:
            gain = rng.uniform(0.62, 0.78)
            bias = rng.uniform(-6.0, 4.0)
        else:
            gain = rng.uniform(0.70, 1.12)
            bias = rng.uniform(-6.0, 6.0)
    return apply_gain_bias_wb(img, gain, bias, rng)


def extract_field_cutouts(field_dir: Path, rng: random.Random) -> dict[int, list[dict[str, Any]]]:
    """Extract clean object cutouts strictly from field_dir/train with source ROI brightness metadata."""
    pools = extract_cutouts_from_train("field", field_dir, {0, 1, 2}, max_per_class=200, rng=rng, erode_px=1)
    src_p50_map: dict[str, float] = {}
    img_dir = field_dir / "train" / "images"
    for p in sorted(img_dir.iterdir()):
        if not p.is_file() or p.suffix.lower() not in IMAGE_EXTS:
            continue
        im = cv2.imread(str(p))
        if im is not None:
            src_p50_map[p.name] = roi_median_gray(im)
    for items in pools.values():
        for d in items:
            d["src_p50"] = src_p50_map.get(d["src"], 128.0)
    return pools


def source_tag_from_name(name: str) -> str:
    return name.split("__", 1)[0] if "__" in name else "other"


def stratified_sample_split(
    ds_dir: Path,
    split: str,
    target_n: int,
    rng: random.Random,
    exclude_shas: set[str],
) -> list[tuple[Path, Path, str]]:
    """Sample target_n items from ds_dir/split preserving (source_tag, primary_class_set)."""
    img_dir = ds_dir / split / "images"
    lbl_dir = ds_dir / split / "labels"
    strata: dict[tuple[str, str], list[tuple[Path, Path, str]]] = defaultdict(list)
    for p in sorted(img_dir.iterdir()):
        if not p.is_file() or p.suffix.lower() not in IMAGE_EXTS:
            continue
        lp = lbl_dir / f"{p.stem}.txt"
        if not lp.is_file():
            continue
        if sha256_file(p) in exclude_shas:
            continue
        lines = [ln.strip() for ln in lp.read_text(encoding="utf-8", errors="replace").splitlines() if ln.strip()]
        cids = sorted({ln.split()[0] for ln in lines if ln})
        ck = ",".join(cids) if cids else "empty"
        strata[(source_tag_from_name(p.name), ck)].append((p, lp, source_tag_from_name(p.name)))

    total = sum(len(v) for v in strata.values())
    if total <= target_n:
        all_items = [it for v in strata.values() for it in v]
        rng.shuffle(all_items)
        return all_items

    selected: list[tuple[Path, Path, str]] = []
    used: set[Path] = set()
    for sk in sorted(strata.keys()):
        grp = list(strata[sk])
        rng.shuffle(grp)
        k = max(0, round(target_n * len(grp) / total))
        for it in grp[:k]:
            selected.append(it)
            used.add(it[0])

    if len(selected) < target_n:
        rem = [it for v in strata.values() for it in v if it[0] not in used]
        rng.shuffle(rem)
        selected.extend(rem[: target_n - len(selected)])
    elif len(selected) > target_n:
        rng.shuffle(selected)
        selected = selected[:target_n]
    return selected


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="2단계 현장 파인튜닝 혼합 데이터셋 생성기 (누수 차단)")
    p.add_argument("--field-dir", required=True, help="검수 완료된 field_3class_v2 디렉터리")
    p.add_argument("--empty-bg", required=True, help="빈 작업대 raw_color.png")
    p.add_argument("--stage1-dir", default="datasets/waste_3class_seg_v1")
    p.add_argument("--output", default="datasets/waste_3class_field_ft_v2")
    p.add_argument("--field-repeat", type=int, default=3)
    p.add_argument("--empty-repeat", type=int, default=10)
    p.add_argument("--paste-count", type=int, default=120)
    p.add_argument("--replay-train", type=int, default=480)
    p.add_argument("--replay-val", type=int, default=120)
    p.add_argument("--weights", default="0.35,0.30,0.35")
    p.add_argument("--seed", type=int, default=42)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    field_dir = Path(args.field_dir).expanduser().resolve()
    stage1_dir = Path(args.stage1_dir).expanduser().resolve()
    empty_path = Path(args.empty_bg).expanduser().resolve()
    out_dir = Path(args.output).expanduser().resolve()
    if out_dir.exists():
        shutil.rmtree(out_dir)

    tr_img = out_dir / "train" / "images"
    tr_lbl = out_dir / "train" / "labels"
    va_img = out_dir / "val" / "images"
    va_lbl = out_dir / "val" / "labels"
    fv_img = out_dir / "field_val" / "images"
    fv_lbl = out_dir / "field_val" / "labels"
    for d in (tr_img, tr_lbl, va_img, va_lbl, fv_img, fv_lbl):
        d.mkdir(parents=True, exist_ok=True)

    rng = random.Random(args.seed)
    empty_bgr = cv2.imread(str(empty_path))
    if empty_bgr is None:
        raise FileNotFoundError(f"empty_bg 이미지를 읽을 수 없습니다: {empty_path}")
    eh, ew = empty_bgr.shape[:2]

    # Collect field_val SHA-256 strictly to forbid any leakage into train or paste donors
    field_val_imgs = sorted(p for p in (field_dir / "val" / "images").iterdir() if p.suffix.lower() in IMAGE_EXTS)
    field_val_shas = {sha256_file(p) for p in field_val_imgs}

    # 1) Copy pure field_val (both standalone field_val/ and merged val/)
    field_val_count = 0
    for p in field_val_imgs:
        lp = field_dir / "val" / "labels" / f"{p.stem}.txt"
        if not lp.is_file():
            continue
        link_or_copy(p, fv_img / p.name, "hardlink")
        link_or_copy(lp, fv_lbl / lp.name, "hardlink")
        link_or_copy(p, va_img / f"fieldval__{p.name}", "hardlink")
        link_or_copy(lp, va_lbl / f"fieldval__{lp.name}", "hardlink")
        field_val_count += 1

    # 2) Real field_train x field_repeat
    field_train_imgs = sorted(p for p in (field_dir / "train" / "images").iterdir() if p.suffix.lower() in IMAGE_EXTS)
    field_train_written = 0
    for p in field_train_imgs:
        assert sha256_file(p) not in field_val_shas, f"field_val leakage in field_train: {p}"
        lp = field_dir / "train" / "labels" / f"{p.stem}.txt"
        if not lp.is_file():
            continue
        for r in range(args.field_repeat):
            dst_stem = f"field__{p.stem}_r{r}"
            if r == 0:
                link_or_copy(p, tr_img / f"{dst_stem}{p.suffix}", "hardlink")
            else:
                img = cv2.imread(str(p))
                aug = exposure_jitter_for_field(img, rng, r, args.field_repeat)
                cv2.imwrite(str(tr_img / f"{dst_stem}.jpg"), aug, [cv2.IMWRITE_JPEG_QUALITY, 94])
            link_or_copy(lp, tr_lbl / f"{dst_stem}.txt", "copy")
            field_train_written += 1

    # 3) Empty workbench negative background x empty_repeat spanning dark [0.82, 1.18] and bright [1.22, 1.60]
    empty_written = 0
    for r in range(args.empty_repeat):
        dst_stem = f"emptybg__wb_r{r}"
        if r == 0:
            aug = empty_bgr.copy()
        elif r % 2 == 1:
            aug = apply_gain_bias_wb(empty_bgr, rng.uniform(1.22, 1.60), rng.uniform(-6.0, 8.0), rng)
        else:
            aug = apply_gain_bias_wb(empty_bgr, rng.uniform(0.82, 1.18), rng.uniform(-8.0, 6.0), rng)
        cv2.imwrite(str(tr_img / f"{dst_stem}.jpg"), aug, [cv2.IMWRITE_JPEG_QUALITY, 94])
        (tr_lbl / f"{dst_stem}.txt").write_text("", encoding="utf-8")
        empty_written += 1

    # 4) Copy-Paste on actual empty_workbench background (field_train prioritized + stage1 train donors)
    field_pools = extract_field_cutouts(field_dir, rng)
    s1_pools = extract_cutouts_from_train("stage1", stage1_dir, {0, 1, 2}, max_per_class=120, rng=rng, erode_px=1)
    # Keep stage-1 pool clean of field_val (different source anyway, double check)
    donor_stats = {
        "field_train": {TARGET_3CLASS[k]: len(v) for k, v in sorted(field_pools.items())},
        "stage1_train": {TARGET_3CLASS[k]: len(v) for k, v in sorted(s1_pools.items())},
    }

    cls_weights = [float(x) for x in args.weights.split(",")]
    paste_written = 0
    paste_cls_inst: Counter[str] = Counter()
    paste_src_inst: Counter[str] = Counter()
    paste_exp_counts: Counter[str] = Counter()
    qc_tiles: list[tuple[np.ndarray, str]] = []

    for i in range(args.paste_count):
        if i % 2 == 0:
            canvas = apply_gain_bias_wb(empty_bgr, rng.uniform(0.82, 1.18), rng.uniform(-8.0, 6.0), rng)
            exp_bucket = "dark"
        else:
            canvas = apply_gain_bias_wb(empty_bgr, rng.uniform(1.22, 1.58), rng.uniform(-5.0, 8.0), rng)
            exp_bucket = "bright"
        canvas_p50 = roi_median_gray(canvas)
        n_objs = rng.choices([1, 2, 3], weights=[0.25, 0.45, 0.30], k=1)[0]
        placed_boxes: list[list[float]] = []
        yolo_lines: list[str] = []
        vis_polys: list[tuple[int, np.ndarray]] = []

        for _ in range(n_objs):
            cid = rng.choices([0, 1, 2], weights=cls_weights, k=1)[0]
            # 75% actual workbench specimen cutout, 25% Stage-1 generalization cutout
            if field_pools.get(cid) and (rng.random() < 0.75 or not s1_pools.get(cid)):
                donor = rng.choice(field_pools[cid])
                scale = rng.uniform(0.80, 1.20)
                bh, bw = donor["mask"].shape[:2]
                target_long = max(48, min(int(min(ew, eh) * 0.60), int(round(max(bh, bw) * scale))))
            else:
                donor = rng.choice(s1_pools[cid])
                target_long = int(round(min(ew, eh) * rng.uniform(0.14, 0.42)))

            angle = rng.uniform(0.0, 360.0)
            obj_bgr, obj_mask = rotate_cutout(donor["bgr"], donor["mask"], angle, target_long)
            oh, ow = obj_mask.shape[:2]
            if oh >= eh - 16 or ow >= ew - 16 or int((obj_mask > 0).sum()) < 256:
                continue

            for _try in range(20):
                # Keep away from camera mount bracket on far bottom/left edge
                x0 = rng.randint(150, max(151, ew - ow - 50))
                y0 = rng.randint(20, max(21, eh - oh - 120))
                cand_box = [float(x0), float(y0), float(x0 + ow), float(y0 + oh)]
                if any(box_iou_xyxy(cand_box, pb) >= 0.05 for pb in placed_boxes):
                    continue
                # Soft drop shadow
                sx = min(ew - ow, x0 + rng.randint(3, 8))
                sy = min(eh - oh, y0 + rng.randint(3, 9))
                sh_mask = cv2.GaussianBlur((obj_mask > 0).astype(np.float32), (11, 11), 3.0) * rng.uniform(0.12, 0.24)
                roi_sh = canvas[sy : sy + oh, sx : sx + ow].astype(np.float32)
                canvas[sy : sy + oh, sx : sx + ow] = np.clip(roi_sh * (1.0 - sh_mask[:, :, None]), 0, 255).astype(np.uint8)

                donor_p50 = float(donor.get("src_p50", 128.0))
                exp_scale = float(np.clip(canvas_p50 / max(40.0, donor_p50), 0.70, 1.45)) * rng.uniform(0.92, 1.08)
                obj_mod = np.clip(obj_bgr.astype(np.float32) * exp_scale + rng.uniform(-6, 6), 0, 255)
                alpha = cv2.GaussianBlur((obj_mask > 0).astype(np.float32), (3, 3), 0.7)[:, :, None]
                roi = canvas[y0 : y0 + oh, x0 : x0 + ow].astype(np.float32)
                canvas[y0 : y0 + oh, x0 : x0 + ow] = np.clip(obj_mod * alpha + roi * (1.0 - alpha), 0, 255).astype(np.uint8)

                full_mask = np.zeros((eh, ew), dtype=bool)
                full_mask[y0 : y0 + oh, x0 : x0 + ow] = obj_mask > 0
                poly_px, _, _ = mask_to_polygon_checked(full_mask, min_raster_iou=0.95)
                if poly_px is not None:
                    coords = [f"{max(0.0, min(1.0, float(px) / ew)):.6f} {max(0.0, min(1.0, float(py) / eh)):.6f}" for px, py in poly_px]
                    yolo_lines.append(f"{cid} " + " ".join(coords))
                    placed_boxes.append(cand_box)
                    vis_polys.append((cid, poly_px))
                    paste_cls_inst[TARGET_3CLASS[cid]] += 1
                    paste_src_inst[f"{donor['tag']}:{TARGET_3CLASS[cid]}"] += 1
                    break

        if not yolo_lines:
            continue
        dst_stem = f"wbpaste__p{i:04d}"
        cv2.imwrite(str(tr_img / f"{dst_stem}.jpg"), canvas, [cv2.IMWRITE_JPEG_QUALITY, 92])
        (tr_lbl / f"{dst_stem}.txt").write_text("\n".join(yolo_lines) + "\n", encoding="utf-8")
        paste_written += 1
        paste_exp_counts[exp_bucket] += 1
        if len(qc_tiles) < 20 and i % max(1, args.paste_count // 20) == 0:
            vis = canvas.copy()
            for cid, poly in vis_polys:
                cv2.polylines(vis, [poly.astype(np.int32)], True, CLASS_COLORS_BGR[cid], 3)
            qc_tiles.append((vis, f"#{i:03d} {exp_bucket[0].upper()} {len(vis_polys)}obj"))

    make_contact_sheet(qc_tiles, out_dir / "qc_field_paste.jpg", cols=5, tile_w=320, tile_h=200)

    # 5) Stage-1 stratified replay (train & val)
    s1_train_sel = stratified_sample_split(stage1_dir, "train", args.replay_train, rng, field_val_shas)
    s1_train_sources: Counter[str] = Counter()
    for p, lp, stag in s1_train_sel:
        dst_name = f"s1__{p.name}"
        link_or_copy(p, tr_img / dst_name, "hardlink")
        link_or_copy(lp, tr_lbl / f"s1__{lp.name}", "hardlink")
        s1_train_sources[stag] += 1

    s1_val_sel = stratified_sample_split(stage1_dir, "val", args.replay_val, rng, field_val_shas)
    s1_val_sources: Counter[str] = Counter()
    for p, lp, stag in s1_val_sel:
        dst_name = f"s1val__{p.name}"
        link_or_copy(p, va_img / dst_name, "hardlink")
        link_or_copy(lp, va_lbl / f"s1val__{lp.name}", "hardlink")
        s1_val_sources[stag] += 1

    # Write training data.yaml (no test key) and standalone field_val YAML
    data_yaml = {
        "path": ".",
        "train": "train/images",
        "val": "val/images",
        "nc": 3,
        "names": TARGET_3CLASS,
    }
    (out_dir / "data.yaml").write_text(yaml.safe_dump(data_yaml, sort_keys=False, allow_unicode=True), encoding="utf-8")

    fv_yaml = {
        "path": ".",
        "train": "field_val/images",
        "val": "field_val/images",
        "nc": 3,
        "names": TARGET_3CLASS,
    }
    (out_dir / "data_field_val.yaml").write_text(yaml.safe_dump(fv_yaml, sort_keys=False, allow_unicode=True), encoding="utf-8")

    # Assert zero leakage of field_val into train
    train_shas = {sha256_file(p) for p in tr_img.iterdir() if p.suffix.lower() in IMAGE_EXTS}
    leak = len(train_shas & field_val_shas)
    assert leak == 0, f"FATAL: field_val leaked into train: {leak}"

    manifest = {
        "output_dir": str(out_dir),
        "train_breakdown": {
            "field_train_repeated": field_train_written,
            "empty_bg_repeated": empty_written,
            "wb_paste": paste_written,
            "stage1_replay": len(s1_train_sel),
            "total": field_train_written + empty_written + paste_written + len(s1_train_sel),
        },
        "val_breakdown": {
            "field_val": field_val_count,
            "stage1_val_replay": len(s1_val_sel),
            "total": field_val_count + len(s1_val_sel),
        },
        "stage1_train_sources": dict(s1_train_sources),
        "stage1_val_sources": dict(s1_val_sources),
        "paste_donor_pools": donor_stats,
        "paste_class_instances": dict(sorted(paste_cls_inst.items())),
        "paste_source_instances": dict(sorted(paste_src_inst.items())),
        "paste_exposure_buckets": dict(sorted(paste_exp_counts.items())),
        "field_val_train_sha_overlap": leak,
        "seed": args.seed,
    }
    (out_dir / "field_mix_manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[field-mix] DONE train={manifest['train_breakdown']} val={manifest['val_breakdown']} leak={leak}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
