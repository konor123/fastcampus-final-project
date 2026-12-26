#!/usr/bin/env python3
"""Segment single-item clean-background TrashNet OTHER categories (paper, cardboard, trash) via SAM2."""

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
from bbox_to_sam2_seg import (  # noqa: E402
    largest_component,
    load_sam,
    make_contact_sheet,
    mask_to_polygon_checked,
)

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
TARGET_3CLASS: dict[int, str] = {0: "pet", 1: "can", 2: "other"}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def estimate_fg_box(img_bgr: np.ndarray) -> tuple[list[float], tuple[float, float]]:
    h, w = img_bgr.shape[:2]
    lab = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2LAB).astype(np.float32)
    pw = max(6, w // 12)
    ph = max(6, h // 12)
    corners = np.concatenate(
        [
            lab[:ph, :pw].reshape(-1, 3),
            lab[:ph, -pw:].reshape(-1, 3),
            lab[-ph:, :pw].reshape(-1, 3),
            lab[-ph:, -pw:].reshape(-1, 3),
        ],
        axis=0,
    )
    bg_med = np.median(corners, axis=0)
    dist = np.linalg.norm(lab - bg_med, axis=2)
    dist_u8 = np.clip(dist * 3.0, 0, 255).astype(np.uint8)
    _, bw = cv2.threshold(dist_u8, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    kern = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    bw = cv2.morphologyEx(bw, cv2.MORPH_OPEN, kern)
    bw = cv2.morphologyEx(bw, cv2.MORPH_CLOSE, kern)

    ys, xs = np.where(bw > 0)
    if xs.size < 0.015 * h * w or xs.size > 0.85 * h * w:
        return [w * 0.12, h * 0.12, w * 0.88, h * 0.88], (w * 0.5, h * 0.5)
    # Use 2..98 percentile to suppress stray corner specs
    x1 = max(0.0, float(np.percentile(xs, 1)) - 6.0)
    y1 = max(0.0, float(np.percentile(ys, 1)) - 6.0)
    x2 = min(float(w), float(np.percentile(xs, 99)) + 6.0)
    y2 = min(float(h), float(np.percentile(ys, 99)) + 6.0)
    cx = float(np.median(xs))
    cy = float(np.median(ys))
    if (x2 - x1) < 20 or (y2 - y1) < 20:
        return [w * 0.12, h * 0.12, w * 0.88, h * 0.88], (w * 0.5, h * 0.5)
    return [x1, y1, x2, y2], (cx, cy)


def outer_band_occupancy(mask_bool: np.ndarray, band_frac: float = 0.02) -> float:
    h, w = mask_bool.shape[:2]
    bh = max(2, int(round(h * band_frac)))
    bw = max(2, int(round(w * band_frac)))
    band = np.zeros((h, w), dtype=bool)
    band[:bh, :] = True
    band[-bh:, :] = True
    band[:, :bw] = True
    band[:, -bw:] = True
    total = int(band.sum())
    return float((mask_bool & band).sum()) / max(1, total)


def segment_tabletop_item(
    sam_model: Any,
    img_bgr: np.ndarray,
    min_area_frac: float = 0.02,
    max_area_frac: float = 0.70,
    max_border_occ: float = 0.01,
    min_dom_cc: float = 0.90,
    min_raster_iou: float = 0.97,
) -> tuple[np.ndarray | None, np.ndarray | None, dict[str, Any]]:
    h, w = img_bgr.shape[:2]
    fg_box, (cx, cy) = estimate_fg_box(img_bgr)
    pad = max(6.0, min(w, h) * 0.03)
    neg_pts = [[pad, pad], [w - pad, pad], [pad, h - pad], [w - pad, h - pad]]
    pts = [[cx, cy]] + neg_pts
    lbls = [1, 0, 0, 0, 0]

    candidates = [
        {"bboxes": [fg_box], "points": [pts], "labels": [lbls]},
        {"points": [pts], "labels": [lbls]},
    ]
    last_info: dict[str, Any] = {"reason": "no_mask"}
    for prompt in candidates:
        res = sam_model.predict(source=img_bgr, verbose=False, **prompt)
        if not res or res[0].masks is None or len(res[0].masks.data) == 0:
            last_info = {"reason": "sam_empty"}
            continue
        mk = res[0].masks.data[0].cpu().numpy()
        if mk.shape != (h, w):
            mk = cv2.resize(mk.astype(np.float32), (w, h), interpolation=cv2.INTER_NEAREST)
        mask_bool = mk > 0.5
        mask_cc, dom_cc = largest_component(mask_bool)
        if dom_cc < min_dom_cc:
            last_info = {"reason": "fragmented_cc", "dom_cc": round(dom_cc, 4)}
            continue
        area_frac = float(mask_cc.sum()) / float(h * w)
        if area_frac < min_area_frac or area_frac > max_area_frac:
            last_info = {"reason": "area_frac_oob", "area_frac": round(area_frac, 4)}
            continue
        border_occ = outer_band_occupancy(mask_cc, 0.02)
        if border_occ >= max_border_occ:
            last_info = {"reason": "border_touch", "border_occ": round(border_occ, 4)}
            continue
        poly_px, riou, preason = mask_to_polygon_checked(mask_cc, min_raster_iou=min_raster_iou)
        if poly_px is None:
            last_info = {"reason": preason, "raster_iou": round(riou, 4)}
            continue
        return poly_px, mask_cc, {
            "reason": "ok",
            "area_frac": round(area_frac, 4),
            "border_occ": round(border_occ, 5),
            "dom_cc": round(dom_cc, 4),
            "raster_iou": round(riou, 4),
            "num_pts": int(len(poly_px)),
        }
    return None, None, last_info


def link_or_copy(src: Path, dst: Path, mode: str) -> None:
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    if mode == "hardlink":
        os.link(src.resolve(), dst)
    elif mode == "symlink":
        os.symlink(src.resolve(), dst)
    else:
        shutil.copy2(src, dst)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="클린 배경 TrashNet OTHER 항목을 SAM2로 3클래스 YOLO-seg(2:other)로 변환")
    p.add_argument("--input", required=True, help="카테고리 하위폴더를 가진 루트 디렉터리")
    p.add_argument("--categories", default="paper,cardboard,trash", help="사용할 하위 폴더명(쉼표 구분)")
    p.add_argument("--output", required=True)
    p.add_argument("--sam-model", default="sam2.1_b.pt")
    p.add_argument("--min-area-frac", type=float, default=0.02)
    p.add_argument("--max-area-frac", type=float, default=0.70)
    p.add_argument("--max-border-occ", type=float, default=0.01)
    p.add_argument("--min-dom-cc", type=float, default=0.90)
    p.add_argument("--min-raster-iou", type=float, default=0.97)
    p.add_argument("--split", default="0.70,0.15,0.15")
    p.add_argument("--link-mode", choices=("hardlink", "symlink", "copy"), default="hardlink")
    p.add_argument("--portable-yaml", action="store_true")
    p.add_argument("--seed", type=int, default=42)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    in_dir = Path(args.input).expanduser().resolve()
    out_dir = Path(args.output).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    cats = [c.strip() for c in args.categories.split(",") if c.strip()]
    r_train, r_val, r_test = [float(x) for x in args.split.split(",")]
    sam_model, used_sam = load_sam(args.sam_model)

    candidates: list[dict[str, Any]] = []
    seen_sha: set[str] = set()
    dup_skipped = 0
    for cat in cats:
        cat_dir = in_dir / cat
        if not cat_dir.is_dir():
            print(f"[warn] missing category dir: {cat_dir}", file=sys.stderr)
            continue
        for p in sorted(cat_dir.rglob("*")):
            if not p.is_file() or p.suffix.lower() not in IMAGE_EXTS:
                continue
            digest = sha256_file(p)
            if digest in seen_sha:
                dup_skipped += 1
                continue
            seen_sha.add(digest)
            candidates.append({"path": p, "cat": cat, "sha256": digest})

    kept_by_cat: dict[str, list[dict[str, Any]]] = defaultdict(list)
    fail_reasons: Counter[str] = Counter()
    fail_by_cat: dict[str, int] = Counter()
    qc_ok_tiles: list[tuple[np.ndarray, str]] = []
    qc_drop_tiles: list[tuple[np.ndarray, str]] = []

    for idx, rec in enumerate(candidates, 1):
        p = rec["path"]
        img = cv2.imread(str(p))
        if img is None:
            fail_reasons["corrupt_image"] += 1
            fail_by_cat[rec["cat"]] += 1
            continue
        h, w = img.shape[:2]
        poly_px, mask_cc, info = segment_tabletop_item(
            sam_model,
            img,
            min_area_frac=args.min_area_frac,
            max_area_frac=args.max_area_frac,
            max_border_occ=args.max_border_occ,
            min_dom_cc=args.min_dom_cc,
            min_raster_iou=args.min_raster_iou,
        )
        if poly_px is None or mask_cc is None:
            fail_reasons[str(info.get("reason", "qc_fail"))] += 1
            fail_by_cat[rec["cat"]] += 1
            if len(qc_drop_tiles) < 20:
                vis = img.copy()
                qc_drop_tiles.append((vis, f"DROP {rec['cat']} {info.get('reason','')}"))
            continue

        coords = [f"{max(0.0, min(1.0, float(px) / w)):.6f} {max(0.0, min(1.0, float(py) / h)):.6f}" for px, py in poly_px]
        rec["line"] = "2 " + " ".join(coords)
        rec["qc"] = info
        kept_by_cat[rec["cat"]].append(rec)
        if len(qc_ok_tiles) < 20 and (idx % max(1, len(candidates) // 20) == 1):
            vis = img.copy()
            col = np.array([210, 140, 240], dtype=np.uint8)
            vis[mask_cc] = (vis[mask_cc] * 0.55 + col * 0.45).astype(np.uint8)
            cv2.polylines(vis, [poly_px.astype(np.int32)], True, (0, 230, 255), 2)
            qc_ok_tiles.append((vis, f"OK {rec['cat']} {info['area_frac']*100:.0f}%"))
        if idx % 200 == 0 or idx == len(candidates):
            kept_tot = sum(len(v) for v in kept_by_cat.values())
            print(f"[tabletop-sam2] {idx}/{len(candidates)} kept={kept_tot} fail={sum(fail_reasons.values())}", flush=True)

    rng = random.Random(args.seed)
    assigned: dict[str, list[dict[str, Any]]] = {"train": [], "val": [], "test": []}
    for cat in sorted(kept_by_cat.keys()):
        items = list(kept_by_cat[cat])
        rng.shuffle(items)
        n = len(items)
        n_val = round(n * r_val / (r_train + r_val + r_test))
        n_test = round(n * r_test / (r_train + r_val + r_test))
        n_train = max(0, n - n_val - n_test)
        assigned["train"].extend(items[:n_train])
        assigned["val"].extend(items[n_train : n_train + n_val])
        assigned["test"].extend(items[n_train + n_val :])

    written: dict[str, int] = {}
    for split in ("train", "val", "test"):
        recs = assigned[split]
        if not recs:
            continue
        img_out = out_dir / split / "images"
        lbl_out = out_dir / split / "labels"
        img_out.mkdir(parents=True, exist_ok=True)
        lbl_out.mkdir(parents=True, exist_ok=True)
        used: set[str] = set()
        for rec in recs:
            src: Path = rec["path"]
            fname = f"{rec['cat']}__{src.name}"
            if fname in used:
                p = Path(fname)
                k = 1
                while f"{p.stem}_{k}{p.suffix}" in used:
                    k += 1
                fname = f"{p.stem}_{k}{p.suffix}"
            used.add(fname)
            link_or_copy(src, img_out / fname, args.link_mode)
            (lbl_out / f"{Path(fname).stem}.txt").write_text(rec["line"] + "\n", encoding="utf-8")
        written[split] = len(recs)

    data_yaml: dict[str, Any] = {
        "path": "." if args.portable_yaml else str(out_dir),
        "train": "train/images",
        "val": "val/images" if "val" in written else "train/images",
        "nc": 3,
        "names": TARGET_3CLASS,
    }
    if "test" in written:
        data_yaml["test"] = "test/images"
    (out_dir / "data.yaml").write_text(yaml.safe_dump(data_yaml, sort_keys=False, allow_unicode=True), encoding="utf-8")

    make_contact_sheet(qc_ok_tiles, out_dir / "qc_trashnet.jpg", cols=5)
    make_contact_sheet(qc_drop_tiles, out_dir / "qc_trashnet_dropped.jpg", cols=5)

    total_scanned = len(candidates)
    total_kept = sum(written.values())
    report = {
        "input_dir": str(in_dir),
        "categories": cats,
        "output_dir": str(out_dir),
        "sam_model": used_sam,
        "total_scanned_unique": total_scanned,
        "dup_skipped": dup_skipped,
        "total_kept": total_kept,
        "pass_rate": round(total_kept / max(1, total_scanned), 4),
        "written": written,
        "kept_by_category": {k: len(v) for k, v in sorted(kept_by_cat.items())},
        "failed_by_category": dict(sorted(fail_by_cat.items())),
        "fail_reasons": dict(sorted(fail_reasons.items(), key=lambda kv: -kv[1])),
        "qc_cfg": {
            "min_area_frac": args.min_area_frac,
            "max_area_frac": args.max_area_frac,
            "max_border_occ": args.max_border_occ,
            "min_dom_cc": args.min_dom_cc,
            "min_raster_iou": args.min_raster_iou,
        },
    }
    (out_dir / "tabletop_sam2_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[tabletop-sam2] DONE scanned={total_scanned} kept={total_kept} ({report['pass_rate']*100:.1f}%) fail={dict(fail_reasons)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
