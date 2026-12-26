#!/usr/bin/env python3
"""Build TRAIN-only shared-background copy-paste synthetic scenes across all 3 classes (pet, can, other)."""

from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
from bbox_to_sam2_seg import box_iou_xyxy, make_contact_sheet, mask_to_polygon_checked  # noqa: E402

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
TARGET_3CLASS: dict[int, str] = {0: "pet", 1: "can", 2: "other"}
CLASS_COLORS_BGR = {0: (235, 190, 40), 1: (70, 210, 120), 2: (210, 140, 240)}


def extract_cutouts_from_train(
    tag: str,
    ds_dir: Path,
    allowed_cids: set[int] | None,
    max_per_class: int,
    rng: random.Random,
    erode_px: int = 1,
) -> dict[int, list[dict[str, Any]]]:
    """Strictly reads ONLY train/ split to prevent any val/test leakage."""
    img_dir = ds_dir / "train" / "images"
    lbl_dir = ds_dir / "train" / "labels"
    if not img_dir.is_dir() or not lbl_dir.is_dir():
        raise FileNotFoundError(f"[{tag}] train/images 또는 train/labels가 없습니다: {ds_dir}")

    imgs = sorted(p for p in img_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS)
    rng.shuffle(imgs)
    out: dict[int, list[dict[str, Any]]] = defaultdict(list)

    for p in imgs:
        if all(len(out[c]) >= max_per_class for c in (allowed_cids or {0, 1, 2})):
            break
        lp = lbl_dir / f"{p.stem}.txt"
        if not lp.is_file():
            continue
        lines = [ln.strip() for ln in lp.read_text(encoding="utf-8", errors="replace").splitlines() if ln.strip()]
        if not lines:
            continue
        # Quick precheck before decoding image
        parsed_objs = []
        for ln in lines:
            toks = ln.split()
            if len(toks) < 7 or len(toks) % 2 != 1:
                continue
            cid = int(toks[0])
            if allowed_cids is not None and cid not in allowed_cids:
                continue
            if len(out[cid]) >= max_per_class:
                continue
            coords = np.array([float(x) for x in toks[1:]], dtype=np.float32).reshape(-1, 2)
            parsed_objs.append((cid, coords))
        if not parsed_objs:
            continue
        img = cv2.imread(str(p))
        if img is None:
            continue
        h, w = img.shape[:2]
        for cid, coords in parsed_objs:
            if len(out[cid]) >= max_per_class:
                continue
            pts = np.stack([coords[:, 0] * w, coords[:, 1] * h], axis=1).astype(np.int32)
            x1, y1 = max(0, int(pts[:, 0].min())), max(0, int(pts[:, 1].min()))
            x2, y2 = min(w, int(pts[:, 0].max()) + 1), min(h, int(pts[:, 1].max()) + 1)
            bw, bh = x2 - x1, y2 - y1
            if bw < 28 or bh < 28:
                continue
            crop_bgr = img[y1:y2, x1:x2].copy()
            mask = np.zeros((bh, bw), dtype=np.uint8)
            cv2.fillPoly(mask, [pts - np.array([x1, y1], dtype=np.int32)], 255)
            fill_frac = float((mask > 0).mean())
            if fill_frac < 0.12:
                continue
            # Slight inward erosion for clean-background donors to remove white edge halo
            if erode_px > 0 and tag in ("trashnet", "pbc"):
                k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * erode_px + 1, 2 * erode_px + 1))
                eroded = cv2.erode(mask, k)
                if float((eroded > 0).sum()) >= 0.75 * float((mask > 0).sum()):
                    mask = eroded
            out[cid].append({"bgr": crop_bgr, "mask": mask, "cid": cid, "tag": tag, "src": p.name})
    return out


def make_shared_background(size: int, rng: random.Random) -> np.ndarray:
    """Create neutral/light tabletop background evenly shared across all 3 classes."""
    style = rng.choices(["light_matte", "warm_gray", "breadboard", "cool_table"], weights=[0.30, 0.25, 0.30, 0.15], k=1)[0]
    if style == "light_matte":
        base = rng.randint(178, 226)
        col = np.array([base + rng.randint(-6, 6), base + rng.randint(-5, 5), base + rng.randint(-5, 5)], dtype=np.float32)
    elif style == "warm_gray":
        base = rng.randint(160, 212)
        col = np.array([base - rng.randint(4, 14), base - rng.randint(0, 6), base + rng.randint(2, 10)], dtype=np.float32)
    elif style == "cool_table":
        base = rng.randint(135, 195)
        col = np.array([base + rng.randint(2, 12), base + rng.randint(-2, 6), base - rng.randint(2, 10)], dtype=np.float32)
    else:
        base = rng.randint(176, 214)
        col = np.array([base, base + rng.randint(-3, 3), base + rng.randint(-3, 3)], dtype=np.float32)

    bg = np.tile(col, (size, size, 1))
    # Smooth illumination gradient
    gx = np.linspace(-1.0, 1.0, size, dtype=np.float32)[None, :]
    gy = np.linspace(-1.0, 1.0, size, dtype=np.float32)[:, None]
    ang = rng.uniform(0, 2 * np.pi)
    grad = (gx * np.cos(ang) + gy * np.sin(ang)) * rng.uniform(8.0, 24.0)
    bg += grad[:, :, None]

    # Subtle sensor/surface noise
    noise = np.random.default_rng(rng.randint(0, 2**31 - 1)).normal(0.0, rng.uniform(1.5, 4.5), (size, size, 1))
    bg += noise
    bg_u8 = np.clip(bg, 0, 255).astype(np.uint8)

    if style == "breadboard":
        # Periodic M6 optical breadboard holes similar to D455F workbench
        step = rng.randint(24, 42)
        ox = rng.randint(0, step - 1)
        oy = rng.randint(0, step - 1)
        hole_r = max(2, int(round(step * rng.uniform(0.09, 0.14))))
        hole_c = rng.randint(52, 92)
        for y in range(oy, size, step):
            for x in range(ox, size, step):
                cv2.circle(bg_u8, (x, y), hole_r, (hole_c, hole_c + 2, hole_c + 4), -1)
    return bg_u8


def rotate_cutout(bgr: np.ndarray, mask: np.ndarray, angle_deg: float, target_long: int) -> tuple[np.ndarray, np.ndarray]:
    bh, bw = mask.shape[:2]
    scale = target_long / max(1, max(bh, bw))
    nw, nh = max(8, int(round(bw * scale))), max(8, int(round(bh * scale)))
    interp = cv2.INTER_AREA if scale < 1.0 else cv2.INTER_LINEAR
    bgr_s = cv2.resize(bgr, (nw, nh), interpolation=interp)
    mask_s = cv2.resize(mask, (nw, nh), interpolation=cv2.INTER_NEAREST)

    mat = cv2.getRotationMatrix2D((nw * 0.5, nh * 0.5), angle_deg, 1.0)
    cos = abs(mat[0, 0])
    sin = abs(mat[0, 1])
    rw = int(round(nh * sin + nw * cos)) + 4
    rh = int(round(nh * cos + nw * sin)) + 4
    mat[0, 2] += rw * 0.5 - nw * 0.5
    mat[1, 2] += rh * 0.5 - nh * 0.5

    bgr_r = cv2.warpAffine(bgr_s, mat, (rw, rh), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0))
    mask_r = cv2.warpAffine(mask_s, mat, (rw, rh), flags=cv2.INTER_NEAREST, borderMode=cv2.BORDER_CONSTANT, borderValue=0)
    return bgr_r, mask_r


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="TRAIN 전용 3클래스 공통 배경 랜덤 Copy-Paste 합성 생성기")
    p.add_argument("--source", action="append", required=True, help="tag=/path/to/3class_seg_dataset (반복 지정)")
    p.add_argument("--output", required=True)
    p.add_argument("--num-images", type=int, default=900)
    p.add_argument("--img-size", type=int, default=640)
    p.add_argument("--weights", default="0.35,0.30,0.35", help="pet,can,other 인스턴스 샘플링 비중")
    p.add_argument("--max-donor-per-class", type=int, default=450)
    p.add_argument("--max-trashnet-donors", type=int, default=160, help="TrashNet OTHER 도너 상한")
    p.add_argument("--seed", type=int, default=42)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    out_dir = Path(args.output).expanduser().resolve()
    img_out = out_dir / "train" / "images"
    lbl_out = out_dir / "train" / "labels"
    img_out.mkdir(parents=True, exist_ok=True)
    lbl_out.mkdir(parents=True, exist_ok=True)

    rng = random.Random(args.seed)
    pools: dict[int, list[dict[str, Any]]] = defaultdict(list)
    donor_stats: dict[str, dict[str, int]] = {}

    for spec in args.source:
        tag, path_str = spec.split("=", 1)
        tag = tag.strip()
        ds_dir = Path(path_str.strip()).expanduser().resolve()
        cap = args.max_trashnet_donors if tag == "trashnet" else args.max_donor_per_class
        allowed = {2} if tag == "trashnet" else {0, 1, 2}
        extracted = extract_cutouts_from_train(tag, ds_dir, allowed, cap, rng)
        donor_stats[tag] = {TARGET_3CLASS[k]: len(v) for k, v in sorted(extracted.items())}
        for cid, items in extracted.items():
            pools[cid].extend(items)

    for cid in (0, 1, 2):
        if not pools[cid]:
            print(f"[error] 클래스 {TARGET_3CLASS[cid]} 도너 마스크가 없습니다.", file=sys.stderr)
            return 2

    cls_weights = [float(x) for x in args.weights.split(",")]
    size = args.img_size
    cls_inst_counts: Counter[str] = Counter()
    donor_src_counts: Counter[str] = Counter()
    qc_tiles: list[tuple[np.ndarray, str]] = []

    for i in range(args.num_images):
        canvas = make_shared_background(size, rng)
        n_objs = rng.choices([1, 2, 3], weights=[0.25, 0.45, 0.30], k=1)[0]
        placed_boxes: list[list[float]] = []
        yolo_lines: list[str] = []
        vis_polys: list[tuple[int, np.ndarray]] = []

        for _ in range(n_objs):
            cid = rng.choices([0, 1, 2], weights=cls_weights, k=1)[0]
            donor = rng.choice(pools[cid])
            target_long = int(round(size * rng.uniform(0.10, 0.50)))
            angle = rng.uniform(0.0, 360.0)
            obj_bgr, obj_mask = rotate_cutout(donor["bgr"], donor["mask"], angle, target_long)
            oh, ow = obj_mask.shape[:2]
            if oh >= size - 8 or ow >= size - 8 or int((obj_mask > 0).sum()) < 64:
                continue

            # Find non-overlapping placement (IoU < 0.05)
            placed = False
            for _try in range(18):
                x0 = rng.randint(4, size - ow - 4)
                y0 = rng.randint(4, size - oh - 4)
                cand_box = [float(x0), float(y0), float(x0 + ow), float(y0 + oh)]
                if any(box_iou_xyxy(cand_box, pb) >= 0.05 for pb in placed_boxes):
                    continue
                # Soft drop shadow
                sx = min(size - ow, x0 + rng.randint(2, 6))
                sy = min(size - oh, y0 + rng.randint(2, 7))
                sh_mask = cv2.GaussianBlur((obj_mask > 0).astype(np.float32), (9, 9), 2.5) * rng.uniform(0.12, 0.25)
                roi_sh = canvas[sy : sy + oh, sx : sx + ow].astype(np.float32)
                canvas[sy : sy + oh, sx : sx + ow] = np.clip(roi_sh * (1.0 - sh_mask[:, :, None]), 0, 255).astype(np.uint8)

                # Slight brightness jitter for blending
                obj_mod = np.clip(obj_bgr.astype(np.float32) * rng.uniform(0.88, 1.12) + rng.uniform(-8, 8), 0, 255)
                alpha = cv2.GaussianBlur((obj_mask > 0).astype(np.float32), (3, 3), 0.7)[:, :, None]
                roi = canvas[y0 : y0 + oh, x0 : x0 + ow].astype(np.float32)
                canvas[y0 : y0 + oh, x0 : x0 + ow] = np.clip(obj_mod * alpha + roi * (1.0 - alpha), 0, 255).astype(np.uint8)

                full_mask = np.zeros((size, size), dtype=bool)
                full_mask[y0 : y0 + oh, x0 : x0 + ow] = obj_mask > 0
                poly_px, _, status = mask_to_polygon_checked(full_mask, min_raster_iou=0.95)
                if poly_px is not None:
                    coords = [f"{max(0.0, min(1.0, float(px) / size)):.6f} {max(0.0, min(1.0, float(py) / size)):.6f}" for px, py in poly_px]
                    yolo_lines.append(f"{cid} " + " ".join(coords))
                    placed_boxes.append(cand_box)
                    vis_polys.append((cid, poly_px))
                    cls_inst_counts[TARGET_3CLASS[cid]] += 1
                    donor_src_counts[f"{donor['tag']}:{TARGET_3CLASS[cid]}"] += 1
                    placed = True
                    break
            if not placed:
                continue

        if not yolo_lines:
            continue
        fname = f"paste_{i:04d}.jpg"
        cv2.imwrite(str(img_out / fname), canvas, [cv2.IMWRITE_JPEG_QUALITY, 92])
        (lbl_out / f"paste_{i:04d}.txt").write_text("\n".join(yolo_lines) + "\n", encoding="utf-8")

        if len(qc_tiles) < 20 and i % max(1, args.num_images // 20) == 0:
            vis = canvas.copy()
            for cid, poly in vis_polys:
                cv2.polylines(vis, [poly.astype(np.int32)], True, CLASS_COLORS_BGR[cid], 2)
            qc_tiles.append((vis, f"#{i:03d} {len(vis_polys)}obj"))

    written = len(list(img_out.glob("*.jpg")))
    data_yaml = {
        "path": ".",
        "train": "train/images",
        "val": "train/images",
        "nc": 3,
        "names": TARGET_3CLASS,
    }
    (out_dir / "data.yaml").write_text(yaml.safe_dump(data_yaml, sort_keys=False, allow_unicode=True), encoding="utf-8")
    make_contact_sheet(qc_tiles, out_dir / "qc_shared_bg_paste.jpg", cols=5)

    manifest = {
        "output_dir": str(out_dir),
        "train_only": True,
        "written_images": written,
        "donor_pool_sizes": donor_stats,
        "placed_instances_by_class": dict(sorted(cls_inst_counts.items())),
        "placed_instances_by_source_class": dict(sorted(donor_src_counts.items())),
        "seed": args.seed,
        "weights": cls_weights,
    }
    (out_dir / "paste_manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[paste] DONE images={written} class_instances={dict(cls_inst_counts)} sources={dict(donor_src_counts)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
