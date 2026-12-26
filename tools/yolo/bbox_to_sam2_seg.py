#!/usr/bin/env python3
"""Convert 2-class bbox YOLO dataset (plastic-bottle-and-can) to 3-class YOLO-seg using SAM2 with strict QC."""

from __future__ import annotations

import argparse
import json
import os
import random
import shutil
import sys
from collections import Counter
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import yaml

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
TARGET_3CLASS: dict[int, str] = {0: "pet", 1: "can", 2: "other"}
CLASS_COLORS_BGR = {0: (235, 190, 40), 1: (70, 210, 120), 2: (210, 140, 240)}


def box_iou_xyxy(a: np.ndarray | list[float], b: np.ndarray | list[float]) -> float:
    x1 = max(float(a[0]), float(b[0]))
    y1 = max(float(a[1]), float(b[1]))
    x2 = min(float(a[2]), float(b[2]))
    y2 = min(float(a[3]), float(b[3]))
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    if inter <= 0.0:
        return 0.0
    aa = max(0.0, float(a[2]) - float(a[0])) * max(0.0, float(a[3]) - float(a[1]))
    ab = max(0.0, float(b[2]) - float(b[0])) * max(0.0, float(b[3]) - float(b[1]))
    denom = aa + ab - inter
    return inter / denom if denom > 0.0 else 0.0


def mask_iou(a: np.ndarray, b: np.ndarray) -> float:
    inter = int(np.logical_and(a, b).sum())
    union = int(np.logical_or(a, b).sum())
    return (inter / union) if union > 0 else 0.0


def largest_component(mask_bool: np.ndarray) -> tuple[np.ndarray, float]:
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(mask_bool.astype(np.uint8), connectivity=8)
    total = int(mask_bool.sum())
    if num_labels <= 1 or total == 0:
        return np.zeros_like(mask_bool, dtype=bool), 0.0
    areas = stats[1:, cv2.CC_STAT_AREA]
    best_idx = 1 + int(np.argmax(areas))
    best_area = int(areas[best_idx - 1])
    return (labels == best_idx), (best_area / total)


def mask_to_polygon_checked(
    mask_cc: np.ndarray,
    min_raster_iou: float = 0.97,
    max_points: int = 120,
) -> tuple[np.ndarray | None, float, str]:
    h, w = mask_cc.shape[:2]
    contours, _ = cv2.findContours(mask_cc.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not contours:
        return None, 0.0, "no_contour"
    cnt = max(contours, key=cv2.contourArea)
    peri = cv2.arcLength(cnt, True)
    if peri <= 0.0:
        return None, 0.0, "zero_perimeter"

    # Try progressively finer approxPolyDP until raster IoU >= min_raster_iou
    best_poly = None
    best_iou = 0.0
    for eps_frac in (0.004, 0.002, 0.001, 0.0005, 0.00025):
        approx = cv2.approxPolyDP(cnt, eps_frac * peri, True)
        if len(approx) < 3:
            continue
        poly_px = approx.reshape(-1, 2)
        raster = np.zeros((h, w), dtype=np.uint8)
        cv2.fillPoly(raster, [poly_px.astype(np.int32)], 1)
        riou = mask_iou(mask_cc, raster > 0)
        if riou > best_iou:
            best_iou = riou
            best_poly = poly_px
        if riou >= min_raster_iou and len(poly_px) <= max_points:
            return poly_px, riou, "ok"
        if riou >= min_raster_iou:
            # Fine polygon passed IoU; accept even if > max_points (up to 400 cap)
            if len(poly_px) <= 400:
                return poly_px, riou, "ok"
    if best_poly is not None and best_iou >= min_raster_iou:
        return best_poly, best_iou, "ok"
    return None, best_iou, "low_raster_iou"


def evaluate_mask_qc(
    raw_mask: np.ndarray,
    gt_xyxy: list[float],
    min_box_iou: float = 0.75,
    min_area_ratio: float = 0.25,
    max_area_ratio: float = 0.98,
    min_inside_frac: float = 0.95,
    min_dom_cc: float = 0.85,
    min_area_640: float = 256.0,
    min_raster_iou: float = 0.97,
) -> tuple[np.ndarray | None, np.ndarray | None, dict[str, Any]]:
    h, w = raw_mask.shape[:2]
    x1, y1, x2, y2 = [float(v) for v in gt_xyxy]
    x1c, y1c = max(0, min(w - 1, int(round(x1)))), max(0, min(h - 1, int(round(y1))))
    x2c, y2c = max(x1c + 1, min(w, int(round(x2)))), max(y1c + 1, min(h, int(round(y2))))
    box_area = max(1.0, (x2 - x1) * (y2 - y1))

    mask_bool = raw_mask > 0.5
    raw_area = int(mask_bool.sum())
    if raw_area == 0:
        return None, None, {"reason": "empty_mask"}

    mask_cc, dom_cc = largest_component(mask_bool)
    cc_area = int(mask_cc.sum())
    if dom_cc < min_dom_cc:
        return None, None, {"reason": "fragmented_cc", "dom_cc": round(dom_cc, 4)}

    area_ratio = cc_area / box_area
    if area_ratio < min_area_ratio or area_ratio > max_area_ratio:
        return None, None, {"reason": "area_ratio_oob", "area_ratio": round(area_ratio, 4)}

    inside_area = int(mask_cc[y1c:y2c, x1c:x2c].sum())
    inside_frac = inside_area / max(1, cc_area)
    if inside_frac < min_inside_frac:
        return None, None, {"reason": "outside_gt_box", "inside_frac": round(inside_frac, 4)}

    ys, xs = np.where(mask_cc)
    m_xyxy = [float(xs.min()), float(ys.min()), float(xs.max() + 1), float(ys.max() + 1)]
    biou = box_iou_xyxy(m_xyxy, [x1, y1, x2, y2])
    if biou < min_box_iou:
        return None, None, {"reason": "low_box_iou", "box_iou": round(biou, 4)}

    area_640 = cc_area * ((640.0 / max(1, max(w, h))) ** 2)
    if area_640 < min_area_640:
        return None, None, {"reason": "too_small_at_640", "area_640": round(area_640, 1)}

    poly_px, riou, poly_reason = mask_to_polygon_checked(mask_cc, min_raster_iou=min_raster_iou)
    if poly_px is None:
        return None, None, {"reason": poly_reason, "raster_iou": round(riou, 4)}

    return poly_px, mask_cc, {
        "reason": "ok",
        "box_iou": round(biou, 4),
        "area_ratio": round(area_ratio, 4),
        "inside_frac": round(inside_frac, 4),
        "dom_cc": round(dom_cc, 4),
        "area_640": round(area_640, 1),
        "raster_iou": round(riou, 4),
        "num_pts": int(len(poly_px)),
    }


def make_contact_sheet(tiles: list[tuple[np.ndarray, str]], out_path: Path, cols: int = 5, tile_w: int = 280, tile_h: int = 280) -> None:
    if not tiles:
        return
    rows = (len(tiles) + cols - 1) // cols
    sheet = np.full((rows * tile_h, cols * tile_w, 3), 24, dtype=np.uint8)
    for idx, (img, caption) in enumerate(tiles):
        r, c = divmod(idx, cols)
        resized = cv2.resize(img, (tile_w, tile_h), interpolation=cv2.INTER_AREA)
        cv2.rectangle(resized, (0, 0), (tile_w, 24), (16, 18, 22), -1)
        cv2.putText(resized, caption[:34], (6, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (240, 244, 248), 1, cv2.LINE_AA)
        y0, x0 = r * tile_h, c * tile_w
        sheet[y0 : y0 + tile_h, x0 : x0 + tile_w] = resized
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out_path), sheet, [cv2.IMWRITE_JPEG_QUALITY, 88])


def overlay_sample(img: np.ndarray, items: list[tuple[int, list[float], np.ndarray | None, str]]) -> np.ndarray:
    vis = img.copy()
    for cid, xyxy, mask_cc, status in items:
        col = CLASS_COLORS_BGR.get(cid, (180, 180, 180)) if status == "ok" else (40, 40, 240)
        if mask_cc is not None:
            mcol = np.array(col, dtype=np.uint8)
            vis[mask_cc] = (vis[mask_cc] * 0.55 + mcol * 0.45).astype(np.uint8)
        x1, y1, x2, y2 = [int(round(v)) for v in xyxy]
        cv2.rectangle(vis, (x1, y1), (x2, y2), col, 2)
        tag = f"{TARGET_3CLASS.get(cid, cid)}" + ("" if status == "ok" else f"!{status[:8]}")
        cv2.putText(vis, tag, (x1, max(16, y1 - 4)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 2, cv2.LINE_AA)
    return vis


def load_sam(model_name: str):
    from ultralytics import SAM

    candidates = [model_name]
    if model_name == "sam2.1_b.pt":
        candidates.append("sam2.1_s.pt")
    last_err = None
    for cand in candidates:
        try:
            m = SAM(cand)
            print(f"[sam2] loaded {cand}")
            return m, cand
        except Exception as exc:
            last_err = exc
            print(f"[warn] failed to load {cand}: {exc}", file=sys.stderr)
    raise RuntimeError(f"SAM2 모델을 불러오지 못했습니다: {last_err}")


def segment_image_boxes(
    sam_model: Any,
    img_bgr: np.ndarray,
    gt_boxes: list[tuple[int, list[float]]],
    qc_cfg: dict[str, float],
) -> tuple[bool, list[str], list[tuple[int, list[float], np.ndarray | None, str]], list[str], int]:
    """Segment all boxes in an image. Returns (all_ok, yolo_lines, vis_items, fail_reasons, retries)."""
    h, w = img_bgr.shape[:2]
    boxes_only = [b for _, b in gt_boxes]
    yolo_lines: list[str] = []
    vis_items: list[tuple[int, list[float], np.ndarray | None, str]] = []
    fail_reasons: list[str] = []
    retries = 0
    all_ok = True

    res = sam_model.predict(source=img_bgr, bboxes=boxes_only, verbose=False)
    masks_tensor = res[0].masks.data if (res and res[0].masks is not None) else None
    if masks_tensor is None or len(masks_tensor) != len(gt_boxes):
        return False, [], [(c, b, None, "sam_mismatch") for c, b in gt_boxes], ["sam_mismatch"], 0

    masks_np = masks_tensor.cpu().numpy()
    for idx, (cid, xyxy) in enumerate(gt_boxes):
        mk = masks_np[idx]
        if mk.shape != (h, w):
            mk = cv2.resize(mk.astype(np.float32), (w, h), interpolation=cv2.INTER_NEAREST)
        poly_px, mask_cc, info = evaluate_mask_qc(mk, xyxy, **qc_cfg)
        if poly_px is None:
            # Retry once with bbox + positive center point
            retries += 1
            cx = (xyxy[0] + xyxy[2]) * 0.5
            cy = (xyxy[1] + xyxy[3]) * 0.5
            r2 = sam_model.predict(
                source=img_bgr,
                bboxes=[xyxy],
                points=[[[cx, cy]]],
                labels=[[1]],
                verbose=False,
            )
            if r2 and r2[0].masks is not None and len(r2[0].masks.data) >= 1:
                mk2 = r2[0].masks.data[0].cpu().numpy()
                if mk2.shape != (h, w):
                    mk2 = cv2.resize(mk2.astype(np.float32), (w, h), interpolation=cv2.INTER_NEAREST)
                poly_px, mask_cc, info = evaluate_mask_qc(mk2, xyxy, **qc_cfg)

        if poly_px is None:
            all_ok = False
            reason = str(info.get("reason", "qc_fail"))
            fail_reasons.append(reason)
            vis_items.append((cid, xyxy, None, reason))
        else:
            coords = []
            for px, py in poly_px:
                nx = max(0.0, min(1.0, float(px) / w))
                ny = max(0.0, min(1.0, float(py) / h))
                coords.append(f"{nx:.6f} {ny:.6f}")
            yolo_lines.append(f"{cid} " + " ".join(coords))
            vis_items.append((cid, xyxy, mask_cc, "ok"))

    return all_ok, yolo_lines, vis_items, fail_reasons, retries


def parse_yolo_label_file(lbl_path: Path, w: int, h: int, cls_remap: dict[int, int]) -> tuple[list[tuple[int, list[float]]], list[str], int]:
    """Return (bbox_items[(new_cid, xyxy)], existing_poly_lines, skipped_lines)."""
    bbox_items: list[tuple[int, list[float]]] = []
    poly_lines: list[str] = []
    skipped = 0
    for raw in lbl_path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = raw.strip()
        if not line:
            continue
        toks = line.split()
        raw_cid = int(toks[0])
        if raw_cid not in cls_remap:
            skipped += 1
            continue
        new_cid = cls_remap[raw_cid]
        if len(toks) == 5:
            cx, cy, bw, bh = [float(t) for t in toks[1:]]
            x1 = max(0.0, (cx - bw * 0.5) * w)
            y1 = max(0.0, (cy - bh * 0.5) * h)
            x2 = min(float(w), (cx + bw * 0.5) * w)
            y2 = min(float(h), (cy + bh * 0.5) * h)
            if x2 - x1 >= 2.0 and y2 - y1 >= 2.0:
                bbox_items.append((new_cid, [x1, y1, x2, y2]))
            else:
                skipped += 1
        elif len(toks) >= 7 and len(toks) % 2 == 1:
            poly_lines.append(f"{new_cid} " + " ".join(toks[1:]))
        else:
            skipped += 1
    return bbox_items, poly_lines, skipped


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
    p = argparse.ArgumentParser(description="YOLO bbox 데이터셋을 SAM2로 3클래스 YOLO-seg로 변환")
    p.add_argument("--input", required=True, help="원본 bbox YOLO 데이터셋 디렉터리")
    p.add_argument("--output", required=True, help="출력 YOLO-seg 디렉터리")
    p.add_argument("--sam-model", default="sam2.1_b.pt")
    p.add_argument("--min-box-iou", type=float, default=0.75)
    p.add_argument("--min-area-ratio", type=float, default=0.25)
    p.add_argument("--max-area-ratio", type=float, default=0.98)
    p.add_argument("--min-inside-frac", type=float, default=0.95)
    p.add_argument("--min-dom-cc", type=float, default=0.85)
    p.add_argument("--min-area-640", type=float, default=256.0)
    p.add_argument("--min-raster-iou", type=float, default=0.97)
    p.add_argument("--keep-empty", action="store_true", help="원본 빈 라벨(배경) 이미지 유지")
    p.add_argument("--sample-qc-only", type=int, default=0, help="지정 수만큼 bottle 우선 샘플링해 QC 시트만 생성")
    p.add_argument("--link-mode", choices=("hardlink", "symlink", "copy"), default="hardlink")
    p.add_argument("--portable-yaml", action="store_true")
    p.add_argument("--seed", type=int, default=42)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    in_dir = Path(args.input).expanduser().resolve()
    out_dir = Path(args.output).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    qc_cfg = {
        "min_box_iou": args.min_box_iou,
        "min_area_ratio": args.min_area_ratio,
        "max_area_ratio": args.max_area_ratio,
        "min_inside_frac": args.min_inside_frac,
        "min_dom_cc": args.min_dom_cc,
        "min_area_640": args.min_area_640,
        "min_raster_iou": args.min_raster_iou,
    }
    cls_remap = {0: 0, 1: 1}  # plastic/bottle -> 0:pet, can -> 1:can
    sam_model, used_sam = load_sam(args.sam_model)
    rng = random.Random(args.seed)

    if args.sample_qc_only > 0:
        img_dir = in_dir / "train" / "images"
        lbl_dir = in_dir / "train" / "labels"
        bottle_imgs: list[Path] = []
        for p in sorted(img_dir.iterdir()):
            if not p.is_file() or p.suffix.lower() not in IMAGE_EXTS:
                continue
            lp = lbl_dir / f"{p.stem}.txt"
            if not lp.is_file():
                continue
            txt = lp.read_text(encoding="utf-8", errors="replace")
            if any(ln.strip().startswith("0 ") for ln in txt.splitlines()):
                bottle_imgs.append(p)
        rng.shuffle(bottle_imgs)
        chosen = bottle_imgs[: args.sample_qc_only]
        tiles: list[tuple[np.ndarray, str]] = []
        ok_n = 0
        fail_c: Counter[str] = Counter()
        for idx, p in enumerate(chosen, 1):
            img = cv2.imread(str(p))
            if img is None:
                continue
            h, w = img.shape[:2]
            b_items, _, _ = parse_yolo_label_file(lbl_dir / f"{p.stem}.txt", w, h, cls_remap)
            if not b_items:
                continue
            all_ok, _, vis_items, fails, _ = segment_image_boxes(sam_model, img, b_items, qc_cfg)
            if all_ok:
                ok_n += 1
            else:
                fail_c.update(fails)
            cap = f"#{idx:02d} {'OK' if all_ok else 'DROP'} {len(b_items)}obj"
            tiles.append((overlay_sample(img, vis_items), cap))
        sheet_path = out_dir / f"qc_pbc_bottles_{len(tiles)}.jpg"
        make_contact_sheet(tiles, sheet_path, cols=5, tile_w=280, tile_h=280)
        rep = {
            "mode": "sample_qc_only",
            "sam_model": used_sam,
            "sampled": len(tiles),
            "qc_pass": ok_n,
            "qc_fail_reasons": dict(fail_c),
            "sheet_path": str(sheet_path),
            "qc_cfg": qc_cfg,
        }
        (out_dir / "sample_qc_report.json").write_text(json.dumps(rep, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"[sam2-qc] sampled={len(tiles)} pass={ok_n} fail={dict(fail_c)} sheet={sheet_path}")
        return 0

    written: dict[str, int] = {}
    quarantined: dict[str, int] = {}
    kept_empty: dict[str, int] = {}
    fail_reasons_total: Counter[str] = Counter()
    class_inst_by_split: dict[str, dict[str, int]] = {}
    total_retries = 0
    total_poly_preserved = 0
    total_skipped_lines = 0
    active_splits: list[str] = []

    for split in ("train", "val", "test"):
        img_dir = in_dir / split / "images"
        if not img_dir.is_dir() and split == "val":
            img_dir = in_dir / "valid" / "images"
        if not img_dir.is_dir():
            continue
        lbl_dir = img_dir.parent / "labels"
        out_img = out_dir / split / "images"
        out_lbl = out_dir / split / "labels"
        out_img.mkdir(parents=True, exist_ok=True)
        out_lbl.mkdir(parents=True, exist_ok=True)
        active_splits.append(split)

        imgs = sorted(p for p in img_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS)
        qc_tiles: list[tuple[np.ndarray, str]] = []
        qc_bad_tiles: list[tuple[np.ndarray, str]] = []
        cls_inst: Counter[str] = Counter()
        w_n = q_n = e_n = 0

        for idx, p in enumerate(imgs, 1):
            lp = lbl_dir / f"{p.stem}.txt"
            if not lp.is_file():
                q_n += 1
                fail_reasons_total["missing_label"] += 1
                continue
            img = cv2.imread(str(p))
            if img is None:
                q_n += 1
                fail_reasons_total["corrupt_image"] += 1
                continue
            h, w = img.shape[:2]
            b_items, poly_lines, sk = parse_yolo_label_file(lp, w, h, cls_remap)
            total_skipped_lines += sk
            total_poly_preserved += len(poly_lines)

            if not b_items and not poly_lines:
                if args.keep_empty:
                    link_or_copy(p, out_img / p.name, args.link_mode)
                    (out_lbl / f"{p.stem}.txt").write_text("", encoding="utf-8")
                    e_n += 1
                    w_n += 1
                continue

            seg_lines: list[str] = list(poly_lines)
            if b_items:
                all_ok, new_lines, vis_items, fails, retries = segment_image_boxes(sam_model, img, b_items, qc_cfg)
                total_retries += retries
                if not all_ok:
                    q_n += 1
                    fail_reasons_total.update(fails)
                    if len(qc_bad_tiles) < 20 and split == "train":
                        qc_bad_tiles.append((overlay_sample(img, vis_items), f"DROP {','.join(fails)[:20]}"))
                    continue
                seg_lines.extend(new_lines)
                if len(qc_tiles) < 20 and (split in ("train", "val")) and (idx % 17 == 1):
                    qc_tiles.append((overlay_sample(img, vis_items), f"OK {len(seg_lines)}obj"))

            link_or_copy(p, out_img / p.name, args.link_mode)
            (out_lbl / f"{p.stem}.txt").write_text("\n".join(seg_lines) + "\n", encoding="utf-8")
            for ln in seg_lines:
                cid = int(ln.split()[0])
                cls_inst[TARGET_3CLASS[cid]] += 1
            w_n += 1
            if idx % 250 == 0 or idx == len(imgs):
                print(f"[sam2] split={split} {idx}/{len(imgs)} kept={w_n} quarantined={q_n}", flush=True)

        written[split] = w_n
        quarantined[split] = q_n
        kept_empty[split] = e_n
        class_inst_by_split[split] = dict(sorted(cls_inst.items()))
        if qc_tiles:
            make_contact_sheet(qc_tiles, out_dir / f"qc_sample_{split}.jpg", cols=5)
        if qc_bad_tiles:
            make_contact_sheet(qc_bad_tiles, out_dir / f"qc_dropped_{split}.jpg", cols=5)

    data_yaml: dict[str, Any] = {
        "path": "." if args.portable_yaml else str(out_dir),
        "train": "train/images",
        "val": "val/images" if "val" in active_splits else "train/images",
        "nc": 3,
        "names": TARGET_3CLASS,
    }
    if "test" in active_splits:
        data_yaml["test"] = "test/images"
    (out_dir / "data.yaml").write_text(yaml.safe_dump(data_yaml, sort_keys=False, allow_unicode=True), encoding="utf-8")

    report = {
        "input_dir": str(in_dir),
        "output_dir": str(out_dir),
        "sam_model": used_sam,
        "qc_cfg": qc_cfg,
        "written": written,
        "quarantined": quarantined,
        "kept_empty": kept_empty,
        "total_retries": total_retries,
        "total_poly_preserved": total_poly_preserved,
        "total_skipped_lines": total_skipped_lines,
        "fail_reasons_total": dict(sorted(fail_reasons_total.items(), key=lambda kv: -kv[1])),
        "class_instances_by_split": class_inst_by_split,
    }
    (out_dir / "sam2_convert_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[sam2] DONE written={written} quarantined={quarantined} retries={total_retries}")
    print(f"[sam2] fail_reasons={dict(fail_reasons_total)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
