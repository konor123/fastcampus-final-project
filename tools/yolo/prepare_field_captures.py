#!/usr/bin/env python3
"""Prepare Stage-2 D455F field captures into grouped 3-class YOLO-seg drafts with full visual QC sheets."""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import shutil
import sys
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
from bbox_to_sam2_seg import (  # noqa: E402
    box_iou_xyxy,
    largest_component,
    load_sam,
    make_contact_sheet,
    mask_to_polygon_checked,
)

LABEL_TO_CID = {"pet": 0, "can": 1, "other": 2, "plastic": 0, "general": 2}
TARGET_3CLASS = {0: "pet", 1: "can", 2: "other"}
COLORS = {0: (235, 190, 40), 1: (70, 210, 120), 2: (210, 140, 240)}


def slugify(text: str) -> str:
    s = re.sub(r"[^a-zA-Z0-9_-]+", "_", (text or "").strip().lower()).strip("_")
    return s[:40]


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def is_border_artifact(xyxy: list[float], w: int, h: int, margin: int = 15) -> bool:
    x1, y1, x2, y2 = xyxy
    bw = x2 - x1
    bh = y2 - y1
    near_left = x2 <= margin
    near_right = x1 >= (w - margin)
    near_top = y2 <= margin
    near_bottom = y1 >= (h - margin)
    if near_left or near_right or near_top or near_bottom:
        return True
    # Also suppress extreme thin slivers hugging the side edge (e.g., [1258, 546, 1280, 625])
    if (x1 >= w - 35 and bw < 45) or (x2 <= 35 and bw < 45):
        return True
    if (y1 >= h - 35 and bh < 45) or (y2 <= 35 and bh < 45):
        return True
    return False


def box_contains_center(outer: list[float], inner: list[float]) -> bool:
    cx = (inner[0] + inner[2]) * 0.5
    cy = (inner[1] + inner[3]) * 0.5
    return outer[0] <= cx <= outer[2] and outer[1] <= cy <= outer[3]


def diff_fg_boxes(
    img_bgr: np.ndarray,
    empty_bg: np.ndarray,
    min_area: int = 1200,
    thresh: int = 16,
    border_margin: int = 15,
    roi_xyxy: tuple[int, int, int, int] = (160, 0, 1200, 680),
) -> list[tuple[list[float], tuple[float, float]]]:
    if img_bgr.shape != empty_bg.shape:
        return []
    h, w = img_bgr.shape[:2]
    rx1, ry1, rx2, ry2 = roi_xyxy
    diff = cv2.absdiff(cv2.GaussianBlur(img_bgr, (5, 5), 0), cv2.GaussianBlur(empty_bg, (5, 5), 0))
    gray = cv2.cvtColor(diff, cv2.COLOR_BGR2GRAY)
    max_ch = np.max(diff, axis=2)
    comb = np.maximum(gray, max_ch)
    roi_comb = comb[max(0, ry1):min(h, ry2), max(0, rx1):min(w, rx2)]
    if roi_comb.size == 0 or float(np.median(roi_comb)) > 18.0:
        return []
    _, bw = cv2.threshold(comb, thresh, 255, cv2.THRESH_BINARY)
    # Zero out outside workbench ROI (camera mount, bottom frame rail, extreme right edge)
    roi_mask = np.zeros_like(bw)
    roi_mask[max(0, ry1):min(h, ry2), max(0, rx1):min(w, rx2)] = 255
    bw = cv2.bitwise_and(bw, roi_mask)
    k_open = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    k_close = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (11, 11))
    bw = cv2.morphologyEx(bw, cv2.MORPH_OPEN, k_open)
    bw = cv2.morphologyEx(bw, cv2.MORPH_CLOSE, k_close)

    num, _labels, stats, centroids = cv2.connectedComponentsWithStats(bw, connectivity=8)
    out: list[tuple[list[float], tuple[float, float]]] = []
    for idx in range(1, num):
        area = int(stats[idx, cv2.CC_STAT_AREA])
        if area < min_area:
            continue
        x, y, cw, ch = [int(v) for v in stats[idx, :4]]
        box = [
            float(max(rx1, x - 8)),
            float(max(ry1, y - 8)),
            float(min(rx2, x + cw + 8)),
            float(min(ry2, y + ch + 8)),
        ]
        if is_border_artifact(box, w, h, margin=border_margin):
            continue
        if area > int(0.45 * w * h):
            continue
        out.append((box, (float(centroids[idx, 0]), float(centroids[idx, 1]))))
    out.sort(key=lambda it: (it[0][2] - it[0][0]) * (it[0][3] - it[0][1]), reverse=True)
    return out


def parse_capture_ts(meta: dict[str, Any], folder_name: str) -> float:
    tw = meta.get("t_capture_wall")
    if isinstance(tw, (int, float)) and tw > 0:
        return float(tw)
    m = re.match(r"^(\d{8}T\d{6})_(\d{3})Z", folder_name)
    if m:
        dt = datetime.strptime(m.group(1), "%Y%m%dT%H%M%S")
        return dt.timestamp() + int(m.group(2)) / 1000.0
    return 0.0


def select_prompt_boxes(
    img_bgr: np.ndarray,
    empty_bg: np.ndarray | None,
    meta: dict[str, Any],
    min_diff_area: int = 1200,
    border_margin: int = 15,
    roi_xyxy: tuple[int, int, int, int] = (160, 0, 1200, 680),
) -> tuple[list[tuple[list[float], tuple[float, float], str]], list[str]]:
    """Combine background-diff blobs with meta.json detections fallback & merged-blob splitting."""
    h, w = img_bgr.shape[:2]
    rx1, ry1, rx2, ry2 = roi_xyxy
    notes: list[str] = []

    raw_meta_dets: list[list[float]] = []
    for d in meta.get("detections", []):
        conf = float(d.get("conf", 0.0))
        xyxy = d.get("xyxy")
        if conf < 0.25 or not xyxy or len(xyxy) != 4:
            continue
        b = [max(0.0, float(xyxy[0])), max(0.0, float(xyxy[1])), min(float(w), float(xyxy[2])), min(float(h), float(xyxy[3]))]
        cx, cy = (b[0] + b[2]) * 0.5, (b[1] + b[3]) * 0.5
        if not (rx1 <= cx <= rx2 and ry1 <= cy <= ry2):
            continue
        if is_border_artifact(b, w, h, margin=border_margin):
            continue
        if (b[2] - b[0]) < 24 or (b[3] - b[1]) < 24:
            continue
        if any(box_iou_xyxy(b, prev) >= 0.50 for prev in raw_meta_dets):
            continue
        raw_meta_dets.append(b)

    diff_boxes = diff_fg_boxes(img_bgr, empty_bg, min_area=min_diff_area, border_margin=border_margin, roi_xyxy=roi_xyxy) if empty_bg is not None else []

    chosen: list[tuple[list[float], tuple[float, float], str]] = []
    if diff_boxes:
        for dbox, dcent in diff_boxes:
            contained = [mb for mb in raw_meta_dets if box_contains_center(dbox, mb)]
            distinct_contained: list[list[float]] = []
            for mb in contained:
                if not any(box_iou_xyxy(mb, eb) >= 0.30 for eb in distinct_contained):
                    distinct_contained.append(mb)
            if len(distinct_contained) >= 2:
                notes.append(f"split_diff_by_meta:{len(distinct_contained)}")
                for mb in distinct_contained:
                    pad_b = [max(0.0, mb[0] - 6), max(0.0, mb[1] - 6), min(float(w), mb[2] + 6), min(float(h), mb[3] + 6)]
                    chosen.append((pad_b, ((mb[0] + mb[2]) * 0.5, (mb[1] + mb[3]) * 0.5), "diff_split"))
            else:
                # If transparent object diff box is much smaller than an overlapping meta box, expand to union
                darea = (dbox[2] - dbox[0]) * (dbox[3] - dbox[1])
                expanded = False
                for mb in raw_meta_dets:
                    marea = (mb[2] - mb[0]) * (mb[3] - mb[1])
                    if box_iou_xyxy(dbox, mb) >= 0.25 and darea < 0.72 * marea:
                        ubox = [
                            max(0.0, min(dbox[0], mb[0]) - 6),
                            max(0.0, min(dbox[1], mb[1]) - 6),
                            min(float(w), max(dbox[2], mb[2]) + 6),
                            min(float(h), max(dbox[3], mb[3]) + 6),
                        ]
                        chosen.append((ubox, ((ubox[0] + ubox[2]) * 0.5, (ubox[1] + ubox[3]) * 0.5), "diff_expanded"))
                        notes.append("expanded_diff_by_meta")
                        expanded = True
                        break
                if not expanded:
                    chosen.append((dbox, dcent, "diff"))

    # Add meta.json detections missed by diff (e.g., low-contrast white paper)
    for mb in raw_meta_dets:
        if not any(box_iou_xyxy(mb, cb[0]) >= 0.30 for cb in chosen):
            pad_b = [max(0.0, mb[0] - 6), max(0.0, mb[1] - 6), min(float(w), mb[2] + 6), min(float(h), mb[3] + 6)]
            chosen.append((pad_b, ((mb[0] + mb[2]) * 0.5, (mb[1] + mb[3]) * 0.5), "meta_fb"))
            notes.append("added_meta_fallback")

    if not chosen:
        notes.append("center_fallback")
        chosen.append(([w * 0.25, h * 0.15, w * 0.75, h * 0.85], (w * 0.5, h * 0.5), "center"))

    return chosen, notes


def assign_burst_groups(records: list[dict[str, Any]], burst_gap_sec: float) -> None:
    """Group unlabeled consecutive captures of the same class within burst_gap_sec."""
    by_date_cls: dict[tuple[str, int], list[dict[str, Any]]] = defaultdict(list)
    for r in records:
        if r["note_slug"]:
            r["group"] = f"{r['date']}__{TARGET_3CLASS[r['cid']]}__{r['note_slug']}"
        else:
            by_date_cls[(r["date"], r["cid"])].append(r)

    for (date_k, cid), items in by_date_cls.items():
        items.sort(key=lambda r: (r["ts"], r["stem"]))
        burst_idx = 0
        prev_ts: float | None = None
        for r in items:
            if prev_ts is not None and (r["ts"] - prev_ts) > burst_gap_sec:
                burst_idx += 1
            r["group"] = f"{date_k}__{TARGET_3CLASS[cid]}__burst{burst_idx:02d}"
            prev_ts = r["ts"]


def parse_val_per_class(spec: str) -> dict[int, int]:
    parts = [p.strip() for p in spec.split(",") if p.strip()]
    if len(parts) == 1:
        n = int(parts[0])
        return {0: n, 1: n, 2: n}
    if len(parts) == 3:
        return {0: int(parts[0]), 1: int(parts[1]), 2: int(parts[2])}
    raise ValueError(f"--val-per-class는 'N' 또는 'pet,can,other' 형식이어야 합니다: {spec}")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="대시보드 현장 캡처(datasets/field_captures) 2단계 파인튜닝 변환기 + 전수 QC")
    p.add_argument("--input", default="datasets/field_captures", help="field_captures 루트")
    p.add_argument("--output", default="datasets/field_3class_v2", help="출력 데이터셋 디렉터리")
    p.add_argument("--empty-bg", default=None, help="빈 작업대 기준 raw_color.png (선택)")
    p.add_argument("--sam-model", default="sam2.1_b.pt")
    p.add_argument("--min-diff-area", type=int, default=1200)
    p.add_argument("--border-margin", type=int, default=15)
    p.add_argument("--roi", default="160,0,1200,680", help="작업대 관심영역 x1,y1,x2,y2 (마운트·하단 레일 배제)")
    p.add_argument("--min-raster-iou", type=float, default=0.96)
    p.add_argument("--burst-gap-sec", type=float, default=3.0, help="note 비었을 때 연속 촬영 묶음 간격(초)")
    p.add_argument("--val-per-class", default="2,2,3", help="클래스별 val 목표 이미지 수 (pet,can,other)")
    p.add_argument("--lock-splits-from", default=None, help="이전 field_3class_* 디렉터리에서 train/val 분할 잠금")
    p.add_argument("--reuse-locked-labels", action="store_true", help="--lock-splits-from의 기존 라벨 .txt 재사용")
    p.add_argument("--force-val", action="append", default=[], help="폴더명 또는 스템 부분 문자열이 일치하는 캡처를 val로 강제 배정")
    p.add_argument("--seed", type=int, default=42)
    return p


def load_locked_splits(lock_dir: Path) -> tuple[dict[str, str], dict[str, Path]]:
    locked_splits: dict[str, str] = {}
    locked_labels: dict[str, Path] = {}
    image_exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    for split in ("train", "val"):
        img_dir = lock_dir / split / "images"
        lbl_dir = lock_dir / split / "labels"
        if not img_dir.is_dir():
            continue
        for p in sorted(img_dir.iterdir()):
            if not p.is_file() or p.suffix.lower() not in image_exts:
                continue
            locked_splits[p.stem] = split
            lp = lbl_dir / f"{p.stem}.txt"
            if lp.is_file():
                locked_labels[p.stem] = lp
    return locked_splits, locked_labels


def render_yolo_lines_on_vis(
    vis: np.ndarray,
    lines: list[str],
    cid_fallback: int,
) -> list[dict[str, Any]]:
    h, w = vis.shape[:2]
    obj_infos: list[dict[str, Any]] = []
    for raw_ln in lines:
        toks = raw_ln.strip().split()
        if len(toks) < 7 or len(toks) % 2 != 1:
            continue
        cid = int(toks[0]) if toks[0].isdigit() else cid_fallback
        coords = np.array([float(v) for v in toks[1:]], dtype=np.float32).reshape(-1, 2)
        poly_px = np.column_stack([coords[:, 0] * w, coords[:, 1] * h])
        pts_i32 = np.round(poly_px).astype(np.int32)
        mask_u8 = np.zeros((h, w), dtype=np.uint8)
        cv2.fillPoly(mask_u8, [pts_i32], 1)
        mask_bool = mask_u8 > 0
        col = np.array(COLORS.get(cid, COLORS[cid_fallback]), dtype=np.uint8)
        vis[mask_bool] = (vis[mask_bool] * 0.52 + col * 0.48).astype(np.uint8)
        cv2.polylines(vis, [pts_i32], True, COLORS.get(cid, COLORS[cid_fallback]), 2)
        x1, y1 = int(np.min(pts_i32[:, 0])), int(np.min(pts_i32[:, 1]))
        x2, y2 = int(np.max(pts_i32[:, 0])), int(np.max(pts_i32[:, 1]))
        cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 230, 255), 2)
        obj_infos.append({"src": "locked_label", "area_px": int(mask_bool.sum()), "dom_cc": 1.0, "riou": 1.0, "pts": len(poly_px)})
    return obj_infos


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    in_root = Path(args.input).expanduser().resolve()
    out_dir = Path(args.output).expanduser().resolve()
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    review_dir = out_dir / "review_overlays"
    review_dir.mkdir(parents=True, exist_ok=True)

    meta_files = sorted(in_root.rglob("meta.json"))
    if not meta_files:
        print(f"[error] meta.json을 찾을 수 없습니다: {in_root}", file=sys.stderr)
        return 2

    empty_bg_path = Path(args.empty_bg).expanduser().resolve() if args.empty_bg else None
    empty_bg = cv2.imread(str(empty_bg_path)) if (empty_bg_path and empty_bg_path.is_file()) else None
    sam_model, used_sam = load_sam(args.sam_model)
    val_targets = parse_val_per_class(args.val_per_class)
    roi_xyxy = tuple(int(v.strip()) for v in args.roi.split(","))  # type: ignore[assignment]
    locked_splits: dict[str, str] = {}
    locked_labels: dict[str, Path] = {}
    if args.lock_splits_from:
        lock_dir = Path(args.lock_splits_from).expanduser().resolve()
        if not lock_dir.is_dir():
            print(f"[error] --lock-splits-from 디렉터리를 찾을 수 없습니다: {lock_dir}", file=sys.stderr)
            return 2
        locked_splits, locked_labels = load_locked_splits(lock_dir)
    force_val_subs = [s for s in args.force_val if s]

    raw_tiles: list[tuple[np.ndarray, str]] = []
    mask_tiles: list[tuple[np.ndarray, str]] = []
    records: list[dict[str, Any]] = []
    empty_refs: list[dict[str, Any]] = []
    skipped: Counter[str] = Counter()
    mask_issues: list[str] = []

    for r_idx, mf in enumerate(meta_files, 1):
        raw_path = mf.parent / "raw_color.png"
        if not raw_path.is_file():
            skipped["missing_raw_color"] += 1
            continue
        meta = json.loads(mf.read_text(encoding="utf-8"))
        lbl = str(meta.get("label", "")).strip().lower()
        img = cv2.imread(str(raw_path))
        if img is None:
            skipped["corrupt_image"] += 1
            continue

        raw_tiles.append((img.copy(), f"#{r_idx:02d} {lbl} {mf.parent.name[-6:]}"))
        if lbl == "unlabeled":
            empty_refs.append({"path": str(raw_path), "folder": mf.parent.name, "note": meta.get("note", ""), "sha256": sha256_file(raw_path)})
            if empty_bg is None and "empty" in str(meta.get("note", "")).lower():
                empty_bg = img.copy()
                empty_bg_path = raw_path
            continue
        if lbl not in LABEL_TO_CID:
            skipped[f"non_train_label:{lbl}"] += 1
            continue

        cid = LABEL_TO_CID[lbl]
        h, w = img.shape[:2]
        date_key = mf.parent.parent.name
        note_slug = slugify(str(meta.get("note", "")))
        ts = parse_capture_ts(meta, mf.parent.name)
        out_stem = f"{date_key}_{mf.parent.name}"

        lines: list[str] = []
        vis = img.copy()
        col = np.array(COLORS[cid], dtype=np.uint8)
        obj_infos: list[dict[str, Any]] = []
        p_notes: list[str] = []

        if args.reuse_locked_labels and out_stem in locked_labels:
            lines = [ln.strip() for ln in locked_labels[out_stem].read_text(encoding="utf-8").splitlines() if ln.strip()]
            obj_infos = render_yolo_lines_on_vis(vis, lines, cid)
            p_notes.append("reused_locked_label")
        else:
            prompt_items, p_notes = select_prompt_boxes(
                img,
                empty_bg,
                meta,
                min_diff_area=args.min_diff_area,
                border_margin=args.border_margin,
                roi_xyxy=roi_xyxy,
            )

            for pidx, (fg_box, center, src_kind) in enumerate(prompt_items):
                res = sam_model.predict(
                    source=img,
                    bboxes=[fg_box],
                    points=[[[center[0], center[1]]]],
                    labels=[[1]],
                    verbose=False,
                )
                mk = None
                if res and res[0].masks is not None and len(res[0].masks.data) > 0:
                    mk = res[0].masks.data[0].cpu().numpy()
                else:
                    res2 = sam_model.predict(source=img, bboxes=[fg_box], verbose=False)
                    if res2 and res2[0].masks is not None and len(res2[0].masks.data) > 0:
                        mk = res2[0].masks.data[0].cpu().numpy()
                if mk is None:
                    mask_issues.append(f"{mf.parent.name}#obj{pidx}:sam_empty")
                    continue
                if mk.shape != (h, w):
                    mk = cv2.resize(mk.astype(np.float32), (w, h), interpolation=cv2.INTER_NEAREST)
                mask_cc, dom_cc = largest_component(mk > 0.5)
                area_px = int(mask_cc.sum())
                if area_px < 400:
                    mask_issues.append(f"{mf.parent.name}#obj{pidx}:tiny_mask({area_px})")
                    continue
                poly_px, riou, status = mask_to_polygon_checked(mask_cc, min_raster_iou=args.min_raster_iou)
                if poly_px is None:
                    poly_px, riou, status = mask_to_polygon_checked(mask_cc, min_raster_iou=0.92)
                if poly_px is None:
                    mask_issues.append(f"{mf.parent.name}#obj{pidx}:poly_fail({status},{riou:.3f})")
                    continue

                coords = [f"{max(0.0, min(1.0, float(px) / w)):.6f} {max(0.0, min(1.0, float(py) / h)):.6f}" for px, py in poly_px]
                lines.append(f"{cid} " + " ".join(coords))
                vis[mask_cc] = (vis[mask_cc] * 0.52 + col * 0.48).astype(np.uint8)
                cv2.polylines(vis, [poly_px.astype(np.int32)], True, COLORS[cid], 2)
                x1, y1, x2, y2 = [int(round(v)) for v in fg_box]
                cv2.rectangle(vis, (x1, y1), (x2, y2), (0, 230, 255), 2)
                obj_infos.append({"src": src_kind, "area_px": area_px, "dom_cc": round(dom_cc, 4), "riou": round(riou, 4), "pts": len(poly_px)})

        if not lines:
            skipped["no_valid_masks"] += 1
            continue

        records.append(
            {
                "src": raw_path,
                "stem": out_stem,
                "folder": mf.parent.name,
                "date": date_key,
                "note_slug": note_slug,
                "ts": ts,
                "sha256": sha256_file(raw_path),
                "cid": cid,
                "lines": lines,
                "objs": obj_infos,
                "prompt_notes": p_notes,
                "vis": vis,
            }
        )

    assign_burst_groups(records, burst_gap_sec=args.burst_gap_sec)

    # Group-level deterministic split targeting val_targets per class (honoring force-val and lock-splits-from)
    rng = random.Random(args.seed)
    assigned: dict[str, list[dict[str, Any]]] = {"train": [], "val": []}
    for r in records:
        if any(sub in r["folder"] or sub in r["stem"] for sub in force_val_subs):
            r["split"] = "val"
            r["prompt_notes"].append("forced_val")
            assigned["val"].append(r)
        elif r["stem"] in locked_splits:
            sp = locked_splits[r["stem"]]
            r["split"] = sp
            r["prompt_notes"].append(f"locked_{sp}")
            assigned[sp].append(r)

    unassigned = [r for r in records if "split" not in r]
    for cid in sorted({r["cid"] for r in unassigned}):
        gmap: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for r in unassigned:
            if r["cid"] == cid:
                gmap[r["group"]].append(r)
        gkeys = sorted(gmap.keys())
        rng.shuffle(gkeys)
        target_v = val_targets.get(cid, 2)
        val_imgs = sum(1 for r in assigned["val"] if r["cid"] == cid)
        total_c = sum(1 for r in records if r["cid"] == cid)
        for gk in gkeys:
            gsize = len(gmap[gk])
            if val_imgs < target_v and (val_imgs + gsize) <= max(target_v, total_c // 2) and (total_c - val_imgs - gsize) >= 2:
                for r in gmap[gk]:
                    r["split"] = "val"
                    assigned["val"].append(r)
                val_imgs += gsize
            else:
                for r in gmap[gk]:
                    r["split"] = "train"
                    assigned["train"].append(r)

    # Write splits & review overlays
    written: dict[str, int] = {}
    instances_by_split: dict[str, dict[str, int]] = {}
    for split in ("train", "val"):
        recs = assigned[split]
        if not recs:
            continue
        io = out_dir / split / "images"
        lo = out_dir / split / "labels"
        io.mkdir(parents=True, exist_ok=True)
        lo.mkdir(parents=True, exist_ok=True)
        cnt: Counter[str] = Counter()
        for r in recs:
            shutil.copy2(r["src"], io / f"{r['stem']}.png")
            (lo / f"{r['stem']}.txt").write_text("\n".join(r["lines"]) + "\n", encoding="utf-8")
            for ln in r["lines"]:
                cnt[TARGET_3CLASS[int(ln.split()[0])]] += 1
        written[split] = len(recs)
        instances_by_split[split] = dict(sorted(cnt.items()))

    # Save sorted full QC sheet
    records.sort(key=lambda r: (r["ts"], r["stem"]))
    for idx, r in enumerate(records, 1):
        vis = r["vis"]
        sp_tag = r["split"].upper()
        gid_short = r["group"].split("__")[-1]
        cv2.putText(vis, f"#{idx:02d} {TARGET_3CLASS[r['cid']]} [{sp_tag}] {gid_short} ({len(r['lines'])}obj)", (12, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (255, 255, 255), 3)
        cv2.putText(vis, f"#{idx:02d} {TARGET_3CLASS[r['cid']]} [{sp_tag}] {gid_short} ({len(r['lines'])}obj)", (12, 34), cv2.FONT_HERSHEY_SIMPLEX, 0.85, COLORS[r["cid"]], 2)
        cv2.imwrite(str(review_dir / f"{idx:02d}_{r['stem']}.jpg"), vis, [cv2.IMWRITE_JPEG_QUALITY, 90])
        mask_tiles.append((vis, f"#{idx:02d} {TARGET_3CLASS[r['cid']]} {sp_tag} {gid_short} {len(r['lines'])}o"))

    make_contact_sheet(raw_tiles, out_dir / "qc_field_raw_all.jpg", cols=5, tile_w=320, tile_h=200)
    make_contact_sheet(mask_tiles, out_dir / "qc_field_masks_all.jpg", cols=5, tile_w=320, tile_h=200)

    # Save empty reference metadata & copy
    if empty_bg_path and empty_bg_path.is_file():
        em_dir = out_dir / "empty_ref"
        em_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(empty_bg_path, em_dir / "empty_workbench.png")

    data_yaml = {
        "path": ".",
        "train": "train/images",
        "val": "val/images" if "val" in written else "train/images",
        "nc": 3,
        "names": TARGET_3CLASS,
    }
    (out_dir / "data.yaml").write_text(yaml.safe_dump(data_yaml, sort_keys=False, allow_unicode=True), encoding="utf-8")

    report = {
        "sam_model": used_sam,
        "empty_bg_used": str(empty_bg_path) if empty_bg_path else None,
        "empty_refs": empty_refs,
        "written": written,
        "instances_by_split": instances_by_split,
        "skipped": dict(skipped),
        "mask_issues": mask_issues,
        "burst_gap_sec": args.burst_gap_sec,
        "val_targets": val_targets,
        "records": [
            {
                "idx": idx,
                "folder": r["folder"],
                "class": TARGET_3CLASS[r["cid"]],
                "split": r["split"],
                "group": r["group"],
                "num_objs": len(r["lines"]),
                "objs": r["objs"],
                "prompt_notes": r["prompt_notes"],
            }
            for idx, r in enumerate(records, 1)
        ],
    }
    (out_dir / "field_draft_report.json").write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[field-prep] written={written} instances={instances_by_split} mask_issues={len(mask_issues)} skipped={dict(skipped)}")
    for r in report["records"]:
        print(f"  #{r['idx']:02d} {r['class']:5s} [{r['split']:5s}] {r['group']:28s} objs={r['num_objs']} notes={r['prompt_notes']} {r['folder']}")
    if mask_issues:
        print(f"[field-prep] ISSUES: {mask_issues}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
