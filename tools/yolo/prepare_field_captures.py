#!/usr/bin/env python3
"""Prepare Stage-2 D455F field captures into grouped 3-class YOLO-seg drafts for human mask review."""

from __future__ import annotations

import argparse
import json
import random
import re
import shutil
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import cv2
import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
from bbox_to_sam2_seg import largest_component, load_sam, mask_to_polygon_checked  # noqa: E402

LABEL_TO_CID = {"pet": 0, "can": 1, "other": 2, "plastic": 0, "general": 2}
TARGET_3CLASS = {0: "pet", 1: "can", 2: "other"}
COLORS = {0: (235, 190, 40), 1: (70, 210, 120), 2: (210, 140, 240)}


def slugify(text: str) -> str:
    s = re.sub(r"[^a-zA-Z0-9_-]+", "_", (text or "").strip().lower()).strip("_")
    return s[:40] or "default_session"


def diff_fg_box(img_bgr: np.ndarray, empty_bg: np.ndarray) -> tuple[list[float] | None, tuple[float, float] | None]:
    if img_bgr.shape != empty_bg.shape:
        return None, None
    diff = cv2.absdiff(cv2.GaussianBlur(img_bgr, (5, 5), 0), cv2.GaussianBlur(empty_bg, (5, 5), 0))
    gray = cv2.cvtColor(diff, cv2.COLOR_BGR2GRAY)
    _, bw = cv2.threshold(gray, 22, 255, cv2.THRESH_BINARY)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (7, 7))
    bw = cv2.morphologyEx(bw, cv2.MORPH_OPEN, k)
    bw = cv2.morphologyEx(bw, cv2.MORPH_CLOSE, k)
    num, labels, stats, centroids = cv2.connectedComponentsWithStats(bw, connectivity=8)
    if num <= 1:
        return None, None
    areas = stats[1:, cv2.CC_STAT_AREA]
    best = 1 + int(np.argmax(areas))
    if int(areas[best - 1]) < 400:
        return None, None
    x, y, w, h = [int(v) for v in stats[best, :4]]
    cx, cy = float(centroids[best, 0]), float(centroids[best, 1])
    return [float(max(0, x - 8)), float(max(0, y - 8)), float(min(img_bgr.shape[1], x + w + 8)), float(min(img_bgr.shape[0], y + h + 8))], (cx, cy)


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="대시보드 현장 캡처(datasets/field_captures) 2단계 파인튜닝용 초안 변환기")
    p.add_argument("--input", default="datasets/field_captures", help="field_captures 루트")
    p.add_argument("--output", default="datasets/field_3class_draft", help="출력 데이터셋 디렉터리")
    p.add_argument("--empty-bg", default=None, help="빈 작업대 기준 raw_color.png (선택)")
    p.add_argument("--sam-model", default="sam2.1_b.pt")
    p.add_argument("--split", default="0.70,0.15,0.15")
    p.add_argument("--seed", type=int, default=42)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    in_root = Path(args.input).expanduser().resolve()
    out_dir = Path(args.output).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    review_dir = out_dir / "review_overlays"
    review_dir.mkdir(parents=True, exist_ok=True)

    meta_files = sorted(in_root.rglob("meta.json"))
    if not meta_files:
        print(f"[error] meta.json을 찾을 수 없습니다: {in_root}", file=sys.stderr)
        return 2

    empty_bg = cv2.imread(str(Path(args.empty_bg).expanduser().resolve())) if args.empty_bg else None
    sam_model, used_sam = load_sam(args.sam_model)

    records: list[dict[str, Any]] = []
    skipped = Counter()
    for mf in meta_files:
        raw_path = mf.parent / "raw_color.png"
        if not raw_path.is_file():
            skipped["missing_raw_color"] += 1
            continue
        meta = json.loads(mf.read_text(encoding="utf-8"))
        lbl = str(meta.get("label", "")).strip().lower()
        if lbl not in LABEL_TO_CID:
            skipped[f"non_train_label:{lbl}"] += 1
            continue
        cid = LABEL_TO_CID[lbl]
        date_key = mf.parent.parent.name
        note_key = slugify(str(meta.get("note", "")))
        group_key = f"{date_key}__{lbl}__{note_key}"

        img = cv2.imread(str(raw_path))
        if img is None:
            skipped["corrupt_image"] += 1
            continue
        h, w = img.shape[:2]
        fg_box, center = (diff_fg_box(img, empty_bg) if empty_bg is not None else (None, None))
        if fg_box is None or center is None:
            # Fallback prompt: center point of frame (always review overlays manually!)
            center = (w * 0.5, h * 0.5)
            fg_box = [w * 0.20, h * 0.15, w * 0.80, h * 0.85]
        res = sam_model.predict(source=img, bboxes=[fg_box], points=[[[center[0], center[1]]]], labels=[[1]], verbose=False)
        if not res or res[0].masks is None or len(res[0].masks.data) == 0:
            skipped["sam_empty"] += 1
            continue
        mk = res[0].masks.data[0].cpu().numpy()
        if mk.shape != (h, w):
            mk = cv2.resize(mk.astype(np.float32), (w, h), interpolation=cv2.INTER_NEAREST)
        mask_cc, _ = largest_component(mk > 0.5)
        poly_px, riou, status = mask_to_polygon_checked(mask_cc, min_raster_iou=0.95)
        if poly_px is None:
            skipped[f"poly_fail:{status}"] += 1
            continue

        coords = [f"{max(0.0, min(1.0, float(px) / w)):.6f} {max(0.0, min(1.0, float(py) / h)):.6f}" for px, py in poly_px]
        line = f"{cid} " + " ".join(coords)
        vis = img.copy()
        col = np.array(COLORS[cid], dtype=np.uint8)
        vis[mask_cc] = (vis[mask_cc] * 0.55 + col * 0.45).astype(np.uint8)
        cv2.polylines(vis, [poly_px.astype(np.int32)], True, COLORS[cid], 2)
        cv2.putText(vis, f"{TARGET_3CLASS[cid]} | {group_key}", (12, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.8, COLORS[cid], 2)
        out_stem = f"{date_key}_{mf.parent.name}"
        cv2.imwrite(str(review_dir / f"{out_stem}.jpg"), vis, [cv2.IMWRITE_JPEG_QUALITY, 88])
        records.append({"src": raw_path, "stem": out_stem, "cid": cid, "group": group_key, "line": line, "riou": riou})

    # Grouped stratified split by (date, class, note) session so consecutive shots never leak
    by_class_groups: dict[int, dict[str, list[dict[str, Any]]]] = defaultdict(lambda: defaultdict(list))
    for r in records:
        by_class_groups[r["cid"]][r["group"]].append(r)

    r_tr, r_va, r_te = [float(x) for x in args.split.split(",")]
    rng = random.Random(args.seed)
    assigned: dict[str, list[dict[str, Any]]] = {"train": [], "val": [], "test": []}
    for cid, gmap in sorted(by_class_groups.items()):
        gkeys = sorted(gmap.keys())
        rng.shuffle(gkeys)
        ng = len(gkeys)
        n_va = round(ng * r_va / (r_tr + r_va + r_te))
        n_te = round(ng * r_te / (r_tr + r_va + r_te))
        if ng >= 3 and n_va + n_te >= ng:
            n_va, n_te = 1, 1
        n_tr = max(0, ng - n_va - n_te)
        for g in gkeys[:n_tr]:
            assigned["train"].extend(gmap[g])
        for g in gkeys[n_tr : n_tr + n_va]:
            assigned["val"].extend(gmap[g])
        for g in gkeys[n_tr + n_va :]:
            assigned["test"].extend(gmap[g])

    written: dict[str, int] = {}
    for split in ("train", "val", "test"):
        recs = assigned[split]
        if not recs:
            continue
        io = out_dir / split / "images"
        lo = out_dir / split / "labels"
        io.mkdir(parents=True, exist_ok=True)
        lo.mkdir(parents=True, exist_ok=True)
        for r in recs:
            shutil.copy2(r["src"], io / f"{r['stem']}.png")
            (lo / f"{r['stem']}.txt").write_text(r["line"] + "\n", encoding="utf-8")
        written[split] = len(recs)

    data_yaml = {
        "path": ".",
        "train": "train/images",
        "val": "val/images" if "val" in written else "train/images",
        "nc": 3,
        "names": TARGET_3CLASS,
    }
    (out_dir / "data.yaml").write_text(yaml.safe_dump(data_yaml, sort_keys=False, allow_unicode=True), encoding="utf-8")
    (out_dir / "field_draft_report.json").write_text(
        json.dumps(
            {
                "sam_model": used_sam,
                "written": written,
                "skipped": dict(skipped),
                "groups_per_class": {TARGET_3CLASS[k]: len(v) for k, v in sorted(by_class_groups.items())},
                "review_overlays_dir": str(review_dir),
                "stage2_finetune_hint": (
                    "검수 후 1단계 리플레이 75% + 현장 25% 비율로 병합하고 "
                    "train_yolo.py --model models/yolo11s_seg_3class_pet_can_other/best.pt "
                    "--epochs 10 --patience 4 --optimizer AdamW --lr0 0.0001 --cos-lr --skip-test 실행"
                ),
            },
            indent=2,
            ensure_ascii=False,
        )
        + "\n",
        encoding="utf-8",
    )
    print(f"[field-prep] written={written} skipped={dict(skipped)} overlays={review_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
