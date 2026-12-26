#!/usr/bin/env python3
"""Convert AI-Hub waste/recycling JSON polygon annotations into 4-class YOLO-seg format."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import shutil
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import yaml
from PIL import Image

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
TARGET_3CLASS: dict[int, str] = {0: "pet", 1: "can", 2: "other"}
TARGET_4CLASS: dict[int, str] = {0: "plastic", 1: "can", 2: "general", 3: "other"}
TARGET_NAME_TO_ID = {v: k for k, v in TARGET_4CLASS.items()}

DEFAULT_KO_CLASS_MAP_3CLASS: dict[str, str] = {
    # 0: pet
    "페트": "pet",
    "페트병": "pet",
    "페트병류": "pet",
    "무색단일": "pet",
    "유색단일": "pet",
    "무색페트": "pet",
    "유색페트": "pet",
    "페트(무색단일)": "pet",
    "페트(유색단일)": "pet",
    "페트병(무색단일)": "pet",
    "페트병(유색단일)": "pet",
    "pet": "pet",
    # 1: can
    "캔": "can",
    "캔류": "can",
    "금속캔": "can",
    "알루미늄캔": "can",
    "철캔": "can",
    "음료캔": "can",
    "can": "can",
    # 2: other (bin 2 general/other; glass & batteries excluded)
    "일반쓰레기": "other",
    "구긴종이": "other",
    "폐스펀지": "other",
    "종이+이물질": "other",
    "오염종이": "other",
    "종이": "other",
    "종이류": "other",
    "종이팩": "other",
    "비닐": "other",
    "비닐류": "other",
    "발포합성수지": "other",
    "스티로폼": "other",
    "플라스틱컵": "other",
    "투명컵": "other",
    "pp": "other",
    "pe": "other",
    "ps": "other",
    "플라스틱": "other",
    "other": "other",
    "general": "other",
}

DEFAULT_KO_CLASS_MAP: dict[str, str] = {
    # 0: plastic (PET bottles / plastic cups only; exclude vinyl film and styrofoam by default)
    "페트": "plastic",
    "페트병": "plastic",
    "페트병류": "plastic",
    "무색단일": "plastic",
    "유색단일": "plastic",
    "무색페트": "plastic",
    "유색페트": "plastic",
    "페트(무색단일)": "plastic",
    "페트(유색단일)": "plastic",
    "페트병(무색단일)": "plastic",
    "페트병(유색단일)": "plastic",
    "플라스틱컵": "plastic",
    "투명컵": "plastic",
    "plastic": "plastic",
    "pet": "plastic",
    # 1: can (beverage/metal cans only; exclude scrap metal and tools)
    "캔": "can",
    "캔류": "can",
    "금속캔": "can",
    "알루미늄캔": "can",
    "철캔": "can",
    "음료캔": "can",
    "can": "can",
    # 2: general (explicit paper/general waste items)
    "일반쓰레기": "general",
    "구긴종이": "general",
    "폐스펀지": "general",
    "종이+이물질": "general",
    "오염종이": "general",
    "종이": "general",
    "종이류": "general",
    "general": "general",
    # 3: other (glass, battery, cartons, OOD candidates)
    "유리": "other",
    "유리류": "other",
    "유리병": "other",
    "백색유리": "other",
    "갈색유리": "other",
    "녹색유리": "other",
    "건전지": "other",
    "전지류": "other",
    "종이팩": "other",
    "other": "other",
}


def norm_label(text: str) -> str:
    return re.sub(r"\s+", "", text.strip().lower())


def load_class_map(custom_json: str | None, schema: str = "4class") -> dict[str, str]:
    base = DEFAULT_KO_CLASS_MAP_3CLASS if schema == "3class" else DEFAULT_KO_CLASS_MAP
    mapping = {norm_label(k): v for k, v in base.items()}
    if custom_json:
        p = Path(custom_json).expanduser().resolve()
        loaded = json.loads(p.read_text(encoding="utf-8"))
        if not isinstance(loaded, dict):
            raise ValueError(f"--class-map JSON은 객체여야 합니다: {p}")
        for k, v in loaded.items():
            mapping[norm_label(str(k))] = str(v).strip().lower()
    return mapping


def map_label_candidates(candidates: list[str], mapping: dict[str, str], excludes: set[str]) -> tuple[str | None, str]:
    """Return (mapped_4class_or_None, matched_reason_or_raw)."""
    cleaned = [c.strip() for c in candidates if c and c.strip()]
    for cand in cleaned:
        nc = norm_label(cand)
        if nc in excludes:
            return None, f"excluded:{cand}"
        for ex in excludes:
            if ex and ex in nc:
                return None, f"excluded:{cand}"
    for cand in cleaned:
        nc = norm_label(cand)
        if nc in mapping:
            return mapping[nc], cand
    # Prefer DETAILS-style compound lookup (e.g. "페트병(무색단일)")
    if len(cleaned) >= 2:
        combo = norm_label(f"{cleaned[0]}({cleaned[1]})")
        if combo in mapping:
            return mapping[combo], f"{cleaned[0]}({cleaned[1]})"
    # Fuzzy substring match for descriptive AI-Hub Korean labels
    for cand in cleaned:
        nc = norm_label(cand)
        for key, val in mapping.items():
            if len(key) >= 2 and key in nc:
                return val, cand
    return None, cleaned[0] if cleaned else "empty"


def polygon_area_norm(pts: list[tuple[float, float]]) -> float:
    if len(pts) < 3:
        return 0.0
    s = 0.0
    n = len(pts)
    for i in range(n):
        x1, y1 = pts[i]
        x2, y2 = pts[(i + 1) % n]
        s += x1 * y2 - x2 * y1
    return abs(s) * 0.5


def normalize_points(raw_pts: Any, width: float, height: float) -> list[tuple[float, float]] | None:
    if width <= 0 or height <= 0 or not raw_pts:
        return None
    pairs: list[tuple[float, float]] = []
    if isinstance(raw_pts, list) and raw_pts:
        first = raw_pts[0]
        if isinstance(first, (int, float)):
            if len(raw_pts) < 6 or len(raw_pts) % 2 != 0:
                return None
            for i in range(0, len(raw_pts), 2):
                pairs.append((float(raw_pts[i]), float(raw_pts[i + 1])))
        elif isinstance(first, (list, tuple)):
            for item in raw_pts:
                if isinstance(item, (list, tuple)) and len(item) >= 2:
                    pairs.append((float(item[0]), float(item[1])))
        elif isinstance(first, dict):
            for item in raw_pts:
                if "x" in item and "y" in item:
                    pairs.append((float(item["x"]), float(item["y"])))
                elif "X" in item and "Y" in item:
                    pairs.append((float(item["X"]), float(item["Y"])))
    if len(pairs) < 3:
        return None
    norm = [(max(0.0, min(1.0, x / width)), max(0.0, min(1.0, y / height))) for x, y in pairs]
    if polygon_area_norm(norm) < 1e-5:
        return None
    return norm


def extract_resolution(raw_res: Any) -> tuple[float, float] | None:
    if not raw_res:
        return None
    m = re.match(r"^\s*(\d+)\s*[*xX×]\s*(\d+)\s*$", str(raw_res))
    if not m:
        return None
    return float(m.group(1)), float(m.group(2))


def index_images(images_root: Path) -> tuple[dict[str, Path], dict[str, Path]]:
    by_name: dict[str, Path] = {}
    by_stem: dict[str, Path] = {}
    for p in sorted(images_root.rglob("*")):
        if p.is_file() and p.suffix.lower() in IMAGE_EXTS:
            by_name.setdefault(p.name, p)
            by_stem.setdefault(p.stem, p)
    return by_name, by_stem


def find_image(name_or_path: str, json_dir: Path, by_name: dict[str, Path], by_stem: dict[str, Path]) -> Path | None:
    cand = (json_dir / name_or_path).resolve()
    if cand.is_file():
        return cand
    base = Path(name_or_path).name
    if base in by_name:
        return by_name[base]
    stem = Path(base).stem
    return by_stem.get(stem)


def image_size_fallback(img_path: Path, w: float | None, h: float | None) -> tuple[float, float]:
    if w and h and w > 0 and h > 0:
        return float(w), float(h)
    with Image.open(img_path) as im:
        iw, ih = im.size
    return float(iw), float(ih)


def parse_aihub_json(
    json_path: Path,
    by_name: dict[str, Path],
    by_stem: dict[str, Path],
    allow_bbox_as_rect: bool,
) -> tuple[str, list[dict[str, Any]], Counter[str]]:
    """Return (detected_format, records[{image_path, width, height, items[{labels, pts}]}], counters)."""
    data = json.loads(json_path.read_text(encoding="utf-8"))
    counters: Counter[str] = Counter()
    records: list[dict[str, Any]] = []

    # Format A: COCO / IMAGE_INFO + ANNOTATION_INFO
    if isinstance(data, dict) and (("images" in data and "annotations" in data) or ("IMAGE_INFO" in data and "ANNOTATION_INFO" in data)):
        if "images" in data:
            raw_imgs = data.get("images", [])
            raw_anns = data.get("annotations", [])
            raw_cats = data.get("categories", [])
        else:
            raw_imgs = data.get("IMAGE_INFO", [])
            if isinstance(raw_imgs, dict):
                raw_imgs = [raw_imgs]
            raw_anns = data.get("ANNOTATION_INFO", [])
            raw_cats = data.get("CATEGORIES", data.get("categories", []))

        cats: dict[Any, str] = {}
        for c in raw_cats:
            cid = c.get("id", c.get("CATEGORY_ID"))
            cname = c.get("name", c.get("NAME", c.get("CLASS", str(cid))))
            cats[cid] = str(cname)

        img_map: dict[Any, dict[str, Any]] = {}
        for im in raw_imgs:
            iid = im.get("id", im.get("IMAGE_ID", im.get("file_name")))
            img_map[iid] = im

        anns_by_img: dict[Any, list[dict[str, Any]]] = defaultdict(list)
        for ann in raw_anns:
            iid = ann.get("image_id", ann.get("IMAGE_ID"))
            if iid is None and len(img_map) == 1:
                iid = next(iter(img_map.keys()))
            anns_by_img[iid].append(ann)

        for iid, im in img_map.items():
            fname = im.get("file_name") or im.get("FILE_NAME") or im.get("image_name") or ""
            img_path = find_image(str(fname), json_path.parent, by_name, by_stem)
            if img_path is None:
                counters["missing_image"] += 1
                continue
            # Prefer explicit pixel keys; AI-Hub IMAGE_INFO may store camera height in string "HEIGHT"
            w_raw = im.get("IMAGE_WIDTH") or im.get("width")
            h_raw = im.get("IMAGE_HEIGHT") or im.get("height")
            if (w_raw is None or h_raw is None) and im.get("RESOLUTION"):
                res = extract_resolution(im.get("RESOLUTION"))
                if res:
                    w_raw, h_raw = res
            if w_raw is None and isinstance(im.get("WIDTH"), (int, float)):
                w_raw = im.get("WIDTH")
            if h_raw is None and isinstance(im.get("HEIGHT"), (int, float)):
                h_raw = im.get("HEIGHT")
            w, h = image_size_fallback(img_path, float(w_raw) if w_raw else None, float(h_raw) if h_raw else None)
            items: list[dict[str, Any]] = []
            has_skipped_box = False
            for ann in anns_by_img.get(iid, []):
                label_cands = []
                if ann.get("DETAILS"):
                    label_cands.append(str(ann["DETAILS"]))
                if ann.get("CLASS"):
                    label_cands.append(str(ann["CLASS"]))
                if ann.get("category_name"):
                    label_cands.append(str(ann["category_name"]))
                cid = ann.get("category_id", ann.get("CATEGORY_ID"))
                if cid in cats:
                    label_cands.append(cats[cid])

                shape_type = str(ann.get("SHAPE_TYPE", ann.get("shape_type", ""))).upper()
                pts = None
                if shape_type == "BOX":
                    if not allow_bbox_as_rect:
                        counters["box_only_skipped"] += 1
                        has_skipped_box = True
                        continue
                    box_vals = None
                    if ann.get("bbox") and len(ann["bbox"]) == 4:
                        box_vals = ann["bbox"]
                    else:
                        raw_pts = ann.get("POINTS")
                        if (
                            isinstance(raw_pts, list)
                            and len(raw_pts) == 1
                            and isinstance(raw_pts[0], (list, tuple))
                            and len(raw_pts[0]) == 4
                        ):
                            box_vals = raw_pts[0]
                    if box_vals is not None:
                        bx, by, bw, bh = [float(v) for v in box_vals]
                        pts = normalize_points(
                            [[bx, by], [bx + bw, by], [bx + bw, by + bh], [bx, by + bh]], w, h
                        )
                        if pts:
                            counters["bbox_converted_rect"] += 1
                    if pts is None:
                        counters["no_polygon_skipped"] += 1
                        continue
                    items.append({"labels": label_cands, "pts": pts})
                    continue

                seg = ann.get("segmentation") or ann.get("POLYGON") or ann.get("POINTS")
                if isinstance(seg, dict):
                    counters["rle_skipped"] += 1
                    continue
                if (
                    isinstance(seg, list)
                    and len(seg) >= 3
                    and all(
                        isinstance(p, (list, tuple))
                        and len(p) == 2
                        and isinstance(p[0], (int, float))
                        and isinstance(p[1], (int, float))
                        for p in seg[:3]
                    )
                ):
                    pts = normalize_points(seg, w, h)
                elif (
                    isinstance(seg, list)
                    and seg
                    and isinstance(seg[0], (list, tuple))
                    and seg[0]
                    and isinstance(seg[0][0], (list, tuple))
                ):
                    best_pts, best_area = None, 0.0
                    for poly in seg:
                        cand = normalize_points(poly, w, h)
                        if cand:
                            area = polygon_area_norm(cand)
                            if area > best_area:
                                best_area, best_pts = area, cand
                    pts = best_pts
                elif (
                    isinstance(seg, list)
                    and seg
                    and isinstance(seg[0], (list, tuple))
                    and len(seg[0]) >= 6
                    and isinstance(seg[0][0], (int, float))
                ):
                    best_pts, best_area = None, 0.0
                    for poly in seg:
                        cand = normalize_points(poly, w, h)
                        if cand:
                            area = polygon_area_norm(cand)
                            if area > best_area:
                                best_area, best_pts = area, cand
                    pts = best_pts
                elif seg is not None:
                    pts = normalize_points(seg, w, h)

                if pts is None and allow_bbox_as_rect and ann.get("bbox"):
                    bx, by, bw, bh = [float(v) for v in ann["bbox"]]
                    pts = normalize_points([[bx, by], [bx + bw, by], [bx + bw, by + bh], [bx, by + bh]], w, h)
                    if pts:
                        counters["bbox_converted_rect"] += 1
                elif pts is None:
                    counters["no_polygon_skipped"] += 1
                    continue

                items.append({"labels": label_cands, "pts": pts})
            if not allow_bbox_as_rect and has_skipped_box:
                if items:
                    counters["mixed_box_image_dropped"] += 1
                continue
            records.append({"image_path": img_path, "width": w, "height": h, "items": items})
        return "format_a_coco_or_info", records, counters

    # Format B: AI-Hub 생활 폐기물 이미지 (FILE NAME / Bounding[])
    if isinstance(data, dict) and ("Bounding" in data or "BOUNDING" in data):
        fname = data.get("FILE NAME") or data.get("FILE_NAME") or json_path.stem
        img_path = find_image(str(fname), json_path.parent, by_name, by_stem)
        if img_path is None:
            counters["missing_image"] += 1
            return "format_b_bounding", records, counters
        res = extract_resolution(data.get("RESOLUTION"))
        w, h = image_size_fallback(img_path, res[0] if res else None, res[1] if res else None)
        items = []
        has_skipped_box = False
        for b in data.get("Bounding", data.get("BOUNDING", [])):
            drawing = str(b.get("Drawing", b.get("DRAWING", ""))).upper()
            label_cands = [str(b.get("DETAILS", "")), str(b.get("CLASS", ""))]
            if drawing == "POLYGON" or any(k in b for k in ("PolygonPoint", "POLYGON", "POINTS", "points")):
                poly_raw = b.get("PolygonPoint") or b.get("POLYGON") or b.get("POINTS") or b.get("points")
                pts = normalize_points(poly_raw, w, h)
                if pts is None:
                    counters["degenerate_polygon_skipped"] += 1
                    continue
                items.append({"labels": label_cands, "pts": pts})
            else:
                if allow_bbox_as_rect and all(k in b for k in ("x1", "y1", "x2", "y2")):
                    x1, y1, x2, y2 = float(b["x1"]), float(b["y1"]), float(b["x2"]), float(b["y2"])
                    pts = normalize_points([[x1, y1], [x2, y1], [x2, y2], [x1, y2]], w, h)
                    if pts:
                        items.append({"labels": label_cands, "pts": pts})
                        counters["bbox_converted_rect"] += 1
                else:
                    counters["box_only_skipped"] += 1
                    has_skipped_box = True
        if not allow_bbox_as_rect and has_skipped_box:
            if items:
                counters["mixed_box_image_dropped"] += 1
            return "format_b_bounding", records, counters
        records.append({"image_path": img_path, "width": w, "height": h, "items": items})
        return "format_b_bounding", records, counters

    # Format C: LabelMe (imagePath / shapes[])
    if isinstance(data, dict) and "shapes" in data:
        fname = data.get("imagePath") or json_path.stem
        img_path = find_image(str(fname), json_path.parent, by_name, by_stem)
        if img_path is None:
            counters["missing_image"] += 1
            return "format_c_labelme", records, counters
        w_raw, h_raw = data.get("imageWidth"), data.get("imageHeight")
        w, h = image_size_fallback(img_path, float(w_raw) if w_raw else None, float(h_raw) if h_raw else None)
        items = []
        for sh in data.get("shapes", []):
            stype = str(sh.get("shape_type", "")).lower()
            if stype != "polygon":
                counters["non_polygon_shape_skipped"] += 1
                continue
            pts = normalize_points(sh.get("points"), w, h)
            if pts is None:
                counters["degenerate_polygon_skipped"] += 1
                continue
            items.append({"labels": [str(sh.get("label", ""))], "pts": pts})
        records.append({"image_path": img_path, "width": w, "height": h, "items": items})
        return "format_c_labelme", records, counters

    counters["unrecognized_json"] += 1
    return "unknown", records, counters


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def link_or_copy(src: Path, dst: Path, mode: str) -> None:
    if dst.exists() or dst.is_symlink():
        dst.unlink()
    if mode == "symlink":
        os.symlink(src.resolve(), dst)
    elif mode == "hardlink":
        os.link(src.resolve(), dst)
    elif mode == "copy":
        shutil.copy2(src, dst)
    else:
        raise ValueError(f"지원하지 않는 link-mode: {mode}")


def parse_split_ratios(spec: str) -> tuple[float, float, float]:
    parts = [p.strip() for p in spec.split(",")]
    if len(parts) != 3:
        raise ValueError(f"--resplit-stratified는 3개 비율(예: 0.70,0.15,0.15)이 필요합니다: {spec}")
    ratios = tuple(float(p) for p in parts)
    if any(r <= 0.0 for r in ratios):
        raise ValueError(f"--resplit-stratified 비율은 모두 0보다 커야 합니다: {ratios}")
    total = sum(ratios)
    if abs(total - 1.0) > 1e-3:
        raise ValueError(f"--resplit-stratified 비율 합이 1.0이 아닙니다: {total:.6f}")
    return (ratios[0] / total, ratios[1] / total, ratios[2] / total)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="AI-Hub 폐기물/재활용품 JSON(3종 형식)을 4클래스 YOLO-seg로 변환")
    parser.add_argument("--input", required=True, help="AI-Hub 압축 해제 루트 디렉터리")
    parser.add_argument("--images-dir", default=None, help="이미지 별도 디렉터리 (미지정 시 --input 하위 전체 검색)")
    parser.add_argument("--labels-dir", default=None, help="JSON 별도 디렉터리 (미지정 시 --input 하위 전체 검색)")
    parser.add_argument("--output", required=True, help="YOLO-seg 출력 디렉터리")
    parser.add_argument("--schema", choices=("3class", "4class"), default="4class", help="출력 클래스 스키마")
    parser.add_argument("--class-map", default=None, help="한국어 라벨 매핑 덮어쓰기 JSON 파일")
    parser.add_argument("--exclude-labels", default="", help="학습에서 제외할 쉼표 구분 라벨 (예: 건전지,전지류)")
    parser.add_argument("--allow-bbox-as-rect", action="store_true", help="BOX 전용 항목을 4점 사각 폴리곤으로 변환")
    parser.add_argument("--max-per-class", type=int, default=0, help="클래스별 최대 이미지 수 샘플링 (0이면 제한 없음)")
    parser.add_argument(
        "--frame-burst-gap",
        type=int,
        default=15,
        help="연속 프레임 버스트 묶음 최대 간격 (0이면 비활성)",
    )
    parser.add_argument(
        "--max-per-burst",
        type=int,
        default=0,
        help="동일 연속 프레임 버스트당 최대 유지 이미지 수 (0이면 제한 없음)",
    )
    parser.add_argument("--resplit-stratified", default="0.70,0.15,0.15")
    parser.add_argument("--link-mode", choices=("symlink", "hardlink", "copy"), default="symlink")
    parser.add_argument("--portable-yaml", action="store_true")
    parser.add_argument("--seed", type=int, default=42)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    input_dir = Path(args.input).expanduser().resolve()
    images_root = Path(args.images_dir).expanduser().resolve() if args.images_dir else input_dir
    labels_root = Path(args.labels_dir).expanduser().resolve() if args.labels_dir else input_dir
    out_dir = Path(args.output).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    target_schema = TARGET_3CLASS if args.schema == "3class" else TARGET_4CLASS
    target_name_to_id = {v: k for k, v in target_schema.items()}
    mapping = load_class_map(args.class_map, schema=args.schema)
    excludes = {norm_label(x) for x in args.exclude_labels.split(",") if x.strip()}
    by_name, by_stem = index_images(images_root)

    json_files = sorted(labels_root.rglob("*.json"))
    if not json_files:
        print(f"[error] JSON 라벨 파일을 찾을 수 없습니다: {labels_root}", file=sys.stderr)
        return 2

    format_counts: Counter[str] = Counter()
    counters: Counter[str] = Counter()
    unmapped_raw: Counter[str] = Counter()
    excluded_raw: Counter[str] = Counter()
    kept_recs: list[dict[str, Any]] = []
    seen_img_paths: set[Path] = set()

    for jf in json_files:
        fmt, recs, local_c = parse_aihub_json(jf, by_name, by_stem, args.allow_bbox_as_rect)
        format_counts[fmt] += 1
        counters.update(local_c)
        for rec in recs:
            img_path: Path = rec["image_path"]
            lines: list[str] = []
            cls_set: set[str] = set()
            has_excluded_item = False
            for item in rec["items"]:
                mapped, info_lbl = map_label_candidates(item["labels"], mapping, excludes)
                if info_lbl.startswith("excluded:"):
                    excluded_raw[info_lbl.split(":", 1)[1]] += 1
                    has_excluded_item = True
                    continue
                if mapped is None or mapped not in target_name_to_id:
                    unmapped_raw[info_lbl] += 1
                    continue
                cid = target_name_to_id[mapped]
                coord_str = " ".join(f"{x:.6f} {y:.6f}" for x, y in item["pts"])
                lines.append(f"{cid} {coord_str}")
                cls_set.add(mapped)

            if not lines:
                if has_excluded_item:
                    counters["image_dropped_excluded_only"] += 1
                else:
                    counters["image_dropped_no_valid_labels"] += 1
                continue
            if img_path in seen_img_paths:
                counters["duplicate_image_ref_skipped"] += 1
                continue
            seen_img_paths.add(img_path)
            kept_recs.append(
                {
                    "image_path": img_path,
                    "lines": lines,
                    "classes": tuple(sorted(cls_set)),
                    "sha256": sha256_file(img_path),
                    "base_stem": img_path.stem.split(".rf.", 1)[0],
                }
            )

    burst_re = re.compile(r"^.+@(?P<sess>.+)__(?P<frame>\d+)$")
    sess_groups: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for rec in kept_recs:
        m = burst_re.match(rec["base_stem"]) if args.frame_burst_gap > 0 else None
        if m:
            rec["frame_num"] = int(m.group("frame"))
            sess_groups[m.group("sess")].append(rec)
        else:
            rec["frame_num"] = -1
            rec["burst_key"] = rec["base_stem"]

    for sess, s_recs in sess_groups.items():
        s_recs.sort(key=lambda r: (r["frame_num"], r["image_path"].name))
        burst_idx = 0
        prev_frame: int | None = None
        for rec in s_recs:
            fnum = rec["frame_num"]
            if prev_frame is not None and fnum - prev_frame > args.frame_burst_gap:
                burst_idx += 1
            rec["burst_key"] = f"{sess}#b{burst_idx}"
            prev_frame = fnum

    if args.max_per_burst and args.max_per_burst > 0:
        burst_map: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for rec in kept_recs:
            burst_map[rec["burst_key"]].append(rec)
        burst_selected: list[dict[str, Any]] = []
        for b_recs in burst_map.values():
            b_recs.sort(key=lambda r: (r["frame_num"], r["image_path"].name))
            nb = len(b_recs)
            if nb <= args.max_per_burst:
                burst_selected.extend(b_recs)
            elif args.max_per_burst == 1:
                burst_selected.append(b_recs[nb // 2])
            else:
                idxs = [round(i * (nb - 1) / (args.max_per_burst - 1)) for i in range(args.max_per_burst)]
                for i in sorted(set(idxs)):
                    burst_selected.append(b_recs[i])
        counters["dropped_by_max_per_burst"] = len(kept_recs) - len(burst_selected)
        kept_recs = burst_selected

    rng = random.Random(args.seed)
    if args.max_per_class and args.max_per_class > 0:
        selected: list[dict[str, Any]] = []
        selected_ids: set[Path] = set()
        cls_counts: Counter[str] = Counter()
        shuffled = list(kept_recs)
        rng.shuffle(shuffled)
        for rec in shuffled:
            if any(cls_counts[c] < args.max_per_class for c in rec["classes"]):
                if rec["image_path"] not in selected_ids:
                    selected.append(rec)
                    selected_ids.add(rec["image_path"])
                    for c in rec["classes"]:
                        cls_counts[c] += 1
        counters["dropped_by_max_per_class"] = len(kept_recs) - len(selected)
        kept_recs = selected

    # Group by (base_stem, sha256, burst_key) to prevent leakage across splits
    n_items = len(kept_recs)
    parent = list(range(n_items))

    def _find(x: int) -> int:
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def _union(a: int, b: int) -> None:
        ra, rb = _find(a), _find(b)
        if ra != rb:
            parent[rb] = ra

    first_stem: dict[str, int] = {}
    first_sha: dict[str, int] = {}
    first_burst: dict[str, int] = {}
    for idx, rec in enumerate(kept_recs):
        st, sh, bk = rec["base_stem"], rec["sha256"], rec["burst_key"]
        if st in first_stem:
            _union(idx, first_stem[st])
        else:
            first_stem[st] = idx
        if sh in first_sha:
            _union(idx, first_sha[sh])
        else:
            first_sha[sh] = idx
        if bk in first_burst:
            _union(idx, first_burst[bk])
        else:
            first_burst[bk] = idx

    comp_map: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for idx, rec in enumerate(kept_recs):
        comp_map[_find(idx)].append(rec)

    strata: dict[tuple[str, ...], list[list[dict[str, Any]]]] = defaultdict(list)
    for grp in comp_map.values():
        grp.sort(key=lambda r: r["image_path"].name)
        cls_u = tuple(sorted({c for r in grp for c in r["classes"]}))
        strata[cls_u].append(grp)

    _, r_val, r_test = parse_split_ratios(args.resplit_stratified)
    assigned: dict[str, list[dict[str, Any]]] = {"train": [], "val": [], "test": []}
    for skey in sorted(strata.keys()):
        grps = strata[skey]
        grps.sort(key=lambda g: g[0]["image_path"].name)
        rng.shuffle(grps)
        ng = len(grps)
        n_val = round(ng * r_val)
        n_test = round(ng * r_test)
        if ng >= 3 and n_val + n_test >= ng:
            n_val, n_test = 1, 1
        elif ng == 2:
            n_val, n_test = 1, 0
        elif ng == 1:
            n_val, n_test = 0, 0
        n_train = max(0, ng - n_val - n_test)
        for grp in grps[:n_train]:
            assigned["train"].extend(grp)
        for grp in grps[n_train : n_train + n_val]:
            assigned["val"].append(grp[0])
        for grp in grps[n_train + n_val :]:
            assigned["test"].append(grp[0])

    written_counts: dict[str, int] = {}
    split_cls_instances: dict[str, dict[str, int]] = {}
    split_cls_images: dict[str, dict[str, int]] = {}
    active_splits: list[str] = []

    for split in ("train", "val", "test"):
        recs = assigned[split]
        if not recs:
            continue
        active_splits.append(split)
        img_out = out_dir / split / "images"
        lbl_out = out_dir / split / "labels"
        img_out.mkdir(parents=True, exist_ok=True)
        lbl_out.mkdir(parents=True, exist_ok=True)
        used_names: set[str] = set()
        ci_inst: Counter[str] = Counter()
        ci_img: Counter[str] = Counter()
        for rec in recs:
            src = rec["image_path"]
            fname = src.name
            if fname in used_names:
                p = Path(fname)
                k = 1
                while f"{p.stem}_{k}{p.suffix}" in used_names:
                    k += 1
                fname = f"{p.stem}_{k}{p.suffix}"
            used_names.add(fname)
            link_or_copy(src, img_out / fname, args.link_mode)
            (lbl_out / f"{Path(fname).stem}.txt").write_text("\n".join(rec["lines"]) + "\n", encoding="utf-8")
            for ln in rec["lines"]:
                cid = int(ln.split()[0])
                ci_inst[target_schema[cid]] += 1
            for cn in rec["classes"]:
                ci_img[cn] += 1
        written_counts[split] = len(recs)
        split_cls_instances[split] = dict(sorted(ci_inst.items()))
        split_cls_images[split] = dict(sorted(ci_img.items()))

    data_yaml: dict[str, Any] = {
        "path": "." if args.portable_yaml else str(out_dir),
        "train": "train/images",
        "val": "val/images" if "val" in active_splits else "train/images",
        "nc": len(target_schema),
        "names": target_schema,
    }
    if "test" in active_splits:
        data_yaml["test"] = "test/images"
    (out_dir / "data.yaml").write_text(yaml.safe_dump(data_yaml, sort_keys=False, allow_unicode=True), encoding="utf-8")

    report = {
        "input_dir": str(input_dir),
        "output_dir": str(out_dir),
        "schema": args.schema,
        "names": target_schema,
        "json_files_scanned": len(json_files),
        "detected_formats": dict(format_counts),
        "allow_bbox_as_rect": args.allow_bbox_as_rect,
        "exclude_labels": sorted(excludes),
        "frame_burst_gap": args.frame_burst_gap,
        "max_per_burst": args.max_per_burst,
        "max_per_class": args.max_per_class,
        "unique_groups": len(comp_map),
        "resplit_stratified": args.resplit_stratified,
        "seed": args.seed,
        "written_counts": written_counts,
        "split_class_instances": split_cls_instances,
        "split_class_images": split_cls_images,
        "counters": dict(sorted(counters.items())),
        "excluded_raw_counts": dict(sorted(excluded_raw.items())),
        "unmapped_raw_counts": dict(sorted(unmapped_raw.items(), key=lambda kv: -kv[1])),
    }
    report_path = out_dir / "aihub_convert_report.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[aihub2seg] formats={dict(format_counts)} written={written_counts}")
    print(f"[aihub2seg] counters={dict(counters)} excluded={dict(excluded_raw)}")
    print(f"[aihub2seg] report saved: {report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
