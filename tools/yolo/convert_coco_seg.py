#!/usr/bin/env python3
"""Inspect or convert COCO instance-segmentation datasets (TACO, Roboflow COCO) to YOLO-seg format."""

from __future__ import annotations

import argparse
import json
import os
import random
import shutil
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import yaml

TARGET_4CLASS: dict[int, str] = {0: "plastic", 1: "can", 2: "general", 3: "other"}
TARGET_NAME_TO_ID = {v: k for k, v in TARGET_4CLASS.items()}

PRESET_MAPS: dict[str, dict[str, str]] = {
    "taco4": {
        "Clear plastic bottle": "plastic",
        "Other plastic bottle": "plastic",
        "Disposable plastic cup": "plastic",
        "Other plastic cup": "plastic",
        "Drink can": "can",
        "Food Can": "can",
        "Normal paper": "general",
        "Tissues": "general",
        "Paper cup": "general",
        "Foam cup": "general",
        "Styrofoam piece": "general",
        "Wrapping paper": "general",
        "Paper bag": "general",
        "Glass bottle": "other",
        "Glass jar": "other",
        "Glass cup": "other",
        "Broken glass": "other",
        "Drink carton": "other",
        "Corrugated carton": "other",
        "Aerosol": "other",
    },
    "trashscan4": {
        "plastic_bottle": "plastic",
        "milk_jug": "plastic",
        "non_white_jug": "plastic",
        "can": "can",
        "General-trash": "general",
        "Paper": "general",
        "Styrofoam": "general",
        "Glass": "other",
        "Cardboard": "other",
        "Paper-pack": "other",
    },
}


def norm_key(name: str) -> str:
    return name.strip().lower()


def load_class_map(preset: str, custom_spec: str | None) -> dict[str, str]:
    raw_map = dict(PRESET_MAPS.get(preset, {}))
    if custom_spec:
        p = Path(custom_spec).expanduser()
        if p.is_file():
            loaded = json.loads(p.read_text(encoding="utf-8"))
            if not isinstance(loaded, dict):
                raise ValueError(f"--class-map JSON은 객체여야 합니다: {p}")
            for k, v in loaded.items():
                raw_map[str(k)] = str(v)
        else:
            for item in custom_spec.split(","):
                item = item.strip()
                if not item:
                    continue
                src, dst = item.split("=", 1)
                raw_map[src.strip()] = dst.strip()
    return {norm_key(k): v.strip().lower() for k, v in raw_map.items()}


def polygon_area_norm(pts: list[tuple[float, float]]) -> float:
    n = len(pts)
    if n < 3:
        return 0.0
    s = 0.0
    for i in range(n):
        x1, y1 = pts[i]
        x2, y2 = pts[(i + 1) % n]
        s += x1 * y2 - x2 * y1
    return abs(s) * 0.5


def best_polygon_from_segmentation(seg: Any, width: float, height: float) -> tuple[list[tuple[float, float]] | None, str]:
    if seg is None:
        return None, "missing"
    if isinstance(seg, dict):
        return None, "rle"
    if not isinstance(seg, list) or not seg:
        return None, "empty"
    best_pts: list[tuple[float, float]] | None = None
    best_area = 0.0
    for poly in seg:
        if not isinstance(poly, list) or len(poly) < 6 or len(poly) % 2 != 0:
            continue
        pts: list[tuple[float, float]] = []
        for i in range(0, len(poly), 2):
            nx = max(0.0, min(1.0, float(poly[i]) / width))
            ny = max(0.0, min(1.0, float(poly[i + 1]) / height))
            pts.append((nx, ny))
        area = polygon_area_norm(pts)
        if area > best_area:
            best_area = area
            best_pts = pts
    if best_pts is None or len(best_pts) < 3 or best_area < 1e-5:
        return None, "degenerate"
    return best_pts, "ok"


def discover_coco_sources(input_dir: Path) -> list[tuple[str, Path, Path]]:
    """Return list of (split_name, json_path, image_root)."""
    direct_json = input_dir / "annotations.json"
    if direct_json.is_file():
        img_root = (input_dir / "data") if (input_dir / "data").is_dir() else input_dir
        return [("all", direct_json, img_root)]

    sources: list[tuple[str, Path, Path]] = []
    for folder, split_name in (("train", "train"), ("valid", "val"), ("val", "val"), ("test", "test")):
        cand = input_dir / folder / "_annotations.coco.json"
        if cand.is_file():
            sources.append((split_name, cand, input_dir / folder))
    if sources:
        return sources

    found = sorted(input_dir.rglob("*coco*.json")) + sorted(input_dir.rglob("annotations.json"))
    if found:
        first = found[0]
        img_root = (first.parent / "data") if (first.parent / "data").is_dir() else first.parent
        return [("all", first, img_root)]
    raise FileNotFoundError(f"COCO JSON 파일을 찾을 수 없습니다: {input_dir}")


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


def inspect_sources(sources: list[tuple[str, Path, Path]]) -> dict[str, Any]:
    cat_total: Counter[str] = Counter()
    cat_poly_ok: Counter[str] = Counter()
    cat_rle: Counter[str] = Counter()
    cat_degen: Counter[str] = Counter()
    cat_bbox_only: Counter[str] = Counter()
    cat_imgs: dict[str, set[str]] = defaultdict(set)
    split_summaries: dict[str, Any] = {}

    for split_name, json_path, img_root in sources:
        data = json.loads(json_path.read_text(encoding="utf-8"))
        cats = {int(c["id"]): str(c["name"]) for c in data.get("categories", [])}
        imgs = {int(im["id"]): im for im in data.get("images", [])}
        present_imgs = 0
        for im in imgs.values():
            if (img_root / im["file_name"]).is_file():
                present_imgs += 1

        split_anns = data.get("annotations", [])
        for ann in split_anns:
            cname = cats.get(int(ann["category_id"]), str(ann["category_id"]))
            im = imgs.get(int(ann["image_id"]))
            if im is None:
                continue
            img_path = img_root / im["file_name"]
            if not img_path.is_file():
                continue
            cat_total[cname] += 1
            cat_imgs[cname].add(f"{split_name}:{im['id']}")
            w, h = float(im.get("width", 0)), float(im.get("height", 0))
            if w <= 0 or h <= 0:
                cat_degen[cname] += 1
                continue
            pts, status = best_polygon_from_segmentation(ann.get("segmentation"), w, h)
            if status == "ok":
                cat_poly_ok[cname] += 1
            elif status == "rle":
                cat_rle[cname] += 1
            elif status in {"missing", "empty"} and ann.get("bbox"):
                cat_bbox_only[cname] += 1
            else:
                cat_degen[cname] += 1

        split_summaries[split_name] = {
            "json": str(json_path),
            "image_root": str(img_root),
            "images_in_json": len(imgs),
            "images_present": present_imgs,
            "annotations_in_json": len(split_anns),
            "categories_count": len(cats),
        }

    categories = {}
    for cname, tot in sorted(cat_total.items(), key=lambda kv: -kv[1]):
        categories[cname] = {
            "total_present": tot,
            "polygon_ok": cat_poly_ok[cname],
            "rle_skipped": cat_rle[cname],
            "bbox_only": cat_bbox_only[cname],
            "degenerate_skipped": cat_degen[cname],
            "images_present": len(cat_imgs[cname]),
        }

    return {"splits": split_summaries, "categories": categories}


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="COCO instance-segmentation 데이터를 YOLO-seg 형식으로 검사/변환")
    parser.add_argument("--input", required=True, help="COCO 데이터셋 루트 디렉터리")
    parser.add_argument("--output", default=None, help="YOLO-seg 출력 디렉터리 (--inspect-only 시 생략 가능)")
    parser.add_argument("--preset", choices=("taco4", "trashscan4", "raw"), default="raw")
    parser.add_argument("--class-map", default=None, help="추가/덮어쓰기 매핑 (JSON 파일 또는 k=v,k2=v2)")
    parser.add_argument("--max-empty-ratio", type=float, default=0.15, help="배경(빈 라벨) 유지 최대 비율 (-1이면 전체 유지)")
    parser.add_argument("--link-mode", choices=("symlink", "hardlink", "copy"), default="symlink")
    parser.add_argument("--portable-yaml", action="store_true", help="data.yaml의 path를 '.'으로 저장")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--inspect-only", action="store_true", help="변환 없이 카테고리 통계만 출력")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    input_dir = Path(args.input).expanduser().resolve()
    sources = discover_coco_sources(input_dir)
    info = inspect_sources(sources)

    if args.inspect_only:
        print(json.dumps(info, indent=2, ensure_ascii=False))
        return 0

    if not args.output:
        print("[error] 변환 시 --output을 지정하세요.", file=sys.stderr)
        return 2

    out_dir = Path(args.output).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(args.seed)

    if args.preset == "raw":
        all_raw_names = sorted(info["categories"].keys())
        schema_names = {i: n for i, n in enumerate(all_raw_names)}
        target_to_id = {norm_key(n): i for i, n in enumerate(all_raw_names)}
        alias_map = {norm_key(n): norm_key(n) for n in all_raw_names}
    else:
        schema_names = dict(TARGET_4CLASS)
        target_to_id = dict(TARGET_NAME_TO_ID)
        alias_map = load_class_map(args.preset, args.class_map)

    stats_skipped: Counter[str] = Counter()
    mapped_instances: Counter[str] = Counter()
    mapped_images: dict[str, set[str]] = defaultdict(set)
    raw_used_instances: Counter[str] = Counter()
    split_written: dict[str, int] = {}
    split_empty_written: dict[str, int] = {}
    split_empty_dropped: dict[str, int] = {}
    active_splits: list[str] = []

    for split_name, json_path, img_root in sources:
        data = json.loads(json_path.read_text(encoding="utf-8"))
        cats = {int(c["id"]): str(c["name"]) for c in data.get("categories", [])}
        imgs = {int(im["id"]): im for im in data.get("images", [])}
        anns_by_img: dict[int, list[dict[str, Any]]] = defaultdict(list)
        for ann in data.get("annotations", []):
            anns_by_img[int(ann["image_id"])].append(ann)

        non_empty_items: list[tuple[Path, str, list[str], set[str]]] = []
        empty_items: list[tuple[Path, str, list[str], set[str]]] = []

        for img_id, im in sorted(imgs.items(), key=lambda kv: kv[0]):
            src_path = img_root / im["file_name"]
            if not src_path.is_file():
                stats_skipped["missing_image_file"] += 1
                continue
            w, h = float(im.get("width", 0)), float(im.get("height", 0))
            if w <= 0 or h <= 0:
                stats_skipped["invalid_image_dim"] += 1
                continue

            lines: list[str] = []
            cls_in_img: set[str] = set()
            for ann in anns_by_img.get(img_id, []):
                raw_cname = cats.get(int(ann["category_id"]), str(ann["category_id"]))
                mapped_name = alias_map.get(norm_key(raw_cname))
                if mapped_name is None or mapped_name not in target_to_id:
                    stats_skipped["unmapped_category"] += 1
                    continue
                pts, status = best_polygon_from_segmentation(ann.get("segmentation"), w, h)
                if pts is None:
                    stats_skipped[f"seg_{status}"] += 1
                    continue
                cid = target_to_id[mapped_name]
                coord_str = " ".join(f"{x:.6f} {y:.6f}" for x, y in pts)
                lines.append(f"{cid} {coord_str}")
                cls_in_img.add(mapped_name)
                raw_used_instances[raw_cname] += 1
                mapped_instances[mapped_name] += 1

            safe_stem = Path(im["file_name"]).as_posix().replace("/", "__")
            safe_name = f"{Path(safe_stem).stem}{src_path.suffix.lower()}"
            if lines:
                non_empty_items.append((src_path, safe_name, lines, cls_in_img))
            else:
                empty_items.append((src_path, safe_name, lines, cls_in_img))

        kept_empty = list(empty_items)
        dropped_empty = 0
        if args.max_empty_ratio >= 0 and non_empty_items:
            max_empty = int(round(len(non_empty_items) * args.max_empty_ratio / max(1e-9, 1.0 - args.max_empty_ratio)))
            if len(kept_empty) > max_empty:
                rng.shuffle(kept_empty)
                dropped_empty = len(kept_empty) - max_empty
                kept_empty = kept_empty[:max_empty]
        elif args.max_empty_ratio == 0:
            dropped_empty = len(kept_empty)
            kept_empty = []

        out_split = "train" if split_name == "all" else split_name
        img_out_dir = out_dir / out_split / "images"
        lbl_out_dir = out_dir / out_split / "labels"
        img_out_dir.mkdir(parents=True, exist_ok=True)
        lbl_out_dir.mkdir(parents=True, exist_ok=True)
        used_names: set[str] = set()

        for src_path, safe_name, lines, cls_in_img in non_empty_items + kept_empty:
            final_name = safe_name
            if final_name in used_names:
                p = Path(safe_name)
                idx = 1
                while f"{p.stem}_{idx}{p.suffix}" in used_names:
                    idx += 1
                final_name = f"{p.stem}_{idx}{p.suffix}"
            used_names.add(final_name)
            link_or_copy(src_path, img_out_dir / final_name, args.link_mode)
            lbl_path = lbl_out_dir / f"{Path(final_name).stem}.txt"
            lbl_path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")
            for cn in cls_in_img:
                mapped_images[cn].add(f"{out_split}:{final_name}")

        split_written[out_split] = len(non_empty_items) + len(kept_empty)
        split_empty_written[out_split] = len(kept_empty)
        split_empty_dropped[out_split] = dropped_empty
        if out_split not in active_splits:
            active_splits.append(out_split)

    data_yaml: dict[str, Any] = {
        "path": "." if args.portable_yaml else str(out_dir),
        "train": "train/images",
        "nc": len(schema_names),
        "names": schema_names,
    }
    if "val" in active_splits:
        data_yaml["val"] = "val/images"
    else:
        data_yaml["val"] = "train/images"
    if "test" in active_splits:
        data_yaml["test"] = "test/images"

    yaml_path = out_dir / "data.yaml"
    yaml_path.write_text(yaml.safe_dump(data_yaml, sort_keys=False, allow_unicode=True), encoding="utf-8")

    report = {
        "input_dir": str(input_dir),
        "output_dir": str(out_dir),
        "preset": args.preset,
        "link_mode": args.link_mode,
        "max_empty_ratio": args.max_empty_ratio,
        "schema_names": schema_names,
        "split_written_images": split_written,
        "split_empty_written": split_empty_written,
        "split_empty_dropped": split_empty_dropped,
        "mapped_instances": dict(sorted(mapped_instances.items())),
        "mapped_images": {k: len(v) for k, v in sorted(mapped_images.items())},
        "raw_used_instances": dict(sorted(raw_used_instances.items(), key=lambda kv: -kv[1])),
        "skipped": dict(sorted(stats_skipped.items())),
        "source_inspection": info,
    }
    report_path = out_dir / "convert_report.json"
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[coco2seg] preset={args.preset} written={split_written} mapped_instances={dict(mapped_instances)}")
    print(f"[coco2seg] skipped={dict(stats_skipped)}")
    print(f"[coco2seg] report saved: {report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
