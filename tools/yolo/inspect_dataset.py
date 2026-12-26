#!/usr/bin/env python3
"""Inspect YOLO dataset structure, label format, quality, leakage, and optionally prepare a normalized copy."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import yaml
from PIL import Image

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
COORD_TOL = 1e-4

SCHEMAS: dict[str, dict[int, str]] = {
    "2class": {0: "plastic", 1: "can"},
    "3class": {0: "pet", 1: "can", 2: "other"},
    "4class": {0: "plastic", 1: "can", 2: "general", 3: "other"},
}

ALIASES_3CLASS: dict[str, str] = {
    "pet": "pet",
    "pet bottle": "pet",
    "plastic bottle": "pet",
    "plastic bottles": "pet",
    "water bottle": "pet",
    "clear bottle": "pet",
    "bottle": "pet",
    "plastic": "pet",
    "can": "can",
    "cans": "can",
    "metal can": "can",
    "aluminum can": "can",
    "aluminium can": "can",
    "soda can": "can",
    "tin can": "can",
    "drink can": "can",
    "beverage can": "can",
    "beer can": "can",
    "other": "other",
    "general": "other",
    "general waste": "other",
    "trash": "other",
    "rubbish": "other",
    "garbage": "other",
    "non recyclable": "other",
    "paper": "other",
    "cardboard": "other",
    "wrapper": "other",
    "plastic wrapper": "other",
    "plastic film": "other",
    "tissue": "other",
    "sponge": "other",
    "styrofoam": "other",
    "cup": "other",
    "misc": "other",
}

DEFAULT_ALIASES: dict[str, str] = {
    "plastic": "plastic",
    "plastic bottle": "plastic",
    "plastic bottles": "plastic",
    "pet": "plastic",
    "pet bottle": "plastic",
    "water bottle": "plastic",
    "clear bottle": "plastic",
    "bottle": "plastic",
    "plastic cup": "plastic",
    "cup": "plastic",
    "can": "can",
    "cans": "can",
    "metal can": "can",
    "aluminum can": "can",
    "aluminium can": "can",
    "soda can": "can",
    "tin can": "can",
    "drink can": "can",
    "beverage can": "can",
    "beer can": "can",
    "general": "general",
    "general waste": "general",
    "trash": "general",
    "rubbish": "general",
    "garbage": "general",
    "non recyclable": "general",
    "paper": "general",
    "tissue": "general",
    "sponge": "general",
    "other": "other",
    "ood": "other",
    "unknown": "other",
    "glass": "other",
    "glass bottle": "other",
    "battery": "other",
    "metal": "other",
    "misc": "other",
}


def norm_name(name: str) -> str:
    return re.sub(r"[-_\s]+", " ", name.strip().lower())


def parse_class_map_arg(spec: str | None) -> dict[str, str]:
    mapping = dict(DEFAULT_ALIASES)
    if not spec:
        return mapping
    spec_path = Path(spec).expanduser()
    if spec_path.is_file():
        loaded = json.loads(spec_path.read_text(encoding="utf-8"))
        if not isinstance(loaded, dict):
            raise ValueError(f"--class-map JSON은 객체여야 합니다: {spec_path}")
        for k, v in loaded.items():
            mapping[norm_name(str(k))] = norm_name(str(v))
        return mapping
    for item in spec.split(","):
        item = item.strip()
        if not item:
            continue
        if "=" not in item:
            raise ValueError(f"--class-map 항목 형식 오류 (src=dst 필요): {item}")
        src, dst = item.split("=", 1)
        mapping[norm_name(src)] = norm_name(dst)
    return mapping


def load_names(data_yaml_cfg: dict[str, Any]) -> dict[int, str]:
    raw_names = data_yaml_cfg.get("names")
    if isinstance(raw_names, list):
        return {idx: str(name) for idx, name in enumerate(raw_names)}
    if isinstance(raw_names, dict):
        return {int(k): str(v) for k, v in sorted(raw_names.items(), key=lambda kv: int(kv[0]))}
    return {}


def resolve_split_images_dir(dataset_dir: Path, yaml_cfg: dict[str, Any], split: str) -> Path | None:
    keys = [split]
    fallback_dirs = [split]
    if split == "val":
        fallback_dirs = ["valid", "val"]

    raw_val = None
    for key in keys:
        if yaml_cfg.get(key):
            raw_val = str(yaml_cfg[key]).replace("\\", "/").strip()
            break

    base_root = dataset_dir
    cfg_path = yaml_cfg.get("path")
    if cfg_path:
        p = Path(str(cfg_path))
        if p.is_absolute() and p.is_dir():
            base_root = p
        elif (dataset_dir / p).is_dir():
            base_root = (dataset_dir / p).resolve()

    if raw_val:
        candidates = [
            (base_root / raw_val).resolve(),
            (dataset_dir / raw_val).resolve(),
            (dataset_dir / re.sub(r"^(?:\.\./)+", "", raw_val)).resolve(),
        ]
        for cand in candidates:
            if cand.is_dir():
                if (cand / "images").is_dir() and not any(
                    f.suffix.lower() in IMAGE_EXTS for f in cand.iterdir() if f.is_file()
                ):
                    return cand / "images"
                return cand

    for folder in fallback_dirs:
        cand_img = dataset_dir / folder / "images"
        if cand_img.is_dir():
            return cand_img
        cand_plain = dataset_dir / folder
        if cand_plain.is_dir():
            return cand_plain
    return None


def infer_labels_dir(images_dir: Path) -> Path:
    parts = list(images_dir.parts)
    for idx in range(len(parts) - 1, -1, -1):
        if parts[idx] == "images":
            new_parts = list(parts)
            new_parts[idx] = "labels"
            return Path(*new_parts)
    return images_dir.parent / "labels"


def base_stem_from_filename(filename: str) -> tuple[str, bool]:
    stem = Path(filename).stem
    if ".rf." in stem:
        return stem.split(".rf.", 1)[0], True
    return stem, False


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def parse_label_file(
    label_path: Path, valid_class_ids: set[int]
) -> dict[str, Any]:
    text = label_path.read_text(encoding="utf-8", errors="replace")
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    if not lines:
        return {
            "empty": True,
            "entries": [],
            "formats": Counter(),
            "oob_count": 0,
            "invalid_cls_count": 0,
            "malformed_count": 0,
        }

    entries: list[tuple[int, list[str], str]] = []
    formats: Counter[str] = Counter()
    oob_count = 0
    invalid_cls_count = 0
    malformed_count = 0

    for line in lines:
        tokens = line.split()
        if len(tokens) == 5:
            fmt = "bbox"
        elif len(tokens) >= 7 and len(tokens) % 2 == 1:
            fmt = "polygon"
        else:
            malformed_count += 1
            formats["malformed"] += 1
            continue

        try:
            cls_id = int(tokens[0])
            coords = [float(t) for t in tokens[1:]]
        except ValueError:
            malformed_count += 1
            formats["malformed"] += 1
            continue

        if valid_class_ids and cls_id not in valid_class_ids:
            invalid_cls_count += 1
        if any(c < -COORD_TOL or c > 1.0 + COORD_TOL for c in coords):
            oob_count += 1

        formats[fmt] += 1
        entries.append((cls_id, tokens[1:], fmt))

    return {
        "empty": False,
        "entries": entries,
        "formats": formats,
        "oob_count": oob_count,
        "invalid_cls_count": invalid_cls_count,
        "malformed_count": malformed_count,
    }


def determine_task_type(format_counts: Counter[str]) -> tuple[str, str | None]:
    has_bbox = format_counts.get("bbox", 0) > 0
    has_poly = format_counts.get("polygon", 0) > 0
    if has_bbox and has_poly:
        return "mixed", None
    if has_poly:
        return "segment", "yolo11s-seg.pt"
    if has_bbox:
        return "detect", "yolo11s.pt"
    return "empty", None


def polygon_to_bbox_tokens(coords: list[str]) -> list[str]:
    vals = [float(t) for t in coords]
    xs = [max(0.0, min(1.0, x)) for x in vals[0::2]]
    ys = [max(0.0, min(1.0, y)) for y in vals[1::2]]
    xmin, xmax = min(xs), max(xs)
    ymin, ymax = min(ys), max(ys)
    w = max(0.0, xmax - xmin)
    h = max(0.0, ymax - ymin)
    cx = xmin + w / 2.0
    cy = ymin + h / 2.0
    return [f"{cx:.6f}", f"{cy:.6f}", f"{w:.6f}", f"{h:.6f}"]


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


def make_unique_name(used: set[str], original_name: str) -> str:
    if original_name not in used:
        used.add(original_name)
        return original_name
    p = Path(original_name)
    idx = 1
    while True:
        cand = f"{p.stem}_dup{idx}{p.suffix}"
        if cand not in used:
            used.add(cand)
            return cand
        idx += 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="YOLO 데이터셋 구조·형식·품질·누수 검사 및 정규화 도구")
    parser.add_argument("dataset", help="데이터셋 디렉터리 또는 data.yaml 경로")
    parser.add_argument("--report", default=None, help="JSON 리포트 출력 경로 (기본: <dataset_dir>/dataset_report.json)")
    parser.add_argument("--prepare-out", default=None, help="정규화된 심볼릭 링크 데이터셋 출력 디렉터리")
    parser.add_argument("--schema", choices=("auto", "2class", "3class", "4class"), default="auto", help="출력 클래스 스키마")
    parser.add_argument("--class-map", default=None, help="클래스 매핑 (src=dst,src2=dst2 또는 JSON 경로)")
    parser.add_argument("--dedup-splits", action="store_true", help="--prepare-out 시 split 간 스템/SHA256 중복을 val/test에서 제거")
    parser.add_argument("--drop-unmapped", action="store_true", help="미매핑 클래스 라벨을 오류 대신 제외")
    parser.add_argument("--polygon-to-bbox", action="store_true", help="--prepare-out 시 polygon 라벨을 외접 bbox로 변환")
    parser.add_argument(
        "--resplit-stratified",
        default=None,
        help="--prepare-out 시 (base_stem, sha256) 그룹 단위 계층 재분할 비율 (예: 0.70,0.15,0.15)",
    )
    parser.add_argument("--seed", type=int, default=42, help="계층 재분할 난수 시드")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    target = Path(args.dataset).expanduser().resolve()
    if target.is_file():
        data_yaml = target
        dataset_dir = target.parent
    elif target.is_dir():
        dataset_dir = target
        data_yaml = dataset_dir / "data.yaml"
        if not data_yaml.is_file():
            raise FileNotFoundError(f"data.yaml을 찾을 수 없습니다: {data_yaml}")
    else:
        raise FileNotFoundError(f"경로를 찾을 수 없습니다: {target}")

    yaml_cfg = yaml.safe_load(data_yaml.read_text(encoding="utf-8")) or {}
    raw_names = load_names(yaml_cfg)

    if args.schema == "3class" or (args.schema == "auto" and raw_names == SCHEMAS["3class"]):
        selected_schema = "3class"
        alias_map = dict(ALIASES_3CLASS)
        if args.class_map:
            alias_map.update(parse_class_map_arg(args.class_map))
    else:
        alias_map = parse_class_map_arg(args.class_map)
        selected_schema = args.schema

    class_mapping: dict[int, tuple[str, str | None]] = {}
    unmapped_classes: list[dict[str, Any]] = []
    mapped_targets: set[str] = set()
    allowed_targets = set(SCHEMAS[selected_schema].values()) if selected_schema in SCHEMAS else {"plastic", "can", "general", "other"}
    for cid, cname in sorted(raw_names.items()):
        mapped = alias_map.get(norm_name(cname))
        if mapped in allowed_targets:
            class_mapping[cid] = (cname, mapped)
            mapped_targets.add(mapped)
        else:
            class_mapping[cid] = (cname, None)
            unmapped_classes.append({"id": cid, "name": cname})

    if args.schema == "auto" and selected_schema == "auto":
        if "pet" in mapped_targets:
            selected_schema = "3class"
        elif {"general", "other"} & mapped_targets:
            selected_schema = "4class"
        else:
            selected_schema = "2class"

    schema_names = SCHEMAS[selected_schema]
    target_name_to_id = {v: k for k, v in schema_names.items()}
    valid_raw_ids = set(raw_names.keys())

    splits_found: dict[str, dict[str, Any]] = {}
    records_by_split: dict[str, list[dict[str, Any]]] = {}
    total_formats: Counter[str] = Counter()
    total_cls_instances: Counter[int] = Counter()
    total_cls_images: Counter[int] = Counter()
    stem_to_splits: dict[str, set[str]] = defaultdict(set)
    sha_to_splits: dict[str, set[str]] = defaultdict(set)

    for split in ("train", "val", "test"):
        img_dir = resolve_split_images_dir(dataset_dir, yaml_cfg, split)
        if img_dir is None:
            continue
        lbl_dir = infer_labels_dir(img_dir)

        images = sorted(p for p in img_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_EXTS)
        image_stems = {p.stem for p in images}
        labels = sorted(p for p in lbl_dir.iterdir() if p.is_file() and p.suffix.lower() == ".txt") if lbl_dir.is_dir() else []
        orphan_labels = [p.name for p in labels if p.stem not in image_stems]

        corrupt_images: list[str] = []
        missing_labels: list[str] = []
        empty_labels = 0
        resolutions: Counter[str] = Counter()
        split_formats: Counter[str] = Counter()
        split_cls_instances: Counter[int] = Counter()
        split_cls_images: Counter[int] = Counter()
        oob_total = 0
        invalid_cls_total = 0
        malformed_total = 0
        rf_aug_images = 0
        unique_base_stems: set[str] = set()
        split_records: list[dict[str, Any]] = []

        for img_path in images:
            res_key = "unknown"
            corrupt = False
            try:
                with Image.open(img_path) as im:
                    w, h = im.size
                    res_key = f"{w}x{h}"
                    im.verify()
            except Exception:
                corrupt = True
                corrupt_images.append(img_path.name)
            resolutions[res_key] += 1

            base_stem, is_rf_aug = base_stem_from_filename(img_path.name)
            unique_base_stems.add(base_stem)
            if is_rf_aug:
                rf_aug_images += 1
            digest = sha256_file(img_path)
            stem_to_splits[base_stem].add(split)
            sha_to_splits[digest].add(split)

            lbl_path = lbl_dir / f"{img_path.stem}.txt"
            parsed = None
            if not lbl_path.is_file():
                missing_labels.append(img_path.name)
            else:
                parsed = parse_label_file(lbl_path, valid_raw_ids)
                if parsed["empty"]:
                    empty_labels += 1
                split_formats.update(parsed["formats"])
                total_formats.update(parsed["formats"])
                oob_total += parsed["oob_count"]
                invalid_cls_total += parsed["invalid_cls_count"]
                malformed_total += parsed["malformed_count"]
                seen_cls: set[int] = set()
                for cid, _coords, _fmt in parsed["entries"]:
                    split_cls_instances[cid] += 1
                    total_cls_instances[cid] += 1
                    seen_cls.add(cid)
                for cid in seen_cls:
                    split_cls_images[cid] += 1
                    total_cls_images[cid] += 1

            split_records.append(
                {
                    "image_path": img_path,
                    "label_path": lbl_path if lbl_path.is_file() else None,
                    "base_stem": base_stem,
                    "sha256": digest,
                    "corrupt": corrupt,
                    "parsed": parsed,
                }
            )

        aug_multiplier = round(len(images) / len(unique_base_stems), 3) if unique_base_stems else 0.0
        splits_found[split] = {
            "images_dir": str(img_dir),
            "labels_dir": str(lbl_dir),
            "image_count": len(images),
            "label_count": len(labels),
            "missing_labels_count": len(missing_labels),
            "missing_labels_sample": missing_labels[:10],
            "orphan_labels_count": len(orphan_labels),
            "orphan_labels_sample": orphan_labels[:10],
            "corrupt_images_count": len(corrupt_images),
            "corrupt_images_sample": corrupt_images[:10],
            "empty_labels_count": empty_labels,
            "resolutions_top10": dict(resolutions.most_common(10)),
            "label_formats": dict(split_formats),
            "oob_coords_count": oob_total,
            "invalid_class_id_count": invalid_cls_total,
            "malformed_lines_count": malformed_total,
            "unique_base_stems": len(unique_base_stems),
            "rf_augmented_images": rf_aug_images,
            "augmentation_multiplier": aug_multiplier,
            "class_instances": {raw_names.get(k, str(k)): v for k, v in sorted(split_cls_instances.items())},
            "class_images": {raw_names.get(k, str(k)): v for k, v in sorted(split_cls_images.items())},
        }
        records_by_split[split] = split_records

    leakage: dict[str, dict[str, Any]] = {}
    for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
        if a not in records_by_split or b not in records_by_split:
            continue
        stem_overlap = sorted(s for s, sp in stem_to_splits.items() if a in sp and b in sp)
        sha_overlap = sorted(h for h, sp in sha_to_splits.items() if a in sp and b in sp)
        leakage[f"{a}<->{b}"] = {
            "base_stem_overlap_count": len(stem_overlap),
            "base_stem_overlap_sample": stem_overlap[:10],
            "sha256_overlap_count": len(sha_overlap),
            "sha256_overlap_sample": [h[:12] for h in sha_overlap[:10]],
        }

    task_type, recommended_model = determine_task_type(total_formats)
    is_two_class_baseline = selected_schema == "2class" and not ({"general", "other"} & mapped_targets)

    report: dict[str, Any] = {
        "dataset_dir": str(dataset_dir),
        "data_yaml": str(data_yaml),
        "task_type": task_type,
        "recommended_model": recommended_model,
        "schema_selected": selected_schema,
        "schema_names": schema_names,
        "two_class_baseline_note": (
            "general/other 클래스가 없어 PLAN.md 4클래스 기준 대비 2클래스 베이스라인입니다."
            if is_two_class_baseline
            else None
        ),
        "raw_names": raw_names,
        "class_mapping": {
            str(cid): {"raw": cname, "mapped": mapped}
            for cid, (cname, mapped) in sorted(class_mapping.items())
        },
        "unmapped_classes": unmapped_classes,
        "label_formats_total": dict(total_formats),
        "class_instances_total": {raw_names.get(k, str(k)): v for k, v in sorted(total_cls_instances.items())},
        "class_images_total": {raw_names.get(k, str(k)): v for k, v in sorted(total_cls_images.items())},
        "splits": splits_found,
        "split_leakage": leakage,
    }

    report_path = Path(args.report).expanduser().resolve() if args.report else (dataset_dir / "dataset_report.json")
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    print(f"[inspect] dataset={dataset_dir}")
    print(f"[inspect] task_type={task_type} recommended_model={recommended_model}")
    print(f"[inspect] schema={selected_schema} names={schema_names}")
    print(f"[inspect] label_formats_total={dict(total_formats)}")
    for split, info in splits_found.items():
        print(
            f"[inspect] split={split} images={info['image_count']} missing_lbl={info['missing_labels_count']} "
            f"orphan_lbl={info['orphan_labels_count']} corrupt={info['corrupt_images_count']} "
            f"empty_lbl={info['empty_labels_count']} aug_mult={info['augmentation_multiplier']} "
            f"oob={info['oob_coords_count']} malformed={info['malformed_lines_count']}"
        )
    for pair, linfo in leakage.items():
        print(
            f"[inspect] leakage {pair}: stem_overlap={linfo['base_stem_overlap_count']} "
            f"sha256_overlap={linfo['sha256_overlap_count']}"
        )
    if is_two_class_baseline:
        print("[inspect] note: general/other가 없으므로 PLAN.md 4클래스 대비 2클래스 베이스라인입니다.")
    print(f"[inspect] report saved: {report_path}")

    # Check class-to-schema mapping errors before preparing
    schema_missing = [
        {"id": cid, "raw": cname, "mapped": mapped}
        for cid, (cname, mapped) in sorted(class_mapping.items())
        if mapped is not None and mapped not in target_name_to_id
    ]
    if unmapped_classes and not args.drop_unmapped:
        print(
            f"[error] 미매핑 클래스 발견: {unmapped_classes}. "
            "--class-map으로 매핑하거나 --drop-unmapped를 지정하세요.",
            file=sys.stderr,
        )
        return 2
    if schema_missing and not args.drop_unmapped:
        print(
            f"[error] 선택 스키마({selected_schema})에 없는 매핑 클래스 발견: {schema_missing}. "
            "--schema 4class 또는 --drop-unmapped를 지정하세요.",
            file=sys.stderr,
        )
        return 2

    if args.prepare_out:
        out_dir = Path(args.prepare_out).expanduser().resolve()
        out_dir.mkdir(parents=True, exist_ok=True)
        excluded: list[dict[str, Any]] = []
        written_counts: dict[str, int] = {}
        dropped_label_lines = 0
        kept_label_lines = 0
        converted_polygon_lines = 0
        resplit_ratios = parse_split_ratios(args.resplit_stratified) if args.resplit_stratified else None

        prepared_by_split: dict[str, list[dict[str, Any]]] = {"train": [], "val": [], "test": []}
        if resplit_ratios is not None:
            all_recs: list[dict[str, Any]] = []
            for split in ("train", "val", "test"):
                for rec in records_by_split.get(split, []):
                    if rec["corrupt"]:
                        excluded.append({"split": split, "file": rec["image_path"].name, "reason": "corrupt"})
                        continue
                    item = dict(rec)
                    item["orig_split"] = split
                    all_recs.append(item)

            n_items = len(all_recs)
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

            first_by_stem: dict[str, int] = {}
            first_by_sha: dict[str, int] = {}
            for idx, rec in enumerate(all_recs):
                st = rec["base_stem"]
                sh = rec["sha256"]
                if st in first_by_stem:
                    _union(idx, first_by_stem[st])
                else:
                    first_by_stem[st] = idx
                if sh in first_by_sha:
                    _union(idx, first_by_sha[sh])
                else:
                    first_by_sha[sh] = idx

            comp_map: dict[int, list[dict[str, Any]]] = defaultdict(list)
            for idx, rec in enumerate(all_recs):
                comp_map[_find(idx)].append(rec)

            strata: dict[tuple[str, ...], list[list[dict[str, Any]]]] = defaultdict(list)
            for group in comp_map.values():
                group.sort(key=lambda r: (r["image_path"].name, r["orig_split"]))
                cls_set: set[str] = set()
                for rec in group:
                    parsed = rec["parsed"]
                    if parsed is None:
                        continue
                    for cid, _coords, _fmt in parsed["entries"]:
                        mapped = class_mapping.get(cid, (str(cid), None))[1]
                        if mapped is not None and mapped in target_name_to_id:
                            cls_set.add(mapped)
                stratum_key = tuple(sorted(cls_set))
                strata[stratum_key].append(group)

            rng = random.Random(args.seed)
            _, r_val, r_test = resplit_ratios
            for stratum_key in sorted(strata.keys()):
                groups = strata[stratum_key]
                groups.sort(key=lambda g: g[0]["image_path"].name)
                rng.shuffle(groups)
                n_g = len(groups)
                n_val = round(n_g * r_val)
                n_test = round(n_g * r_test)
                if n_val + n_test >= n_g and n_g >= 3:
                    n_val = max(1, n_g // 6)
                    n_test = max(1, n_g // 6)
                n_train = max(0, n_g - n_val - n_test)
                assigned = (
                    [("train", g) for g in groups[:n_train]]
                    + [("val", g) for g in groups[n_train : n_train + n_val]]
                    + [("test", g) for g in groups[n_train + n_val :]]
                )
                for dst_split, group in assigned:
                    if dst_split == "train":
                        seen_sha_in_group: set[str] = set()
                        for rec in group:
                            if rec["sha256"] in seen_sha_in_group:
                                excluded.append(
                                    {"split": dst_split, "file": rec["image_path"].name, "reason": "train_dup_sha256"}
                                )
                                continue
                            seen_sha_in_group.add(rec["sha256"])
                            prepared_by_split["train"].append(rec)
                    else:
                        prepared_by_split[dst_split].append(group[0])
                        extra_reason = f"{dst_split}_group_extra_copy"
                        for rec in group[1:]:
                            excluded.append(
                                {"split": dst_split, "file": rec["image_path"].name, "reason": extra_reason}
                            )
        else:
            seen_train_stems: set[str] = set()
            seen_train_shas: set[str] = set()
            seen_kept_stems: set[str] = set()
            seen_kept_shas: set[str] = set()
            for split in ("train", "val", "test"):
                if split not in records_by_split:
                    continue
                for rec in records_by_split[split]:
                    img_path: Path = rec["image_path"]
                    base_stem: str = rec["base_stem"]
                    digest: str = rec["sha256"]
                    if rec["corrupt"]:
                        excluded.append({"split": split, "file": img_path.name, "reason": "corrupt"})
                        continue
                    if args.dedup_splits and split == "val":
                        if base_stem in seen_train_stems:
                            excluded.append({"split": split, "file": img_path.name, "reason": "train_stem_overlap"})
                            continue
                        if digest in seen_train_shas:
                            excluded.append({"split": split, "file": img_path.name, "reason": "train_sha256_overlap"})
                            continue
                    elif args.dedup_splits and split == "test":
                        if base_stem in seen_kept_stems:
                            excluded.append({"split": split, "file": img_path.name, "reason": "train_or_val_stem_overlap"})
                            continue
                        if digest in seen_kept_shas:
                            excluded.append({"split": split, "file": img_path.name, "reason": "train_or_val_sha256_overlap"})
                            continue
                    prepared_by_split[split].append(rec)
                    if split == "train":
                        seen_train_stems.add(base_stem)
                        seen_train_shas.add(digest)
                    seen_kept_stems.add(base_stem)
                    seen_kept_shas.add(digest)

        active_splits = [sp for sp in ("train", "val", "test") if prepared_by_split[sp] or (resplit_ratios is None and sp in records_by_split)]
        for split in active_splits:
            img_out = out_dir / split / "images"
            lbl_out = out_dir / split / "labels"
            img_out.mkdir(parents=True, exist_ok=True)
            lbl_out.mkdir(parents=True, exist_ok=True)
            used_names: set[str] = set()
            kept_in_split = 0

            for rec in prepared_by_split[split]:
                img_path = rec["image_path"]
                out_name = make_unique_name(used_names, img_path.name)
                link_path = img_out / out_name
                if link_path.exists() or link_path.is_symlink():
                    link_path.unlink()
                os.symlink(img_path.resolve(), link_path)

                out_lbl_path = lbl_out / f"{Path(out_name).stem}.txt"
                out_lines: list[str] = []
                parsed = rec["parsed"]
                if parsed is not None:
                    for cid, coords, fmt in parsed["entries"]:
                        mapped = class_mapping.get(cid, (str(cid), None))[1]
                        if mapped is None or mapped not in target_name_to_id:
                            dropped_label_lines += 1
                            continue
                        new_id = target_name_to_id[mapped]
                        out_coords = coords
                        if fmt == "polygon" and args.polygon_to_bbox:
                            out_coords = polygon_to_bbox_tokens(coords)
                            converted_polygon_lines += 1
                        out_lines.append(f"{new_id} {' '.join(out_coords)}")
                        kept_label_lines += 1
                out_lbl_path.write_text("\n".join(out_lines) + ("\n" if out_lines else ""), encoding="utf-8")
                kept_in_split += 1

            written_counts[split] = kept_in_split

        out_yaml: dict[str, Any] = {
            "path": str(out_dir),
            "train": "train/images",
            "val": "val/images",
            "nc": len(schema_names),
            "names": schema_names,
        }
        if "test" in active_splits:
            out_yaml["test"] = "test/images"
        out_yaml_path = out_dir / "data.yaml"
        out_yaml_path.write_text(yaml.safe_dump(out_yaml, sort_keys=False, allow_unicode=True), encoding="utf-8")

        manifest = {
            "source_dataset": str(dataset_dir),
            "prepared_dir": str(out_dir),
            "schema": selected_schema,
            "names": schema_names,
            "dedup_splits": args.dedup_splits,
            "drop_unmapped": args.drop_unmapped,
            "polygon_to_bbox": args.polygon_to_bbox,
            "converted_polygon_lines": converted_polygon_lines,
            "resplit_stratified": args.resplit_stratified,
            "seed": args.seed if resplit_ratios is not None else None,
            "written_counts": written_counts,
            "kept_label_lines": kept_label_lines,
            "dropped_label_lines": dropped_label_lines,
            "excluded_count": len(excluded),
            "excluded": excluded,
        }
        manifest_path = out_dir / "prepare_manifest.json"
        manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
        print(
            f"[prepare] written={written_counts} excluded={len(excluded)} "
            f"converted_polygons={converted_polygon_lines} out_yaml={out_yaml_path}"
        )
        print(f"[prepare] manifest saved: {manifest_path}")

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
