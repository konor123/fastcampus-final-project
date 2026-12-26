#!/usr/bin/env python3
"""Merge multiple 4-class YOLO-seg datasets with leak-free union-find stratified splitting."""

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

import yaml

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
TARGET_3CLASS: dict[int, str] = {0: "pet", 1: "can", 2: "other"}
TARGET_4CLASS: dict[int, str] = {0: "plastic", 1: "can", 2: "general", 3: "other"}
SCHEMAS: dict[str, dict[int, str]] = {"3class": TARGET_3CLASS, "4class": TARGET_4CLASS}


def load_names(cfg: dict[str, Any]) -> dict[int, str]:
    raw = cfg.get("names", {})
    if isinstance(raw, list):
        return {i: str(v) for i, v in enumerate(raw)}
    if isinstance(raw, dict):
        return {int(k): str(v) for k, v in raw.items()}
    return {}


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def parse_split_ratios(spec: str) -> tuple[float, float, float]:
    parts = [p.strip() for p in spec.split(",")]
    if len(parts) != 3:
        raise ValueError(f"--split은 3개 비율(예: 0.70,0.15,0.15)이 필요합니다: {spec}")
    ratios = tuple(float(p) for p in parts)
    if any(r <= 0.0 for r in ratios):
        raise ValueError(f"--split 비율은 모두 0보다 커야 합니다: {ratios}")
    total = sum(ratios)
    if abs(total - 1.0) > 1e-3:
        raise ValueError(f"--split 비율 합이 1.0이 아닙니다: {total:.6f}")
    return (ratios[0] / total, ratios[1] / total, ratios[2] / total)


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


def detect_schema_from_source(ds_dir: Path) -> str:
    data_yaml = ds_dir / "data.yaml"
    if not data_yaml.is_file():
        return "4class"
    cfg = yaml.safe_load(data_yaml.read_text(encoding="utf-8")) or {}
    names = load_names(cfg)
    if names == TARGET_3CLASS:
        return "3class"
    return "4class"


def collect_source_records(tag: str, ds_dir: Path, target_schema: dict[int, str]) -> list[dict[str, Any]]:
    data_yaml = ds_dir / "data.yaml"
    if not data_yaml.is_file():
        raise FileNotFoundError(f"[{tag}] data.yaml이 없습니다: {data_yaml}")
    cfg = yaml.safe_load(data_yaml.read_text(encoding="utf-8")) or {}
    names = load_names(cfg)
    if names != target_schema:
        raise ValueError(f"[{tag}] 스키마 불일치: expected={target_schema}, got={names}")

    records: list[dict[str, Any]] = []
    seen_real: set[Path] = set()
    for split in ("train", "valid", "val", "test"):
        img_dir = ds_dir / split / "images"
        lbl_dir = ds_dir / split / "labels"
        if not img_dir.is_dir():
            continue
        for img_path in sorted(img_dir.iterdir()):
            if not img_path.is_file() or img_path.suffix.lower() not in IMAGE_EXTS:
                continue
            real_img = img_path.resolve()
            if real_img in seen_real:
                continue
            seen_real.add(real_img)
            lbl_path = lbl_dir / f"{img_path.stem}.txt"
            if not lbl_path.is_file():
                continue
            raw_lines = [ln.strip() for ln in lbl_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
            cls_set: set[str] = set()
            for ln in raw_lines:
                toks = ln.split()
                if len(toks) < 7 or len(toks) % 2 != 1:
                    raise ValueError(f"[{tag}] polygon이 아닌 라벨 발견: {lbl_path} ({len(toks)} tokens)")
                cid = int(toks[0])
                if cid not in target_schema:
                    raise ValueError(f"[{tag}] 잘못된 클래스 ID {cid}: {lbl_path}")
                cls_set.add(target_schema[cid])

            base_stem = img_path.stem.split(".rf.", 1)[0]
            records.append(
                {
                    "tag": tag,
                    "src_img": real_img,
                    "orig_name": img_path.name,
                    "lines": raw_lines,
                    "classes": tuple(sorted(cls_set)),
                    "group_stem": f"{tag}__{base_stem}",
                    "sha256": sha256_file(real_img),
                    "orig_split": "val" if split == "valid" else split,
                }
            )
    return records


def parse_max_source_train(specs: list[str]) -> dict[str, int]:
    limits: dict[str, int] = {}
    for spec in specs:
        if "=" not in spec:
            raise ValueError(f"--max-source-train 형식 오류 (tag=N 필요): {spec}")
        tag, n_str = spec.split("=", 1)
        n = int(n_str.strip())
        if n < 0:
            raise ValueError(f"--max-source-train 값은 0 이상이어야 합니다: {spec}")
        limits[tag.strip()] = n
    return limits


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="다수 YOLO-seg 3/4클래스 데이터셋 누수 없는 통합 병합기")
    parser.add_argument("--source", action="append", required=True, help="tag=/path/to/dataset (반복 지정)")
    parser.add_argument("--schema", choices=("auto", "3class", "4class"), default="auto", help="출력 스키마")
    parser.add_argument("--max-source-train", action="append", default=[], help="tag=N 형식으로 소스별 train 최대 이미지 수 제한")
    parser.add_argument("--omit-test-in-yaml", action="store_true", help="학습용 data.yaml에서 test 키 제외(data_with_test.yaml 별도 저장)")
    parser.add_argument("--output", required=True, help="통합 출력 디렉터리")
    parser.add_argument("--split", default="0.70,0.15,0.15", help="train,val,test 비율")
    parser.add_argument(
        "--preserve-source-splits",
        action="store_true",
        help="소스별 원본 split(train/val/test) 유지 (중복 컴포넌트는 train > val > test 우선순위로 단일 split 고정)",
    )
    parser.add_argument("--link-mode", choices=("symlink", "hardlink", "copy"), default="symlink")
    parser.add_argument("--portable-yaml", action="store_true", help="data.yaml의 path를 '.'으로 저장")
    parser.add_argument("--seed", type=int, default=42)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    out_dir = Path(args.output).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    _, r_val, r_test = parse_split_ratios(args.split)

    parsed_sources: list[tuple[str, Path]] = []
    for spec in args.source:
        if "=" not in spec:
            raise ValueError(f"--source 형식 오류 (tag=/path 필요): {spec}")
        tag, path_str = spec.split("=", 1)
        parsed_sources.append((tag.strip(), Path(path_str.strip()).expanduser().resolve()))

    selected_schema = detect_schema_from_source(parsed_sources[0][1]) if args.schema == "auto" else args.schema
    target_schema = SCHEMAS[selected_schema]
    train_limits = parse_max_source_train(args.max_source_train)

    all_recs: list[dict[str, Any]] = []
    source_counts: dict[str, int] = {}
    capped_train_dropped: dict[str, int] = {}
    rng_cap = random.Random(args.seed)
    for tag, ds_dir in parsed_sources:
        recs = collect_source_records(tag, ds_dir, target_schema)
        source_counts[tag] = len(recs)
        if tag in train_limits:
            train_recs = [r for r in recs if r["orig_split"] == "train"]
            non_train_recs = [r for r in recs if r["orig_split"] != "train"]
            cap = train_limits[tag]
            if len(train_recs) > cap:
                train_recs_sorted = sorted(train_recs, key=lambda r: r["orig_name"])
                rng_cap.shuffle(train_recs_sorted)
                # Keep deterministic stratified mix by class set when capping
                by_cls: dict[tuple[str, ...], list[dict[str, Any]]] = defaultdict(list)
                for r in train_recs_sorted:
                    by_cls[r["classes"]].append(r)
                total_tr = len(train_recs_sorted)
                kept_tr: list[dict[str, Any]] = []
                for ck in sorted(by_cls.keys()):
                    grp = by_cls[ck]
                    k_take = round(cap * len(grp) / max(1, total_tr))
                    kept_tr.extend(grp[:k_take])
                if len(kept_tr) < cap:
                    used_set = {r["src_img"] for r in kept_tr}
                    for r in train_recs_sorted:
                        if len(kept_tr) >= cap:
                            break
                        if r["src_img"] not in used_set:
                            kept_tr.append(r)
                            used_set.add(r["src_img"])
                elif len(kept_tr) > cap:
                    kept_tr = kept_tr[:cap]
                capped_train_dropped[tag] = len(train_recs) - len(kept_tr)
                recs = kept_tr + non_train_recs
        all_recs.extend(recs)

    if not all_recs:
        print("[error] 병합할 유효 이미지가 없습니다.", file=sys.stderr)
        return 2

    # Global union-find across (tag+base_stem, sha256)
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

    first_stem: dict[str, int] = {}
    first_sha: dict[str, int] = {}
    for idx, rec in enumerate(all_recs):
        gs, sh = rec["group_stem"], rec["sha256"]
        if gs in first_stem:
            _union(idx, first_stem[gs])
        else:
            first_stem[gs] = idx
        if sh in first_sha:
            _union(idx, first_sha[sh])
        else:
            first_sha[sh] = idx

    comp_map: dict[int, list[dict[str, Any]]] = defaultdict(list)
    for idx, rec in enumerate(all_recs):
        comp_map[_find(idx)].append(rec)

    assigned: dict[str, list[dict[str, Any]]] = {"train": [], "val": [], "test": []}
    excluded: list[dict[str, Any]] = []
    if args.preserve_source_splits:
        for grp in comp_map.values():
            grp.sort(key=lambda r: (r["tag"], r["orig_name"]))
            present = {r["orig_split"] for r in grp}
            if "train" in present:
                dst = "train"
            elif "val" in present:
                dst = "val"
            else:
                dst = "test"
            kept_in_dst = [r for r in grp if r["orig_split"] == dst]
            for r in grp:
                if r["orig_split"] != dst:
                    excluded.append(
                        {
                            "split": r["orig_split"],
                            "file": f"{r['tag']}__{r['orig_name']}",
                            "reason": f"cross_split_leak_to_{dst}",
                        }
                    )
            if dst == "train":
                seen_sha: set[str] = set()
                for rec in kept_in_dst:
                    if rec["sha256"] in seen_sha:
                        excluded.append(
                            {"split": dst, "file": f"{rec['tag']}__{rec['orig_name']}", "reason": "train_dup_sha256"}
                        )
                        continue
                    seen_sha.add(rec["sha256"])
                    assigned["train"].append(rec)
            else:
                assigned[dst].append(kept_in_dst[0])
                for rec in kept_in_dst[1:]:
                    excluded.append(
                        {"split": dst, "file": f"{rec['tag']}__{rec['orig_name']}", "reason": f"{dst}_group_extra_copy"}
                    )
    else:
        strata: dict[tuple[str, tuple[str, ...]], list[list[dict[str, Any]]]] = defaultdict(list)
        for grp in comp_map.values():
            grp.sort(key=lambda r: (r["tag"], r["orig_name"]))
            cls_u = tuple(sorted({c for r in grp for c in r["classes"]}))
            strata[(grp[0]["tag"], cls_u)].append(grp)

        rng = random.Random(args.seed)
        for skey in sorted(strata.keys()):
            grps = strata[skey]
            grps.sort(key=lambda g: (g[0]["tag"], g[0]["orig_name"]))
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
            for dst, part in (
                ("train", grps[:n_train]),
                ("val", grps[n_train : n_train + n_val]),
                ("test", grps[n_train + n_val :]),
            ):
                for grp in part:
                    if dst == "train":
                        seen_sha = set()
                        for rec in grp:
                            if rec["sha256"] in seen_sha:
                                excluded.append({"split": dst, "file": f"{rec['tag']}__{rec['orig_name']}", "reason": "train_dup_sha256"})
                                continue
                            seen_sha.add(rec["sha256"])
                            assigned["train"].append(rec)
                    else:
                        assigned[dst].append(grp[0])
                        for rec in grp[1:]:
                            excluded.append({"split": dst, "file": f"{rec['tag']}__{rec['orig_name']}", "reason": f"{dst}_group_extra_copy"})

    written_counts: dict[str, int] = {}
    by_split_source: dict[str, dict[str, int]] = {}
    by_split_cls_inst: dict[str, dict[str, int]] = {}
    by_split_cls_img: dict[str, dict[str, int]] = {}
    by_split_empty: dict[str, int] = {}

    for split in ("train", "val", "test"):
        recs = assigned[split]
        if not recs:
            continue
        img_out = out_dir / split / "images"
        lbl_out = out_dir / split / "labels"
        img_out.mkdir(parents=True, exist_ok=True)
        lbl_out.mkdir(parents=True, exist_ok=True)
        used: set[str] = set()
        sc: Counter[str] = Counter()
        ci_inst: Counter[str] = Counter()
        ci_img: Counter[str] = Counter()
        empty_c = 0
        for rec in recs:
            fname = f"{rec['tag']}__{rec['orig_name']}"
            if fname in used:
                p = Path(fname)
                k = 1
                while f"{p.stem}_{k}{p.suffix}" in used:
                    k += 1
                fname = f"{p.stem}_{k}{p.suffix}"
            used.add(fname)
            link_or_copy(rec["src_img"], img_out / fname, args.link_mode)
            lbl_path = lbl_out / f"{Path(fname).stem}.txt"
            lbl_path.write_text("\n".join(rec["lines"]) + ("\n" if rec["lines"] else ""), encoding="utf-8")
            sc[rec["tag"]] += 1
            if not rec["lines"]:
                empty_c += 1
            for ln in rec["lines"]:
                ci_inst[target_schema[int(ln.split()[0])]] += 1
            for cn in rec["classes"]:
                ci_img[cn] += 1

        written_counts[split] = len(recs)
        by_split_source[split] = dict(sorted(sc.items()))
        by_split_cls_inst[split] = dict(sorted(ci_inst.items()))
        by_split_cls_img[split] = dict(sorted(ci_img.items()))
        by_split_empty[split] = empty_c

    data_yaml: dict[str, Any] = {
        "path": "." if args.portable_yaml else str(out_dir),
        "train": "train/images",
        "val": "val/images" if "val" in written_counts else "train/images",
        "nc": len(target_schema),
        "names": target_schema,
    }
    if "test" in written_counts:
        full_yaml = dict(data_yaml)
        full_yaml["test"] = "test/images"
        if args.omit_test_in_yaml:
            (out_dir / "data_with_test.yaml").write_text(
                yaml.safe_dump(full_yaml, sort_keys=False, allow_unicode=True), encoding="utf-8"
            )
        else:
            data_yaml["test"] = "test/images"
    (out_dir / "data.yaml").write_text(yaml.safe_dump(data_yaml, sort_keys=False, allow_unicode=True), encoding="utf-8")

    manifest = {
        "output_dir": str(out_dir),
        "schema": selected_schema,
        "names": target_schema,
        "sources_input": source_counts,
        "max_source_train": train_limits,
        "capped_train_dropped": capped_train_dropped,
        "omit_test_in_yaml": args.omit_test_in_yaml,
        "split_ratio": args.split,
        "preserve_source_splits": args.preserve_source_splits,
        "link_mode": args.link_mode,
        "portable_yaml": args.portable_yaml,
        "seed": args.seed,
        "written_counts": written_counts,
        "by_split_source": by_split_source,
        "by_split_class_instances": by_split_cls_inst,
        "by_split_class_images": by_split_cls_img,
        "by_split_empty_images": by_split_empty,
        "excluded_count": len(excluded),
        "excluded_sample": excluded[:20],
    }
    manifest_path = out_dir / "merge_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[merge] written={written_counts} excluded={len(excluded)}")
    print(f"[merge] manifest saved: {manifest_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
