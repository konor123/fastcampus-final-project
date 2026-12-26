#!/usr/bin/env python3
"""Source-separated evaluation + quarantined glass OOD audit + ONNX verification for 3-class YOLO11s-seg."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort
import yaml
from ultralytics import YOLO

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def pack_metrics(metrics_obj: Any, names: dict[int, str]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for key in ("box", "seg"):
        part = getattr(metrics_obj, key, None)
        if part is None:
            continue
        rec: dict[str, Any] = {
            "precision": round(float(part.mp), 4),
            "recall": round(float(part.mr), 4),
            "mAP50": round(float(part.map50), 4),
            "mAP50_95": round(float(part.map), 4),
            "per_class": {},
        }
        ap_idx = list(getattr(part, "ap_class_index", []))
        for pos, cid in enumerate(ap_idx):
            cname = names.get(int(cid), str(int(cid)))
            rec["per_class"][cname] = {
                "precision": round(float(part.p[pos]), 4) if pos < len(part.p) else None,
                "recall": round(float(part.r[pos]), 4) if pos < len(part.r) else None,
                "AP50": round(float(part.ap50[pos]), 4) if pos < len(part.ap50) else None,
            }
        out[key] = rec
    return out


def make_resolved_yaml(ds_dir: Path, tmp_dir: Path, name: str, split: str = "test") -> Path | None:
    src_yaml = ds_dir / "data_with_test.yaml"
    if not src_yaml.is_file():
        src_yaml = ds_dir / "data.yaml"
    if not src_yaml.is_file():
        return None
    img_dir = ds_dir / split / "images"
    if not img_dir.is_dir():
        return None
    cfg = yaml.safe_load(src_yaml.read_text(encoding="utf-8")) or {}
    cfg["path"] = str(ds_dir.resolve())
    cfg["train"] = "train/images"
    cfg["val"] = f"{split}/images"
    cfg.pop("test", None)
    safe = re.sub(r"[^A-Za-z0-9._-]+", "_", name)
    out = tmp_dir / f".eval_{safe}.yaml"
    out.write_text(yaml.safe_dump(cfg, sort_keys=False, allow_unicode=True), encoding="utf-8")
    return out


def eval_glass_ood(model: YOLO, ood_dir: Path, imgsz: int, device: str) -> dict[str, Any]:
    manifest_path = ood_dir / "glass_ood_manifest.json"
    if not manifest_path.is_file():
        return {"error": "missing glass_ood_manifest.json"}
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    pet_cat_names = {"Clear plastic bottle", "Other plastic bottle"}
    results: dict[str, Any] = {}
    for split_name in ("val", "test", "glass_other"):
        recs = [r for r in manifest.get("images", []) if r.get("ood_split") == split_name]
        if not recs:
            continue
        def _empty_bucket() -> dict[str, Any]:
            return {
                "count": 0,
                "pet_fp_ge_025": 0,
                "pet_fp_ge_075": 0,
                "any_ge_025": 0,
                "any_ge_075": 0,
                "max_pet_confs": [],
                "fp75_samples": [],
            }

        all_b = _empty_bucket()
        only_b = _empty_bucket()
        mixed_b = _empty_bucket()
        for r in recs:
            img_path = ood_dir / "images" / r["file"]
            if not img_path.is_file():
                continue
            cats = list(r.get("categories", []))
            has_real_pet = any(c in pet_cat_names for c in cats)
            pred = model.predict(str(img_path), imgsz=imgsz, conf=0.05, device=device, verbose=False)[0]
            boxes = pred.boxes
            best_pet = 0.0
            best_any = 0.0
            if boxes is not None and len(boxes) > 0:
                for i in range(len(boxes)):
                    cid = int(boxes.cls[i].item())
                    cname = str(model.names[cid])
                    conf = float(boxes.conf[i].item())
                    if conf > best_any:
                        best_any = conf
                    if cname == "pet" and conf > best_pet:
                        best_pet = conf
            target_b = mixed_b if has_real_pet else only_b
            for b in (all_b, target_b):
                b["count"] += 1
                b["max_pet_confs"].append(best_pet)
                if best_pet >= 0.25:
                    b["pet_fp_ge_025"] += 1
                if best_pet >= 0.75:
                    b["pet_fp_ge_075"] += 1
                    b["fp75_samples"].append({"file": r["file"], "pet_conf": round(best_pet, 4), "cats": cats})
                if best_any >= 0.25:
                    b["any_ge_025"] += 1
                if best_any >= 0.75:
                    b["any_ge_075"] += 1

        def _finalize(b: dict[str, Any]) -> dict[str, Any]:
            n = b["count"]
            confs = b["max_pet_confs"]
            return {
                "count": n,
                "pet_fp_ge_025": b["pet_fp_ge_025"],
                "pet_fp_rate_ge_025": round(b["pet_fp_ge_025"] / max(1, n), 4),
                "pet_fp_ge_075": b["pet_fp_ge_075"],
                "pet_fp_rate_ge_075": round(b["pet_fp_ge_075"] / max(1, n), 4),
                "any_ge_025": b["any_ge_025"],
                "any_ge_075": b["any_ge_075"],
                "any_rate_ge_075": round(b["any_ge_075"] / max(1, n), 4),
                "max_pet_conf_median": round(float(np.median(confs)), 4) if n else None,
                "fp75_samples": b["fp75_samples"][:15],
            }

        entry = _finalize(all_b)
        entry["glass_only"] = _finalize(only_b)
        entry["glass_with_pet"] = _finalize(mixed_b)
        results[split_name] = entry
    return results


def verify_onnx(onnx_path: Path, imgsz: int = 640) -> dict[str, Any]:
    sess = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
    in_name = sess.get_inputs()[0].name
    dummy = np.zeros((1, 3, imgsz, imgsz), dtype=np.float32)
    outs = sess.run(None, {in_name: dummy})
    info = []
    ok = True
    for o in outs:
        finite = bool(np.isfinite(o).all())
        ok = ok and finite
        info.append({"shape": list(o.shape), "dtype": str(o.dtype), "finite": finite})
    return {"ok": ok, "input_name": in_name, "outputs": info}


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(description="3클래스 YOLO11s-seg 분리 평가 + 유리병 OOD 감사 + ONNX 검증")
    p.add_argument("--weights", required=True)
    p.add_argument("--onnx", default=None)
    p.add_argument("--combined", required=True)
    p.add_argument("--source-test", action="append", default=[], help="tag=/path/to/dataset (test split 평가)")
    p.add_argument("--glass-ood", default=None)
    p.add_argument("--imgsz", type=int, default=640)
    p.add_argument("--device", default="0")
    p.add_argument("--output", required=True)
    p.add_argument("--save-dir", default=None)
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    weights = Path(args.weights).expanduser().resolve()
    out_json = Path(args.output).expanduser().resolve()
    save_dir = Path(args.save_dir).expanduser().resolve() if args.save_dir else out_json.parent
    tmp_dir = save_dir / "_eval_tmp"
    tmp_dir.mkdir(parents=True, exist_ok=True)

    model = YOLO(str(weights))
    names = {int(k): str(v) for k, v in model.names.items()}
    report: dict[str, Any] = {
        "weights": str(weights),
        "names": names,
        "imgsz": args.imgsz,
        "splits": {},
        "glass_ood": None,
        "onnx_verify": None,
    }

    combined_dir = Path(args.combined).expanduser().resolve()
    for sp in ("val", "test"):
        y = make_resolved_yaml(combined_dir, tmp_dir, f"combined_{sp}", split=sp)
        if y is None:
            continue
        m = model.val(data=str(y), split="val", imgsz=args.imgsz, device=args.device, workers=4, project=str(save_dir), name=f"eval_combined_{sp}", exist_ok=True)
        report["splits"][f"combined_{sp}"] = pack_metrics(m, names)

    for spec in args.source_test:
        tag, path_str = spec.split("=", 1)
        sdir = Path(path_str.strip()).expanduser().resolve()
        y = make_resolved_yaml(sdir, tmp_dir, f"{tag}_test", split="test")
        if y is None:
            continue
        m = model.val(data=str(y), split="val", imgsz=args.imgsz, device=args.device, workers=4, project=str(save_dir), name=f"eval_{tag}_test", exist_ok=True)
        report["splits"][f"{tag}_test"] = pack_metrics(m, names)

    if args.glass_ood:
        report["glass_ood"] = eval_glass_ood(model, Path(args.glass_ood).expanduser().resolve(), args.imgsz, args.device)

    if args.onnx:
        op = Path(args.onnx).expanduser().resolve()
        if op.is_file():
            report["onnx_verify"] = verify_onnx(op, imgsz=args.imgsz)

    for p in tmp_dir.glob("*.yaml"):
        p.unlink()
    try:
        tmp_dir.rmdir()
    except OSError:
        pass

    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[eval-breakdown] saved: {out_json}")
    for k, v in report["splits"].items():
        seg = v.get("seg", {})
        pc = {cn: cv["AP50"] for cn, cv in seg.get("per_class", {}).items()}
        print(f"  {k}: Mask mAP50={seg.get('mAP50')} mAP50-95={seg.get('mAP50_95')} per_class={pc}")
    if report["glass_ood"]:
        for k, v in report["glass_ood"].items():
            print(f"  glass_ood[{k}]: n={v['count']} pet>=0.25:{v['pet_fp_ge_025']} ({v['pet_fp_rate_ge_025']*100:.1f}%) pet>=0.75:{v['pet_fp_ge_075']} ({v['pet_fp_rate_ge_075']*100:.1f}%)")
    if report["onnx_verify"]:
        print(f"  onnx_verify: ok={report['onnx_verify']['ok']} outputs={[o['shape'] for o in report['onnx_verify']['outputs']]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
