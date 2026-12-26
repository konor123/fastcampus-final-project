#!/usr/bin/env python3
"""Train and evaluate YOLO11 (detect or segment) with format and Blackwell CUDA preflight checks."""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch
import ultralytics
import yaml
from ultralytics import YOLO


def resolve_split_images_dir(data_yaml: Path, cfg: dict[str, Any], split: str) -> Path | None:
    raw = cfg.get(split)
    if not raw and split == "val":
        for cand in ("valid/images", "val/images"):
            p = data_yaml.parent / cand
            if p.is_dir():
                return p
        return None
    if not raw:
        return None

    cfg_path = cfg.get("path")
    base = Path(str(cfg_path)) if cfg_path else data_yaml.parent
    if not base.is_absolute():
        base = (data_yaml.parent / base).resolve()

    raw_p = Path(str(raw))
    target = raw_p if raw_p.is_absolute() else (base / raw_p).resolve()
    return target if target.is_dir() else None


def prepare_ultralytics_data_yaml(
    data_yaml: Path,
    cfg: dict[str, Any],
    runtime_dir: Path,
    run_name: str,
) -> tuple[Path, Path]:
    cfg_path = cfg.get("path")
    if cfg_path:
        raw_root = Path(str(cfg_path)).expanduser()
        if raw_root.is_absolute():
            return data_yaml, raw_root.resolve()
        resolved_root = (data_yaml.parent / raw_root).resolve()
    else:
        resolved_root = data_yaml.parent.resolve()

    resolved_cfg = dict(cfg)
    resolved_cfg["path"] = str(resolved_root)

    safe_name = re.sub(r"[^A-Za-z0-9._-]+", "_", run_name).strip("._-") or "run"
    runtime_dir.mkdir(parents=True, exist_ok=True)
    resolved_yaml = runtime_dir / f".{safe_name}.data.resolved.yaml"
    resolved_yaml.write_text(
        yaml.safe_dump(resolved_cfg, sort_keys=False, allow_unicode=True),
        encoding="utf-8",
    )
    return resolved_yaml, resolved_root


def infer_labels_dir(images_dir: Path) -> Path:
    parts = list(images_dir.parts)
    for idx in range(len(parts) - 1, -1, -1):
        if parts[idx] == "images":
            new_parts = list(parts)
            new_parts[idx] = "labels"
            return Path(*new_parts)
    return images_dir.parent / "labels"


def detect_label_format(data_yaml: Path, cfg: dict[str, Any]) -> str:
    counts: Counter[str] = Counter()
    for split in ("train", "val"):
        img_dir = resolve_split_images_dir(data_yaml, cfg, split)
        if img_dir is None:
            continue
        lbl_dir = infer_labels_dir(img_dir)
        if not lbl_dir.is_dir():
            continue
        for lbl_file in sorted(lbl_dir.glob("*.txt"))[:500]:
            for raw_line in lbl_file.read_text(encoding="utf-8", errors="replace").splitlines():
                line = raw_line.strip()
                if not line:
                    continue
                n = len(line.split())
                if n == 5:
                    counts["detect"] += 1
                elif n >= 7 and n % 2 == 1:
                    counts["segment"] += 1
                else:
                    counts["malformed"] += 1

    if counts["detect"] > 0 and counts["segment"] > 0:
        return "mixed"
    if counts["segment"] > 0:
        return "segment"
    if counts["detect"] > 0:
        return "detect"
    return "empty"


def model_task_from_name(model_name: str) -> str:
    stem = Path(model_name).stem.lower()
    if "-seg" in stem or stem.endswith("seg"):
        return "segment"
    return "detect"


def infer_model_task(model_name: str) -> str:
    candidate = Path(model_name).expanduser()
    if candidate.is_file():
        known_tasks = {"detect", "segment", "classify", "pose", "obb"}
        try:
            ckpt = torch.load(str(candidate), map_location="cpu", weights_only=False)
            if isinstance(ckpt, dict):
                train_args = ckpt.get("train_args")
                if isinstance(train_args, dict):
                    t = train_args.get("task")
                    if isinstance(t, str) and t.lower() in known_tasks:
                        return t.lower()
                ckpt_model = ckpt.get("model")
                t = getattr(ckpt_model, "task", None)
                if isinstance(t, str) and t.lower() in known_tasks:
                    return t.lower()
        except Exception:
            pass
        try:
            t = YOLO(str(candidate)).task
            if isinstance(t, str) and t.lower() in known_tasks:
                return t.lower()
        except Exception:
            pass
    return model_task_from_name(model_name)


def cuda_preflight(device: str) -> dict[str, Any]:
    if str(device).lower() == "cpu":
        return {"device": "cpu", "cuda_available": torch.cuda.is_available()}
    if not torch.cuda.is_available():
        raise RuntimeError(f"device={device}가 지정되었으나 CUDA를 사용할 수 없습니다.")

    dev_idx = 0
    first_tok = str(device).split(",")[0].strip()
    if first_tok.isdigit():
        dev_idx = int(first_tok)
    torch_dev = torch.device(f"cuda:{dev_idx}")
    a = torch.randn(64, 64, device=torch_dev)
    b = a @ a
    torch.cuda.synchronize(torch_dev)
    if not bool(torch.isfinite(b).all().item()):
        raise RuntimeError("CUDA preflight 행렬곱 결과에 비정상 값이 포함되었습니다.")

    cap = torch.cuda.get_device_capability(dev_idx)
    hip_ver = getattr(torch.version, "hip", None)
    gpu_name = torch.cuda.get_device_name(dev_idx)
    try:
        archs = torch.cuda.get_arch_list()
    except Exception:
        archs = []

    if hip_ver:
        hip_vis = os.environ.get("HIP_VISIBLE_DEVICES")
        if hip_vis is None:
            print(
                "[warn] ROCm 환경에서 HIP_VISIBLE_DEVICES가 미설정입니다. "
                "homePC(RX 6700 XT) WSL2에서는 내장 그래픽 회피를 위해 HIP_VISIBLE_DEVICES=1을 설정하세요.",
                file=sys.stderr,
            )
        if any(tok in gpu_name.lower() for tok in ("raphael", "renoir", "cezanne", "igpu", "integrated")):
            print(f"[warn] 선택된 HIP 장치가 내장 그래픽일 수 있습니다: {gpu_name}", file=sys.stderr)

    info = {
        "device": str(torch_dev),
        "gpu_name": gpu_name,
        "capability": f"sm_{cap[0]}{cap[1]}",
        "cuda_version": torch.version.cuda,
        "hip_version": hip_ver,
        "hip_visible_devices": os.environ.get("HIP_VISIBLE_DEVICES"),
        "torch_version": torch.__version__,
        "archs": archs,
    }
    backend = f"ROCm/HIP {hip_ver}" if hip_ver else f"CUDA {torch.version.cuda}"
    print(f"[preflight] {backend} OK: {info['gpu_name']} ({info['capability']}), torch={info['torch_version']}")
    return info


def extract_metrics(metrics_obj: Any, names: dict[int, str], task: str) -> dict[str, Any]:
    box = getattr(metrics_obj, "box", None)
    seg = getattr(metrics_obj, "seg", None) if task == "segment" else None

    def _pack(part: Any) -> dict[str, Any] | None:
        if part is None:
            return None
        summary: dict[str, Any] = {
            "precision": float(part.mp) if getattr(part, "mp", None) is not None else None,
            "recall": float(part.mr) if getattr(part, "mr", None) is not None else None,
            "mAP50": float(part.map50) if getattr(part, "map50", None) is not None else None,
            "mAP50_95": float(part.map) if getattr(part, "map", None) is not None else None,
            "per_class": {},
        }
        ap_idx = list(getattr(part, "ap_class_index", []))
        p_arr = getattr(part, "p", [])
        r_arr = getattr(part, "r", [])
        ap50_arr = getattr(part, "ap50", [])
        for pos, cid in enumerate(ap_idx):
            cname = names.get(int(cid), str(int(cid)))
            summary["per_class"][cname] = {
                "precision": float(p_arr[pos]) if pos < len(p_arr) else None,
                "recall": float(r_arr[pos]) if pos < len(r_arr) else None,
                "AP50": float(ap50_arr[pos]) if pos < len(ap50_arr) else None,
            }
        return summary

    result: dict[str, Any] = {"box": _pack(box)}
    if seg is not None:
        result["seg"] = _pack(seg)
    return result


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="YOLO11 학습·평가·ONNX 내보내기 스크립트")
    parser.add_argument("--data", required=True, help="data.yaml 경로")
    parser.add_argument("--task", choices=("auto", "detect", "segment"), default="auto", help="태스크 유형")
    parser.add_argument("--model", default=None, help="초기 가중치/모델 (기본: detect=yolo11s.pt, segment=yolo11s-seg.pt)")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--imgsz", type=int, default=640)
    parser.add_argument("--batch", type=int, default=32)
    parser.add_argument("--device", default="0")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--patience", type=int, default=20)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--project", default="./runs")
    parser.add_argument("--name", default="plastic_can_baseline")
    parser.add_argument("--smoke-test", action="store_true", help="1 epoch 빠른 GPU 스모크 테스트")
    parser.add_argument("--export-onnx", action="store_true", help="학습 후 best.pt를 ONNX로 내보내기")
    parser.add_argument("--resume", action="store_true", help="지정한 --model 체크포인트에서 학습 재개")
    parser.add_argument("--lr0", type=float, default=None, help="초기 학습률 (선택)")
    parser.add_argument("--optimizer", default="auto", help="옵티마이저 (auto, AdamW, SGD 등)")
    parser.add_argument("--cos-lr", action="store_true", help="코사인 학습률 스케줄 사용")
    parser.add_argument("--degrees", type=float, default=15.0)
    parser.add_argument("--fliplr", type=float, default=0.5)
    parser.add_argument("--flipud", type=float, default=0.2)
    parser.add_argument("--hsv-h", type=float, default=0.015)
    parser.add_argument("--hsv-s", type=float, default=0.5)
    parser.add_argument("--hsv-v", type=float, default=0.4)
    parser.add_argument("--scale", type=float, default=0.5)
    parser.add_argument("--mosaic", type=float, default=1.0)
    parser.add_argument("--close-mosaic", type=int, default=10)
    parser.add_argument("--copy-paste", type=float, default=0.0)
    parser.add_argument("--erasing", type=float, default=0.0)
    parser.add_argument("--mixup", type=float, default=0.0)
    parser.add_argument("--skip-test", action="store_true", help="학습 후 test split 자동 평가 건너뜀(검증 동결 원칙)")
    parser.add_argument("--no-amp", action="store_true", help="AMP 비활성화 (ROCm MIOpen 이슈 시 fp32 학습)")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    data_yaml = Path(args.data).expanduser().resolve()
    if not data_yaml.is_file():
        print(f"[error] data.yaml을 찾을 수 없습니다: {data_yaml}", file=sys.stderr)
        return 2

    cfg = yaml.safe_load(data_yaml.read_text(encoding="utf-8")) or {}
    raw_names = cfg.get("names", {})
    if isinstance(raw_names, list):
        names = {i: str(v) for i, v in enumerate(raw_names)}
    elif isinstance(raw_names, dict):
        names = {int(k): str(v) for k, v in raw_names.items()}
    else:
        names = {}

    detected_fmt = detect_label_format(data_yaml, cfg)
    if detected_fmt == "mixed":
        print("[error] 데이터셋에 bbox와 polygon 라벨이 혼재합니다. 먼저 정리하세요.", file=sys.stderr)
        return 2

    task = detected_fmt if (args.task == "auto" and detected_fmt in {"detect", "segment"}) else args.task
    if task == "auto":
        print("[error] 라벨에서 태스크 형식을 자동 판별하지 못했습니다. --task detect|segment를 명시하세요.", file=sys.stderr)
        return 2

    if detected_fmt in {"detect", "segment"} and task != detected_fmt:
        print(f"[error] --task {task}와 실제 라벨 형식({detected_fmt})이 일치하지 않습니다.", file=sys.stderr)
        return 2

    model_name = args.model or ("yolo11s-seg.pt" if task == "segment" else "yolo11s.pt")
    if not args.resume:
        inferred_model_task = infer_model_task(model_name)
        if inferred_model_task != task:
            print(
                f"[error] 모델({model_name}, {inferred_model_task})과 데이터 라벨 형식({task})이 불일치합니다.",
                file=sys.stderr,
            )
            return 2

    if args.resume and not args.model:
        print("[error] --resume 사용 시 재개할 체크포인트(--model path/to/last.pt)를 지정하세요.", file=sys.stderr)
        return 2

    gpu_info = cuda_preflight(args.device)

    epochs = 1 if args.smoke_test else args.epochs
    batch = 8 if args.smoke_test else args.batch
    workers = 2 if args.smoke_test else args.workers
    patience = 0 if args.smoke_test else args.patience
    exist_ok = bool(args.smoke_test)

    project_dir = Path(args.project).expanduser().resolve()
    effective_data_yaml, resolved_dataset_root = prepare_ultralytics_data_yaml(
        data_yaml, cfg, project_dir, args.name
    )

    train_kwargs: dict[str, Any] = {
        "data": str(effective_data_yaml),
        "epochs": epochs,
        "imgsz": args.imgsz,
        "batch": batch,
        "device": args.device,
        "workers": workers,
        "patience": patience,
        "seed": args.seed,
        "deterministic": True,
        "amp": not args.no_amp,
        "optimizer": args.optimizer,
        "cos_lr": bool(args.cos_lr),
        "degrees": args.degrees,
        "fliplr": args.fliplr,
        "flipud": args.flipud,
        "hsv_h": args.hsv_h,
        "hsv_s": args.hsv_s,
        "hsv_v": args.hsv_v,
        "scale": args.scale,
        "mosaic": args.mosaic,
        "close_mosaic": args.close_mosaic,
        "copy_paste": args.copy_paste,
        "erasing": args.erasing,
        "mixup": args.mixup,
        "project": str(project_dir),
        "name": args.name,
        "exist_ok": exist_ok,
    }
    if args.lr0 is not None:
        train_kwargs["lr0"] = args.lr0
    if args.resume:
        train_kwargs["resume"] = True

    print(f"[train] task={task} model={model_name} epochs={epochs} batch={batch} imgsz={args.imgsz} device={args.device}")
    model = YOLO(model_name)
    results = model.train(**train_kwargs)

    save_dir = Path(getattr(results, "save_dir", Path(train_kwargs["project"]) / args.name)).resolve()
    weights_dir = save_dir / "weights"
    best_pt = weights_dir / "best.pt"
    last_pt = weights_dir / "last.pt"

    val_target = best_pt if best_pt.is_file() else last_pt
    eval_model = YOLO(str(val_target))

    val_metrics_raw = eval_model.val(
        data=str(effective_data_yaml),
        split="val",
        imgsz=args.imgsz,
        device=args.device,
        workers=workers,
        project=str(save_dir),
        name="eval_val",
        exist_ok=True,
    )
    val_metrics = extract_metrics(val_metrics_raw, names, task)

    test_metrics = None
    if not args.skip_test and resolve_split_images_dir(data_yaml, cfg, "test") is not None:
        test_metrics_raw = eval_model.val(
            data=str(effective_data_yaml),
            split="test",
            imgsz=args.imgsz,
            device=args.device,
            workers=workers,
            project=str(save_dir),
            name="eval_test",
            exist_ok=True,
        )
        test_metrics = extract_metrics(test_metrics_raw, names, task)

    onnx_path = None
    if args.export_onnx and best_pt.is_file():
        exported = eval_model.export(format="onnx", imgsz=args.imgsz, simplify=True)
        onnx_path = str(Path(exported).resolve()) if exported else None

    summary = {
        "completed_at_utc": datetime.now(timezone.utc).isoformat(),
        "task": task,
        "detected_label_format": detected_fmt,
        "model": model_name,
        "smoke_test": args.smoke_test,
        "data_yaml": str(data_yaml),
        "resolved_data_yaml": str(effective_data_yaml),
        "resolved_dataset_root": str(resolved_dataset_root),
        "save_dir": str(save_dir),
        "best_pt": str(best_pt) if best_pt.is_file() else None,
        "last_pt": str(last_pt) if last_pt.is_file() else None,
        "onnx_path": onnx_path,
        "hyperparameters": train_kwargs,
        "runtime": {
            "ultralytics_version": ultralytics.__version__,
            "gpu": gpu_info,
        },
        "metrics_val": val_metrics,
        "metrics_test": test_metrics,
    }
    summary_path = save_dir / "train_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[ok] summary saved: {summary_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
