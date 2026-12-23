#!/usr/bin/env python3
"""Download or unpack a Roboflow Universe dataset and normalize data.yaml paths."""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import sys
import zipfile
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import yaml

DEFAULT_WORKSPACE = "plastic-detection-m4jyi"
DEFAULT_PROJECT = "plastic-bottle-and-can-v8uxc-eehkg"
DEFAULT_FORMAT = "yolov11"
DEFAULT_OUTPUT = "./datasets/plastic-bottle-and-can"
DEFAULT_API_KEY_FILE = "~/.config/roboflow/api_key"


def parse_roboflow_url(url: str) -> tuple[str, str, int | None]:
    parsed = urlparse(url)
    parts = [p for p in parsed.path.split("/") if p]
    if len(parts) < 2:
        raise ValueError(f"Roboflow URL 형식을 해석할 수 없습니다: {url}")
    workspace, project = parts[0], parts[1]
    version: int | None = None
    if len(parts) >= 4 and parts[2] in {"dataset", "model"}:
        try:
            version = int(parts[3])
        except ValueError as exc:
            raise ValueError(f"URL 버전 번호가 정수가 아닙니다: {parts[3]}") from exc
    return workspace, project, version


def read_api_key(api_key_file: Path) -> str | None:
    env_key = os.environ.get("ROBOFLOW_API_KEY", "").strip()
    if env_key:
        return env_key
    expanded = api_key_file.expanduser()
    if expanded.is_file():
        file_key = expanded.read_text(encoding="utf-8").strip()
        if file_key:
            return file_key
    return None


def print_missing_auth_help(api_key_file: Path) -> None:
    msg = (
        "Roboflow API 키 또는 로컬 ZIP 경로가 필요합니다.\n"
        "아래 방법 중 하나를 선택해 다시 실행하세요.\n\n"
        "1) 환경변수 사용:\n"
        "   export ROBOFLOW_API_KEY=\"<YOUR_PRIVATE_API_KEY>\"\n"
        "   python tools/yolo/download_roboflow.py\n\n"
        f"2) 키 파일 저장({api_key_file}):\n"
        f"   mkdir -p \"{api_key_file.expanduser().parent}\"\n"
        f"   printf '%s' \"<YOUR_PRIVATE_API_KEY>\" > \"{api_key_file.expanduser()}\"\n"
        f"   chmod 600 \"{api_key_file.expanduser()}\"\n\n"
        "3) 웹에서 받은 ZIP 압축 해제:\n"
        "   python tools/yolo/download_roboflow.py --zip /path/to/export.zip --output ./datasets/plastic-bottle-and-can\n"
    )
    print(msg, file=sys.stderr)


def safe_extract_zip(zip_path: Path, output_dir: Path) -> None:
    if not zip_path.is_file():
        raise FileNotFoundError(f"ZIP 파일을 찾을 수 없습니다: {zip_path}")
    output_dir.mkdir(parents=True, exist_ok=True)
    base_resolved = output_dir.resolve()
    with zipfile.ZipFile(zip_path, "r") as zf:
        for info in zf.infolist():
            member_path = Path(info.filename)
            if member_path.is_absolute():
                raise ValueError(f"ZIP 내부 절대 경로가 거부되었습니다: {info.filename}")
            target = (base_resolved / member_path).resolve()
            try:
                target.relative_to(base_resolved)
            except ValueError as exc:
                raise ValueError(f"ZIP 경로 탈출 항목이 거부되었습니다: {info.filename}") from exc
            mode = (info.external_attr >> 16) & 0o170000
            if mode == 0o120000:
                raise ValueError(f"ZIP 내부 심볼릭 링크 항목이 거부되었습니다: {info.filename}")
        zf.extractall(base_resolved)


def locate_data_yaml(root: Path) -> Path:
    direct = root / "data.yaml"
    if direct.is_file():
        return direct
    matches = sorted(root.rglob("data.yaml"))
    if not matches:
        raise FileNotFoundError(f"data.yaml을 찾을 수 없습니다: {root}")
    if len(matches) > 1:
        print(f"[warn] 여러 data.yaml 발견, 첫 번째 항목 사용: {matches[0]}", file=sys.stderr)
    return matches[0]


def flatten_if_nested(output_dir: Path) -> Path:
    data_yaml = locate_data_yaml(output_dir)
    if data_yaml.parent.resolve() != output_dir.resolve():
        nested_dir = data_yaml.parent
        print(f"[info] 하위 디렉터리 내용을 루트로 이동: {nested_dir} -> {output_dir}")
        for entry in list(nested_dir.iterdir()):
            dest = output_dir / entry.name
            if dest.exists():
                raise FileExistsError(f"경로 충돌로 이동할 수 없습니다: {dest}")
            shutil.move(str(entry), str(dest))
        shutil.rmtree(nested_dir, ignore_errors=True)
        return output_dir / "data.yaml"
    return data_yaml


def _candidate_split_path(dataset_dir: Path, raw_value: str | None, fallback_names: tuple[str, ...]) -> str | None:
    if raw_value:
        norm = raw_value.replace("\\", "/").strip()
        stripped = re.sub(r"^(?:\.\./)+", "", norm)
        direct_rel = Path(stripped)
        if not direct_rel.is_absolute() and (dataset_dir / direct_rel).exists():
            return direct_rel.as_posix()
        resolved = (dataset_dir / norm).resolve()
        try:
            rel_to_ds = resolved.relative_to(dataset_dir.resolve())
            if resolved.exists():
                return rel_to_ds.as_posix()
        except ValueError:
            pass
    for name in fallback_names:
        cand = dataset_dir / name / "images"
        if cand.is_dir():
            return f"{name}/images"
        cand_flat = dataset_dir / name
        if cand_flat.is_dir():
            return name
    return None


def normalize_data_yaml(data_yaml: Path) -> dict[str, Any]:
    raw_text = data_yaml.read_text(encoding="utf-8")
    data = yaml.safe_load(raw_text) or {}
    if not isinstance(data, dict):
        raise ValueError(f"data.yaml 최상위 구조가 dict가 아닙니다: {data_yaml}")

    dataset_dir = data_yaml.parent.resolve()
    orig_backup = dataset_dir / "data.yaml.orig"
    updated = dict(data)
    changed = False

    train_val = _candidate_split_path(dataset_dir, str(data.get("train", "")) if data.get("train") else None, ("train",))
    val_val = _candidate_split_path(dataset_dir, str(data.get("val", "")) if data.get("val") else None, ("valid", "val"))
    test_val = _candidate_split_path(dataset_dir, str(data.get("test", "")) if data.get("test") else None, ("test",))

    target_path = str(dataset_dir)
    if updated.get("path") != target_path:
        updated["path"] = target_path
        changed = True
    if train_val and updated.get("train") != train_val:
        updated["train"] = train_val
        changed = True
    if val_val and updated.get("val") != val_val:
        updated["val"] = val_val
        changed = True
    if test_val and updated.get("test") != test_val:
        updated["test"] = test_val
        changed = True

    if changed:
        if not orig_backup.exists():
            shutil.copy2(data_yaml, orig_backup)
        data_yaml.write_text(yaml.safe_dump(updated, sort_keys=False, allow_unicode=True), encoding="utf-8")
        print(f"[info] data.yaml 경로 정규화 완료 (백업: {orig_backup.name})")
    else:
        print("[info] data.yaml 경로가 이미 정규화되어 있습니다.")

    return updated


def extract_version_number(ver_obj: Any) -> int | None:
    raw = getattr(ver_obj, "version", None)
    if raw is None:
        raw = getattr(ver_obj, "id", None)
    if raw is None:
        return None
    if isinstance(raw, int):
        return raw
    match = re.search(r"(\d+)$", str(raw).strip())
    return int(match.group(1)) if match else None


def locate_coco_annotations(root: Path) -> list[Path]:
    return sorted(root.rglob("_annotations.coco.json")) + sorted(
        p for p in root.rglob("*.json") if p.name == "annotations.json"
    )


def download_via_sdk(
    api_key: str,
    workspace: str,
    project_slug: str,
    version_num: int | None,
    export_format: str,
    output_dir: Path,
) -> tuple[int, Path | None, list[Path]]:
    from roboflow import Roboflow

    rf = Roboflow(api_key=api_key)
    project = rf.workspace(workspace).project(project_slug)
    versions = project.versions()
    if not versions:
        raise RuntimeError(f"프로젝트에 사용 가능한 버전이 없습니다: {workspace}/{project_slug}")

    print(f"[info] 프로젝트 버전 목록 ({workspace}/{project_slug}):")
    numeric_versions: list[tuple[int, Any]] = []
    for v in versions:
        vnum = extract_version_number(v)
        vname = getattr(v, "name", "")
        vaug = getattr(v, "augmentation", None)
        print(f"  - version={vnum} name={vname!r} augmentation={vaug}")
        if vnum is not None:
            numeric_versions.append((vnum, v))

    if version_num is None:
        if not numeric_versions:
            raise RuntimeError("정수 버전 번호를 찾을 수 없습니다. --version을 명시하세요.")
        version_num = max(vnum for vnum, _ in numeric_versions)
        print(f"[info] 최신 버전 자동 선택: v{version_num}")

    output_dir.mkdir(parents=True, exist_ok=True)
    version = project.version(version_num)
    dataset = version.download(export_format, location=str(output_dir.resolve()), overwrite=True)
    ds_loc = Path(getattr(dataset, "location", output_dir)).resolve()

    if export_format.lower().startswith("coco"):
        coco_files = locate_coco_annotations(ds_loc)
        if not coco_files:
            coco_files = locate_coco_annotations(output_dir)
        return version_num, None, coco_files

    try:
        data_yaml = locate_data_yaml(ds_loc)
    except FileNotFoundError:
        coco_files = locate_coco_annotations(ds_loc)
        if coco_files:
            return version_num, None, coco_files
        raise

    if data_yaml.parent.resolve() != output_dir.resolve():
        for entry in list(data_yaml.parent.iterdir()):
            dest = output_dir / entry.name
            if dest.exists():
                raise FileExistsError(f"경로 충돌로 이동할 수 없습니다: {dest}")
            shutil.move(str(entry), str(dest))
        shutil.rmtree(data_yaml.parent, ignore_errors=True)
        data_yaml = output_dir / "data.yaml"
    return version_num, data_yaml, []


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Roboflow Universe 데이터셋 다운로드 및 경로 정규화 도구")
    parser.add_argument("--url", help="Roboflow Universe URL")
    parser.add_argument("--workspace", default=DEFAULT_WORKSPACE, help=f"워크스페이스 슬러그 (기본: {DEFAULT_WORKSPACE})")
    parser.add_argument("--project", default=DEFAULT_PROJECT, help=f"프로젝트 슬러그 (기본: {DEFAULT_PROJECT})")
    parser.add_argument("--version", type=int, default=None, help="다운로드할 버전 번호 (미지정 시 최신 버전)")
    parser.add_argument("--format", default=DEFAULT_FORMAT, help=f"내보내기 형식 (기본: {DEFAULT_FORMAT})")
    parser.add_argument("--output", default=DEFAULT_OUTPUT, help=f"출력 디렉터리 (기본: {DEFAULT_OUTPUT})")
    parser.add_argument(
        "--api-key-file",
        default=DEFAULT_API_KEY_FILE,
        help=f"ROBOFLOW_API_KEY 미설정 시 읽을 키 파일 (기본: {DEFAULT_API_KEY_FILE})",
    )
    parser.add_argument("--zip", dest="zip_path", default=None, help="로컬에 내려받은 Roboflow ZIP 파일 경로")
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    workspace = args.workspace
    project_slug = args.project
    version_num = args.version
    if args.url:
        parsed_ws, parsed_proj, parsed_ver = parse_roboflow_url(args.url)
        workspace = parsed_ws
        project_slug = parsed_proj
        if version_num is None and parsed_ver is not None:
            version_num = parsed_ver

    output_dir = Path(args.output).expanduser().resolve()
    api_key_file = Path(args.api_key_file)

    coco_files: list[Path] = []
    data_yaml: Path | None = None
    if args.zip_path:
        zip_path = Path(args.zip_path).expanduser().resolve()
        print(f"[info] 로컬 ZIP 압축 해제: {zip_path} -> {output_dir}")
        safe_extract_zip(zip_path, output_dir)
        if args.format.lower().startswith("coco"):
            coco_files = locate_coco_annotations(output_dir)
        else:
            try:
                data_yaml = flatten_if_nested(output_dir)
            except FileNotFoundError:
                coco_files = locate_coco_annotations(output_dir)
                if not coco_files:
                    raise
        source = f"zip:{zip_path.name}"
    else:
        api_key = read_api_key(api_key_file)
        if not api_key:
            print_missing_auth_help(api_key_file)
            return 2
        version_num, data_yaml, coco_files = download_via_sdk(
            api_key=api_key,
            workspace=workspace,
            project_slug=project_slug,
            version_num=version_num,
            export_format=args.format,
            output_dir=output_dir,
        )
        source = "roboflow_api"

    yaml_data: dict[str, Any] = {}
    if data_yaml is not None:
        yaml_data = normalize_data_yaml(data_yaml)

    meta = {
        "workspace": workspace,
        "project": project_slug,
        "version": version_num,
        "format": args.format,
        "source": source,
        "downloaded_at_utc": datetime.now(timezone.utc).isoformat(),
        "data_yaml": str(data_yaml.resolve()) if data_yaml is not None else None,
        "coco_annotations": [str(p.resolve()) for p in coco_files],
        "names": yaml_data.get("names"),
        "nc": yaml_data.get("nc"),
    }
    meta_path = output_dir / "download_meta.json"
    meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[ok] 메타데이터 저장: {meta_path}")
    if data_yaml is not None:
        print(f"[ok] data.yaml: {data_yaml.resolve()}")
    else:
        print(f"[ok] COCO annotations ({len(coco_files)}): {[str(p) for p in coco_files]}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
