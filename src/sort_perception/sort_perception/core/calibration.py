"""Verified D455F camera and hand-eye calibration loader."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np

ALLOWED_SERIAL = "341522302478"
BLOCKED_SERIAL = "313522301601"
DEFAULT_CAL_REL = Path("cal") / "2026-12-21-handeye-341522302478"


def find_default_cal_dir() -> Path:
    here = Path(__file__).resolve()
    for base in (*here.parents, Path.cwd().resolve()):
        cand = base / DEFAULT_CAL_REL
        if cand.is_dir():
            return cand
    return DEFAULT_CAL_REL


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fp:
        for chunk in iter(lambda: fp.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def load_verified_calibration(cal_dir: Path | None = None) -> dict[str, Any]:
    target_dir = find_default_cal_dir() if cal_dir is None else Path(cal_dir)
    sums_path = target_dir / "SHA256SUMS"
    if not sums_path.is_file():
        raise RuntimeError(f"SHA256SUMS 없음: {sums_path}")
    expected: dict[str, str] = {}
    for line in sums_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line:
            continue
        parts = line.split()
        if len(parts) >= 2:
            expected[parts[-1].lstrip("*")] = parts[0].lower()

    for name in ("camera.json", "T_ee_cam.json"):
        fpath = target_dir / name
        if not fpath.is_file():
            raise RuntimeError(f"보정 파일 누락: {fpath}")
        if name not in expected:
            raise RuntimeError(f"SHA256SUMS에 {name} 항목 누락")
        actual = sha256_file(fpath)
        if actual != expected[name]:
            raise RuntimeError(f"보정 파일 해시 불일치({name}): {actual} != {expected[name]}")

    cam = json.loads((target_dir / "camera.json").read_text(encoding="utf-8"))
    he = json.loads((target_dir / "T_ee_cam.json").read_text(encoding="utf-8"))
    for label, obj in (("camera.json", cam), ("T_ee_cam.json", he)):
        serial = str(obj.get("serial") or obj.get("camera_serial") or "")
        if serial == BLOCKED_SERIAL:
            raise RuntimeError(f"구 시리얼 {BLOCKED_SERIAL} 거부({label})")
        if serial != ALLOWED_SERIAL:
            raise RuntimeError(f"시리얼 불일치({label}): {serial} != {ALLOWED_SERIAL}")

    return {
        "cal_dir": str(target_dir),
        "serial": ALLOWED_SERIAL,
        "width": int(cam["width"]),
        "height": int(cam["height"]),
        "K": np.array(cam["K"], dtype=np.float64),
        "dist": np.array(cam["dist"], dtype=np.float64),
        "T_ee_cam": np.array(he["matrix"], dtype=np.float64),
    }
