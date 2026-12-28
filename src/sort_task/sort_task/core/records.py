"""Bench path defaults and joint trajectory CSV writer."""
from __future__ import annotations

import csv
from dataclasses import dataclass, field
from pathlib import Path

from sort_perception.adapters.dashboard_source import DEFAULT_PIN_FILE

DEFAULT_OUT_REL = Path("records") / "bench" / "throw_bench"
DEFAULT_SCAN_JSON = Path("/tmp/scan_y_result.json")
DEFAULT_SCAN_OVERLAY = Path("/tmp/scan_y_overlay.png")
DEFAULT_STAGE_A_JSON = Path("/tmp/stage_a_result.json")
DEFAULT_LANDING_CAM = "/dev/v4l/by-id/usb-Jieli_Technology_USB_Composite_Device-video-index0"


def find_default_out_dir() -> Path:
    here = Path(__file__).resolve()
    for base in (*here.parents, Path.cwd().resolve()):
        if (base / "records").is_dir() or (base / "cal").is_dir():
            return base / DEFAULT_OUT_REL
    return DEFAULT_OUT_REL


@dataclass(frozen=True)
class BenchPaths:
    out_dir: Path = field(default_factory=find_default_out_dir)
    pin_file: Path = DEFAULT_PIN_FILE
    scan_json: Path = DEFAULT_SCAN_JSON
    scan_overlay: Path = DEFAULT_SCAN_OVERLAY
    stage_a_json: Path = DEFAULT_STAGE_A_JSON
    landing_cam: str = DEFAULT_LANDING_CAM


def write_joint_csv(path: Path, times_rel: list[float], posj: list[list[float]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as cf:
        wr = csv.writer(cf)
        wr.writerow(["t_s", "j1", "j2", "j3", "j4", "j5", "j6"])
        for tv, row in zip(times_rel, posj):
            wr.writerow([f"{tv:.6f}"] + [f"{x:.4f}" for x in row])
