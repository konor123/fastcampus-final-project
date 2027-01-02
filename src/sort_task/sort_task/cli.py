"""CLI entrypoint for AprilTag 36h11 bin measurement and whip can throwing."""
from __future__ import annotations

import argparse
from pathlib import Path

from sort_motion.core.limits import DEFAULT_NS, GRASP_CURRENT_MA, OPEN_BOOST_MA
from sort_perception.adapters.dashboard_source import DEFAULT_PIN_FILE
from sort_perception.core.calibration import find_default_cal_dir
from sort_perception.core.can_locator import NOMINAL_CAN_HEIGHT_MM
from sort_task.bench.workflows import run_pick_and_throw, run_scan_bin, run_scan_bins, run_stage_a
from sort_task.core.records import (
    DEFAULT_LANDING_CAM,
    DEFAULT_SCAN_JSON,
    DEFAULT_SCAN_OVERLAY,
    DEFAULT_STAGE_A_JSON,
    find_default_out_dir,
)


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="AprilTag 36h11 마커 측정 및 WHIP-C45-E5 캔 투척")
    ap.add_argument("--cal-dir", type=Path, default=find_default_cal_dir())
    ap.add_argument("--ns", default=DEFAULT_NS)
    ap.add_argument("--dashboard-port", type=int, default=8090)
    ap.add_argument("--pin-file", type=Path, default=DEFAULT_PIN_FILE)
    ap.add_argument("--out-dir", type=Path, default=find_default_out_dir())
    ap.add_argument("--dashboard-job-id", type=str, default=None)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_scan = sub.add_parser("scan-bin")
    p_scan.add_argument("--tag-size-m", type=float, default=0.160)
    p_scan.add_argument("--mouth-dy-m", type=float, default=0.120)
    p_scan.add_argument("--mouth-dz-m", type=float, default=-0.125)
    p_scan.add_argument("--k-drag", type=float, default=0.18)
    p_scan.add_argument("--tau-lead-s", type=float, default=0.305)
    p_scan.add_argument("--profile", choices=("auto", "c45", "long"), default="auto")
    p_scan.add_argument("--v-eff", type=float, default=1.0)
    p_scan.add_argument("--target-tag-id", type=int, default=None)
    p_scan.add_argument("--out-json", type=Path, default=DEFAULT_SCAN_JSON)
    p_scan.add_argument("--overlay-out", type=Path, default=DEFAULT_SCAN_OVERLAY)

    p_sbins = sub.add_parser("scan-bins")
    p_sbins.add_argument("--mode", choices=("directional", "full360"), default="directional")
    p_sbins.add_argument("--yaw-deg", type=float, default=90.0)
    p_sbins.add_argument("--span-deg", type=float, default=44.0)
    p_sbins.add_argument("--step-deg", type=float, default=30.0)
    p_sbins.add_argument("--pitches", type=str, default="mid,down")
    p_sbins.add_argument("--target-cls", choices=("all", "pet", "can", "other"), default="all")
    p_sbins.add_argument("--cache-dir", type=Path, default=Path("/tmp/final-project-dashboard/sort_cache"))
    p_sbins.add_argument("--tag-size-m", type=float, default=0.160)
    p_sbins.add_argument("--mouth-dy-m", type=float, default=0.120)
    p_sbins.add_argument("--mouth-dz-m", type=float, default=-0.125)
    p_sbins.add_argument("--out-json", type=Path, default=None)

    p_sa = sub.add_parser("stage-a")
    p_sa.add_argument("--scan-json", type=Path, default=DEFAULT_SCAN_JSON)
    p_sa.add_argument("--mouth-dy-m", type=float, default=None)
    p_sa.add_argument("--mouth-dz-m", type=float, default=None)
    p_sa.add_argument("--k-drag", type=float, default=0.18)
    p_sa.add_argument("--tau-lead-s", type=float, default=0.305)
    p_sa.add_argument("--profile", choices=("auto", "c45", "long"), default="auto")
    p_sa.add_argument("--tau-gripper-s", type=float, default=0.255)
    p_sa.add_argument("--v-eff", type=float, default=1.0)
    p_sa.add_argument("--out-json", type=Path, default=DEFAULT_STAGE_A_JSON)

    p_pt = sub.add_parser("pick-and-throw")
    p_pt.add_argument("--stage-a-json", type=Path, default=DEFAULT_STAGE_A_JSON)
    p_pt.add_argument("--stage-a-pet", type=Path, default=None)
    p_pt.add_argument("--stage-a-can", type=Path, default=None)
    p_pt.add_argument("--stage-a-other", type=Path, default=None)
    p_pt.add_argument("--trig-j5-override", type=float, default=None)
    p_pt.add_argument("--grasp-current-ma", type=int, default=GRASP_CURRENT_MA)
    p_pt.add_argument("--open-current-ma", type=int, default=OPEN_BOOST_MA)
    p_pt.add_argument("--vel-scale-override", type=float, default=None)
    p_pt.add_argument("--landing-cam", type=str, default=DEFAULT_LANDING_CAM)
    p_pt.add_argument("--landing-cam-rotate", type=int, choices=(0, 90, 180, 270), default=180)
    p_pt.add_argument("--no-landing-cam", action="store_true")
    p_pt.add_argument("--target-cls", choices=("can", "pet", "other", "auto"), default="can")
    p_pt.add_argument("--target-xy-mm", nargs=2, type=float, metavar=("X_MM", "Y_MM"), default=None)
    p_pt.add_argument("--target-match-radius-mm", type=float, default=125.0)
    p_pt.add_argument("--nominal-height-mm", type=float, default=NOMINAL_CAN_HEIGHT_MM)
    p_pt.add_argument("--grasp-z-override", type=float, default=None)
    p_pt.add_argument("--require-vision-verify", action="store_true")
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.cmd == "scan-bin":
        return run_scan_bin(args)
    if args.cmd == "scan-bins":
        return run_scan_bins(args)
    if args.cmd == "stage-a":
        return run_stage_a(args)
    if args.cmd == "pick-and-throw":
        return run_pick_and_throw(args)
    raise ValueError(args.cmd)


if __name__ == "__main__":
    raise SystemExit(main())
