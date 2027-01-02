#!/usr/bin/env python3
"""Throw test history: numbers come from the robot logs, result and decision are written by hand.

  add LOG.json --title ... --change ... --result ... --learned ... [--outcome over|short|in|ok]   append one test
  build                                                                                     history.json -> index.html
"""
from __future__ import annotations

import argparse
import csv
import json
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import empty_swing as es

OUT = Path(__file__).resolve().parents[2] / "records" / "throw_history"
OUTCOMES = ("in", "over", "short", "ok", "unknown")


def numbers(log: Path) -> dict:
    """Measured values of one swing or throw log written by empty_swing.py or bottle_throw.py."""
    d = json.loads(log.read_text(encoding="utf-8"))
    throw = "throw" in d
    s, p = (d["throw"], d["plan_used"]) if throw else (d["swing"], d["plan"])
    with log.with_suffix(".csv").open(encoding="utf-8") as f:
        rows = [[float(v) for v in r] for r in list(csv.reader(f))[1:]]
    peak = es.flange_peak_even([r[0] for r in rows], [r[1:7] for r in rows])
    return {
        "time": datetime.fromisoformat(d["ts"]).astimezone(ZoneInfo("Asia/Seoul")).strftime("%Y-%m-%d %H:%M"),
        "kind": "throw" if throw else "swing",
        "log": log.name,
        "profile": p["profile"],
        "release": "time" if p.get("open_delay_s") else "joint",
        "speed_plan_mps": round(p["v_flange_est_mps"], 2),
        "speed_mps": round(peak, 2) if peak else None,
        "swing_s": round(s["T_move_s"], 2),
        "lag_ms": None if p.get("open_delay_s") else round(1000 * s["drl_lag_s"]),
        "fire_j5_deg": s["q_fire_j5_drl"],
        "grasp_pulse": d["grasp"]["pos_pulse"] if throw else None,
    }


def add(log: Path, out: Path = OUT, **notes) -> dict:
    path = out / "history.json"
    doc = json.loads(path.read_text(encoding="utf-8"))
    if any(t.get("log") == log.name for t in doc["tests"]):
        raise ValueError(f"이미 기록된 시험입니다: {log.name}")
    test = {**numbers(log), **notes}
    doc["tests"].append(test)
    path.write_text(json.dumps(doc, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    return test


def build(out: Path = OUT) -> Path:
    doc = json.loads((out / "history.json").read_text(encoding="utf-8"))
    data = json.dumps(doc, ensure_ascii=False).replace("<", "\\u003c")
    page = (out / "template.html").read_text(encoding="utf-8").replace("/*DATA*/null", data)
    (out / "index.html").write_text(page, encoding="utf-8")
    return out / "index.html"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("add")
    a.add_argument("log", type=Path)
    for k in ("title", "change", "result", "learned"):
        a.add_argument(f"--{k}", required=True)
    a.add_argument("--outcome", choices=OUTCOMES, default="unknown")
    a.add_argument("--object", default="")
    a.add_argument("--grasp", default="")
    sub.add_parser("build")
    args = vars(ap.parse_args())
    if args.pop("cmd") == "add":
        print(json.dumps(add(args.pop("log"), **args), ensure_ascii=False))
    print(build())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
