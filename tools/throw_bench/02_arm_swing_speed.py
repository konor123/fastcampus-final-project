#!/usr/bin/env python3
"""E0509 빈손 스윙 속도·가속도·개시 지연 실측 벤치 (그리퍼 동작 없음)."""
from __future__ import annotations

import argparse
import csv
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402


def parse_args():
    ap = argparse.ArgumentParser(description="E0509 빈손 스윙 통과 속도 벤치")
    ap.add_argument("--swing-mode", choices=("j1", "whip"), default="j1")
    ap.add_argument("--sweep-deg", type=float, default=25.0, help="중심 자세 기준 ±스윕 각도(deg)")
    ap.add_argument("--vel-scale", type=float, default=0.3, help="E0509 축별 최대 속도 대비 비율")
    ap.add_argument("--acc-scale", type=float, default=0.5, help="기본 가속도 대비 비율")
    ap.add_argument("--duration", type=float, default=0.0, help=">0이면 time 지정(vel/acc 무시)")
    ap.add_argument("--sync-type", type=int, choices=(0, 1), default=1)
    ap.add_argument("--tcp-z-offset", type=float, default=common.DEFAULT_TCP_Z_OFFSET_M)
    ap.add_argument("--mock-posj", default=None, help="ROS 없이 dry-run 시 사용할 시작 관절각 'j1,..,j6'")
    ap.add_argument("--ns", default=common.DEFAULT_NS)
    ap.add_argument("--out-dir", type=Path, default=Path("records/bench/throw_bench"))
    ap.add_argument("--execute", action="store_true", help="명시해야 실제 로봇 구동")
    ap.add_argument("--dry-run", action="store_true", help="계획 출력만 수행(기본 동작)")
    return ap.parse_args()


def main() -> int:
    args = parse_args()
    do_exec = bool(args.execute) and not bool(args.dry_run)
    vel_dps = [v * float(args.vel_scale) for v in common.E0509_MAX_VEL_DPS]
    acc_dps2 = [a * float(args.acc_scale) for a in common.E0509_DEFAULT_ACC_DPS2]

    if not do_exec:
        center = common.parse_posj(args.mock_posj) if args.mock_posj else [0.0, 0.0, 90.0, 0.0, 90.0, 0.0]
        p_start, p_mid, p_end, p_idx, p_dir = common.build_swing_waypoints(center, args.swing_mode, args.sweep_deg)
        p_mid_xyz, _ = common.fk_e0509(p_mid, args.tcp_z_offset)
        print(json.dumps({
            "mode": "dry-run",
            "swing_mode": args.swing_mode,
            "sweep_deg": args.sweep_deg,
            "p_start_deg": p_start,
            "p_mid_deg": p_mid,
            "p_end_deg": p_end,
            "p_mid_tcp_m": [round(float(x), 4) for x in p_mid_xyz],
            "vel_dps": [round(v, 2) for v in vel_dps],
            "acc_dps2": [round(a, 2) for a in acc_dps2],
            "duration_s": args.duration,
            "sync_type": args.sync_type,
            "primary_joint": f"joint_{p_idx+1}",
            "trigger_dir": p_dir,
        }, ensure_ascii=False, indent=2))
        return 0

    import rclpy

    args.out_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    json_path = args.out_dir / f"02_swing_{args.swing_mode}_{stamp}.json"
    csv_path = args.out_dir / f"02_swing_{args.swing_mode}_{stamp}.csv"

    rclpy.init()
    node = rclpy.create_node("throw_bench_swing")
    try:
        bot = common.DoosanBenchClient(node, args.ns)
        rec = common.JointStateRecorder(node, args.ns)
        st_before = bot.get_status()
        if st_before["drl_state"] not in common.DRL_IDLE_STATES:
            raise RuntimeError(f"다른 DRL 실행 중 (drl_state={st_before['drl_state']})")
        bot.ensure_autonomous_mode()
        center = bot.get_current_posj()
        p_start, p_mid, p_end, _, _ = common.build_swing_waypoints(center, args.swing_mode, args.sweep_deg)

        print(f"시작 자세 저속 이동: {p_start}")
        if not bot.move_joint(p_start, vel_dps=20.0, acc_dps2=40.0, sync_type=0):
            raise RuntimeError("시작 자세 이동 실패")
        common.wait_settled(rec, p_start, lambda s: rclpy.spin_once(node, timeout_sec=s), timeout_s=6.0)

        rec.start()
        t_pre_end = time.monotonic() + 0.20
        while time.monotonic() < t_pre_end:
            rclpy.spin_once(node, timeout_sec=0.01)

        t_cmd = time.monotonic()
        ok = bot.move_spline_joint([p_mid, p_end], vel_dps, acc_dps2, duration_s=args.duration, sync_type=args.sync_type)
        t_ack = time.monotonic()
        if not ok:
            rec.stop()
            raise RuntimeError("move_spline_joint 거부됨")

        settled = common.wait_settled(rec, p_end, lambda s: rclpy.spin_once(node, timeout_sec=s), timeout_s=8.0)
        times, posj = rec.stop()
        st_after = bot.get_status()
        metrics = common.compute_swing_metrics(times, posj, t_cmd_s=t_cmd, tcp_z_offset_m=args.tcp_z_offset)

        result = {
            "ts": datetime.now(timezone.utc).isoformat(),
            "swing_mode": args.swing_mode,
            "sweep_deg": args.sweep_deg,
            "vel_scale": args.vel_scale,
            "acc_scale": args.acc_scale,
            "duration_s": args.duration,
            "sync_type": args.sync_type,
            "ack_ms": round((t_ack - t_cmd) * 1000.0, 2),
            "settled": settled,
            "status_before": st_before,
            "status_after": st_after,
            "metrics": metrics,
        }
        json_path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        with csv_path.open("w", newline="", encoding="utf-8") as cf:
            wr = csv.writer(cf)
            wr.writerow(["t_s", "j1", "j2", "j3", "j4", "j5", "j6"])
            for tv, row in zip(times, posj):
                wr.writerow([f"{tv - t_cmd:.6f}"] + [f"{x:.4f}" for x in row])

        print(json.dumps({
            "v_tcp_peak_mps": round(metrics["v_tcp_peak_mps"], 3),
            "t_onset_ms": None if metrics["t_onset_s"] is None else round(metrics["t_onset_s"] * 1000.0, 1),
            "ack_ms": result["ack_ms"],
            "a_tcp_peak_mps2": round(metrics["a_tcp_peak_mps2"], 2),
            "decel_arc_m": round(metrics["decel_arc_m"], 3),
            "joint_vel_peak_dps": [round(v, 1) for v in metrics["joint_vel_peak_dps"]],
            "alarm_after": (st_after["alarm_level"], st_after["alarm_group"], st_after["alarm_index"]),
            "saved": str(json_path),
        }, ensure_ascii=False, indent=2))

        print("중심 자세 복귀 중...")
        bot.move_joint(center, vel_dps=20.0, acc_dps2=40.0, sync_type=0)
        return 0
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    raise SystemExit(main())
