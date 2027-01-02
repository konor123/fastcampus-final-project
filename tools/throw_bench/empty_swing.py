#!/usr/bin/env python3
"""Empty-hand throw swing at a chosen speed, without the camera or the dashboard.

It checks the swing itself (time, speed, alarms). The bin position is assumed unless --scan-json is given.
Do not use it as a Stage A file for real throws.

  (no flag)  print the plan, connect to nothing
  --check    read the robot state, move nothing
  --run      move the robot: HOME -> start pose -> swing -> HOME
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
for _p in ("sort_motion", "sort_perception", "sort_task"):
    sys.path.insert(0, str(ROOT / "src" / _p))

import numpy as np  # noqa: E402

from sort_motion.adapters.doosan_ros import DoosanBenchClient, JointStateRecorder, move_joint_settled  # noqa: E402
from sort_motion.adapters.executor import run_whip_swing_drl  # noqa: E402
from sort_motion.core.kinematics import fk_e0509  # noqa: E402
from sort_motion.core.limits import DEFAULT_NS, HOME_POSJ, LONG_PROFILES, vel_scale_range  # noqa: E402, F401
from sort_motion.core.planner import plan_whip_throw  # noqa: E402
from sort_motion.core.profiles import long_vel_acc_for_scale  # noqa: E402, F401
from sort_motion.core.refine import refine_plan_from_stage_a  # noqa: E402
from sort_task.core.guards import (  # noqa: E402
    evaluate_preflight_robot_ready,
    evaluate_preflight_robot_state,
    validate_stage_a_outcome,
)
from sort_task.core.records import write_joint_csv  # noqa: E402

CAN = {"k_drag": 0.32, "v_eff": 0.93}
TAU_LEAD_S = 0.310
TAU_GRIPPER_S = 0.280
HOME_TOL_DEG = 3.0


def build_plan(profile: str, g_xyz_m: list[float], speed_percent: float) -> dict:
    """Swing plan. Below 100 % the same path runs slower: velocity x f, acceleration x f^2."""
    if not 30.0 <= speed_percent <= 100.0:
        raise ValueError("speed_percent는 30~100이어야 합니다.")
    plan = plan_whip_throw(g_xyz_m, tau_lead_s=TAU_LEAD_S, profile=profile, **CAN)
    if not plan.get("feasible"):
        raise ValueError(f"계획 불가: {plan.get('detail') or plan.get('reason')}")
    f = speed_percent / 100.0
    return {
        **plan,
        "vel_dps": [round(v * f, 2) for v in plan["vel_dps"]],
        "acc_dps2": [round(a * f * f, 2) for a in plan["acc_dps2"]],
        "T_est_s": round(plan["T_est_s"] / f, 4),
        "v_flange_est_mps": round(plan["v_flange_est_mps"] * f, 3),
        "speed_percent": speed_percent,
    }


def preflight(bot: DoosanBenchClient, change_mode: bool) -> dict:
    st = bot.get_status()
    evaluate_preflight_robot_state(st)
    if change_mode and st["robot_mode"] != 1:
        bot.ensure_autonomous_mode()
        st = bot.get_status()
    evaluate_preflight_robot_ready(st)
    return st


def check_at_home(q: list[float]) -> None:
    off = max(abs(a - b) for a, b in zip(q, HOME_POSJ))
    if off > HOME_TOL_DEG:
        raise RuntimeError(f"로봇이 HOME 자세가 아닙니다(최대 {off:.1f}° 차이). 펜던트로 HOME에 둔 뒤 다시 실행하세요.")


def flange_peak_even(times: list[float], posj: list[list[float]], rate_hz: float = 100.0) -> float | None:
    """Peak flange speed with samples spread evenly in time.

    Joint states are published at 100 Hz but arrive in bunches, so speeds from arrival times read too high.
    Returns None when samples are missing and even spacing would be wrong."""
    dt = (times[-1] - times[0]) / (len(times) - 1)
    if abs(dt * rate_hz - 1.0) > 0.02:
        return None
    x = np.array([fk_e0509(q, tcp_z_offset_m=0.0)[0] for q in posj])
    return float(np.linalg.norm(x[3:] - x[:-3], axis=1).max() / (3 * dt))


def even_times(times: list[float]) -> list[float]:
    return np.linspace(times[0], times[-1], len(times)).tolist()


def signal_timing(times: list[float], posj: list[list[float]], marker_times: dict[str, float]) -> dict:
    """When the gripper signal went out, seen from the PC clock (markers are polled, so up to about 20 ms late)."""
    t, j5 = even_times(times), [q[4] for q in posj]
    onset = next(ti for ti, v in zip(t, j5) if abs(v - j5[0]) > 0.05)
    sent = marker_times["101"]
    return {"onset_after_cmd_s": round(onset - marker_times["10"], 3), "signal_after_onset_s": round(sent - onset, 3),
            "signal_after_cmd_s": round(sent - marker_times["10"], 3), "j5_at_signal_deg": round(float(np.interp(sent, t, j5)), 1)}


def execute(bot, rec, node, rclpy, plan: dict, out_dir: Path) -> dict:
    wps = plan["waypoints"]
    for name in ("p_mid_trans", "p_pre_start", "p_start"):
        print(f"이동: {name}", flush=True)
        move_joint_settled(bot, rec, node, rclpy, wps[name], vel=20.0, acc=40.0)
    print(f"스윙: {plan['profile']} {plan['speed_percent']:.0f}%", flush=True)
    res = run_whip_swing_drl(bot, rec, node, rclpy, plan, pre_close_pulse=380, label="empty_swing")
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    stem = f"empty_swing_{plan['profile']}_{plan['speed_percent']:.0f}pct_{stamp}"
    write_joint_csv(out_dir / f"{stem}.csv", res["times_rel"], res["posj"])
    even = flange_peak_even(res["times_rel"], res["posj"])
    res["v_flange_peak_arrival_mps"] = res["v_flange_peak_mps"]
    if even is not None:
        res["v_flange_peak_mps"] = round(even, 3)
    print("HOME 복귀", flush=True)
    for q in (wps["p_return_mid"], wps["p_mid_trans"], HOME_POSJ):
        move_joint_settled(bot, rec, node, rclpy, q, vel=20.0, acc=40.0)

    out = {
        "ts": datetime.now(timezone.utc).isoformat(),
        "note": "속도 확인용 빈손 스윙. 실물 투척용 Stage A 결과가 아님.",
        "ok": validate_stage_a_outcome(res),
        "plan": plan,
        "swing": {k: v for k, v in res.items() if k not in ("times_rel", "posj")},
    }
    if {"10", "101"} <= res["marker_times_s"].keys():
        out["signal_timing"] = signal_timing(res["times_rel"], res["posj"], res["marker_times_s"])
    if out["ok"] and even is not None and plan["speed_percent"] == 100.0 and plan["profile"] != "long_fast":  # not a planner swing
        # Arrival times moved the calibrated long_opt landing by 80 mm, so calibrate on even times.
        out["refined"] = refine_plan_from_stage_a(
            plan, even_times(res["times_rel"]), res["posj"], res["q_fire_j5_drl"], plan["g_xyz_m"],
            tau_gripper_s=TAU_GRIPPER_S, **CAN,
        )
    (out_dir / f"{stem}.json").write_text(json.dumps(out, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"저장: {out_dir / stem}.json / .csv")
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--profile", choices=LONG_PROFILES, default="long_late")
    ap.add_argument("--r-bin-m", type=float, default=1.45)
    ap.add_argument("--mouth-z-m", type=float, default=-0.02)
    ap.add_argument("--scan-json", type=Path, help="use the bin measured by scan-bin instead of --r-bin-m/--mouth-z-m")
    ap.add_argument("--speed-percent", type=float, default=50.0)
    ap.add_argument("--ns", default=DEFAULT_NS)
    ap.add_argument("--out-dir", type=Path, default=Path.home() / "empty_swing_logs")
    g = ap.add_mutually_exclusive_group()
    g.add_argument("--check", action="store_true")
    g.add_argument("--run", action="store_true")
    args = ap.parse_args(argv)

    g_xyz = [0.0, args.r_bin_m, args.mouth_z_m]
    if args.scan_json:
        g_xyz = json.loads(args.scan_json.read_text(encoding="utf-8"))["scan"]["g_xyz_m"]
    plan = build_plan(args.profile, g_xyz, args.speed_percent)
    plan["g_xyz_m"] = g_xyz
    print(
        f"{plan['profile']} {args.speed_percent:.0f}%: 예상 스윙 {plan['T_est_s']:.2f} s, "
        f"손목 끝 최고 {plan['v_flange_est_mps']:.2f} m/s, 방향 J1 {plan['j1_throw_deg']:.0f}°"
    )
    if not (args.check or args.run):
        print("계획만 출력했습니다. 로봇에 연결하지 않았습니다.")
        return 0

    import rclpy

    rclpy.init()
    node = rclpy.create_node("empty_swing")
    bot = DoosanBenchClient(node, args.ns)
    try:
        st = preflight(bot, change_mode=args.run)
        q = bot.get_current_posj()
        print("로봇 상태:", st)
        print("관절 각도:", [round(v, 1) for v in q])
        check_at_home(q)
        if args.check:
            print("점검 통과. 로봇을 움직이지 않았습니다.")
            return 0
        rec = JointStateRecorder(node, args.ns)
        args.out_dir.mkdir(parents=True, exist_ok=True)
        for s in (3, 2, 1):
            print(f"{s}초 뒤 로봇이 움직입니다. 멈추려면 비상정지를 누르세요.", flush=True)
            time.sleep(1.0)
        try:
            out = execute(bot, rec, node, rclpy, plan, args.out_dir)
        except BaseException:
            print("중단: 로봇 정지 명령을 보냅니다.", flush=True)
            for stop in (bot.drl_stop, bot.move_stop):
                try:
                    stop()
                except Exception as exc:
                    print(f"정지 명령 실패: {exc}")
            raise
        s = out["swing"]
        print(
            f"결과 {'정상' if out['ok'] else '확인 필요'}: 스윙 {s['T_move_s']:.2f} s, "
            f"손목 끝 최고 {s['v_flange_peak_mps']:.2f} m/s (보정 전 {s['v_flange_peak_arrival_mps']:.2f}), 상태 {s['status_after']}"
        )
        return 0 if out["ok"] else 3
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    sys.exit(main())
