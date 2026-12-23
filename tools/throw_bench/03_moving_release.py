#!/usr/bin/env python3
"""E0509 이동 중 RH-P12-RN(A) 동시 릴리즈 검증 벤치 (`resident` vs `single-drl`)."""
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


def _set_reg7(bot: common.DoosanBenchClient, hi_addr: int, value: int) -> None:
    v = int(value) & 0x3FFF
    bot.write_reg_byte(hi_addr, (v >> 7) & 0x7F)
    bot.write_reg_byte(hi_addr + 1, v & 0x7F)


def _read_u16(bot: common.DoosanBenchClient, hi_addr: int) -> int:
    return (bot.read_reg_byte(hi_addr) << 8) | bot.read_reg_byte(hi_addr + 1)


def _wait_alive_inc(bot: common.DoosanBenchClient, regs: common.ResidentRegs, timeout_s: float = 4.0) -> int:
    base = bot.read_reg_byte(regs.alive)
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        cur = bot.read_reg_byte(regs.alive)
        if cur != base:
            return cur
        time.sleep(0.05)
    raise RuntimeError("상주 DRL alive 카운터가 증가하지 않았습니다.")


def _send_resident_cmd(
    bot: common.DoosanBenchClient,
    regs: common.ResidentRegs,
    pulse: int,
    current_ma: int,
    arm: bool,
    wait_done: bool = True,
    timeout_s: float = 6.0,
) -> tuple[int, float, int]:
    _set_reg7(bot, regs.pos_hi, pulse)
    _set_reg7(bot, regs.cur_hi, current_ma)
    bot.write_reg_byte(regs.arm, 1 if arm else 0)
    prev = bot.read_reg_byte(regs.seq) & 0x7F
    nxt = (prev % 127) + 1
    t0 = time.monotonic()
    bot.write_reg_byte(regs.seq, nxt)
    call_ms = (time.monotonic() - t0) * 1000.0
    if not wait_done:
        return nxt, call_ms, 0
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if (bot.read_reg_byte(regs.done_seq) & 0x7F) == nxt:
            return nxt, call_ms, bot.read_reg_byte(regs.cmd_result)
        time.sleep(0.03)
    raise RuntimeError(f"상주 DRL 명령(seq={nxt}) 응답 시간 초과")


def _arm_resident(bot: common.DoosanBenchClient, regs: common.ResidentRegs, open_pulse: int, open_current_ma: int) -> None:
    _set_reg7(bot, regs.pos_hi, open_pulse)
    _set_reg7(bot, regs.cur_hi, open_current_ma)
    bot.write_reg_byte(regs.arm, 1)
    _wait_alive_inc(bot, regs, timeout_s=3.0)


def parse_args():
    ap = argparse.ArgumentParser(description="E0509 스윙 중 RH-P12 동시 릴리즈 벤치")
    ap.add_argument("--path", choices=("resident", "single-drl"), default="resident")
    ap.add_argument("--swing-mode", choices=("j1", "whip"), default="j1")
    ap.add_argument("--sweep-deg", type=float, default=25.0)
    ap.add_argument("--vel-scale", type=float, default=0.4)
    ap.add_argument("--acc-scale", type=float, default=0.6)
    ap.add_argument("--duration", type=float, default=0.0)
    ap.add_argument("--trigger-offset-deg", type=float, default=-5.0, help="중간 지점 기준 선행 각도(진행 방향 부호 적용)")
    ap.add_argument("--close-pulse", type=int, default=660)
    ap.add_argument("--open-pulse", type=int, default=0)
    ap.add_argument("--close-current", type=int, default=150)
    ap.add_argument("--open-current", type=int, default=500)
    ap.add_argument("--profile-vel", type=int, default=None)
    ap.add_argument("--with-readback", action="store_true", help="resident 트리거 시 Modbus 응답 대기 포함")
    ap.add_argument("--tcp-z-offset", type=float, default=common.DEFAULT_TCP_Z_OFFSET_M)
    ap.add_argument("--mock-posj", default=None)
    ap.add_argument("--ns", default=common.DEFAULT_NS)
    ap.add_argument("--out-dir", type=Path, default=Path("records/bench/throw_bench"))
    ap.add_argument("--execute", action="store_true", help="명시해야 실제 로봇 구동")
    ap.add_argument("--dry-run", action="store_true")
    return ap.parse_args()


def _crossed(q_val: float, trigger_deg: float, trigger_dir: int) -> bool:
    return (trigger_dir > 0 and q_val >= trigger_deg) or (trigger_dir < 0 and q_val <= trigger_deg)


def main() -> int:
    args = parse_args()
    do_exec = bool(args.execute) and not bool(args.dry_run)
    vel_dps = [v * float(args.vel_scale) for v in common.E0509_MAX_VEL_DPS]
    acc_dps2 = [a * float(args.acc_scale) for a in common.E0509_DEFAULT_ACC_DPS2]
    center = common.parse_posj(args.mock_posj) if args.mock_posj else [0.0, 0.0, 90.0, 0.0, 90.0, 0.0]

    p_start, p_mid, p_end, p_idx, trig_dir = common.build_swing_waypoints(center, args.swing_mode, args.sweep_deg)
    trig_deg = p_mid[p_idx] + trig_dir * float(args.trigger_offset_deg)

    if args.path == "resident":
        drl_code = common.render_resident_throw_drl(no_readback_on_trigger=not args.with_readback)
    else:
        drl_code = common.render_single_drl_throw(
            p_mid=p_mid, p_end=p_end, vel_dps=vel_dps, acc_dps2=acc_dps2, duration_s=args.duration,
            trigger_joint_idx=p_idx, trigger_deg=trig_deg, trigger_dir=trig_dir,
            close_pulse=args.close_pulse, open_pulse=args.open_pulse,
            close_current_ma=args.close_current, open_current_ma=args.open_current,
            profile_vel=args.profile_vel,
        )

    if not do_exec:
        print(json.dumps({
            "mode": "dry-run",
            "path": args.path,
            "swing_mode": args.swing_mode,
            "p_start_deg": p_start,
            "p_mid_deg": p_mid,
            "p_end_deg": p_end,
            "trigger_joint": f"joint_{p_idx+1}",
            "trigger_deg": round(trig_deg, 3),
            "trigger_dir": trig_dir,
            "close": f"{args.close_pulse}@{args.close_current}mA",
            "open": f"{args.open_pulse}@{args.open_current}mA",
            "drl_lines": len(drl_code.splitlines()),
            "ast_ok": True,
        }, ensure_ascii=False, indent=2))
        return 0

    import rclpy

    args.out_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    json_path = args.out_dir / f"03_release_{args.path}_{args.swing_mode}_{stamp}.json"
    csv_path = args.out_dir / f"03_release_{args.path}_{args.swing_mode}_{stamp}.csv"

    rclpy.init()
    node = rclpy.create_node("throw_bench_release")
    regs = common.ResidentRegs()
    try:
        bot = common.DoosanBenchClient(node, args.ns)
        rec = common.JointStateRecorder(node, args.ns)
        st_before = bot.get_status()
        if st_before["drl_state"] not in common.DRL_IDLE_STATES:
            raise RuntimeError(f"다른 DRL 실행 중 (drl_state={st_before['drl_state']})")
        bot.ensure_autonomous_mode()
        center = bot.get_current_posj()
        p_start, p_mid, p_end, p_idx, trig_dir = common.build_swing_waypoints(center, args.swing_mode, args.sweep_deg)
        trig_deg = p_mid[p_idx] + trig_dir * float(args.trigger_offset_deg)

        print(f"시작 자세 이동: {p_start}")
        if not bot.move_joint(p_start, vel_dps=20.0, acc_dps2=40.0, sync_type=0):
            raise RuntimeError("시작 자세 이동 실패")
        common.wait_settled(rec, p_start, lambda s: rclpy.spin_once(node, timeout_sec=s), timeout_s=6.0)

        t_trig: float | None = None
        reg_call_ms: float | None = None
        final_pos_pulse: int | None = None
        fired_flag = 0

        if args.path == "resident":
            bot.write_reg_byte(regs.init, 0)
            if not bot.drl_start(drl_code):
                raise RuntimeError("상주 DRL 기동 실패")
            deadline = time.monotonic() + 10.0
            while time.monotonic() < deadline:
                init_val = bot.read_reg_byte(regs.init)
                if init_val == 1:
                    break
                if init_val != 0:
                    raise RuntimeError(f"상주 DRL 초기화 실패: init={init_val}")
                time.sleep(0.05)
            else:
                raise RuntimeError("상주 DRL 초기화 시간 초과")
            _wait_alive_inc(bot, regs, timeout_s=4.0)

            try:
                _send_resident_cmd(bot, regs, args.close_pulse, args.close_current, arm=False)
                _arm_resident(bot, regs, args.open_pulse, args.open_current)

                rec.start()
                t_cmd = time.monotonic()
                if not bot.move_spline_joint([p_mid, p_end], vel_dps, acc_dps2, duration_s=args.duration, sync_type=1):
                    raise RuntimeError("move_spline_joint(sync_type=1) 거부됨")

                trig_seq = (bot.read_reg_byte(regs.seq) & 0x7F) % 127 + 1
                deadline = time.monotonic() + 6.0
                while time.monotonic() < deadline:
                    rclpy.spin_once(node, timeout_sec=0.004)
                    q = rec.latest_posj()
                    if q is not None and t_trig is None and _crossed(q[p_idx], trig_deg, trig_dir):
                        t_trig = time.monotonic()
                        bot.write_reg_byte(regs.seq, trig_seq)
                        reg_call_ms = (time.monotonic() - t_trig) * 1000.0
                        fired_flag = 1
                        break
                settled = common.wait_settled(rec, p_end, lambda s: rclpy.spin_once(node, timeout_sec=s), timeout_s=8.0)
                time.sleep(1.2)
                final_pos_pulse = _read_u16(bot, regs.st_pos_hi)
            finally:
                bot.write_reg_byte(regs.stop, 1)
                time.sleep(0.5)
        else:
            drl_code = common.render_single_drl_throw(
                p_mid=p_mid, p_end=p_end, vel_dps=vel_dps, acc_dps2=acc_dps2, duration_s=args.duration,
                trigger_joint_idx=p_idx, trigger_deg=trig_deg, trigger_dir=trig_dir,
                close_pulse=args.close_pulse, open_pulse=args.open_pulse,
                close_current_ma=args.close_current, open_current_ma=args.open_current,
                profile_vel=args.profile_vel,
            )
            rec.start()
            t_cmd = time.monotonic()
            if not bot.drl_start(drl_code):
                rec.stop()
                raise RuntimeError("single-drl drl_start 실패")
            deadline = time.monotonic() + 12.0
            while time.monotonic() < deadline:
                rclpy.spin_once(node, timeout_sec=0.01)
                marker = bot.read_reg_byte(15)
                if marker == 101 and t_trig is None:
                    t_trig = time.monotonic()
                if marker >= 240 and marker != 250:
                    raise RuntimeError(f"single-drl 오류 마커: {marker}")
                if marker == 250:
                    fired_flag = bot.read_reg_byte(16)
                    final_pos_pulse = _read_u16(bot, 17) | (_read_u16(bot, 19) << 16)
                    break
            else:
                raise RuntimeError("single-drl 시간 초과")
            settled = common.wait_settled(rec, p_end, lambda s: rclpy.spin_once(node, timeout_sec=s), timeout_s=4.0)

        times, posj = rec.stop()
        st_after = bot.get_status()
        metrics = common.compute_swing_metrics(times, posj, t_cmd_s=t_cmd, tcp_z_offset_m=args.tcp_z_offset)
        trig_state = (
            common.interpolate_speed_at_time(times, posj, t_trig, tcp_z_offset_m=args.tcp_z_offset)
            if t_trig is not None
            else None
        )

        result = {
            "ts": datetime.now(timezone.utc).isoformat(),
            "path": args.path,
            "swing_mode": args.swing_mode,
            "sweep_deg": args.sweep_deg,
            "trigger_joint": f"joint_{p_idx+1}",
            "trigger_deg": trig_deg,
            "trigger_dir": trig_dir,
            "fired": fired_flag,
            "reg_call_ms": None if reg_call_ms is None else round(reg_call_ms, 2),
            "final_pos_pulse": final_pos_pulse,
            "settled": settled,
            "trig_state": trig_state,
            "metrics": metrics,
            "status_before": st_before,
            "status_after": st_after,
        }
        json_path.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        with csv_path.open("w", newline="", encoding="utf-8") as cf:
            wr = csv.writer(cf)
            wr.writerow(["t_s", "j1", "j2", "j3", "j4", "j5", "j6"])
            for tv, row in zip(times, posj):
                wr.writerow([f"{tv - t_cmd:.6f}"] + [f"{x:.4f}" for x in row])

        print(json.dumps({
            "path": args.path,
            "fired": fired_flag,
            "final_pos_pulse": final_pos_pulse,
            "reg_call_ms": result["reg_call_ms"],
            "v_tcp_peak_mps": round(metrics["v_tcp_peak_mps"], 3),
            "v_tcp_at_trigger_mps": None if trig_state is None else round(trig_state["v_tcp_mps"], 3),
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
