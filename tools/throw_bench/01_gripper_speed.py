#!/usr/bin/env python3
"""RH-P12-RN(A) 설정 조회 및 개방 속도 측정 벤치 (팔 이동 없음)."""
from __future__ import annotations

import argparse
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import common  # noqa: E402


def _u16(b_hi: int, b_lo: int) -> int:
    return (b_hi << 8) | b_lo


def _i16(b_hi: int, b_lo: int) -> int:
    v = _u16(b_hi, b_lo)
    return v - 65536 if v >= 32768 else v


def _u32_le_words(lo_hi: int, lo_lo: int, hi_hi: int, hi_lo: int) -> int:
    return _u16(lo_hi, lo_lo) | (_u16(hi_hi, hi_lo) << 16)


def _i32_le_words(lo_hi: int, lo_lo: int, hi_hi: int, hi_lo: int) -> int:
    v = _u32_le_words(lo_hi, lo_lo, hi_hi, hi_lo)
    return v - (1 << 32) if v >= (1 << 31) else v


def run_drl_pages(bot: common.DoosanBenchClient, code: str, timeout_s: float) -> dict:
    st = bot.get_status()
    if st["drl_state"] not in common.DRL_IDLE_STATES:
        raise RuntimeError(f"다른 DRL 실행 중 (drl_state={st['drl_state']})")
    if not bot.drl_start(code):
        raise RuntimeError("drl_start 실패")
    pages: dict[int, list[int]] = {}
    events: list[tuple[float, int]] = []
    t0 = time.monotonic()
    deadline = t0 + timeout_s
    seen_fire = False
    while time.monotonic() < deadline:
        marker = bot.read_reg_byte(15)
        now = time.monotonic() - t0
        if marker in (100, 101) and (not events or events[-1][1] != marker):
            events.append((round(now, 4), marker))
            if marker == 101:
                seen_fire = True
        if marker >= 240 and marker != 250:
            raise RuntimeError(f"DRL 오류 마커: {marker}")
        if 1 <= marker <= 10 and marker not in pages:
            payload = [bot.read_reg_byte(a) for a in range(16, 24)]
            if bot.read_reg_byte(15) == marker:
                pages[marker] = payload
        if marker == 250:
            return {"pages": pages, "events": events, "seen_fire": seen_fire, "elapsed_s": round(now, 3)}
        time.sleep(0.03)
    raise RuntimeError("DRL 제한시간 초과")


def summarize_open_speed(pages: dict[int, list[int]], close_pulse: int, open_pulse: int) -> dict:
    rows = []
    for k in sorted(pages):
        p = pages[k]
        dt_ms = _u16(p[0], p[1])
        pos = _i32_le_words(p[2], p[3], p[4], p[5])
        cur = _i16(p[6], p[7])
        rows.append({"idx": k, "dt_ms": dt_ms, "pos_pulse": pos, "cur_ma": cur})
    moving = [r for r in rows if abs(r["pos_pulse"] - close_pulse) > 5]
    est_pps = None
    if len(moving) >= 2:
        first, last = moving[0], moving[-1]
        ddt = last["dt_ms"] - first["dt_ms"]
        if ddt > 0:
            est_pps = abs(last["pos_pulse"] - first["pos_pulse"]) / (ddt / 1000.0)
    elif len(moving) == 1 and moving[0]["dt_ms"] > 0:
        est_pps = abs(moving[0]["pos_pulse"] - close_pulse) / (moving[0]["dt_ms"] / 1000.0)

    result = {"samples": rows, "close_pulse": close_pulse, "open_pulse": open_pulse, "est_pulse_per_s": est_pps}
    if est_pps and est_pps > 0:
        mm_s_740 = est_pps / 740.0 * 106.0
        mm_s_1150 = est_pps / 1150.0 * 106.0
        result["est_mm_s_740range"] = round(mm_s_740, 2)
        result["est_mm_s_1150range"] = round(mm_s_1150, 2)
        result["est_open_3mm_ms_740"] = round(3.0 / mm_s_740 * 1000.0, 1)
        result["est_open_5mm_ms_740"] = round(5.0 / mm_s_740 * 1000.0, 1)
        result["est_open_3mm_ms_1150"] = round(3.0 / mm_s_1150 * 1000.0, 1)
        result["est_open_5mm_ms_1150"] = round(5.0 / mm_s_1150 * 1000.0, 1)
    return result


def parse_args():
    ap = argparse.ArgumentParser(description="RH-P12-RN(A) 설정 조회 및 개방 속도 벤치")
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--read-config", action="store_true", help="읽기 전용 설정 조회 (기본)")
    mode.add_argument("--open-bench", action="store_true", help="개방 속도 측정 (팔 이동 없음)")
    ap.add_argument("--close-pulse", type=int, default=660)
    ap.add_argument("--open-pulse", type=int, default=0)
    ap.add_argument("--close-current", type=int, default=150)
    ap.add_argument("--open-current", type=int, default=400)
    ap.add_argument("--profile-vel", type=int, default=None, help="RAM Profile Velocity 덮어쓰기(미지정 시 유지)")
    ap.add_argument("--fire-only", action="store_true", help="240 fps 슬로모션 촬영용 원샷 발사 모드")
    ap.add_argument("--trials", type=int, default=1)
    ap.add_argument("--ns", default=common.DEFAULT_NS)
    ap.add_argument("--out-dir", type=Path, default=Path("records/bench/throw_bench"))
    ap.add_argument("--dry-run", action="store_true", help="DRL 생성·구문 검증만 수행")
    return ap.parse_args()


def main() -> int:
    args = parse_args()
    do_open = bool(args.open_bench)
    if do_open:
        code = common.render_open_bench_drl(
            close_pulse=args.close_pulse,
            open_pulse=args.open_pulse,
            close_current_ma=args.close_current,
            open_current_ma=args.open_current,
            profile_vel=args.profile_vel,
            fire_only=args.fire_only,
        )
        mode_name = "open-bench"
    else:
        code = common.render_read_config_drl()
        mode_name = "read-config"

    if args.dry_run:
        print(f"[dry-run] mode={mode_name} drl_lines={len(code.splitlines())} ast_ok=True")
        print(f"[dry-run] close={args.close_pulse}@{args.close_current}mA open={args.open_pulse}@{args.open_current}mA profile_vel={args.profile_vel} fire_only={args.fire_only}")
        return 0

    import rclpy

    args.out_dir.mkdir(parents=True, exist_ok=True)
    log_path = args.out_dir / f"01_{mode_name}_{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}.jsonl"
    rclpy.init()
    node = rclpy.create_node("throw_bench_gripper")
    try:
        bot = common.DoosanBenchClient(node, args.ns)
        bot.ensure_autonomous_mode()
        trials = max(1, args.trials) if do_open else 1
        with log_path.open("a", encoding="utf-8") as fp:
            for t_idx in range(1, trials + 1):
                res = run_drl_pages(bot, code, timeout_s=30.0)
                record: dict = {
                    "ts": datetime.now(timezone.utc).isoformat(),
                    "mode": mode_name,
                    "trial": t_idx,
                    "events": res["events"],
                    "elapsed_s": res["elapsed_s"],
                    "raw_pages": res["pages"],
                }
                if not do_open:
                    p = res["pages"]
                    if all(k in p for k in (1, 2, 3, 4, 5)):
                        record["config"] = {
                            "model": _u16(p[1][0], p[1][1]),
                            "firmware": p[1][2],
                            "operating_mode": p[1][3],
                            "current_limit_ma": _u16(p[2][0], p[2][1]),
                            "max_accel": _u32_le_words(p[2][2], p[2][3], 0, 0),
                            "vel_limit": _u32_le_words(p[2][4], p[2][5], p[2][6], p[2][7]),
                            "profile_accel": _u32_le_words(p[3][0], p[3][1], p[3][2], p[3][3]),
                            "profile_vel": _u32_le_words(p[3][4], p[3][5], p[3][6], p[3][7]),
                            "torque_enable": p[4][0],
                            "hw_error": p[4][1],
                            "watchdog": p[4][2],
                            "goal_current_ma": _u16(p[4][3], p[4][4]),
                            "tick_100ms_delta": _u16(p[5][0], p[5][1]),
                            "present_pos_pulse": _i32_le_words(p[5][2], p[5][3], p[5][4], p[5][5]),
                            "present_cur_ma": _i16(p[5][6], p[5][7]),
                        }
                        print(json.dumps(record["config"], ensure_ascii=False, indent=2))
                else:
                    summary = summarize_open_speed(res["pages"], args.close_pulse, args.open_pulse)
                    record["summary"] = summary
                    print(f"[trial {t_idx}]", json.dumps(summary, ensure_ascii=False, indent=2))
                fp.write(json.dumps(record, ensure_ascii=False) + "\n")
                fp.flush()
                if t_idx < trials:
                    time.sleep(1.0)
        print(f"저장 완료: {log_path}")
        return 0
    finally:
        node.destroy_node()
        rclpy.shutdown()


if __name__ == "__main__":
    raise SystemExit(main())
