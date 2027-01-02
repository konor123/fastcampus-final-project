"""DRL gripper and whip-swing execution helpers over DoosanBenchClient."""
from __future__ import annotations

import time
from typing import Any

from sort_motion.adapters.doosan_ros import (
    DoosanBenchClient,
    JointStateRecorder,
    assert_normal_drl_stop,
    read_u16,
    wait_drl_idle,
    wait_settled,
)
from sort_motion.core.drl import render_gripper_cmd_drl, render_whip_throw_drl
from sort_motion.core.limits import (
    DEFAULT_TCP_Z_OFFSET_M,
    GRASP_CURRENT_MA,
    OPEN_BOOST_MA,
    OPEN_PULSE,
)
from sort_motion.core.refine import analyze_whip_csv_run
from sort_motion.core.registers import (
    GRIPPER_DONE_MARKERS,
    MARKER_OK,
    THROW_DONE_MARKERS,
    decode_i16,
)


def run_gripper_drl(
    bot: DoosanBenchClient,
    pulse: int,
    current_ma: int,
    wait_s: float = 1.5,
    context: str = "gripper",
) -> dict[str, Any]:
    bot.write_reg_byte(15, 0)
    for addr in range(17, 23):
        bot.write_reg_byte(addr, 0)
    time.sleep(0.05)
    code = render_gripper_cmd_drl(pulse, current_ma, wait_s=wait_s)
    if not bot.drl_start(code):
        raise RuntimeError(f"{context}: drl_start 실패")
    deadline = time.monotonic() + 15.0
    marker = 0
    while time.monotonic() < deadline:
        marker = bot.read_reg_byte(15)
        if marker in GRIPPER_DONE_MARKERS:
            break
        time.sleep(0.05)
    if marker not in GRIPPER_DONE_MARKERS:
        raise RuntimeError(f"{context}: 그리퍼 DRL 완료 대기 시간 초과 (marker={marker})")
    ds = wait_drl_idle(bot, timeout_s=8.0)
    st = assert_normal_drl_stop(bot, context)
    pos_pulse = read_u16(bot, 17) | (read_u16(bot, 19) << 16)
    cur_ma = decode_i16(read_u16(bot, 21))
    if marker != MARKER_OK:
        raise RuntimeError(f"{context}: 그리퍼 DRL 오류 마커 {marker}")
    return {
        "marker": marker,
        "pos_pulse": int(pos_pulse),
        "cur_ma": int(cur_ma),
        "drl_state_after": ds,
        "status_after": st,
    }


def run_whip_swing_drl(
    bot: DoosanBenchClient,
    rec: JointStateRecorder,
    node,
    rclpy,
    plan: dict[str, Any],
    pre_close_pulse: int | None,
    label: str,
    grasp_current_ma: int = GRASP_CURRENT_MA,
    open_current_ma: int = OPEN_BOOST_MA,
) -> dict[str, Any]:
    wps = plan["waypoints"]
    code = render_whip_throw_drl(
        p_end=wps["p_end"],
        vel_dps=plan["vel_dps"],
        acc_dps2=plan["acc_dps2"],
        trig_j5_deg=plan["trig_j5_deg"],
        open_pulse=OPEN_PULSE,
        open_current_ma=int(open_current_ma),
        pre_close_pulse=pre_close_pulse,
        pre_close_current_ma=int(grasp_current_ma),
        open_delay_s=plan.get("open_delay_s"),
    )
    bot.write_reg_byte(15, 0)
    bot.write_reg_byte(16, 0)
    bot.write_reg_byte(23, 0)
    time.sleep(0.05)
    rec.start()
    t_cmd = time.monotonic()
    if not bot.drl_start(code):
        rec.stop()
        raise RuntimeError(f"{label}: drl_start 실패")
    marker = 0
    fired = 0
    q_fire_j5_drl = None
    marker_times_s: dict[str, float] = {}
    deadline = time.monotonic() + 18.0
    while time.monotonic() < deadline:
        rclpy.spin_once(node, timeout_sec=0.01)
        m = bot.read_reg_byte(15)
        if m != marker:
            marker = m
            # first sight only: one bad register read must not replace the real time
            marker_times_s.setdefault(str(m), round(time.monotonic() - t_cmd, 4))
        if marker in THROW_DONE_MARKERS:
            break
    if marker not in THROW_DONE_MARKERS:
        rec.stop()
        raise RuntimeError(f"{label}: 스윙 DRL 완료 대기 시간 초과 (marker={marker})")
    ds = wait_drl_idle(bot, timeout_s=8.0)
    wait_settled(rec, wps["p_end"], lambda s: rclpy.spin_once(node, timeout_sec=s), timeout_s=5.0)
    times, posj = rec.stop()
    st_after = assert_normal_drl_stop(bot, label)

    fired = bot.read_reg_byte(16)
    q_enc = bot.read_reg_byte(23)
    if fired == 1:
        q_fire_j5_drl = int(q_enc) - 120
    final_pos_pulse = read_u16(bot, 17) | (read_u16(bot, 19) << 16)
    final_cur_ma = decode_i16(read_u16(bot, 21))
    times_rel = [float(t - t_cmd) for t in times]

    ana = analyze_whip_csv_run(
        times_rel,
        posj,
        float(plan["trig_j5_deg"]),
        q_fire_j5_drl,
        tcp_z_offset_m=float(plan.get("com_z_offset_m", DEFAULT_TCP_Z_OFFSET_M)),
    )
    return {
        "label": label,
        "marker": marker,
        "fired": int(fired),
        "q_fire_j5_drl": q_fire_j5_drl,
        "final_pos_pulse": int(final_pos_pulse),
        "final_cur_ma": int(final_cur_ma),
        "drl_state_after": ds,
        "status_after": st_after,
        "T_move_s": round(ana["T_move_s"], 4),
        "v_flange_peak_mps": round(ana["v_flange_peak_mps"], 3),
        "v_tcp_peak_mps": round(ana["v_tcp_peak_mps"], 3),
        "dt_j5_cmd_s": None if ana["dt_j5_cmd_s"] is None else round(ana["dt_j5_cmd_s"], 4),
        "dt_j5_drl_s": None if ana["dt_j5_drl_s"] is None else round(ana["dt_j5_drl_s"], 4),
        "drl_lag_s": round(ana["drl_lag_s"], 4),
        "marker_times_s": marker_times_s,
        "times_rel": times_rel,
        "posj": posj,
    }
