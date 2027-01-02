"""How fast do the fingers let go of a squeezed bottle? Arm standing still, bottle lying on the table.

Used by `bottle_throw.py open-test`. The opening command is the same frame the throw sends.
"""
from __future__ import annotations

import time

from sort_motion.adapters.doosan_ros import assert_normal_drl_stop, wait_drl_idle
from sort_motion.core.drl import DRL_MODBUS_HELPER, validate_drl_code
from sort_motion.core.registers import decode_i16

SAMPLES = 14  # one read takes about 0.115 s, so repeats start reading at shifted times (first_read_s)
FULL_OPEN_MM, FULL_PULSE = 106.0, 1150.0


def gap_mm(pulse: float) -> float:
    return FULL_OPEN_MM * (1.0 - pulse / FULL_PULSE)


def render_open_sampling_drl(open_ma: int, samples: int = SAMPLES, page_hold_s: float = 0.2, first_read_s: float = 0.0,
                             hold_pulse: int | None = None) -> str:
    """Move the closing target to hold_pulse (if given), then open fully at open_ma and report gripper tick (ms), finger position and current of each read (registers 15..21)."""
    if not 150 <= int(open_ma) <= 660:
        raise ValueError(f"open_ma 범위 오류: {open_ma}")
    hold = ""
    if hold_pulse is not None:
        if not 0 <= int(hold_pulse) <= 700:
            raise ValueError(f"hold_pulse 범위 오류: {hold_pulse}")
        hold = f"if not write_pos_checked({int(hold_pulse)}):\n    status_code = 242\nwait(0.5)\n"
    return validate_drl_code(f"""# RH-P12-RN(A) opening curve. No arm motion.
READ_TIMEOUT = 0.5
{DRL_MODBUS_HELPER}
set_output_register_int(15, 0)
flange_serial_open(baudrate=57600, bytesize=DR_EIGHTBITS, parity=DR_PARITY_NONE, stopbits=DR_STOPBITS_ONE)
flange_serial_read(READ_TIMEOUT)
status_code = 250
rows = []
{hold}mid_ram = read_words(276, 6)
if status_code != 250:
    pass
elif mid_ram is None:
    status_code = 243
else:
    # The controller needs about 0.7 s to check one reply, so build the frames first and only store the replies.
    ask = make_frame([1, 3, 1, 28, 0, 8])
    open_frame = make_atomic_open_frame({int(open_ma)}, mid_ram, 0)
    flange_serial_write(ask)
    wait(0.05)
    res, rx = flange_serial_read()
    rows.append(rx)
    # Without waiting for the answer the next write replaces the opening command and the fingers stay shut.
    flange_serial_write(open_frame)
    wait(0.05)
    flange_serial_read()
    wait({float(first_read_s)!r})
    # Asking once ahead halves the time per read: each read then returns the answer to the question before.
    flange_serial_write(ask)
    wait(0.02)
    flange_serial_read(0.01)
    for k in range({int(samples)}):
        flange_serial_write(ask)
        wait(0.05)
        res, rx = flange_serial_read()
        rows.append(rx)
flange_serial_close()
n = 0
for rx in rows:
    n = n + 1
    rx = rx[-21:]
    if len(rx) == 21 and rx[0] == 1 and rx[1] == 3:
        vals = [rx[3], rx[4], rx[15], rx[16], rx[9], rx[10]]
        set_output_register_int(15, 0)
        for i in range(6):
            set_output_register_int(16 + i, vals[i])
        set_output_register_int(15, n)
        wait({float(page_hold_s)!r})
set_output_register_int(15, status_code)
""", forbid_exit=True)


def run_open_sampling(bot, open_ma: int, first_read_s: float = 0.0, hold_pulse: int | None = None,
                      timeout_s: float = 30.0) -> list[dict]:
    bot.write_reg_byte(15, 0)
    time.sleep(0.05)
    if not bot.drl_start(render_open_sampling_drl(open_ma, first_read_s=first_read_s, hold_pulse=hold_pulse)):
        raise RuntimeError("open-test: drl_start 실패")
    pages: dict[int, list[int]] = {}
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        m = bot.read_reg_byte(15)
        if 1 <= m <= SAMPLES + 1 and m not in pages:
            p = [bot.read_reg_byte(a) for a in range(16, 22)]
            if bot.read_reg_byte(15) == m:
                pages[m] = p
        elif m == 250:
            break
        elif m >= 240:
            raise RuntimeError(f"open-test: 그리퍼 통신 오류 {m}")
        time.sleep(0.02)
    else:
        raise RuntimeError("open-test: 제한시간 초과")
    wait_drl_idle(bot, timeout_s=8.0)
    assert_normal_drl_stop(bot, "open-test")
    if 1 not in pages:
        raise RuntimeError("open-test: 첫 기록을 읽지 못했습니다.")
    t0 = pages[1][0] * 256 + pages[1][1]
    return [
        {"t_ms": (p[0] * 256 + p[1] - t0) & 32767,  # the gripper's clock wraps at 32768
         "pulse": decode_i16(p[2] * 256 + p[3]), "cur_ma": decode_i16(p[4] * 256 + p[5])}
        for _, p in sorted(pages.items())
    ]


def time_to_gap(rows: list[dict], mm: float) -> float | None:
    """ms after the last read before the command until the fingers are mm apart."""
    for a, b in zip(rows, rows[1:]):
        ga, gb = gap_mm(a["pulse"]), gap_mm(b["pulse"])
        if ga < mm <= gb:
            return round(a["t_ms"] + (mm - ga) / (gb - ga) * (b["t_ms"] - a["t_ms"]), 1)
    return None


def make_gripper(real, currents: list[int], tests: list[dict], save, sample=run_open_sampling):
    """Stand-in for the workflow's gripper call: at the grasp it only closes and opens, and the bottle is never lifted."""
    def gripper(bot, pulse, ma, **kw):
        ctx = kw.get("context")
        if ctx in ("lift_hold_check", "lift_settle_check"):  # the fingers are open and empty: leave them so
            return {"marker": 250, "pos_pulse": 0, "cur_ma": 0}
        if ctx != "grasp":
            return real(bot, pulse, ma, **kw)
        for open_ma in currents:
            g = real(bot, pulse, ma, **kw)
            if not 150 <= g["pos_pulse"] <= 620:
                print(f"병이 잡히지 않아 멈춥니다 (그리퍼 값 {g['pos_pulse']})", flush=True)
                break
            rows = sample(bot, open_ma, 0.023 * (sum(t["open_ma"] == open_ma for t in tests) % 5))
            tests.append({"open_ma": open_ma, "grasp_ma": ma, "grasp_pulse": g["pos_pulse"], "rows": rows})
            save()
            print(f"{len(tests)}/{len(currents)}: 여는 힘 {open_ma} mA, 쥔 폭 {gap_mm(g['pos_pulse']):.1f} mm, "
                  f"82 mm까지 {time_to_gap(rows, 82.0)} ms, 끝 {gap_mm(rows[-1]['pulse']):.1f} mm", flush=True)
        real(bot, 0, 400, wait_s=1.0, context="open_test_end")
        return {"marker": 250, "pos_pulse": 0, "cur_ma": 0}

    return gripper
