"""DRL code generators and static validation for E0509 + RH-P12-RN(A)."""
from __future__ import annotations

import ast

from sort_motion.core.limits import (
    GRASP_CURRENT_MA,
    OPEN_BOOST_MA,
    OPEN_PULSE,
    READ_TIMEOUT_S,
    validate_waypoints_deg,
)
from sort_motion.core.registers import ResidentRegs, validate_reg_addr

DRL_MODBUS_HELPER = """
def crc16(d):
    c = 0xFFFF
    for b in d:
        c = c ^ b
        for i in range(8):
            if c & 1:
                c = (c >> 1) ^ 0xA001
            else:
                c = c >> 1
    return c

def make_frame(pdu):
    c = crc16(pdu)
    return bytes(pdu + [c & 255, (c >> 8) & 255])

def read_words(addr, count):
    flange_serial_write(make_frame([1, 3, (addr >> 8) & 255, addr & 255, 0, count]))
    res, rx = flange_serial_read(READ_TIMEOUT)
    expected = 5 + 2 * count
    if res != expected or len(rx) != expected:
        return None
    c = crc16(rx[:-2])
    if rx[0] != 1 or rx[1] != 3 or rx[2] != 2 * count or rx[-2] != (c & 255) or rx[-1] != ((c >> 8) & 255):
        return None
    vals = []
    for i in range(count):
        vals.append(rx[3 + i * 2] * 256 + rx[4 + i * 2])
    return vals

def write_checked(pdu):
    flange_serial_write(make_frame(pdu))
    res, rx = flange_serial_read(READ_TIMEOUT)
    if res != 8 or len(rx) != 8:
        return False
    c = crc16(rx[:-2])
    return list(rx[:6]) == pdu[:6] and rx[-2] == (c & 255) and rx[-1] == ((c >> 8) & 255)

def write_current_checked(cur):
    return write_checked([1, 6, 1, 19, (cur >> 8) & 255, cur & 255])

def write_u32_checked(addr, val):
    lo = val & 65535
    hi = (val >> 16) & 65535
    return write_checked([1, 16, (addr >> 8) & 255, addr & 255, 0, 2, 4,
                          (lo >> 8) & 255, lo & 255, (hi >> 8) & 255, hi & 255])

def write_pos_checked(pos):
    return write_u32_checked(282, pos)

def make_pos_frame(pos):
    lo = pos & 65535
    hi = (pos >> 16) & 65535
    return make_frame([1, 16, 1, 26, 0, 2, 4,
                       (lo >> 8) & 255, lo & 255, (hi >> 8) & 255, hi & 255])

def word_bytes(v):
    return [(v >> 8) & 255, v & 255]

def make_atomic_open_frame(cur, mid, pos):
    lo = pos & 65535
    hi = (pos >> 16) & 65535
    words9 = [cur & 65535, mid[0], mid[1], mid[2], mid[3], mid[4], mid[5], lo, hi]
    pdu = [1, 16, 1, 19, 0, 9, 18]
    for w in words9:
        pdu = pdu + word_bytes(w)
    return make_frame(pdu)
"""


def validate_drl_code(code: str, forbid_exit: bool = False) -> str:
    if forbid_exit and "exit(" in code:
        raise ValueError("DRL 코드에 exit( 호출을 포함할 수 없습니다.")
    ast.parse(code)
    return code


def render_gripper_cmd_drl(
    pulse: int,
    current_ma: int,
    wait_s: float = 1.0,
    read_timeout_s: float = READ_TIMEOUT_S,
) -> str:
    """Move RH-P12-RN(A) to pulse at current_ma and return final state in regs 15..22."""
    if not 0 <= int(pulse) <= 1150:
        raise ValueError(f"pulse 범위 오류: {pulse}")
    if not 1 <= int(current_ma) <= 660:
        raise ValueError(f"current_ma 범위 오류: {current_ma}")
    code = f"""# RH-P12-RN(A) single command + readback (registers 15..22).
READ_TIMEOUT = {repr(float(read_timeout_s))}
{DRL_MODBUS_HELPER}
set_output_register_int(15, 0)
flange_serial_open(baudrate=57600, bytesize=DR_EIGHTBITS, parity=DR_PARITY_NONE, stopbits=DR_STOPBITS_ONE)
flange_serial_read(READ_TIMEOUT)
ok = True
status_code = 250
ram0 = read_words(256, 4)
if ram0 is None:
    ok = False
    status_code = 240
elif (ram0[3] & 255) != 0:
    ok = False
    status_code = 245
elif ram0[0] != 1:
    if not write_checked([1, 6, 1, 0, 0, 1]):
        ok = False
        status_code = 240
    else:
        wait(0.22)
if ok:
    if not write_current_checked({int(current_ma)}):
        ok = False
        status_code = 241
if ok:
    wait(0.22)
    if not write_pos_checked({int(pulse)}):
        ok = False
        status_code = 242
if ok:
    wait({repr(float(wait_s))})
    flange_serial_read(0.20)
    st = read_words(287, 5)
    if st is not None:
        set_output_register_int(17, (st[3] >> 8) & 255)
        set_output_register_int(18, st[3] & 255)
        set_output_register_int(19, (st[4] >> 8) & 255)
        set_output_register_int(20, st[4] & 255)
        set_output_register_int(21, (st[0] >> 8) & 255)
        set_output_register_int(22, st[0] & 255)
    else:
        status_code = 244
flange_serial_close()
set_output_register_int(15, status_code)
"""
    assert "exit(" not in code
    return validate_drl_code(code, forbid_exit=True)


def render_whip_throw_drl(
    p_end: list[float],
    vel_dps: list[float],
    acc_dps2: list[float],
    trig_j5_deg: float,
    open_pulse: int = OPEN_PULSE,
    open_current_ma: int = OPEN_BOOST_MA,
    pre_close_pulse: int | None = None,
    pre_close_current_ma: int = GRASP_CURRENT_MA,
    read_timeout_s: float = READ_TIMEOUT_S,
) -> str:
    """Zero-delay 2-loop DRL overhand whip throw without exit calls."""
    validate_waypoints_deg([p_end])
    if not (-120.0 <= float(trig_j5_deg) <= 10.0):
        raise ValueError(f"trig_j5_deg 범위 오류: {trig_j5_deg}")
    if not (1 <= int(open_current_ma) <= 660):
        raise ValueError(f"open_current_ma 범위 오류: {open_current_ma}")

    vel_str = ", ".join(f"{float(v):.1f}" for v in vel_dps)
    acc_str = ", ".join(f"{float(a):.1f}" for a in acc_dps2)
    pos_str = ", ".join(f"{float(v):.3f}" for v in p_end)

    pre_close_block = ""
    if pre_close_pulse is not None:
        pre_close_block = (
            f"if ok:\n"
            f"    if not write_current_checked({int(pre_close_current_ma)}):\n"
            f"        ok = False\n"
            f"        status_code = 241\n"
            f"if ok:\n"
            f"    wait(0.22)\n"
            f"    if not write_pos_checked({int(pre_close_pulse)}):\n"
            f"        ok = False\n"
            f"        status_code = 242\n"
            f"if ok:\n"
            f"    wait(0.90)\n"
        )
    post_open_wait_s = 1.25 if int(open_current_ma) < 450 else 0.80

    code = f"""# WHIP-C45-E5 zero-delay 2-loop throw DRL (registers 15..23, +120 signed J5 offset).
READ_TIMEOUT = {repr(float(read_timeout_s))}
TRIG_J5 = {repr(float(trig_j5_deg))}
{DRL_MODBUS_HELPER}
set_output_register_int(15, 0)
set_output_register_int(16, 0)
set_output_register_int(23, 0)
flange_serial_open(baudrate=57600, bytesize=DR_EIGHTBITS, parity=DR_PARITY_NONE, stopbits=DR_STOPBITS_ONE)
flange_serial_read(READ_TIMEOUT)
ok = True
status_code = 250
ram0 = read_words(256, 4)
if ram0 is None:
    ok = False
    status_code = 240
elif (ram0[3] & 255) != 0:
    ok = False
    status_code = 245
elif ram0[0] != 1:
    if not write_checked([1, 6, 1, 0, 0, 1]):
        ok = False
        status_code = 240
    else:
        wait(0.22)
{pre_close_block}if ok:
    mid_ram = read_words(276, 6)
    if mid_ram is None:
        ok = False
        status_code = 243
if ok:
    open_frame = make_atomic_open_frame({int(open_current_ma)}, mid_ram, {int(open_pulse)})
    fired = 0
    set_output_register_int(15, 10)
    amovej(posj({pos_str}), vel=[{vel_str}], acc=[{acc_str}])
    elapsed = 0.0
    while elapsed < 4.5:
        q = get_current_posj()
        if q[4] >= TRIG_J5:
            flange_serial_write(open_frame)
            fired = 1
            q_enc = int(round(q[4])) + 120
            if q_enc < 0:
                q_enc = 0
            if q_enc > 240:
                q_enc = 240
            set_output_register_int(23, q_enc)
            set_output_register_int(16, 1)
            set_output_register_int(15, 101)
            break
        wait(0.002)
        elapsed = elapsed + 0.002
    settle_t = 0.0
    while settle_t < 5.0:
        if check_motion() == 0 and (elapsed + settle_t) > 0.15:
            break
        wait(0.005)
        settle_t = settle_t + 0.005
    wait({repr(float(post_open_wait_s))})
    flange_serial_read(0.25)
    st = read_words(287, 5)
    if st is not None:
        set_output_register_int(17, (st[3] >> 8) & 255)
        set_output_register_int(18, st[3] & 255)
        set_output_register_int(19, (st[4] >> 8) & 255)
        set_output_register_int(20, st[4] & 255)
        set_output_register_int(21, (st[0] >> 8) & 255)
        set_output_register_int(22, st[0] & 255)
    else:
        status_code = 244
flange_serial_close()
set_output_register_int(15, status_code)
"""
    assert "exit(" not in code
    return validate_drl_code(code, forbid_exit=True)


def render_read_config_drl(read_timeout_s: float = 0.5, page_hold_s: float = 1.0) -> str:
    code = f"""# RH-P12-RN(A) read-only configuration probe (registers 15..23).
READ_TIMEOUT = {repr(float(read_timeout_s))}
PAGE_HOLD = {repr(float(page_hold_s))}
{DRL_MODBUS_HELPER}
def emit_page(marker, payload):
    set_output_register_int(15, 0)
    for i in range(8):
        set_output_register_int(16 + i, payload[i] & 255)
    set_output_register_int(15, marker)
    wait(PAGE_HOLD)

set_output_register_int(15, 0)
flange_serial_open(baudrate=57600, bytesize=DR_EIGHTBITS, parity=DR_PARITY_NONE, stopbits=DR_STOPBITS_ONE)
flange_serial_read(READ_TIMEOUT)
ident = read_words(0, 6)
if ident is None:
    set_output_register_int(15, 240)
    flange_serial_close()
    exit()
emit_page(1, word_bytes(ident[0]) + [ident[3] & 255, (ident[5] >> 8) & 255, 0, 0, 0, 0])

lim = read_words(19, 5)
if lim is None:
    set_output_register_int(15, 241)
    flange_serial_close()
    exit()
emit_page(2, word_bytes(lim[0]) + word_bytes(lim[1]) + word_bytes(lim[3]) + word_bytes(lim[4]))

prof = read_words(278, 4)
if prof is None:
    set_output_register_int(15, 241)
    flange_serial_close()
    exit()
emit_page(3, word_bytes(prof[0]) + word_bytes(prof[1]) + word_bytes(prof[2]) + word_bytes(prof[3]))

ram = read_words(256, 20)
if ram is None:
    set_output_register_int(15, 241)
    flange_serial_close()
    exit()
emit_page(4, [ram[0] & 255, ram[3] & 255, ram[17] & 255] + word_bytes(ram[19]) + [0, 0, 0])

a = read_words(284, 8)
wait(0.1)
b = read_words(284, 8)
if a is None or b is None:
    set_output_register_int(15, 241)
    flange_serial_close()
    exit()
dt_ms = (b[0] - a[0]) & 65535
emit_page(5, word_bytes(dt_ms) + word_bytes(b[6]) + word_bytes(b[7]) + word_bytes(b[3]))

flange_serial_close()
set_output_register_int(15, 250)
"""
    return validate_drl_code(code)


def render_open_bench_drl(
    close_pulse: int = 660,
    open_pulse: int = 0,
    close_current_ma: int = 150,
    open_current_ma: int = 400,
    profile_vel: int | None = None,
    fire_only: bool = False,
    read_timeout_s: float = 0.5,
    page_hold_s: float = 0.35,
) -> str:
    if not 0 <= int(close_pulse) <= 1150 or not 0 <= int(open_pulse) <= 1150:
        raise ValueError("pulse 값은 0..1150 범위여야 합니다.")
    if not 1 <= int(close_current_ma) <= 1984 or not 1 <= int(open_current_ma) <= 1984:
        raise ValueError("전류 값은 1..1984 mA 범위여야 합니다.")
    if profile_vel is not None and not 0 <= int(profile_vel) <= 65535:
        raise ValueError("profile_vel 값은 0..65535 범위여야 합니다.")

    prof_block = ""
    if profile_vel is not None:
        prof_block = (
            f"wait(0.22)\n"
            f"if not write_u32_checked(280, {int(profile_vel)}):\n"
            f"    set_output_register_int(15, 243)\n"
            f"    flange_serial_close()\n"
            f"    exit()\n"
        )

    if fire_only:
        measure_block = f"""
set_output_register_int(15, 100)
wait(0.30)
set_output_register_int(15, 101)
flange_serial_write(make_pos_frame({int(open_pulse)}))
wait(1.50)
st = read_words(284, 8)
if st is None:
    set_output_register_int(15, 244)
    flange_serial_close()
    exit()
emit_page(1, [1, 1] + word_bytes(st[6]) + word_bytes(st[7]) + word_bytes(st[3]))
"""
    else:
        measure_block = f"""
t0 = read_words(284, 1)
if t0 is None:
    set_output_register_int(15, 244)
    flange_serial_close()
    exit()
tick0 = t0[0]
wait(0.22)
set_output_register_int(15, 100)
wait(0.30)
set_output_register_int(15, 101)
flange_serial_write(make_pos_frame({int(open_pulse)}))
samples = []
for k in range(6):
    st = read_words(284, 8)
    if st is not None:
        dt_ms = (st[0] - tick0) & 65535
        samples.append((k + 1, dt_ms, st[6], st[7], st[3]))
for s_idx, dt_ms, pos_lo, pos_hi, cur_w in samples:
    emit_page(s_idx, word_bytes(dt_ms) + word_bytes(pos_lo) + word_bytes(pos_hi) + word_bytes(cur_w))
"""

    code = f"""# RH-P12-RN(A) opening speed bench (registers 15..23). RAM only; no arm motion.
READ_TIMEOUT = {repr(float(read_timeout_s))}
PAGE_HOLD = {repr(float(page_hold_s))}
{DRL_MODBUS_HELPER}
def emit_page(marker, payload):
    set_output_register_int(15, 0)
    for i in range(8):
        set_output_register_int(16 + i, payload[i] & 255)
    set_output_register_int(15, marker)
    wait(PAGE_HOLD)

set_output_register_int(15, 0)
flange_serial_open(baudrate=57600, bytesize=DR_EIGHTBITS, parity=DR_PARITY_NONE, stopbits=DR_STOPBITS_ONE)
flange_serial_read(READ_TIMEOUT)
if not write_current_checked({int(close_current_ma)}):
    set_output_register_int(15, 241)
    flange_serial_close()
    exit()
wait(0.22)
if not write_pos_checked({int(close_pulse)}):
    set_output_register_int(15, 242)
    flange_serial_close()
    exit()
wait(1.50)
if not write_current_checked({int(open_current_ma)}):
    set_output_register_int(15, 242)
    flange_serial_close()
    exit()
{prof_block}{measure_block}
flange_serial_close()
set_output_register_int(15, 250)
"""
    return validate_drl_code(code)


def render_resident_throw_drl(
    spin_s: float = 0.004,
    read_timeout_s: float = 0.3,
    arm_timeout_s: float = 15.0,
    no_readback_on_trigger: bool = True,
    regs: ResidentRegs = ResidentRegs(),
) -> str:
    for name, addr in regs.__dict__.items():
        validate_reg_addr(addr)
        if name.endswith("_hi"):
            validate_reg_addr(addr + 1)
    if not 0.001 <= spin_s <= 0.05:
        raise ValueError("spin_s는 0.001..0.05 s 범위여야 합니다.")

    fire_block = (
        "                flange_serial_write(make_pos_frame(reg7(R_POS_HI)))\n"
        if no_readback_on_trigger
        else "                if not write_pos_checked(reg7(R_POS_HI)):\n                    result = 242\n"
    )

    code = f"""# RH-P12-RN(A) resident loop for dynamic release bench (registers 0..17).
READ_TIMEOUT = {repr(float(read_timeout_s))}
SPIN = {repr(float(spin_s))}
ARM_TIMEOUT = {repr(float(arm_timeout_s))}
R_SEQ = {regs.seq}
R_POS_HI = {regs.pos_hi}
R_CUR_HI = {regs.cur_hi}
R_ARM = {regs.arm}
R_STOP = {regs.stop}
R_ALIVE = {regs.alive}
R_ST_POS_HI = {regs.st_pos_hi}
R_ST_POS_LO = {regs.st_pos_hi + 1}
R_ST_CUR_HI = {regs.st_cur_hi}
R_ST_CUR_LO = {regs.st_cur_hi + 1}
R_ERROR = {regs.error}
R_INIT = {regs.init}
R_MODE = {regs.mode}
R_FIRMWARE = {regs.firmware}
R_DONE_SEQ = {regs.done_seq}
R_CMD_RESULT = {regs.cmd_result}
{DRL_MODBUS_HELPER}
def reg7(hi_addr):
    return (get_output_register_int(hi_addr) & 127) * 128 + (get_output_register_int(hi_addr + 1) & 127)

def publish_state():
    v = read_words(287, 5)
    if v is None:
        return False
    set_output_register_int(R_ST_POS_HI, (v[3] >> 8) & 255)
    set_output_register_int(R_ST_POS_LO, v[3] & 255)
    set_output_register_int(R_ST_CUR_HI, (v[0] >> 8) & 255)
    set_output_register_int(R_ST_CUR_LO, v[0] & 255)
    return True

def init_gripper():
    flange_serial_read(READ_TIMEOUT)
    ident = read_words(0, 6)
    if ident is None:
        return 241
    set_output_register_int(R_MODE, (ident[5] >> 8) & 255)
    set_output_register_int(R_FIRMWARE, ident[3] & 255)
    if ident[0] != 35074:
        return 246
    if (ident[5] >> 8) != 5:
        return 247
    ram = read_words(256, 20)
    if ram is None:
        return 241
    set_output_register_int(R_ERROR, ram[3] & 255)
    if ram[3] & 255:
        return 244
    if ram[0] != 1 and not write_checked([1, 6, 1, 0, 0, 1]):
        return 241
    if not publish_state():
        return 241
    return 1

def run_loop():
    alive = 0
    done_seq = get_output_register_int(R_SEQ) & 127
    set_output_register_int(R_DONE_SEQ, done_seq)
    goal_current = -1
    armed_since = -1.0
    polls = 0
    while (get_output_register_int(R_STOP) & 127) != 1:
        seq = get_output_register_int(R_SEQ) & 127
        if seq != done_seq:
            result = 0
            cur = reg7(R_CUR_HI)
            if cur != goal_current and not (get_output_register_int(R_ARM) & 127):
                if write_current_checked(cur):
                    goal_current = cur
                else:
                    result = 242
            if result == 0:
{fire_block}            done_seq = seq
            set_output_register_int(R_CMD_RESULT, result)
            set_output_register_int(R_DONE_SEQ, done_seq)
            set_output_register_int(R_ARM, 0)
            armed_since = -1.0
        elif (get_output_register_int(R_ARM) & 127) == 1 and (armed_since < 0.0 or armed_since < ARM_TIMEOUT):
            cur = reg7(R_CUR_HI)
            if cur != goal_current:
                if write_current_checked(cur):
                    goal_current = cur
                wait(0.22)
            if armed_since < 0.0:
                armed_since = 0.0
            armed_since = armed_since + SPIN
            wait(SPIN)
            alive = (alive + 1) & 255
            set_output_register_int(R_ALIVE, alive)
        else:
            if publish_state():
                polls = polls + 1
                if polls % 10 == 0:
                    err = read_words(259, 1)
                    if err is not None:
                        set_output_register_int(R_ERROR, err[0] & 255)
                alive = (alive + 1) & 255
                set_output_register_int(R_ALIVE, alive)

set_output_register_int(R_INIT, 0)
set_output_register_int(R_ARM, 0)
set_output_register_int(R_STOP, 0)
set_output_register_int(R_CMD_RESULT, 0)
flange_serial_open(baudrate=57600, bytesize=DR_EIGHTBITS, parity=DR_PARITY_NONE, stopbits=DR_STOPBITS_ONE)
status = init_gripper()
set_output_register_int(R_INIT, status)
if status == 1:
    run_loop()
flange_serial_close()
"""
    return validate_drl_code(code)


def render_single_drl_throw(
    p_mid: list[float],
    p_end: list[float],
    vel_dps: list[float],
    acc_dps2: list[float],
    duration_s: float,
    trigger_joint_idx: int,
    trigger_deg: float,
    trigger_dir: int,
    close_pulse: int = 660,
    open_pulse: int = 0,
    close_current_ma: int = 150,
    open_current_ma: int = 500,
    profile_vel: int | None = None,
    read_timeout_s: float = 0.5,
) -> str:
    validate_waypoints_deg([p_mid, p_end])
    if not 0 <= int(trigger_joint_idx) <= 5:
        raise ValueError("trigger_joint_idx는 0..5여야 합니다.")
    if trigger_dir not in (-1, 1):
        raise ValueError("trigger_dir는 -1 또는 +1이어야 합니다.")

    prof_block = ""
    if profile_vel is not None:
        prof_block = (
            f"wait(0.22)\n"
            f"if not write_u32_checked(280, {int(profile_vel)}):\n"
            f"    set_output_register_int(15, 243)\n"
            f"    flange_serial_close()\n"
            f"    exit()\n"
        )

    if duration_s > 0.0:
        move_stmt = f"amovesj([posj({', '.join(f'{v:.3f}' for v in p_mid)}), posj({', '.join(f'{v:.3f}' for v in p_end)})], time={float(duration_s):.3f})"
    else:
        vel_str = ", ".join(f"{float(v):.2f}" for v in vel_dps)
        acc_str = ", ".join(f"{float(v):.2f}" for v in acc_dps2)
        move_stmt = (
            f"amovesj([posj({', '.join(f'{v:.3f}' for v in p_mid)}), "
            f"posj({', '.join(f'{v:.3f}' for v in p_end)})], vel=[{vel_str}], acc=[{acc_str}])"
        )

    code = f"""# Single-DRL throw bench: amovesj + phase-triggered flange_serial_write (registers 15..23).
READ_TIMEOUT = {repr(float(read_timeout_s))}
TRIG_IDX = {int(trigger_joint_idx)}
TRIG_DEG = {repr(float(trigger_deg))}
TRIG_DIR = {int(trigger_dir)}
{DRL_MODBUS_HELPER}
set_output_register_int(15, 0)
set_output_register_int(16, 0)
flange_serial_open(baudrate=57600, bytesize=DR_EIGHTBITS, parity=DR_PARITY_NONE, stopbits=DR_STOPBITS_ONE)
flange_serial_read(READ_TIMEOUT)
if not write_current_checked({int(close_current_ma)}):
    set_output_register_int(15, 241)
    flange_serial_close()
    exit()
wait(0.22)
if not write_pos_checked({int(close_pulse)}):
    set_output_register_int(15, 242)
    flange_serial_close()
    exit()
wait(0.80)
if not write_current_checked({int(open_current_ma)}):
    set_output_register_int(15, 242)
    flange_serial_close()
    exit()
{prof_block}wait(0.25)
open_frame = make_pos_frame({int(open_pulse)})
fired = 0
set_output_register_int(15, 10)
{move_stmt}
elapsed = 0.0
while elapsed < 6.0:
    q = get_current_posj()
    if fired == 0:
        if (TRIG_DIR > 0 and q[TRIG_IDX] >= TRIG_DEG) or (TRIG_DIR < 0 and q[TRIG_IDX] <= TRIG_DEG):
            flange_serial_write(open_frame)
            fired = 1
            set_output_register_int(16, 1)
            set_output_register_int(15, 101)
    if check_motion() == 0 and elapsed > 0.15:
        break
    wait(0.002)
    elapsed = elapsed + 0.002
wait(0.60)
st = read_words(287, 5)
if st is not None:
    set_output_register_int(17, (st[3] >> 8) & 255)
    set_output_register_int(18, st[3] & 255)
    set_output_register_int(19, (st[4] >> 8) & 255)
    set_output_register_int(20, st[4] & 255)
    set_output_register_int(21, (st[0] >> 8) & 255)
    set_output_register_int(22, st[0] & 255)
flange_serial_close()
set_output_register_int(15, 250)
"""
    return validate_drl_code(code)


def render_palpate_drl(
    target_pulse: int,
    i1_ma: int,
    i2_ma: int,
    *,
    delta_p_cap: int = 260,
    retract_pulse_delta: int = 45,
    palpate_profile_vel: int | None = None,
    final_hold_ma: int | None = None,
    settle_s: float = 0.55,
    retract_wait_s: float = 0.45,
    read_timeout_s: float = READ_TIMEOUT_S,
) -> str:
    """Tabletop 3-point active palpation DRL (p1 -> p2 -> active retract -> p3, regs 15..23)."""
    if not (0 <= int(target_pulse) <= 1150):
        raise ValueError(f"target_pulse 범위 오류: {target_pulse}")
    if not (50 <= int(i1_ma) < int(i2_ma) <= 450):
        raise ValueError(f"전류 범위 오류: i1={i1_ma}, i2={i2_ma} (50 <= i1 < i2 <= 450)")
    if not (10 <= int(delta_p_cap) <= 500):
        raise ValueError(f"delta_p_cap 범위 오류: {delta_p_cap}")
    if not (5 <= int(retract_pulse_delta) <= 200):
        raise ValueError(f"retract_pulse_delta 범위 오류: {retract_pulse_delta}")
    if palpate_profile_vel is not None and not (1 <= int(palpate_profile_vel) <= 65535):
        raise ValueError(f"palpate_profile_vel 범위 오류: {palpate_profile_vel}")
    if final_hold_ma is not None and not (50 <= int(final_hold_ma) <= 450):
        raise ValueError(f"final_hold_ma 범위 오류: {final_hold_ma}")

    set_vel_block = ""
    if palpate_profile_vel is not None:
        set_vel_block = (
            f"if ok:\n"
            f"    if not write_u32_checked(280, {int(palpate_profile_vel)}):\n"
            f"        ok = False\n"
            f"        status_code = 243\n"
        )
    hold_block = ""
    if final_hold_ma is not None:
        hold_block = (
            f"if ok:\n"
            f"    if not write_current_checked({int(final_hold_ma)}):\n"
            f"        status_code = 246\n"
        )
    retract_ma = max(int(i1_ma), 180)
    cur2_thresh = int(round(0.80 * int(i2_ma)))

    code = f"""# RH-P12-RN(A) tabletop 3-point active palpation (registers 15..23).
READ_TIMEOUT = {repr(float(read_timeout_s))}
{DRL_MODBUS_HELPER}
def i16(w):
    v = w & 65535
    if v >= 32768:
        return v - 65536
    return v

set_output_register_int(15, 0)
for ra in range(16, 24):
    set_output_register_int(ra, 0)
flange_serial_open(baudrate=57600, bytesize=DR_EIGHTBITS, parity=DR_PARITY_NONE, stopbits=DR_STOPBITS_ONE)
flange_serial_read(READ_TIMEOUT)
ok = True
status_code = 250
orig_vel = None
mid_ram = None
p1 = 0
p2 = 0
p3 = 0
cur1 = 0
cur2 = 0
p2_sat = 0
retract_ok = 0
vel_restored = 0
cur2_settled = 0

ram0 = read_words(256, 4)
if ram0 is None:
    ok = False
    status_code = 240
elif (ram0[3] & 255) != 0:
    ok = False
    status_code = 245
elif ram0[0] != 1:
    if not write_checked([1, 6, 1, 0, 0, 1]):
        ok = False
        status_code = 240
    else:
        wait(0.22)

if ok:
    pv_words = read_words(280, 2)
    mid_ram = read_words(276, 6)
    if pv_words is None or mid_ram is None:
        ok = False
        status_code = 243
    else:
        orig_vel = (pv_words[0] & 65535) | ((pv_words[1] & 65535) << 16)

{set_vel_block}if ok:
    if not write_current_checked({int(i1_ma)}):
        ok = False
        status_code = 241
if ok:
    wait(0.18)
    if not write_pos_checked({int(target_pulse)}):
        ok = False
        status_code = 242
if ok:
    wait({repr(float(settle_s))})
    st1 = read_words(287, 5)
    if st1 is None:
        ok = False
        status_code = 244
    else:
        cur1 = i16(st1[0])
        p1 = (st1[3] & 65535) | ((st1[4] & 65535) << 16)

if ok:
    p_cap = p1 + {int(delta_p_cap)}
    if p_cap > 1150:
        p_cap = 1150
    if not write_current_checked({int(i2_ma)}):
        ok = False
        status_code = 241
if ok:
    wait(0.18)
    if not write_pos_checked(p_cap):
        ok = False
        status_code = 242
if ok:
    wait({repr(float(settle_s))})
    st2 = read_words(287, 5)
    if st2 is None:
        ok = False
        status_code = 244
    else:
        cur2 = i16(st2[0])
        p2 = (st2[3] & 65535) | ((st2[4] & 65535) << 16)
        if p2 >= p_cap - 2:
            p2_sat = 1
        if abs(cur2) >= {int(cur2_thresh)}:
            cur2_settled = 1

if ok:
    p_ret = p1 - {int(retract_pulse_delta)}
    if p_ret < 0:
        p_ret = 0
    flange_serial_write(make_atomic_open_frame({int(retract_ma)}, mid_ram, p_ret))
    wait({repr(float(retract_wait_s))})
    flange_serial_read(0.15)
    retract_ok = 1
    if not write_current_checked({int(i1_ma)}):
        ok = False
        status_code = 241
if ok:
    wait(0.18)
    if not write_pos_checked({int(target_pulse)}):
        ok = False
        status_code = 242
if ok:
    wait({repr(float(settle_s))})
    st3 = read_words(287, 5)
    if st3 is None:
        ok = False
        status_code = 244
    else:
        p3 = (st3[3] & 65535) | ((st3[4] & 65535) << 16)

if orig_vel is not None:
    if write_u32_checked(280, orig_vel):
        wait(0.05)
        pv_chk = read_words(280, 2)
        if pv_chk is not None:
            got_vel = (pv_chk[0] & 65535) | ((pv_chk[1] & 65535) << 16)
            if got_vel == orig_vel:
                vel_restored = 1
    if vel_restored == 0 and status_code == 250:
        status_code = 243

{hold_block}p1c = p1 & 4095
p2c = p2 & 4095
p3c = p3 & 4095
c2u = cur2 & 65535
flags = (p2_sat & 1) | ((vel_restored & 1) << 1) | ((retract_ok & 1) << 2) | ((cur2_settled & 1) << 3)
set_output_register_int(16, p1c & 255)
set_output_register_int(17, p2c & 255)
set_output_register_int(18, p3c & 255)
set_output_register_int(19, ((p1c >> 8) & 15) | (((p2c >> 8) & 15) << 4))
set_output_register_int(20, ((p3c >> 8) & 15) | ((flags & 15) << 4))
set_output_register_int(21, c2u & 255)
set_output_register_int(22, (c2u >> 8) & 255)
set_output_register_int(23, (cur1 // 4) & 255)
flange_serial_close()
set_output_register_int(15, status_code)
"""
    assert "exit(" not in code
    return validate_drl_code(code, forbid_exit=True)
