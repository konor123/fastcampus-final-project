"""E0509 + RH-P12-RN(A) 투척 가능성 검증 공통 모듈.

DRCF v2(GF02100300) 실측 규약:
- 출력 정수 레지스터 주소는 0..23만 허용된다.
- get_output_register_int 응답은 (value >> 24) & 0xFF,
  set_output_register_int 요청은 (value & 0x7F) << 24 형식을 사용한다.
- RH-P12-RN(A) 플랜지 RS-485는 Modbus-RTU ID 1, 57600 8N1,
  wire 주소 = 40xxx - 40001(u32는 low word first)을 사용한다.
"""
from __future__ import annotations

import ast
import math
import threading
import time
from dataclasses import dataclass
from typing import Callable

import numpy as np

DEFAULT_NS = "/dsr01"
REG_MAX = 23

E0509_MAX_VEL_DPS = (120.0, 120.0, 150.0, 225.0, 225.0, 225.0)
E0509_DEFAULT_ACC_DPS2 = (240.0, 240.0, 300.0, 450.0, 450.0, 450.0)
E0509_JOINT_LIMITS_DEG = (
    (-350.0, 350.0),
    (-350.0, 350.0),
    (-150.0, 150.0),
    (-350.0, 350.0),
    (-150.0, 150.0),
    (-350.0, 350.0),
)
DEFAULT_TCP_Z_OFFSET_M = 0.1656

# e0509.urdf 조인트 원점·회전 (base_link -> link_6)
_E0509_JOINTS = (
    ((0.0, 0.0, 0.2045), (0.0, 0.0, 0.0)),
    ((0.0, 0.0, 0.0), (0.0, -math.pi / 2.0, -math.pi / 2.0)),
    ((0.373, 0.0, 0.0), (0.0, 0.0, math.pi / 2.0)),
    ((0.0, -0.373, 0.0), (math.pi / 2.0, 0.0, 0.0)),
    ((0.0, 0.0, 0.0), (-math.pi / 2.0, 0.0, 0.0)),
    ((0.0, -0.1725, 0.0), (math.pi / 2.0, 0.0, 0.0)),
)

# RH-P12-RN(A) Modbus-RTU RAM/식별 주소 (wire address = 40xxx - 40001)
RH_ADDR_MODEL = 0
RH_ADDR_FIRMWARE = 3
RH_ADDR_MODE = 5
RH_ADDR_MAX_CURRENT = 19
RH_ADDR_MAX_VEL = 22
RH_ADDR_TORQUE_ENABLE = 256
RH_ADDR_HW_ERROR = 259
RH_ADDR_WATCHDOG = 273
RH_ADDR_GOAL_CURRENT = 275
RH_ADDR_PROFILE_ACCEL = 278
RH_ADDR_PROFILE_VEL = 280
RH_ADDR_GOAL_POS = 282
RH_ADDR_REALTIME_TICK = 284
RH_ADDR_PRESENT_CUR = 287
RH_ADDR_PRESENT_VEL = 288
RH_ADDR_PRESENT_POS = 290

# 상주 DRL 레지스터 맵 (0..17)
@dataclass(frozen=True)
class ResidentRegs:
    seq: int = 0
    pos_hi: int = 1
    cur_hi: int = 3
    arm: int = 5
    stop: int = 6
    alive: int = 7
    st_pos_hi: int = 8
    st_cur_hi: int = 10
    error: int = 12
    init: int = 13
    mode: int = 14
    firmware: int = 15
    done_seq: int = 16
    cmd_result: int = 17


# DRCF 상태 코드
ROBOT_STATE_STANDBY = 1
ROBOT_STATE_MOVING = 2
DRL_STATE_PLAY = 0
DRL_STATE_STOP = 1
DRL_STATE_HOLD = 2
DRL_STATE_LAST = 3
DRL_IDLE_STATES = (DRL_STATE_STOP, DRL_STATE_LAST)

_DRL_MODBUS_HELPER = """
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


# ------------------------------------------------------------ 레지스터·Modbus 헬퍼

def validate_reg_addr(addr: int) -> int:
    if isinstance(addr, bool) or not isinstance(addr, int) or not 0 <= addr <= REG_MAX:
        raise ValueError(f"출력 레지스터 주소는 0..{REG_MAX} 정수여야 합니다: {addr!r}")
    return addr


def encode_reg_byte(value: int) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or not 0 <= value <= 127:
        raise ValueError(f"PC -> DRL 레지스터 값은 0..127 정수여야 합니다: {value!r}")
    return value << 24


def decode_reg_byte(raw_value: int) -> int:
    return (int(raw_value) >> 24) & 0xFF


def crc16_modbus(pdu: list[int] | bytes) -> int:
    crc = 0xFFFF
    for byte in pdu:
        crc ^= int(byte) & 0xFF
        for _ in range(8):
            if crc & 1:
                crc = (crc >> 1) ^ 0xA001
            else:
                crc >>= 1
    return crc


def modbus_frame(pdu: list[int]) -> bytes:
    crc = crc16_modbus(pdu)
    return bytes([b & 0xFF for b in pdu] + [crc & 0xFF, (crc >> 8) & 0xFF])


def pdu_read_holding(addr: int, count: int, unit_id: int = 1) -> list[int]:
    return [unit_id & 0xFF, 3, (addr >> 8) & 0xFF, addr & 0xFF, (count >> 8) & 0xFF, count & 0xFF]


def pdu_write_single(addr: int, value: int, unit_id: int = 1) -> list[int]:
    return [unit_id & 0xFF, 6, (addr >> 8) & 0xFF, addr & 0xFF, (value >> 8) & 0xFF, value & 0xFF]


def pdu_write_u32_le_words(addr: int, value: int, unit_id: int = 1) -> list[int]:
    u = int(value) & 0xFFFFFFFF
    lo = u & 0xFFFF
    hi = (u >> 16) & 0xFFFF
    return [
        unit_id & 0xFF, 16,
        (addr >> 8) & 0xFF, addr & 0xFF,
        0, 2, 4,
        (lo >> 8) & 0xFF, lo & 0xFF,
        (hi >> 8) & 0xFF, hi & 0xFF,
    ]


def validate_drl_code(code: str) -> str:
    ast.parse(code)
    return code


def parse_posj(text: str) -> list[float]:
    parts = [p.strip() for p in text.split(",") if p.strip()]
    if len(parts) != 6:
        raise ValueError(f"posj는 쉼표로 구분된 6개 각도(deg)여야 합니다: {text!r}")
    return [float(p) for p in parts]


def validate_waypoints_deg(waypoints: list[list[float]]) -> None:
    for idx, q in enumerate(waypoints):
        if len(q) != 6:
            raise ValueError(f"경유점 {idx} 길이가 6이 아닙니다: {q}")
        for j, (val, (lo, hi)) in enumerate(zip(q, E0509_JOINT_LIMITS_DEG)):
            if not math.isfinite(val) or not (lo <= val <= hi):
                raise ValueError(
                    f"경유점 {idx} J{j+1}={val:.2f} deg가 허용 범위 [{lo}, {hi}]를 벗어났습니다."
                )


# ------------------------------------------------------------ E0509 기구학·스윙 지표

def _rpy_to_mat(r: float, p: float, y: float) -> np.ndarray:
    cr, sr = math.cos(r), math.sin(r)
    cp, sp = math.cos(p), math.sin(p)
    cy, sy = math.cos(y), math.sin(y)
    rx = np.array([[1.0, 0.0, 0.0], [0.0, cr, -sr], [0.0, sr, cr]])
    ry = np.array([[cp, 0.0, sp], [0.0, 1.0, 0.0], [-sp, 0.0, cp]])
    rz = np.array([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]])
    return rz @ ry @ rx


def _rot_z(q: float) -> np.ndarray:
    c, s = math.cos(q), math.sin(q)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


def fk_e0509(q_deg: list[float] | np.ndarray, tcp_z_offset_m: float = DEFAULT_TCP_Z_OFFSET_M) -> tuple[np.ndarray, np.ndarray]:
    if len(q_deg) != 6:
        raise ValueError(f"q_deg 길이가 6이 아닙니다: {len(q_deg)}")
    t_mat = np.eye(4, dtype=float)
    for (xyz, rpy), qd in zip(_E0509_JOINTS, q_deg):
        tf = np.eye(4, dtype=float)
        tf[:3, :3] = _rpy_to_mat(*rpy)
        tf[:3, 3] = xyz
        t_mat = t_mat @ tf
        tq = np.eye(4, dtype=float)
        tq[:3, :3] = _rot_z(math.radians(float(qd)))
        t_mat = t_mat @ tq
    if tcp_z_offset_m:
        tt = np.eye(4, dtype=float)
        tt[2, 3] = float(tcp_z_offset_m)
        t_mat = t_mat @ tt
    return t_mat[:3, 3].copy(), t_mat[:3, :3].copy()


def build_swing_waypoints(
    center_posj: list[float],
    swing_mode: str,
    sweep_deg: float,
) -> tuple[list[float], list[float], list[float], int, int]:
    if len(center_posj) != 6:
        raise ValueError("center_posj는 6개 관절 각도(deg)여야 합니다.")
    s = float(sweep_deg)
    if not math.isfinite(s) or abs(s) < 1.0:
        raise ValueError(f"sweep_deg 크기는 1 deg 이상이어야 합니다: {sweep_deg}")

    p_mid = [float(v) for v in center_posj]
    p_start = list(p_mid)
    p_end = list(p_mid)

    if swing_mode == "j1":
        p_start[0] -= s
        p_end[0] += s
        primary_joint_idx = 0
        trigger_dir = 1 if s > 0 else -1
    elif swing_mode == "whip":
        p_start[1] -= 0.6 * s
        p_end[1] += 0.6 * s
        p_start[2] += 0.8 * s
        p_end[2] -= 0.8 * s
        p_start[4] += 1.0 * s
        p_end[4] -= 1.0 * s
        primary_joint_idx = 4
        trigger_dir = -1 if s > 0 else 1
    else:
        raise ValueError(f"지원하지 않는 swing_mode: {swing_mode!r}")

    validate_waypoints_deg([p_start, p_mid, p_end])
    return p_start, p_mid, p_end, primary_joint_idx, trigger_dir


def compute_swing_metrics(
    times_s: list[float],
    posj_deg_list: list[list[float]],
    t_cmd_s: float | None = None,
    tcp_z_offset_m: float = DEFAULT_TCP_Z_OFFSET_M,
    onset_deg: float = 0.02,
) -> dict:
    if len(times_s) < 3 or len(times_s) != len(posj_deg_list):
        raise ValueError("최소 3개 이상의 동일한 길이 시계열이 필요합니다.")

    t = np.asarray(times_s, dtype=float)
    q = np.asarray(posj_deg_list, dtype=float)
    if np.any(np.diff(t) <= 0.0):
        raise ValueError("times_s는 엄격히 단조 증가해야 합니다.")

    # 기준 자세: 명령 전 구간 평균 또는 첫 표본
    q_ref = q[0]
    t_onset_s: float | None = None
    for idx in range(len(t)):
        if t_cmd_s is not None and t[idx] < t_cmd_s:
            continue
        if np.max(np.abs(q[idx] - q_ref)) >= onset_deg:
            t_onset_s = float(t[idx] - (t_cmd_s if t_cmd_s is not None else t[0]))
            break

    pos = np.array([fk_e0509(row, tcp_z_offset_m)[0] for row in q], dtype=float)
    dq_dt = np.gradient(q, t, axis=0)
    d2q_dt2 = np.gradient(dq_dt, t, axis=0)
    vel = np.gradient(pos, t, axis=0)
    speed = np.linalg.norm(vel, axis=1)
    acc = np.gradient(vel, t, axis=0)
    acc_mag = np.linalg.norm(acc, axis=1)

    peak_idx = int(np.argmax(speed))
    seg_len = np.linalg.norm(np.diff(pos, axis=0), axis=1)
    total_arc = float(np.sum(seg_len))
    decel_arc = float(np.sum(seg_len[peak_idx:])) if peak_idx < len(seg_len) else 0.0

    return {
        "samples": int(len(t)),
        "duration_s": float(t[-1] - t[0]),
        "t_onset_s": t_onset_s,
        "joint_vel_peak_dps": [float(v) for v in np.max(np.abs(dq_dt), axis=0)],
        "joint_acc_peak_dps2": [float(v) for v in np.max(np.abs(d2q_dt2), axis=0)],
        "v_tcp_peak_mps": float(speed[peak_idx]),
        "v_tcp_peak_t_s": float(t[peak_idx]),
        "v_tcp_peak_vec_mps": [float(v) for v in vel[peak_idx]],
        "pos_at_peak_m": [float(v) for v in pos[peak_idx]],
        "a_tcp_peak_mps2": float(np.max(acc_mag)),
        "total_arc_m": total_arc,
        "decel_arc_m": decel_arc,
    }


def interpolate_speed_at_time(
    times_s: list[float],
    posj_deg_list: list[list[float]],
    query_t_s: float,
    tcp_z_offset_m: float = DEFAULT_TCP_Z_OFFSET_M,
) -> dict | None:
    if len(times_s) < 3 or query_t_s < times_s[0] or query_t_s > times_s[-1]:
        return None
    t = np.asarray(times_s, dtype=float)
    q = np.asarray(posj_deg_list, dtype=float)
    pos = np.array([fk_e0509(row, tcp_z_offset_m)[0] for row in q], dtype=float)
    vel = np.gradient(pos, t, axis=0)
    speed = np.linalg.norm(vel, axis=1)
    idx = int(np.argmin(np.abs(t - query_t_s)))
    return {
        "sample_t_s": float(t[idx]),
        "dt_s": float(t[idx] - query_t_s),
        "pos_m": [float(v) for v in pos[idx]],
        "posj_deg": [float(v) for v in q[idx]],
        "v_tcp_mps": float(speed[idx]),
        "vel_vec_mps": [float(v) for v in vel[idx]],
    }


# ------------------------------------------------------------ DRL 생성기 (0..23 레지스터 전용)

def render_read_config_drl(read_timeout_s: float = 0.5, page_hold_s: float = 1.0) -> str:
    code = f"""# RH-P12-RN(A) read-only configuration probe (registers 15..23).
READ_TIMEOUT = {repr(float(read_timeout_s))}
PAGE_HOLD = {repr(float(page_hold_s))}
{_DRL_MODBUS_HELPER}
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
{_DRL_MODBUS_HELPER}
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
{_DRL_MODBUS_HELPER}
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
{_DRL_MODBUS_HELPER}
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


# ------------------------------------------------------------ ROS 2 지연 로딩 클라이언트

class JointStateRecorder:
    """`/dsr01/joint_states` 100 Hz 시계열을 메모리 버퍼에 기록한다."""

    def __init__(self, node, ns: str = DEFAULT_NS):
        from sensor_msgs.msg import JointState

        self._lock = threading.Lock()
        self._recording = False
        self._times: list[float] = []
        self._posj: list[list[float]] = []
        self._latest_q: list[float] | None = None
        self._sub = node.create_subscription(JointState, f"{ns.rstrip('/')}/joint_states", self._cb, 50)

    def _cb(self, msg) -> None:
        if len(msg.position) < 6:
            return
        name_to_val = {n: math.degrees(float(p)) for n, p in zip(msg.name, msg.position)}
        ordered = []
        for idx in range(1, 7):
            key = f"joint_{idx}"
            if key in name_to_val:
                ordered.append(name_to_val[key])
        if len(ordered) != 6:
            ordered = [math.degrees(float(p)) for p in msg.position[:6]]
        now = time.monotonic()
        with self._lock:
            self._latest_q = ordered
            if self._recording:
                self._times.append(now)
                self._posj.append(ordered)

    def start(self) -> None:
        with self._lock:
            self._times = []
            self._posj = []
            self._recording = True

    def stop(self) -> tuple[list[float], list[list[float]]]:
        with self._lock:
            self._recording = False
            return list(self._times), [list(row) for row in self._posj]

    def latest_posj(self) -> list[float] | None:
        with self._lock:
            return None if self._latest_q is None else list(self._latest_q)

    def snapshot(self) -> tuple[list[float], list[list[float]]]:
        with self._lock:
            return list(self._times), [list(row) for row in self._posj]


class DoosanBenchClient:
    """`doosan-robot2` `dade65d` 서비스 래퍼 (DRCF v2)."""

    def __init__(self, node, ns: str = DEFAULT_NS):
        self.node = node
        self.ns = ns.rstrip("/")
        self._clients: dict[tuple, object] = {}

    def call(self, srv_type, suffix: str, timeout_s: float = 5.0, **fields):
        import rclpy

        full = f"{self.ns}/{suffix.lstrip('/')}"
        key = (srv_type, full)
        cli = self._clients.get(key)
        if cli is None:
            cli = self.node.create_client(srv_type, full)
            self._clients[key] = cli
        if not cli.wait_for_service(timeout_sec=min(timeout_s, 5.0)):
            raise RuntimeError(f"서비스 대기 시간 초과: {full}")
        fut = cli.call_async(srv_type.Request(**fields))
        rclpy.spin_until_future_complete(self.node, fut, timeout_sec=timeout_s)
        if not fut.done() or fut.result() is None:
            raise RuntimeError(f"서비스 응답 시간 초과: {full}")
        return fut.result()

    def get_status(self) -> dict:
        from dsr_msgs2.srv import GetDrlState, GetLastAlarm, GetRobotMode, GetRobotState

        rs = self.call(GetRobotState, "system/get_robot_state").robot_state
        rm = self.call(GetRobotMode, "system/get_robot_mode").robot_mode
        ds = self.call(GetDrlState, "drl/get_drl_state").drl_state
        alm = self.call(GetLastAlarm, "system/get_last_alarm").log_alarm
        return {
            "robot_state": int(rs),
            "robot_mode": int(rm),
            "drl_state": int(ds),
            "alarm_level": int(alm.level),
            "alarm_group": int(alm.group),
            "alarm_index": int(alm.index),
        }

    def ensure_autonomous_mode(self) -> None:
        from dsr_msgs2.srv import SetRobotMode

        st = self.get_status()
        if st["robot_mode"] != 1:
            res = self.call(SetRobotMode, "system/set_robot_mode", robot_mode=1)
            if not res.success:
                raise RuntimeError("AUTONOMOUS 모드 전환 실패")

    def get_current_posj(self) -> list[float]:
        from dsr_msgs2.srv import GetCurrentPosj

        res = self.call(GetCurrentPosj, "aux_control/get_current_posj")
        return [float(v) for v in res.pos[:6]]

    def get_current_posx(self) -> list[float]:
        from dsr_msgs2.srv import GetCurrentPosx

        res = self.call(GetCurrentPosx, "aux_control/get_current_posx", ref=0)
        return [float(v) for v in res.task_pos_info[0].data[:6]]

    def move_joint(self, posj_deg: list[float], vel_dps: float = 20.0, acc_dps2: float = 40.0, sync_type: int = 0) -> bool:
        from dsr_msgs2.srv import MoveJoint

        validate_waypoints_deg([posj_deg])
        res = self.call(
            MoveJoint, "motion/move_joint", timeout_s=60.0,
            pos=[float(v) for v in posj_deg],
            vel=float(vel_dps), acc=float(acc_dps2),
            time=0.0, radius=0.0, mode=0, blend_type=0, sync_type=int(sync_type),
        )
        return bool(res.success)

    def move_spline_joint(
        self,
        waypoints_deg: list[list[float]],
        vel_dps: list[float],
        acc_dps2: list[float],
        duration_s: float = 0.0,
        sync_type: int = 1,
    ) -> bool:
        from dsr_msgs2.srv import MoveSplineJoint
        from std_msgs.msg import Float64MultiArray

        validate_waypoints_deg(waypoints_deg)
        arr = [Float64MultiArray(data=[float(v) for v in wp]) for wp in waypoints_deg]
        res = self.call(
            MoveSplineJoint, "motion/move_spline_joint", timeout_s=60.0,
            pos=arr, pos_cnt=int(len(arr)),
            vel=[float(v) for v in vel_dps],
            acc=[float(v) for v in acc_dps2],
            time=float(duration_s), mode=0, sync_type=int(sync_type),
        )
        return bool(res.success)

    def move_stop(self, stop_mode: int = 1) -> bool:
        from dsr_msgs2.srv import MoveStop

        return bool(self.call(MoveStop, "motion/move_stop", stop_mode=int(stop_mode)).success)

    def read_reg_byte(self, address: int) -> int:
        from dsr_msgs2.srv import GetOutputRegisterInt

        validate_reg_addr(address)
        res = self.call(GetOutputRegisterInt, "plc/get_output_register_int", address=int(address), timeout_ms=1000)
        if not res.success:
            raise RuntimeError(f"get_output_register_int({address}) 실패")
        return decode_reg_byte(res.value)

    def write_reg_byte(self, address: int, value: int) -> bool:
        from dsr_msgs2.srv import SetOutputRegisterInt

        validate_reg_addr(address)
        res = self.call(
            SetOutputRegisterInt, "plc/set_output_register_int",
            address=int(address), value=encode_reg_byte(int(value)),
        )
        return bool(res.success)

    def drl_start(self, code: str) -> bool:
        from dsr_msgs2.srv import DrlStart

        res = self.call(DrlStart, "drl/drl_start", timeout_s=10.0, robot_system=0, code=code)
        return bool(res.success)

    def drl_stop(self, stop_mode: int = 1) -> bool:
        from dsr_msgs2.srv import DrlStop

        return bool(self.call(DrlStop, "drl/drl_stop", timeout_s=5.0, stop_mode=int(stop_mode)).success)

    def get_drl_state(self) -> int:
        from dsr_msgs2.srv import GetDrlState

        return int(self.call(GetDrlState, "drl/get_drl_state").drl_state)


def wait_settled(
    recorder: JointStateRecorder,
    target_posj: list[float],
    spin_fn: Callable[[float], None],
    tol_deg: float = 0.5,
    hold_s: float = 0.25,
    timeout_s: float = 8.0,
) -> bool:
    deadline = time.monotonic() + timeout_s
    prev_q: list[float] | None = None
    stable_since: float | None = None
    while time.monotonic() < deadline:
        spin_fn(0.02)
        q = recorder.latest_posj()
        if q is None:
            continue
        err = max(abs(a - b) for a, b in zip(q, target_posj))
        dq = 0.0 if prev_q is None else max(abs(a - b) for a, b in zip(q, prev_q))
        prev_q = q
        if err <= tol_deg and dq <= 0.05:
            if stable_since is None:
                stable_since = time.monotonic()
            elif time.monotonic() - stable_since >= hold_s:
                return True
        else:
            stable_since = None
    return False
