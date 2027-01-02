"""DRCF v2 output register encoding (0..23) and RH-P12-RN(A) register map."""
from __future__ import annotations

from dataclasses import dataclass

from sort_motion.core.limits import REG_MAX

# RH-P12-RN(A) Modbus-RTU RAM/ID addresses (wire address = 40xxx - 40001)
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

# DRCF state codes
ROBOT_STATE_STANDBY = 1
ROBOT_STATE_MOVING = 2
DRL_STATE_PLAY = 0
DRL_STATE_STOP = 1
DRL_STATE_HOLD = 2
DRL_STATE_LAST = 3
DRL_IDLE_STATES = (DRL_STATE_STOP, DRL_STATE_LAST)

MARKER_OK = 250
GRIPPER_DONE_MARKERS = (240, 241, 242, 244, 245, 250)
THROW_DONE_MARKERS = (240, 241, 242, 243, 244, 245, 246, 250)
PALPATE_DONE_MARKERS = (240, 241, 242, 243, 244, 245, 246, 250)
NORMAL_DRL_STOP_ALARM = (1, 1, 2007)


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


def decode_i16(word: int) -> int:
    w = int(word) & 0xFFFF
    return w - 0x10000 if w >= 0x8000 else w


def encode_palpate_registers(
    p1: int,
    p2: int,
    p3: int,
    cur2_ma: int,
    cur1_ma: int = 0,
    *,
    p2_saturated: bool = False,
    vel_restored: bool = True,
    retract_ok: bool = True,
    cur2_settled: bool = True,
) -> dict[int, int]:
    """Pack 3-point palpation results losslessly into DRCF output registers 16..23."""
    for name, val in (("p1", p1), ("p2", p2), ("p3", p3)):
        if not (0 <= int(val) <= 4095):
            raise ValueError(f"{name} out of 12-bit range [0, 4095]: {val}")
    if not (-32768 <= int(cur2_ma) <= 32767):
        raise ValueError(f"cur2_ma out of int16 range: {cur2_ma}")

    p1c, p2c, p3c = int(p1) & 0xFFF, int(p2) & 0xFFF, int(p3) & 0xFFF
    c2u = int(cur2_ma) & 0xFFFF
    flags = (
        (1 if p2_saturated else 0)
        | ((1 if vel_restored else 0) << 1)
        | ((1 if retract_ok else 0) << 2)
        | ((1 if cur2_settled else 0) << 3)
    )
    return {
        16: p1c & 0xFF,
        17: p2c & 0xFF,
        18: p3c & 0xFF,
        19: ((p1c >> 8) & 0x0F) | (((p2c >> 8) & 0x0F) << 4),
        20: ((p3c >> 8) & 0x0F) | ((flags & 0x0F) << 4),
        21: c2u & 0xFF,
        22: (c2u >> 8) & 0xFF,
        23: (int(cur1_ma) // 4) & 0xFF,
    }


def decode_palpate_registers(regs: dict[int, int]) -> dict[str, int | bool]:
    """Decode DRCF output registers 16..23 back into 3-point palpation readings and flags."""
    r16 = int(regs[16]) & 0xFF
    r17 = int(regs[17]) & 0xFF
    r18 = int(regs[18]) & 0xFF
    r19 = int(regs[19]) & 0xFF
    r20 = int(regs[20]) & 0xFF
    r21 = int(regs[21]) & 0xFF
    r22 = int(regs[22]) & 0xFF
    r23 = int(regs[23]) & 0xFF

    p1 = r16 | ((r19 & 0x0F) << 8)
    p2 = r17 | (((r19 >> 4) & 0x0F) << 8)
    p3 = r18 | ((r20 & 0x0F) << 8)
    flags = (r20 >> 4) & 0x0F
    cur2_ma = decode_i16(r21 | (r22 << 8))
    cur1_byte = r23 - 256 if r23 >= 128 else r23

    return {
        "p1": p1,
        "p2": p2,
        "p3": p3,
        "cur2_ma": cur2_ma,
        "cur1_ma_approx": cur1_byte * 4,
        "p2_saturated": bool(flags & 0x01),
        "vel_restored": bool(flags & 0x02),
        "retract_ok": bool(flags & 0x04),
        "cur2_settled": bool(flags & 0x08),
    }
