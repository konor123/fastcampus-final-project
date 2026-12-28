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
