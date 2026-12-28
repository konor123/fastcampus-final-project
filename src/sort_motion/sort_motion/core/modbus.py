"""Modbus-RTU CRC16 and PDU frame builders for RH-P12-RN(A)."""
from __future__ import annotations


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
