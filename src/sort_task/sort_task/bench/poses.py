"""Predefined scan and verification poses for the tabletop throw bench."""
from __future__ import annotations

SCAN_Y_POSES: list[tuple[str, list[float]]] = [
    ("SCAN_Y_MID", [90.0, -15.0, 80.0, 0.0, 45.0, 90.0]),
    ("SCAN_Y_DOWN", [90.0, -15.0, 75.0, 0.0, 65.0, 90.0]),
    ("SCAN_Y_FWD_HIGH_R", [78.0, 5.0, 50.0, 0.0, 75.0, 90.0]),
    ("SCAN_Y_UP_C", [82.0, -10.0, 55.0, 0.0, 85.0, 90.0]),
    ("SCAN_Y_HIGH", [90.0, -25.0, 75.0, 0.0, 50.0, 90.0]),
    ("SCAN_Y_LEFT", [112.0, -15.0, 80.0, 0.0, 45.0, 90.0]),
    ("SCAN_Y_RIGHT", [68.0, -15.0, 80.0, 0.0, 45.0, 90.0]),
    ("SCAN_Y_DOWN_LEFT", [112.0, -15.0, 75.0, 0.0, 65.0, 90.0]),
    ("SCAN_Y_DOWN_RIGHT", [68.0, -15.0, 75.0, 0.0, 65.0, 90.0]),
    ("SCAN_Y_VERY_DOWN", [90.0, -10.0, 70.0, 0.0, 80.0, 90.0]),
]

VERIFY_FLANGE_XYZ_MM = (480.0, 0.0, 485.0)
