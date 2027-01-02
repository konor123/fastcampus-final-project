"""Physical constants, joint limits, and immutable reference swing profiles for E0509."""
from __future__ import annotations

import math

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

HOME_POSJ = [0.0, 0.0, 90.0, 0.0, 90.0, 0.0]
TRANS_HOME_TO_Y = [45.0, -10.0, 80.0, 0.0, 65.0, 45.0]

GRAVITY_MPS2 = 9.81
MAX_VEL_SCALE = 0.76
MIN_VEL_SCALE = 0.22
MAX_FLANGE_SPEED_MPS = 2.45
J1_SECTOR_BOUNDS = (40.0, 140.0)

OPEN_PULSE = 0
OPEN_BOOST_MA = 650
GRASP_TARGET_PULSE = 680
GRASP_CURRENT_MA = 280
READ_TIMEOUT_S = 0.5

# WHIP-C45-E5 reference trajectory (vel_scale = 0.76, T_ref_76 = 0.950 s).
WHIP_T_REF_76_S = 0.950
WHIP_U_GRID = np.array([
    0.0, 0.025, 0.05, 0.075, 0.1, 0.125, 0.15, 0.175, 0.2, 0.225,
    0.25, 0.275, 0.3, 0.325, 0.35, 0.375, 0.4, 0.425, 0.45, 0.475,
    0.5, 0.525, 0.55, 0.575, 0.6, 0.625, 0.65, 0.675, 0.7, 0.725,
    0.75, 0.775, 0.8, 0.825, 0.85, 0.875, 0.9, 0.925, 0.95, 0.975, 1.0,
], dtype=float)
WHIP_J5_GRID = np.array([
    -94.92, -94.75, -94.449, -93.985, -93.309, -92.433, -91.299, -89.908, -88.33, -86.312,
    -84.09, -81.643, -78.933, -75.981, -72.844, -69.485, -65.962, -62.411, -58.739, -55.066,
    -51.444, -47.871, -44.169, -40.593, -37.068, -33.703, -30.459, -27.434, -24.619, -22.034,
    -19.711, -17.664, -15.881, -14.388, -13.111, -12.078, -11.362, -10.793, -10.415, -10.182, -10.065,
], dtype=float)
WHIP_R_GRID = np.array([
    -0.5996, -0.5983, -0.5957, -0.5916, -0.5854, -0.577, -0.5657, -0.5512, -0.5327, -0.509,
    -0.4803, -0.4458, -0.4044, -0.3575, -0.3035, -0.2437, -0.1788, -0.1087, -0.0357, 0.0384,
    0.1134, 0.1873, 0.2607, 0.3315, 0.3965, 0.4553, 0.5084, 0.5546, 0.5936, 0.6269,
    0.6542, 0.6761, 0.6935, 0.7069, 0.7172, 0.7248, 0.7299, 0.7335, 0.7359, 0.7373, 0.7379,
], dtype=float)
WHIP_Z_GRID = np.array([
    0.8135, 0.8158, 0.8202, 0.827, 0.8368, 0.8496, 0.8658, 0.8852, 0.9079, 0.9342,
    0.9626, 0.9927, 1.024, 1.0542, 1.0829, 1.1084, 1.1295, 1.145, 1.1539, 1.1558,
    1.15, 1.1371, 1.1164, 1.0888, 1.0559, 1.0185, 0.9779, 0.9359, 0.8939, 0.8526,
    0.8135, 0.7777, 0.7455, 0.7177, 0.6939, 0.6748, 0.6606, 0.6502, 0.643, 0.6386, 0.6365,
], dtype=float)
WHIP_VY_GRID = np.array([
    0.037, 0.0808, 0.1379, 0.2142, 0.3069, 0.412, 0.5402, 0.6871, 0.8747, 1.1002,
    1.3404, 1.5813, 1.8465, 2.1179, 2.4045, 2.6657, 2.8414, 3.0165, 3.0849, 3.1897,
    3.1104, 3.0919, 3.042, 2.8672, 2.6121, 2.3481, 2.1083, 1.7901, 1.5153, 1.2671,
    1.0364, 0.8243, 0.6462, 0.4913, 0.377, 0.2653, 0.1809, 0.1229, 0.0771, 0.0428, 0.0192,
], dtype=float)
WHIP_VZ_GRID = np.array([
    0.0654, 0.1404, 0.2322, 0.3481, 0.4781, 0.6093, 0.7497, 0.8821, 1.0241, 1.158,
    1.2484, 1.2869, 1.2912, 1.2481, 1.1533, 0.9992, 0.7729, 0.5173, 0.2247, -0.0832,
    -0.3902, -0.7073, -1.0165, -1.2842, -1.4833, -1.6408, -1.763, -1.775, -1.7532, -1.6942,
    -1.5883, -1.4361, -1.2684, -1.0759, -0.9112, -0.6993, -0.5143, -0.3692, -0.2407, -0.1355, -0.0603,
], dtype=float)

# WHIP-LONG-Y reference parameters (COM offset = 0.1656 m fingertip + 0.0225 m can COM height).
LONG_MAX_VEL_SCALE = 0.88
LONG_MIN_VEL_SCALE = 0.45
LONG_T_REF_88_S = 1.12
LONG_COM_Z_OFFSET_M = 0.188
LONG_J2_START, LONG_J2_END = 20.0, 55.0
LONG_J3_START, LONG_J3_END = -60.0, 10.0
LONG_J5_START, LONG_J5_END = -120.0, 10.0
LONG_J6_DEG = -90.0
LONG_U_REL = 0.550

# WHIP-LONG family: (J2 start, end, J3 start, end, J5 start, end) in deg. All share J6, the S-curve and vel_scale range.
# long_late: same path as long, release phase chosen per target to tolerate +-50 ms release error.
# long_opt: smoother path from sim/mujoco_throw, same release-phase search. Only empty swings so far.
# long_push: the hand still pushes the object outwards while a release would land in the bin.
# long_fast: short swing at twice the acceleration, so the hand still pushes hard when a release reaches a bin at 1.6 m.
#   The planner knows neither its speed nor its acceleration: build it with bottle_throw.py fast-plan. Only empty swings so far (up to 92 %).
LONG_WAYPOINTS_DEG = {
    "long": (LONG_J2_START, LONG_J2_END, LONG_J3_START, LONG_J3_END, LONG_J5_START, LONG_J5_END),
    "long_late": (LONG_J2_START, LONG_J2_END, LONG_J3_START, LONG_J3_END, LONG_J5_START, LONG_J5_END),
    "long_opt": (20.0, 62.0, -62.0, 13.0, -119.0, 11.0),
    "long_push": (4.0, 10.0, -23.0, 88.0, -129.0, 34.0),
    "long_fast": (-22.0, -0.7, 41.2, 103.6, -128.4, -35.0),
}
LONG_PROFILES = tuple(LONG_WAYPOINTS_DEG)
THROW_PROFILES = ("auto", "c45", *LONG_PROFILES)
ROBUST_RELEASE_ERR_S = (-0.050, -0.025, 0.025, 0.050)
ROBUST_U_REL_RANGE = (0.50, 0.72)


def is_long_profile(profile: str | None) -> bool:
    return str(profile) in LONG_WAYPOINTS_DEG


def vel_scale_range(profile: str | None) -> tuple[float, float]:
    if is_long_profile(profile):
        return LONG_MIN_VEL_SCALE, LONG_MAX_VEL_SCALE
    return MIN_VEL_SCALE, MAX_VEL_SCALE


def long_t_ref_88_s(profile: str = "long") -> float:
    """Expected move time at vel_scale 0.88: the slowest joint sets the time (amplitude / v + v / a), scaled to the measured long swing."""
    def _rel(name: str) -> float:
        wp = LONG_WAYPOINTS_DEG[name]
        amp = max((wp[2 * i + 1] - wp[2 * i]) / E0509_MAX_VEL_DPS[j] for i, j in enumerate((1, 2, 4)))
        return amp + E0509_MAX_VEL_DPS[4] * LONG_MAX_VEL_SCALE / E0509_DEFAULT_ACC_DPS2[4]

    return LONG_T_REF_88_S * (_rel(profile) / _rel("long"))

_WHIP_S_GRID = (WHIP_J5_GRID - (-95.0)) / 85.0
_WHIP_S_GRID[0] = 0.0
_WHIP_S_GRID[-1] = 1.0
WHIP_S_GRID = _WHIP_S_GRID

for _arr in (
    WHIP_U_GRID,
    WHIP_J5_GRID,
    WHIP_R_GRID,
    WHIP_Z_GRID,
    WHIP_VY_GRID,
    WHIP_VZ_GRID,
    WHIP_S_GRID,
):
    _arr.flags.writeable = False


def validate_waypoints_deg(waypoints: list[list[float]]) -> None:
    for idx, q in enumerate(waypoints):
        if len(q) != 6:
            raise ValueError(f"경유점 {idx} 길이가 6이 아닙니다: {q}")
        for j, (val, (lo, hi)) in enumerate(zip(q, E0509_JOINT_LIMITS_DEG)):
            if not math.isfinite(val) or not (lo <= val <= hi):
                raise ValueError(
                    f"경유점 {idx} J{j+1}={val:.2f} deg가 허용 범위 [{lo}, {hi}]를 벗어났습니다."
                )
