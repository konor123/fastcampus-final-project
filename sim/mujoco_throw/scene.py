"""Programmatic MJCF scene builder for 6-DOF specimen and 3 open bins (MJX-safe)."""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Literal

import mujoco
import numpy as np

from sim.mujoco_throw.constants import (
    BIN_DEPTH_M,
    BIN_FLOOR_THICKNESS_M,
    BIN_INNER_HALF_WIDTH_M,
    BIN_WALL_THICKNESS_M,
    DEFAULT_DT_S,
    GRAVITY_MPS2,
    NUM_BINS,
    default_bin_layout,
)

SpecimenShape = Literal["capsule", "box", "sphere", "compound_pet"]


@dataclass(frozen=True)
class SpecimenGeometry:
    """Specimen primitive geometry parameters (MJX BOX-compatible only)."""

    shape: SpecimenShape = "capsule"
    mass_kg: float = 0.020
    radius_m: float = 0.026
    half_length_m: float = 0.020
    half_extents_m: tuple[float, float, float] = (0.028, 0.028, 0.038)
    dim_scale: float = 1.0
    shell: bool = False


@dataclass(frozen=True)
class ContactParams:
    """Contact friction and solref/solimp parameters for walls and floor."""

    wall_friction: tuple[float, float, float] = (0.35, 0.005, 0.0001)
    floor_friction: tuple[float, float, float] = (0.55, 0.005, 0.0001)
    wall_solref: tuple[float, float] = (0.004, 0.35)
    floor_solref: tuple[float, float] = (0.004, 0.65)
    solimp: tuple[float, float, float, float, float] = (0.90, 0.95, 0.001, 0.5, 2.0)


@dataclass(frozen=True)
class SceneIDs:
    """Resolved MuJoCo IDs for the throwing scene."""

    specimen_body_id: int
    specimen_geom_ids: tuple[int, ...]
    bin_body_ids: tuple[int, ...]
    bin_mocap_ids: tuple[int, ...]
    bin_wall_geom_ids: tuple[int, ...]
    bin_floor_geom_ids: tuple[int, ...]


def _capsule_inertia(mass: float, r: float, half_len: float, shell: bool) -> tuple[float, float, float]:
    """Analytic principal inertia (Ixx, Iyy, Izz) of a Z-aligned capsule."""
    L = 2.0 * half_len
    if shell:
        a_cyl = 2.0 * math.pi * r * L
        a_sph = 4.0 * math.pi * r * r
        a_tot = a_cyl + a_sph
        m_c = mass * (a_cyl / a_tot)
        m_h = 0.5 * mass * (a_sph / a_tot)
        i_zz_c = m_c * r * r
        i_xx_c = m_c * (0.5 * r * r + (L * L) / 12.0)
        d_cm = 0.5 * r
        i_zz_h = m_h * (2.0 / 3.0) * r * r
        i_xx_h_cm = i_zz_h - m_h * d_cm * d_cm
        i_xx_h = i_xx_h_cm + m_h * (half_len + d_cm) ** 2
    else:
        v_cyl = math.pi * r * r * L
        v_sph = (4.0 / 3.0) * math.pi * r * r * r
        v_tot = v_cyl + v_sph
        m_c = mass * (v_cyl / v_tot)
        m_h = 0.5 * mass * (v_sph / v_tot)
        i_zz_c = 0.5 * m_c * r * r
        i_xx_c = m_c * (0.25 * r * r + (L * L) / 12.0)
        d_cm = (3.0 / 8.0) * r
        i_zz_h = (2.0 / 5.0) * m_h * r * r
        i_xx_h_cm = i_zz_h - m_h * d_cm * d_cm
        i_xx_h = i_xx_h_cm + m_h * (half_len + d_cm) ** 2

    i_zz = i_zz_c + 2.0 * i_zz_h
    i_xx = i_xx_c + 2.0 * i_xx_h
    return (float(i_xx), float(i_xx), float(i_zz))


def compute_specimen_inertia(geom: SpecimenGeometry) -> tuple[float, float, float]:
    """Compute positive-definite diaginertia (Ixx, Iyy, Izz) in kg*m^2."""
    m = float(geom.mass_kg)
    s = float(geom.dim_scale)
    if m <= 0.0 or s <= 0.0:
        raise ValueError(f"mass_kg and dim_scale must be positive: mass={m}, scale={s}")

    if geom.shape == "sphere":
        r = float(geom.radius_m) * s
        coeff = (2.0 / 3.0) if geom.shell else (2.0 / 5.0)
        val = coeff * m * r * r
        return (val, val, val)

    if geom.shape == "box":
        hx, hy, hz = (float(v) * s for v in geom.half_extents_m)
        lx, ly, lz = 2.0 * hx, 2.0 * hy, 2.0 * hz
        if geom.shell:
            # Thin-walled rectangular shell approximation scaled to target mass.
            ax, ay, az = ly * lz, lx * lz, lx * ly
            a_tot = 2.0 * (ax + ay + az)
            mx, my, mz = m * ax / a_tot, m * ay / a_tot, m * az / a_tot
            ix = 2.0 * (mx * (ly**2 + lz**2) / 12.0 + my * (lz**2 / 12.0 + (0.5 * ly) ** 2) + mz * (ly**2 / 12.0 + (0.5 * lz) ** 2))
            iy = 2.0 * (my * (lx**2 + lz**2) / 12.0 + mx * (lz**2 / 12.0 + (0.5 * lx) ** 2) + mz * (lx**2 / 12.0 + (0.5 * lz) ** 2))
            iz = 2.0 * (mz * (lx**2 + ly**2) / 12.0 + mx * (ly**2 / 12.0 + (0.5 * lx) ** 2) + my * (lx**2 / 12.0 + (0.5 * ly) ** 2))
            return (float(ix), float(iy), float(iz))
        ix = (1.0 / 12.0) * m * (ly * ly + lz * lz)
        iy = (1.0 / 12.0) * m * (lx * lx + lz * lz)
        iz = (1.0 / 12.0) * m * (lx * lx + ly * ly)
        return (float(ix), float(iy), float(iz))

    if geom.shape == "capsule":
        return _capsule_inertia(m, float(geom.radius_m) * s, float(geom.half_length_m) * s, geom.shell)

    if geom.shape == "compound_pet":
        r = float(geom.radius_m) * s
        h = float(geom.half_length_m) * s
        r_cap = 0.42 * r
        m_body = 0.88 * m
        m_cap = 0.12 * m
        # Shift body and cap relative to combined COM so inertial pos stays (0, 0, 0).
        gap = h + r + 0.35 * r_cap
        z_body = -(m_cap / m) * gap
        z_cap = (m_body / m) * gap
        ibx, iby, ibz = _capsule_inertia(m_body, r, h, shell=True)
        ic = (2.0 / 5.0) * m_cap * r_cap * r_cap
        ix = ibx + m_body * z_body * z_body + ic + m_cap * z_cap * z_cap
        iy = iby + m_body * z_body * z_body + ic + m_cap * z_cap * z_cap
        iz = ibz + ic
        return (float(ix), float(iy), float(iz))

    raise ValueError(f"Unsupported specimen shape: {geom.shape!r}")


def derive_specimen_areas(geom: SpecimenGeometry) -> tuple[float, float, float, float]:
    """Return (a_side_m2, a_end_m2, a_max_m2, a_min_m2) consistent with scaled geometry."""
    s = float(geom.dim_scale)
    if geom.shape == "sphere":
        r = float(geom.radius_m) * s
        a = math.pi * r * r
        return (a, a, a, a)
    if geom.shape in ("capsule", "compound_pet"):
        r = float(geom.radius_m) * s
        h = float(geom.half_length_m) * s
        a_end = math.pi * r * r
        a_side = a_end + 4.0 * r * h
        return (a_side, a_end, a_side, a_end)
    if geom.shape == "box":
        hx, hy, hz = (float(v) * s for v in geom.half_extents_m)
        ax, ay, az = 4.0 * hy * hz, 4.0 * hx * hz, 4.0 * hx * hy
        a_max = math.sqrt(ax * ax + ay * ay + az * az)
        a_min = min(ax, ay, az)
        return (max(ax, ay), az, a_max, a_min)
    raise ValueError(f"Unsupported specimen shape: {geom.shape!r}")


def _fmt_vec(vals) -> str:
    return " ".join(f"{float(v):.6g}" for v in vals)


def _specimen_geom_xml(geom: SpecimenGeometry) -> str:
    s = float(geom.dim_scale)
    # All child geoms have mass="0" so the single body <inertial> sets exact mass without double-counting.
    # contype="1" conaffinity="2" restricts contacts to specimen <-> bins/ground only (never bin <-> ground).
    if geom.shape == "sphere":
        r = float(geom.radius_m) * s
        return f'      <geom name="specimen_geom_0" type="sphere" size="{r:.6f}" mass="0" contype="1" conaffinity="2" rgba="0.90 0.25 0.20 1"/>'
    if geom.shape == "box":
        hx, hy, hz = (float(v) * s for v in geom.half_extents_m)
        return f'      <geom name="specimen_geom_0" type="box" size="{hx:.6f} {hy:.6f} {hz:.6f}" mass="0" contype="1" conaffinity="2" rgba="0.20 0.65 0.90 1"/>'
    if geom.shape == "capsule":
        r = float(geom.radius_m) * s
        h = float(geom.half_length_m) * s
        return f'      <geom name="specimen_geom_0" type="capsule" size="{r:.6f} {h:.6f}" mass="0" contype="1" conaffinity="2" rgba="0.20 0.80 0.40 1"/>'
    if geom.shape == "compound_pet":
        r = float(geom.radius_m) * s
        h = float(geom.half_length_m) * s
        r_cap = 0.42 * r
        gap = h + r + 0.35 * r_cap
        z_body = -0.12 * gap
        z_cap = 0.88 * gap
        return "\n".join(
            [
                f'      <geom name="specimen_geom_body" type="capsule" pos="0 0 {z_body:.6f}" size="{r:.6f} {h:.6f}" mass="0" contype="1" conaffinity="2" rgba="0.30 0.70 0.95 0.85"/>',
                f'      <geom name="specimen_geom_cap" type="sphere" pos="0 0 {z_cap:.6f}" size="{r_cap:.6f}" mass="0" contype="1" conaffinity="2" rgba="0.95 0.85 0.15 1"/>',
            ]
        )
    raise ValueError(f"Unsupported specimen shape: {geom.shape!r}")


def build_throw_scene_xml(
    *,
    specimen: SpecimenGeometry | None = None,
    contact: ContactParams | None = None,
    bin_pos: np.ndarray | None = None,
    bin_quat_wxyz: np.ndarray | None = None,
    dt_s: float = DEFAULT_DT_S,
    integrator: Literal["Euler", "RK4"] = "RK4",
    ground_z_m: float = -0.760,
    include_ground: bool = True,
    specimen_init_pos: tuple[float, float, float] = (0.0, 0.0, 0.25),
    specimen_init_quat: tuple[float, float, float, float] = (1.0, 0.0, 0.0, 0.0),
) -> str:
    """Build MJCF XML with 3 open mocap bins and 1 freejoint specimen (no CYLINDER/ELLIPSOID)."""
    spec = specimen if specimen is not None else SpecimenGeometry()
    cp = contact if contact is not None else ContactParams()
    if bin_pos is None or bin_quat_wxyz is None:
        default_pos, default_quat = default_bin_layout()
        bin_pos = default_pos if bin_pos is None else np.asarray(bin_pos, dtype=np.float64)
        bin_quat_wxyz = default_quat if bin_quat_wxyz is None else np.asarray(bin_quat_wxyz, dtype=np.float64)
    else:
        bin_pos = np.asarray(bin_pos, dtype=np.float64)
        bin_quat_wxyz = np.asarray(bin_quat_wxyz, dtype=np.float64)

    if bin_pos.shape != (NUM_BINS, 3) or bin_quat_wxyz.shape != (NUM_BINS, 4):
        raise ValueError(f"Expected bin_pos (3,3) and bin_quat_wxyz (3,4), got {bin_pos.shape}, {bin_quat_wxyz.shape}")

    if cp.wall_solref[0] < 2.0 * dt_s or cp.floor_solref[0] < 2.0 * dt_s:
        raise ValueError(f"solref timeconst must be >= 2*dt ({2.0 * dt_s:.6f}s), got wall={cp.wall_solref[0]}, floor={cp.floor_solref[0]}")

    ix, iy, iz = compute_specimen_inertia(spec)
    a = BIN_INNER_HALF_WIDTH_M
    D = BIN_DEPTH_M
    tw = BIN_WALL_THICKNESS_M
    tf = BIN_FLOOR_THICKNESS_M

    wf = _fmt_vec(cp.wall_friction)
    ff = _fmt_vec(cp.floor_friction)
    wsr = _fmt_vec(cp.wall_solref)
    fsr = _fmt_vec(cp.floor_solref)
    simp = _fmt_vec(cp.solimp)

    bin_colors = (
        "0.20 0.50 0.88 0.65",
        "0.85 0.35 0.25 0.65",
        "0.45 0.48 0.52 0.65",
    )

    bin_blocks = []
    for i in range(NUM_BINS):
        rgba = bin_colors[i]
        p = _fmt_vec(bin_pos[i])
        q = _fmt_vec(bin_quat_wxyz[i])
        bin_blocks.append(
            f"""    <body name="bin_{i}" mocap="true" pos="{p}" quat="{q}">
      <geom name="bin_{i}_floor" type="box" pos="0 0 {-(D + 0.5 * tf):.6f}" size="{a + tw:.6f} {a + tw:.6f} {0.5 * tf:.6f}" contype="2" conaffinity="1" friction="{ff}" solref="{fsr}" solimp="{simp}" rgba="{rgba}"/>
      <geom name="bin_{i}_wall_px" type="box" pos="{a + 0.5 * tw:.6f} 0 {-0.5 * D:.6f}" size="{0.5 * tw:.6f} {a + tw:.6f} {0.5 * D:.6f}" contype="2" conaffinity="1" friction="{wf}" solref="{wsr}" solimp="{simp}" rgba="{rgba}"/>
      <geom name="bin_{i}_wall_nx" type="box" pos="{-(a + 0.5 * tw):.6f} 0 {-0.5 * D:.6f}" size="{0.5 * tw:.6f} {a + tw:.6f} {0.5 * D:.6f}" contype="2" conaffinity="1" friction="{wf}" solref="{wsr}" solimp="{simp}" rgba="{rgba}"/>
      <geom name="bin_{i}_wall_py" type="box" pos="0 {a + 0.5 * tw:.6f} {-0.5 * D:.6f}" size="{a:.6f} {0.5 * tw:.6f} {0.5 * D:.6f}" contype="2" conaffinity="1" friction="{wf}" solref="{wsr}" solimp="{simp}" rgba="{rgba}"/>
      <geom name="bin_{i}_wall_ny" type="box" pos="0 {-(a + 0.5 * tw):.6f} {-0.5 * D:.6f}" size="{a:.6f} {0.5 * tw:.6f} {0.5 * D:.6f}" contype="2" conaffinity="1" friction="{wf}" solref="{wsr}" solimp="{simp}" rgba="{rgba}"/>
    </body>"""
        )

    ground_xml = ""
    if include_ground:
        ground_xml = (
            f'    <geom name="ground_plane" type="plane" pos="0 0 {ground_z_m:.6f}" '
            f'size="3 3 0.05" contype="2" conaffinity="1" friction="{ff}" solref="{fsr}" solimp="{simp}" rgba="0.88 0.89 0.90 1"/>\n'
        )

    spec_geoms_xml = _specimen_geom_xml(spec)

    return f"""<mujoco model="throw_scene">
  <compiler angle="radian" autolimits="true"/>
  <option timestep="{dt_s:.8f}" integrator="{integrator}" gravity="0 0 -{GRAVITY_MPS2:.6f}" density="0" viscosity="0"/>
  <default>
    <geom condim="3" margin="0" gap="0"/>
  </default>
  <worldbody>
    <light name="key_light" pos="0.4 -0.6 1.8" dir="0 0.2 -1" diffuse="0.9 0.9 0.9"/>
    <camera name="overview" pos="0.51 -1.35 0.55" xyaxes="1 0 0 0 0.35 0.9367"/>
{ground_xml}{chr(10).join(bin_blocks)}
    <body name="specimen" pos="{_fmt_vec(specimen_init_pos)}" quat="{_fmt_vec(specimen_init_quat)}">
      <freejoint name="specimen_free"/>
      <inertial pos="0 0 0" mass="{spec.mass_kg:.8f}" diaginertia="{ix:.10e} {iy:.10e} {iz:.10e}"/>
{spec_geoms_xml}
    </body>
  </worldbody>
</mujoco>
"""


def get_scene_ids(mj_model: mujoco.MjModel) -> SceneIDs:
    """Resolve body, mocap, and geom IDs for the throwing scene."""
    spec_bid = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_BODY, "specimen")
    if spec_bid < 0:
        raise ValueError("Missing body 'specimen' in MJCF model.")

    spec_gids = tuple(
        gid
        for gid in range(mj_model.ngeom)
        if mj_model.geom_bodyid[gid] == spec_bid
    )
    bin_bids = []
    bin_mocap_ids = []
    wall_gids = []
    floor_gids = []
    for i in range(NUM_BINS):
        bid = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_BODY, f"bin_{i}")
        if bid < 0:
            raise ValueError(f"Missing body 'bin_{i}' in MJCF model.")
        mid = int(mj_model.body_mocapid[bid])
        if mid < 0:
            raise ValueError(f"Body 'bin_{i}' must be mocap='true'.")
        bin_bids.append(bid)
        bin_mocap_ids.append(mid)
        fgid = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_GEOM, f"bin_{i}_floor")
        floor_gids.append(fgid)
        for suffix in ("px", "nx", "py", "ny"):
            wgid = mujoco.mj_name2id(mj_model, mujoco.mjtObj.mjOBJ_GEOM, f"bin_{i}_wall_{suffix}")
            wall_gids.append(wgid)

    return SceneIDs(
        specimen_body_id=int(spec_bid),
        specimen_geom_ids=tuple(int(g) for g in spec_gids),
        bin_body_ids=tuple(int(b) for b in bin_bids),
        bin_mocap_ids=tuple(int(m) for m in bin_mocap_ids),
        bin_wall_geom_ids=tuple(int(g) for g in wall_gids),
        bin_floor_geom_ids=tuple(int(g) for g in floor_gids),
    )
