"""MuJoCo/MJX 6-DOF throwing simulation package (SPEC-410)."""

from sim.mujoco_throw.constants import (
    BIN_DEPTH_M,
    BIN_FLOOR_THICKNESS_M,
    BIN_IDS,
    BIN_INNER_HALF_WIDTH_M,
    BIN_INNER_WIDTH_M,
    BIN_WALL_THICKNESS_M,
    DEFAULT_DT_S,
    GRAVITY_MPS2,
    NUM_BINS,
    RHO_AIR_KGM3,
    SETTLE_ANG_VEL_RADPS,
    SETTLE_DURATION_S,
    SETTLE_LIN_VEL_MPS,
    SUBSTEPS_PER_2MS,
)
from sim.mujoco_throw.scene import (
    SceneIDs,
    SpecimenGeometry,
    build_throw_scene_xml,
    compute_specimen_inertia,
    derive_specimen_areas,
    get_scene_ids,
)

__all__ = [
    "BIN_DEPTH_M",
    "BIN_FLOOR_THICKNESS_M",
    "BIN_IDS",
    "BIN_INNER_HALF_WIDTH_M",
    "BIN_INNER_WIDTH_M",
    "BIN_WALL_THICKNESS_M",
    "DEFAULT_DT_S",
    "GRAVITY_MPS2",
    "NUM_BINS",
    "RHO_AIR_KGM3",
    "SETTLE_ANG_VEL_RADPS",
    "SETTLE_DURATION_S",
    "SETTLE_LIN_VEL_MPS",
    "SUBSTEPS_PER_2MS",
    "SceneIDs",
    "SpecimenGeometry",
    "build_throw_scene_xml",
    "compute_specimen_inertia",
    "derive_specimen_areas",
    "get_scene_ids",
]
