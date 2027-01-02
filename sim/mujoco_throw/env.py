"""CPU MuJoCo and batched JAX/MJX 6-DOF throwing rollout environments (SPEC-410)."""
from __future__ import annotations

import math
from typing import Any

import mujoco
import numpy as np

from sim.mujoco_throw.aero import AeroParams, compute_aero_wrench_jax, compute_aero_wrench_np
from sim.mujoco_throw.constants import (
    BIN_DEPTH_M,
    BIN_FLOOR_THICKNESS_M,
    BIN_INNER_HALF_WIDTH_M,
    DEFAULT_DT_S,
    NUM_BINS,
    OUTCOME_ENTER_THEN_EXIT,
    OUTCOME_IN,
    OUTCOME_MISS,
    OUTCOME_WRONG_BIN,
    SETTLE_ANG_VEL_RADPS,
    SETTLE_DURATION_S,
    SETTLE_LIN_VEL_MPS,
    default_bin_layout,
    quat_wxyz_to_rotmat_jax,
    quat_wxyz_to_rotmat_np,
)
from sim.mujoco_throw.scene import ContactParams, SpecimenGeometry, build_throw_scene_xml, get_scene_ids


def _segment_tunnels_bin_np(
    p_prev_local: np.ndarray,
    p_curr_local: np.ndarray,
    half_w: float = BIN_INNER_HALF_WIDTH_M,
    depth: float = BIN_DEPTH_M,
    floor_tol: float = 0.015,
) -> bool:
    """Detect thin-wall side crossings or floor pass-through in one bin's mouth frame."""
    inside_prev = (
        abs(p_prev_local[0]) < half_w
        and abs(p_prev_local[1]) < half_w
        and -depth <= p_prev_local[2] < 0.0
    )
    inside_curr = (
        abs(p_curr_local[0]) < half_w
        and abs(p_curr_local[1]) < half_w
        and -depth <= p_curr_local[2] < 0.0
    )

    if (
        abs(p_curr_local[0]) < half_w
        and abs(p_curr_local[1]) < half_w
        and p_curr_local[2] < -(depth + floor_tol)
        and p_prev_local[2] >= -(depth + floor_tol)
    ):
        return True

    if inside_prev == inside_curr:
        return False

    # Check intersections with the 4 vertical wall planes x = +-half_w, y = +-half_w.
    dp = p_curr_local - p_prev_local
    for axis in (0, 1):
        if abs(dp[axis]) < 1e-12:
            continue
        other = 1 - axis
        for side in (-half_w, half_w):
            t = (side - p_prev_local[axis]) / dp[axis]
            if 0.0 <= t <= 1.0:
                hit = p_prev_local + t * dp
                if abs(hit[other]) <= half_w and -depth <= hit[2] <= 0.0:
                    return True
    return False


def _segment_tunnels_bin_jax(
    p_prev_local,
    p_curr_local,
    half_w: float = BIN_INNER_HALF_WIDTH_M,
    depth: float = BIN_DEPTH_M,
    floor_tol: float = 0.015,
):
    import jax.numpy as jnp

    inside_prev = (
        (jnp.abs(p_prev_local[0]) < half_w)
        & (jnp.abs(p_prev_local[1]) < half_w)
        & (p_prev_local[2] >= -depth)
        & (p_prev_local[2] < 0.0)
    )
    inside_curr = (
        (jnp.abs(p_curr_local[0]) < half_w)
        & (jnp.abs(p_curr_local[1]) < half_w)
        & (p_curr_local[2] >= -depth)
        & (p_curr_local[2] < 0.0)
    )
    floor_tunnel = (
        (jnp.abs(p_curr_local[0]) < half_w)
        & (jnp.abs(p_curr_local[1]) < half_w)
        & (p_curr_local[2] < -(depth + floor_tol))
        & (p_prev_local[2] >= -(depth + floor_tol))
    )

    dp = p_curr_local - p_prev_local

    def hit_plane(axis: int, side: float):
        other = 1 - axis
        denom = jnp.where(jnp.abs(dp[axis]) > 1e-12, dp[axis], 1.0)
        t = (side - p_prev_local[axis]) / denom
        hit = p_prev_local + t * dp
        return (
            (jnp.abs(dp[axis]) > 1e-12)
            & (t >= 0.0)
            & (t <= 1.0)
            & (jnp.abs(hit[other]) <= half_w)
            & (hit[2] >= -depth)
            & (hit[2] <= 0.0)
        )

    wall_hit = (
        hit_plane(0, -half_w)
        | hit_plane(0, half_w)
        | hit_plane(1, -half_w)
        | hit_plane(1, half_w)
    )
    return floor_tunnel | ((inside_prev != inside_curr) & wall_hit)


def classify_rollout_np(
    positions: np.ndarray,
    lin_vels: np.ndarray,
    ang_vels: np.ndarray,
    bin_pos: np.ndarray,
    bin_quat_wxyz: np.ndarray,
    target_id: int,
    dt_s: float,
    *,
    settle_lin_vel: float = SETTLE_LIN_VEL_MPS,
    settle_ang_vel: float = SETTLE_ANG_VEL_RADPS,
    settle_duration_s: float = SETTLE_DURATION_S,
) -> dict[str, Any]:
    """Mutually exclusive outcome classifier over a trajectory (REQ-SIM-002 / 003)."""
    n_steps = positions.shape[0]
    n_bins = bin_pos.shape[0]
    settle_steps_req = max(1, int(math.ceil(settle_duration_s / dt_s)))
    bin_rots_t = np.stack([quat_wxyz_to_rotmat_np(bin_quat_wxyz[i]).T for i in range(n_bins)], axis=0)

    consec = np.zeros(n_bins, dtype=np.int64)
    settled_mask = np.zeros(n_bins, dtype=bool)
    inside_final = np.zeros(n_bins, dtype=bool)
    entered_target = False
    mouth_u_m = 0.0
    crossed_mouth = False
    wall_tunnel_count = 0

    prev_locals = np.stack(
        [bin_rots_t[i] @ (positions[0] - bin_pos[i]) for i in range(n_bins)],
        axis=0,
    )

    for k in range(n_steps):
        p = positions[k]
        speed = float(np.linalg.norm(lin_vels[k]))
        omega = float(np.linalg.norm(ang_vels[k]))
        slow = (speed < settle_lin_vel) and (omega < settle_ang_vel)

        for i in range(n_bins):
            pl = bin_rots_t[i] @ (p - bin_pos[i])
            if k > 0 and _segment_tunnels_bin_np(prev_locals[i], pl):
                wall_tunnel_count += 1
            inside = (
                abs(pl[0]) < BIN_INNER_HALF_WIDTH_M
                and abs(pl[1]) < BIN_INNER_HALF_WIDTH_M
                and -BIN_DEPTH_M <= pl[2] < 0.0
            )
            if i == target_id:
                if inside and pl[2] < -0.02:
                    entered_target = True
                if k > 0 and prev_locals[i][2] >= 0.0 > pl[2] and not crossed_mouth:
                    alpha = float(prev_locals[i][2] / max(prev_locals[i][2] - pl[2], 1e-12))
                    xc = float(prev_locals[i][0] + alpha * (pl[0] - prev_locals[i][0]))
                    yc = float(prev_locals[i][1] + alpha * (pl[1] - prev_locals[i][1]))
                    if abs(xc) <= BIN_INNER_HALF_WIDTH_M and abs(yc) <= BIN_INNER_HALF_WIDTH_M:
                        crossed_mouth = True
                        entered_target = True
                        mouth_u_m = float(max(abs(xc), abs(yc)) / BIN_INNER_HALF_WIDTH_M)

            if inside and slow:
                consec[i] += 1
            else:
                consec[i] = 0
            settled_mask[i] = inside and (consec[i] >= settle_steps_req)
            if k == n_steps - 1:
                inside_final[i] = inside
            prev_locals[i] = pl

    settled_bin_id = -1
    if bool(settled_mask[target_id] and inside_final[target_id]):
        outcome = OUTCOME_IN
        settled_bin_id = int(target_id)
    else:
        wrong_ids = [i for i in range(n_bins) if i != target_id and settled_mask[i] and inside_final[i]]
        if wrong_ids:
            outcome = OUTCOME_WRONG_BIN
            settled_bin_id = int(wrong_ids[0])
        elif entered_target:
            outcome = OUTCOME_ENTER_THEN_EXIT
        else:
            outcome = OUTCOME_MISS

    return {
        "outcome": int(outcome),
        "settled_bin_id": int(settled_bin_id),
        "entered_target": bool(entered_target),
        "mouth_u_m": float(mouth_u_m),
        "crossed_mouth": bool(crossed_mouth),
        "wall_tunnel_count": int(wall_tunnel_count),
    }


def _find_plane_crossing_np(positions: np.ndarray, times: np.ndarray, z_target: float) -> dict[str, float | None]:
    """Linearly interpolate first descending crossing through horizontal plane z = z_target."""
    for k in range(1, positions.shape[0]):
        z0 = float(positions[k - 1, 2])
        z1 = float(positions[k, 2])
        if z0 >= z_target > z1:
            alpha = (z0 - z_target) / max(z0 - z1, 1e-12)
            p = positions[k - 1] + alpha * (positions[k] - positions[k - 1])
            t = float(times[k - 1] + alpha * (times[k] - times[k - 1]))
            return {"x": float(p[0]), "y": float(p[1]), "z": float(p[2]), "t": t}
    return {"x": None, "y": None, "z": None, "t": None}


class ThrowSimCPU:
    """Reference single-rollout MuJoCo CPU simulator."""

    def __init__(
        self,
        *,
        specimen: SpecimenGeometry | None = None,
        contact: ContactParams | None = None,
        dt_s: float = DEFAULT_DT_S,
        integrator: str = "RK4",
        include_ground: bool = True,
        ground_z_m: float = -0.760,
    ) -> None:
        self.specimen = specimen if specimen is not None else SpecimenGeometry()
        self.contact = contact if contact is not None else ContactParams()
        self.dt_s = float(dt_s)
        self.integrator = integrator
        xml = build_throw_scene_xml(
            specimen=self.specimen,
            contact=self.contact,
            dt_s=self.dt_s,
            integrator=self.integrator,
            include_ground=include_ground,
            ground_z_m=ground_z_m,
        )
        self.model = mujoco.MjModel.from_xml_string(xml)
        self.data = mujoco.MjData(self.model)
        self.ids = get_scene_ids(self.model)
        self._bin_wall_set = set(self.ids.bin_wall_geom_ids)
        self._spec_geom_set = set(self.ids.specimen_geom_ids)

    def reset_and_rollout(
        self,
        qpos0: np.ndarray,
        qvel0: np.ndarray,
        *,
        bin_pos: np.ndarray | None = None,
        bin_quat_wxyz: np.ndarray | None = None,
        target_id: int = 1,
        aero: AeroParams | None = None,
        duration_s: float = 1.5,
        record_trajectory: bool = True,
    ) -> dict[str, Any]:
        if bin_pos is None or bin_quat_wxyz is None:
            d_pos, d_quat = default_bin_layout()
            bin_pos = d_pos if bin_pos is None else np.asarray(bin_pos, dtype=np.float64)
            bin_quat_wxyz = d_quat if bin_quat_wxyz is None else np.asarray(bin_quat_wxyz, dtype=np.float64)
        else:
            bin_pos = np.asarray(bin_pos, dtype=np.float64)
            bin_quat_wxyz = np.asarray(bin_quat_wxyz, dtype=np.float64)

        aero_cfg = aero if aero is not None else AeroParams(mass_kg=self.specimen.mass_kg, k_max=0.15)
        n_steps = max(1, int(round(duration_s / self.dt_s)))

        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[:] = np.asarray(qpos0, dtype=np.float64)
        self.data.qvel[:] = np.asarray(qvel0, dtype=np.float64)
        self.data.mocap_pos[list(self.ids.bin_mocap_ids), :] = bin_pos
        self.data.mocap_quat[list(self.ids.bin_mocap_ids), :] = bin_quat_wxyz
        mujoco.mj_forward(self.model, self.data)

        positions = np.zeros((n_steps + 1, 3), dtype=np.float64)
        lin_vels = np.zeros((n_steps + 1, 3), dtype=np.float64)
        ang_vels = np.zeros((n_steps + 1, 3), dtype=np.float64)
        times = np.zeros(n_steps + 1, dtype=np.float64)

        positions[0] = self.data.qpos[0:3]
        lin_vels[0] = self.data.qvel[0:3]
        ang_vels[0] = self.data.qvel[3:6]
        times[0] = 0.0
        rim_contact = False

        spec_bid = self.ids.specimen_body_id
        bin_rot_t = quat_wxyz_to_rotmat_np(bin_quat_wxyz[target_id]).T
        target_pos = bin_pos[target_id]

        for k in range(n_steps):
            self.data.xfrc_applied[spec_bid, :] = compute_aero_wrench_np(
                self.data.qpos, self.data.qvel, aero_cfg
            )
            mujoco.mj_step(self.model, self.data)
            positions[k + 1] = self.data.qpos[0:3]
            lin_vels[k + 1] = self.data.qvel[0:3]
            ang_vels[k + 1] = self.data.qvel[3:6]
            times[k + 1] = (k + 1) * self.dt_s

            if not rim_contact and self.data.ncon > 0:
                for ci in range(self.data.ncon):
                    con = self.data.contact[ci]
                    g1, g2 = int(con.geom1), int(con.geom2)
                    if (g1 in self._spec_geom_set and g2 in self._bin_wall_set) or (
                        g2 in self._spec_geom_set and g1 in self._bin_wall_set
                    ):
                        p_loc = bin_rot_t @ (np.asarray(con.pos) - target_pos)
                        if abs(p_loc[2]) < 0.04 and max(abs(p_loc[0]), abs(p_loc[1])) <= BIN_INNER_HALF_WIDTH_M + 0.02:
                            rim_contact = True
                            break

        cls_out = classify_rollout_np(
            positions, lin_vels, ang_vels, bin_pos, bin_quat_wxyz, target_id, self.dt_s
        )
        cls_out["rim_contact"] = bool(rim_contact)
        cls_out["final_qpos"] = self.data.qpos.copy()
        cls_out["final_qvel"] = self.data.qvel.copy()
        cls_out["max_z_m"] = float(np.max(positions[:, 2]))
        if record_trajectory:
            cls_out["positions"] = positions
            cls_out["lin_vels"] = lin_vels
            cls_out["ang_vels"] = ang_vels
            cls_out["times"] = times
        return cls_out

    def find_plane_crossing(self, rollout: dict[str, Any], z_target: float) -> dict[str, float | None]:
        return _find_plane_crossing_np(rollout["positions"], rollout["times"], float(z_target))

    def render_frame(self, width: int = 320, height: int = 240, camera: str = "overview") -> np.ndarray:
        renderer = mujoco.Renderer(self.model, height=height, width=width)
        try:
            renderer.update_scene(self.data, camera=camera)
            return renderer.render()
        finally:
            renderer.close()


class ThrowSimMJX:
    """Batched JAX/MJX 6-DOF throwing simulator using lax.scan and explicit impl='jax'."""

    def __init__(
        self,
        *,
        specimen: SpecimenGeometry | None = None,
        contact: ContactParams | None = None,
        dt_s: float = DEFAULT_DT_S,
        integrator: str = "RK4",
        duration_s: float = 1.5,
        include_ground: bool = True,
        ground_z_m: float = -0.760,
        device=None,
    ) -> None:
        import jax
        import jax.numpy as jnp
        from mujoco import mjx

        self._jax = jax
        self._jnp = jnp
        self._mjx = mjx

        self.specimen = specimen if specimen is not None else SpecimenGeometry()
        self.contact = contact if contact is not None else ContactParams()
        self.dt_s = float(dt_s)
        self.integrator = integrator
        self.duration_s = float(duration_s)
        self.n_steps = max(1, int(round(self.duration_s / self.dt_s)))
        self.settle_steps_req = max(1, int(math.ceil(SETTLE_DURATION_S / self.dt_s)))
        self.use_box_area = self.specimen.shape == "box"

        xml = build_throw_scene_xml(
            specimen=self.specimen,
            contact=self.contact,
            dt_s=self.dt_s,
            integrator=self.integrator,
            include_ground=include_ground,
            ground_z_m=ground_z_m,
        )
        self.mj_model = mujoco.MjModel.from_xml_string(xml)
        self.ids = get_scene_ids(self.mj_model)
        self.device = device if device is not None else jax.devices()[0]
        # Always pass impl="jax" so ROCm, CUDA, and CPU devices work uniformly.
        self.mjx_model = mjx.put_model(self.mj_model, device=self.device, impl="jax")
        self._base_data = mjx.make_data(self.mj_model, device=self.device, impl="jax")

        self.recompile_count = 0
        self._compiled_batches: dict[int, Any] = {}
        self._compiled_traj_fn = None

        self._spec_bid = int(self.ids.specimen_body_id)
        self._bin_mocap_ids = jnp.array(self.ids.bin_mocap_ids, dtype=jnp.int32)

    def _build_rollout_single(self, return_trajectory: bool = False):
        jax = self._jax
        jnp = self._jnp
        mjx = self._mjx
        mx = self.mjx_model
        base_d = self._base_data
        spec_bid = self._spec_bid
        mocap_ids = self._bin_mocap_ids
        n_steps = self.n_steps
        settle_steps_req = self.settle_steps_req
        use_box_area = self.use_box_area

        def rollout_single(
            qpos0,
            qvel0,
            bin_pos,
            bin_quat,
            target_id,
            mass_kg,
            k_max,
            a_side_m2,
            a_end_m2,
            a_max_m2,
            a_min_ratio,
            area_face_xyz_m2,
            r_cp_body_m,
            c_omega,
            v_air_world_mps,
        ):
            d0 = base_d.replace(
                qpos=qpos0,
                qvel=qvel0,
                mocap_pos=base_d.mocap_pos.at[mocap_ids].set(bin_pos),
                mocap_quat=base_d.mocap_quat.at[mocap_ids].set(bin_quat),
            )
            d0 = mjx.forward(mx, d0)
            bin_rots_t = jax.vmap(lambda q: quat_wxyz_to_rotmat_jax(q).T)(bin_quat)
            prev_locals0 = jax.vmap(lambda rt, bp: rt @ (d0.qpos[0:3] - bp))(bin_rots_t, bin_pos)

            consec0 = jnp.zeros(NUM_BINS, dtype=jnp.int32)
            entered0 = jnp.bool_(False)
            crossed0 = jnp.bool_(False)
            mouth_u0 = jnp.float32(0.0)
            tunnel0 = jnp.int32(0)

            def body_fn(carry, _):
                d, prev_locals, consec, entered, crossed, mouth_u, tunnel_cnt = carry
                wrench = compute_aero_wrench_jax(
                    d.qpos,
                    d.qvel,
                    mass_kg=mass_kg,
                    k_max=k_max,
                    a_side_m2=a_side_m2,
                    a_end_m2=a_end_m2,
                    a_max_m2=a_max_m2,
                    a_min_ratio=a_min_ratio,
                    area_face_xyz_m2=area_face_xyz_m2,
                    r_cp_body_m=r_cp_body_m,
                    c_omega=c_omega,
                    v_air_world_mps=v_air_world_mps,
                    use_box_area=use_box_area,
                )
                d = d.replace(xfrc_applied=d.xfrc_applied.at[spec_bid].set(wrench))
                d_next = mjx.step(mx, d)

                p = d_next.qpos[0:3]
                v_lin = d_next.qvel[0:3]
                omega = d_next.qvel[3:6]
                speed_sq = jnp.sum(v_lin * v_lin)
                omega_sq = jnp.sum(omega * omega)
                slow = (speed_sq < SETTLE_LIN_VEL_MPS * SETTLE_LIN_VEL_MPS) & (
                    omega_sq < SETTLE_ANG_VEL_RADPS * SETTLE_ANG_VEL_RADPS
                )

                curr_locals = jax.vmap(lambda rt, bp: rt @ (p - bp))(bin_rots_t, bin_pos)
                tunnels = jax.vmap(_segment_tunnels_bin_jax)(prev_locals, curr_locals)
                tunnel_cnt = tunnel_cnt + jnp.sum(tunnels.astype(jnp.int32))

                inside = (
                    (jnp.abs(curr_locals[:, 0]) < BIN_INNER_HALF_WIDTH_M)
                    & (jnp.abs(curr_locals[:, 1]) < BIN_INNER_HALF_WIDTH_M)
                    & (curr_locals[:, 2] >= -BIN_DEPTH_M)
                    & (curr_locals[:, 2] < 0.0)
                )
                consec_next = jnp.where(inside & slow, consec + 1, jnp.zeros_like(consec))

                pl_t = curr_locals[target_id]
                prev_t = prev_locals[target_id]
                in_t_deep = inside[target_id] & (pl_t[2] < -0.02)
                cross_z = (prev_t[2] >= 0.0) & (pl_t[2] < 0.0)
                alpha = prev_t[2] / jnp.maximum(prev_t[2] - pl_t[2], 1e-12)
                xc = prev_t[0] + alpha * (pl_t[0] - prev_t[0])
                yc = prev_t[1] + alpha * (pl_t[1] - prev_t[1])
                cross_ok = cross_z & (jnp.abs(xc) <= BIN_INNER_HALF_WIDTH_M) & (jnp.abs(yc) <= BIN_INNER_HALF_WIDTH_M)
                new_u = jnp.maximum(jnp.abs(xc), jnp.abs(yc)) / BIN_INNER_HALF_WIDTH_M

                first_cross = cross_ok & (~crossed)
                mouth_u_next = jnp.where(first_cross, new_u.astype(jnp.float32), mouth_u)
                crossed_next = crossed | cross_ok
                entered_next = entered | in_t_deep | cross_ok

                out_step = (p, v_lin) if return_trajectory else None
                return (d_next, curr_locals, consec_next, entered_next, crossed_next, mouth_u_next, tunnel_cnt), out_step

            carry_final, traj = jax.lax.scan(
                body_fn,
                (d0, prev_locals0, consec0, entered0, crossed0, mouth_u0, tunnel0),
                xs=None,
                length=n_steps,
            )
            d_f, final_locals, consec_f, entered_f, crossed_f, mouth_u_f, tunnel_f = carry_final
            inside_f = (
                (jnp.abs(final_locals[:, 0]) < BIN_INNER_HALF_WIDTH_M)
                & (jnp.abs(final_locals[:, 1]) < BIN_INNER_HALF_WIDTH_M)
                & (final_locals[:, 2] >= -BIN_DEPTH_M)
                & (final_locals[:, 2] < 0.0)
            )
            settled_f = inside_f & (consec_f >= settle_steps_req)
            target_settled = settled_f[target_id]
            other_mask = (jnp.arange(NUM_BINS) != target_id) & settled_f
            any_wrong = jnp.any(other_mask)
            wrong_id = jnp.argmax(other_mask.astype(jnp.int32))

            outcome = jnp.where(
                target_settled,
                jnp.int32(OUTCOME_IN),
                jnp.where(
                    any_wrong,
                    jnp.int32(OUTCOME_WRONG_BIN),
                    jnp.where(entered_f, jnp.int32(OUTCOME_ENTER_THEN_EXIT), jnp.int32(OUTCOME_MISS)),
                ),
            )
            settled_bin_id = jnp.where(
                target_settled,
                target_id.astype(jnp.int32),
                jnp.where(any_wrong, wrong_id.astype(jnp.int32), jnp.int32(-1)),
            )
            result = {
                "outcome": outcome,
                "settled_bin_id": settled_bin_id,
                "entered_target": entered_f,
                "crossed_mouth": crossed_f,
                "mouth_u_m": mouth_u_f,
                "wall_tunnel_count": tunnel_f,
                "final_qpos": d_f.qpos,
                "final_qvel": d_f.qvel,
            }
            if return_trajectory:
                pos_traj, vel_traj = traj
                result["positions"] = jnp.concatenate([d0.qpos[0:3][None, :], pos_traj], axis=0)
                result["lin_vels"] = jnp.concatenate([d0.qvel[0:3][None, :], vel_traj], axis=0)
            return result

        return rollout_single

    def get_batched_fn(self, batch_size: int):
        """Return JIT-compiled vmap rollout function, tracking compilations."""
        jax = self._jax
        if batch_size not in self._compiled_batches:
            single = self._build_rollout_single(return_trajectory=False)
            vmapped = jax.vmap(single)

            def wrapped(*args):
                self.recompile_count += 1
                return vmapped(*args)

            self._compiled_batches[batch_size] = jax.jit(wrapped)
        return self._compiled_batches[batch_size]

    def rollout_single_with_trajectory(
        self,
        qpos0: np.ndarray,
        qvel0: np.ndarray,
        *,
        bin_pos: np.ndarray | None = None,
        bin_quat_wxyz: np.ndarray | None = None,
        target_id: int = 1,
        aero: AeroParams | None = None,
    ) -> dict[str, Any]:
        jnp = self._jnp
        if bin_pos is None or bin_quat_wxyz is None:
            d_pos, d_quat = default_bin_layout()
            bin_pos = d_pos if bin_pos is None else np.asarray(bin_pos, dtype=np.float32)
            bin_quat_wxyz = d_quat if bin_quat_wxyz is None else np.asarray(bin_quat_wxyz, dtype=np.float32)
        aero_cfg = aero if aero is not None else AeroParams(mass_kg=self.specimen.mass_kg, k_max=0.15)
        if self._compiled_traj_fn is None:
            self._compiled_traj_fn = self._jax.jit(self._build_rollout_single(return_trajectory=True))
        out = self._compiled_traj_fn(
            jnp.asarray(qpos0, dtype=jnp.float32),
            jnp.asarray(qvel0, dtype=jnp.float32),
            jnp.asarray(bin_pos, dtype=jnp.float32),
            jnp.asarray(bin_quat_wxyz, dtype=jnp.float32),
            jnp.asarray(target_id, dtype=jnp.int32),
            jnp.asarray(aero_cfg.mass_kg, dtype=jnp.float32),
            jnp.asarray(aero_cfg.k_max, dtype=jnp.float32),
            jnp.asarray(aero_cfg.a_side_m2, dtype=jnp.float32),
            jnp.asarray(aero_cfg.a_end_m2, dtype=jnp.float32),
            jnp.asarray(aero_cfg.a_max_m2, dtype=jnp.float32),
            jnp.asarray(aero_cfg.a_min_ratio, dtype=jnp.float32),
            jnp.asarray(aero_cfg.area_face_xyz_m2, dtype=jnp.float32),
            jnp.asarray(aero_cfg.r_cp_body_m, dtype=jnp.float32),
            jnp.asarray(aero_cfg.c_omega_nms_per_rad, dtype=jnp.float32),
            jnp.asarray(aero_cfg.v_air_world_mps, dtype=jnp.float32),
        )
        res = {k: np.asarray(v) for k, v in out.items()}
        res["times"] = np.arange(self.n_steps + 1, dtype=np.float64) * self.dt_s
        return res

    def rollout_batch(self, batch: dict[str, Any]) -> dict[str, Any]:
        """Run a batched rollout over leading dim B."""
        jnp = self._jnp
        qpos0 = jnp.asarray(batch["qpos0"], dtype=jnp.float32)
        batch_size = int(qpos0.shape[0])
        fn = self.get_batched_fn(batch_size)
        return fn(
            qpos0,
            jnp.asarray(batch["qvel0"], dtype=jnp.float32),
            jnp.asarray(batch["bin_pos"], dtype=jnp.float32),
            jnp.asarray(batch["bin_quat"], dtype=jnp.float32),
            jnp.asarray(batch["target_id"], dtype=jnp.int32),
            jnp.asarray(batch["mass_kg"], dtype=jnp.float32),
            jnp.asarray(batch["k_max"], dtype=jnp.float32),
            jnp.asarray(batch["a_side_m2"], dtype=jnp.float32),
            jnp.asarray(batch["a_end_m2"], dtype=jnp.float32),
            jnp.asarray(batch["a_max_m2"], dtype=jnp.float32),
            jnp.asarray(batch["a_min_ratio"], dtype=jnp.float32),
            jnp.asarray(batch["area_face_xyz_m2"], dtype=jnp.float32),
            jnp.asarray(batch["r_cp_body_m"], dtype=jnp.float32),
            jnp.asarray(batch["c_omega"], dtype=jnp.float32),
            jnp.asarray(batch["v_air_world_mps"], dtype=jnp.float32),
        )

    def make_batch_inputs(
        self,
        batch_size: int,
        *,
        seed: int = 0,
        bin_pos: np.ndarray | None = None,
        bin_quat_wxyz: np.ndarray | None = None,
        target_id: int = 1,
        v0_mps: float = 1.65870,
        theta_deg: float = 20.0,
    ) -> dict[str, Any]:
        """Construct deterministic DR batch inputs aimed at target bin mouth."""
        from sim.mujoco_throw.dr import sample_dr_params

        jnp = self._jnp
        dr = sample_dr_params(seed, batch_size)
        if bin_pos is None or bin_quat_wxyz is None:
            d_pos, d_quat = default_bin_layout()
            bin_pos = d_pos if bin_pos is None else np.asarray(bin_pos, dtype=np.float32)
            bin_quat_wxyz = d_quat if bin_quat_wxyz is None else np.asarray(bin_quat_wxyz, dtype=np.float32)

        qpos0 = np.zeros((batch_size, 7), dtype=np.float32)
        qpos0[:, 3] = 1.0
        qpos0[:, 0:3] = dr["grasp_offset_m"].astype(np.float32)

        qvel0 = np.zeros((batch_size, 6), dtype=np.float32)
        th = math.radians(theta_deg) + dr["angle_err_rad"][:, 0]
        az = dr["angle_err_rad"][:, 1]
        v = v0_mps * dr["speed_scale"]
        qvel0[:, 0] = (v * np.cos(th) * np.cos(az)).astype(np.float32)
        qvel0[:, 1] = (v * np.cos(th) * np.sin(az)).astype(np.float32)
        qvel0[:, 2] = (v * np.sin(th)).astype(np.float32)
        qvel0[:, 3:6] = dr["extra_spin_radps"].astype(np.float32)

        return {
            "qpos0": jnp.asarray(qpos0),
            "qvel0": jnp.asarray(qvel0),
            "bin_pos": jnp.asarray(np.broadcast_to(bin_pos[None, ...], (batch_size, NUM_BINS, 3)).copy(), dtype=jnp.float32),
            "bin_quat": jnp.asarray(np.broadcast_to(bin_quat_wxyz[None, ...], (batch_size, NUM_BINS, 4)).copy(), dtype=jnp.float32),
            "target_id": jnp.full((batch_size,), int(target_id), dtype=jnp.int32),
            "mass_kg": jnp.asarray(dr["mass_kg"], dtype=jnp.float32),
            "k_max": jnp.asarray(dr["k_max"], dtype=jnp.float32),
            "a_side_m2": jnp.asarray(dr["a_max_m2"], dtype=jnp.float32),
            "a_end_m2": jnp.asarray(dr["a_min_m2"], dtype=jnp.float32),
            "a_max_m2": jnp.asarray(dr["a_max_m2"], dtype=jnp.float32),
            "a_min_ratio": jnp.asarray(dr["a_min_ratio"], dtype=jnp.float32),
            "area_face_xyz_m2": jnp.zeros((batch_size, 3), dtype=jnp.float32),
            "r_cp_body_m": jnp.asarray(dr["r_cp_body_m"], dtype=jnp.float32),
            "c_omega": jnp.asarray(dr["c_omega"], dtype=jnp.float32),
            "v_air_world_mps": jnp.zeros((batch_size, 3), dtype=jnp.float32),
        }
