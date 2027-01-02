"""End-to-end bench workflows composing sort_motion, sort_perception, and sort_task."""
from __future__ import annotations

import hashlib
import json
import os
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from sort_motion.adapters.doosan_ros import (
    DoosanBenchClient,
    JointStateRecorder,
    move_joint_settled,
    move_line,
)
from sort_motion.adapters.executor import run_gripper_drl, run_whip_swing_drl
from sort_motion.core.limits import (
    GRASP_TARGET_PULSE,
    HOME_POSJ,
    LONG_MAX_VEL_SCALE,
    LONG_MIN_VEL_SCALE,
    MAX_FLANGE_SPEED_MPS,
    MAX_VEL_SCALE,
    MIN_VEL_SCALE,
    OPEN_PULSE,
    TRANS_HOME_TO_Y,
)
from sort_motion.core.planner import plan_whip_throw
from sort_motion.core.profiles import long_vel_acc_for_scale, whip_vel_acc_for_scale
from sort_motion.core.refine import refine_plan_from_stage_a
from sort_motion.motion_adapter import check_posx_vs_fk, posx_to_T
from sort_perception.adapters.dashboard_source import LocalDashboardClient
from sort_perception.core.apriltag import detect_apriltag_36h11, detect_aruco_diag
from sort_perception.core.calibration import load_verified_calibration
from sort_perception.core.can_locator import (
    AmbiguousTargetError,
    CLASS_NOMINAL_HEIGHT_MM,
    CLASS_TAG_IDS,
    DEFAULT_Z_TABLE_MM,
    NOMINAL_CAN_HEIGHT_MM,
    NoTargetFoundError,
    clamp_grasp_z_flange_mm,
    draw_bin_overlay,
    draw_can_view2_overlay,
    estimate_can_stereo_z_top_mm,
    pick_matching_can,
    select_isolated_can,
    select_isolated_target,
    select_target_near_xy,
)
from sort_perception.core.geometry import fuse_poses, marker_to_mouth_T, pixel_ray_base, project_pixel_to_z
from sort_task.bench.landing_cam import LandingCamRecorder
from sort_task.bench.poses import (
    SCAN_Y_POSES,
    VERIFY_FLANGE_XYZ_MM,
    build_360_scan_poses,
    build_directional_scan_poses,
    build_safe_j1_transit_waypoints,
    validate_scan_bins_spec,
)

TAG_ID_TO_CLASS: dict[int, str] = {0: "pet", 1: "can", 2: "other"}
BIN_DEFAULT_PHYSICS: dict[str, dict[str, Any]] = {
    "pet": {"profile": "long", "k_drag": 0.25, "v_eff": 0.96, "tau_lead_s": 0.305},
    "can": {"profile": "long", "k_drag": 0.32, "v_eff": 0.93, "tau_lead_s": 0.310},
    "other": {"profile": "auto", "k_drag": 0.25, "v_eff": 0.96, "tau_lead_s": 0.305},
}
from sort_task.core.guards import (
    evaluate_grasp_verify,
    evaluate_preflight_dashboard,
    evaluate_preflight_robot_ready,
    evaluate_preflight_robot_state,
    select_valid_scan_tag_id,
    validate_stage_a_doc,
    validate_stage_a_outcome,
)
from sort_task.core.records import write_joint_csv


def _emit_event(phase: str, message: str, **extra: Any) -> None:
    payload = {"ts": datetime.now(timezone.utc).isoformat(), "phase": phase, "message": message, **extra}
    print(f"SORT_EVENT {json.dumps(payload, ensure_ascii=False)}", flush=True)


def _atomic_write_text(path: Path, text: str) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fp:
            fp.write(text)
        os.replace(tmp_name, path)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def _load_validated_stage_a(path: Path, expected_tag_id: int | None = None) -> tuple[dict[str, Any], dict[str, Any]]:
    doc = json.loads(Path(path).read_text(encoding="utf-8"))
    ok, reason = validate_stage_a_doc(doc, expected_tag_id=expected_tag_id)
    if not ok:
        raise RuntimeError(f"stage-a 검증 실패 ({path}): {reason}")
    return doc, doc["refined_plan"]


def _apply_plan_overrides(plan: dict[str, Any], args) -> dict[str, Any]:
    out = dict(plan)
    vs_limit = LONG_MAX_VEL_SCALE if str(out.get("profile") or "c45") == "long" else MAX_VEL_SCALE
    if float(out["vel_scale"]) > vs_limit:
        raise RuntimeError(f"vel_scale 안전 상한 초과: {out['vel_scale']}")
    if args.trig_j5_override is not None:
        trig = float(args.trig_j5_override)
        if not (-120.0 <= trig <= 10.0):
            raise RuntimeError(f"trig_j5_override 범위 오류: {trig} (-120..10 deg)")
        out["trig_j5_deg"] = trig
    if args.vel_scale_override is not None:
        is_long = str(out.get("profile") or "c45") == "long"
        vs_min = LONG_MIN_VEL_SCALE if is_long else MIN_VEL_SCALE
        vs_max = LONG_MAX_VEL_SCALE if is_long else MAX_VEL_SCALE
        vs_ov = float(args.vel_scale_override)
        if not (vs_min <= vs_ov <= vs_max):
            raise RuntimeError(f"vel_scale_override 범위 오류: {vs_ov} not in [{vs_min}, {vs_max}]")
        vel_dps, acc_dps2 = long_vel_acc_for_scale(vs_ov) if is_long else whip_vel_acc_for_scale(vs_ov)
        out["vel_scale"] = round(vs_ov, 4)
        out["vel_dps"] = vel_dps
        out["acc_dps2"] = acc_dps2
    return out


def preflight_check(
    bot: DoosanBenchClient,
    dash: LocalDashboardClient,
    dashboard_job_id: str | None = None,
) -> dict[str, Any]:
    allow_id = None
    if dashboard_job_id:
        job_token = os.environ.get("SORT_DASHBOARD_JOB_TOKEN", "").strip()
        if not job_token:
            raise RuntimeError("대시보드 작업 토큰(SORT_DASHBOARD_JOB_TOKEN)이 없습니다.")
        if not dash.verify_sort_job(str(dashboard_job_id), job_token):
            raise RuntimeError("대시보드 일회성 작업 권한 검증에 실패했습니다.")
        allow_id = str(dashboard_job_id)
    dash_info = evaluate_preflight_dashboard(dash.get_state(), allow_armed_job_id=allow_id)
    st = bot.get_status()
    evaluate_preflight_robot_state(st)
    if st["robot_mode"] != 1:
        bot.ensure_autonomous_mode()
        st = bot.get_status()
    evaluate_preflight_robot_ready(st)
    return {
        "robot_status": st,
        "dashboard_lock": dash_info["dashboard_lock"],
        "vision_frame_id": dash_info["vision_frame_id"],
    }


def run_scan_bin(args) -> int:
    import rclpy

    cal = load_verified_calibration(args.cal_dir)
    rclpy.init()
    node = rclpy.create_node("marker_scan_bin")
    try:
        bot = DoosanBenchClient(node, args.ns)
        rec = JointStateRecorder(node, args.ns)
        with LocalDashboardClient(port=args.dashboard_port, pin_file=args.pin_file) as dash:
            job_id = getattr(args, "dashboard_job_id", None)
            pre = preflight_check(bot, dash, dashboard_job_id=job_id)
            _emit_event("PREFLIGHT", "통 스캔 사전 점검 완료", target_tag_id=args.target_tag_id)
            print("PREFLIGHT OK:", json.dumps(pre["robot_status"]))

            q_now0 = bot.get_current_posj()
            if max(abs(a - b) for a, b in zip(q_now0, SCAN_Y_POSES[0][1])) >= 2.0:
                move_joint_settled(bot, rec, node, rclpy, TRANS_HOME_TO_Y, vel=20.0, acc=40.0)
            chosen_scan = None
            diag_notes: list[dict[str, Any]] = []
            saved_fallback_img = None

            for pose_name, q_scan in SCAN_Y_POSES:
                _emit_event("SCAN", f"통 스캔 중: {pose_name}", pose=pose_name)
                print(f"Scanning at {pose_name}: {q_scan}")
                move_joint_settled(bot, rec, node, rclpy, q_scan, vel=20.0, acc=40.0)
                time.sleep(0.35)
                q_now = bot.get_current_posj()
                px_now = bot.get_current_posx()
                pos_err, rot_err = check_posx_vs_fk(px_now, q_now)
                T_base_ee = posx_to_T(px_now)
                T_base_cam = T_base_ee @ cal["T_ee_cam"]

                st_f = dash.wait_fresh_state(min_advances=2, timeout_s=4.0)
                frames = dash.grab_distinct_raw_frames(n=10, min_frame_id=int(st_f["vision"]["frame_id"]), timeout_s=6.0)
                q_after = bot.get_current_posj()
                drift = max(abs(a - b) for a, b in zip(q_now, q_after))
                if drift > 0.5:
                    raise RuntimeError(f"스캔 중 관절 흔들림 감지: {drift:.2f} deg")

                per_id: dict[int, list[dict[str, Any]]] = {}
                aruco_seen: set[int] = set()
                for _, img in frames:
                    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
                    dets = detect_apriltag_36h11(gray, cal["K"], cal["dist"], tag_size_m=args.tag_size_m)
                    for d in dets:
                        per_id.setdefault(d["id"], []).append(d)
                    if not dets:
                        aruco_seen.update(detect_aruco_diag(gray))

                counts = {str(k): len(v) for k, v in per_id.items()}
                diag_notes.append({"pose": pose_name, "apriltag_counts": counts, "aruco_4x4_50": sorted(aruco_seen)})
                print(f"  {pose_name}: apriltag={counts}, aruco4x4={sorted(aruco_seen)}, px_fk_err=({pos_err:.2f}mm, {rot_err:.2f}deg)")
                if saved_fallback_img is None:
                    saved_fallback_img = (pose_name, frames[-1][1].copy())

                tid = select_valid_scan_tag_id({mid: len(lst) for mid, lst in per_id.items()}, target_tag_id=args.target_tag_id, min_frames=8)
                if tid is not None:
                    T_cm_list = [d["T_cam_marker"] for d in per_id[tid]]
                    T_cm_fused, stats = fuse_poses(T_cm_list)
                    T_base_marker = T_base_cam @ T_cm_fused
                    T_base_mouth = T_base_marker @ marker_to_mouth_T(args.mouth_dy_m, args.mouth_dz_m)
                    reproj_mean = float(np.mean([d["reproj_px"] for d in per_id[tid]]))
                    edge_min = float(np.min([d["min_edge_px"] for d in per_id[tid]]))
                    margin_min = float(np.min([d["min_margin_px"] for d in per_id[tid]]))
                    ov = draw_bin_overlay(frames[-1][1], cal["K"], cal["dist"], T_base_cam, T_base_marker, T_base_mouth, tid, args.tag_size_m)
                    cv2.imwrite(str(args.overlay_out), ov)
                    chosen_scan = {
                        "pose_name": pose_name,
                        "pose_posj_deg": q_now,
                        "pose_posx_mm_deg": px_now,
                        "px_vs_fk_err": {"pos_mm": round(pos_err, 3), "rot_deg": round(rot_err, 3)},
                        "tag_id": tid,
                        "all_detected_counts": counts,
                        "tag_size_m": float(args.tag_size_m),
                        "mouth_dy_m": float(args.mouth_dy_m),
                        "mouth_dz_m": float(args.mouth_dz_m),
                        "fuse_stats": stats,
                        "reproj_px_mean": round(reproj_mean, 3),
                        "min_edge_px": round(edge_min, 1),
                        "min_margin_px": round(margin_min, 1),
                        "marker_up_z": round(float(T_base_marker[2, 1]), 4),
                        "marker_normal_base": [round(float(x), 4) for x in T_base_marker[:3, 2]],
                        "marker_pos_base_m": [round(float(x), 4) for x in T_base_marker[:3, 3]],
                        "T_base_cam": T_base_cam.tolist(),
                        "T_base_marker": T_base_marker.tolist(),
                        "T_base_mouth": T_base_mouth.tolist(),
                        "g_xyz_m": [round(float(x), 4) for x in T_base_mouth[:3, 3]],
                    }
                    break

            move_joint_settled(bot, rec, node, rclpy, TRANS_HOME_TO_Y, vel=20.0, acc=40.0)
            move_joint_settled(bot, rec, node, rclpy, HOME_POSJ, vel=20.0, acc=40.0)

            if chosen_scan is None:
                if saved_fallback_img is not None:
                    cv2.imwrite(str(args.overlay_out), saved_fallback_img[1])
                out = {"ts": datetime.now(timezone.utc).isoformat(), "found": False, "diag": diag_notes}
                _atomic_write_text(args.out_json, json.dumps(out, ensure_ascii=False, indent=2) + "\n")
                _emit_event("FAILED", "AprilTag 통 마커를 찾지 못했습니다.", found=False)
                print("NO_APRILTAG_FOUND:", json.dumps(out, ensure_ascii=False, indent=2))
                return 2

            plan = plan_whip_throw(
                chosen_scan["g_xyz_m"],
                k_drag=args.k_drag,
                tau_lead_s=args.tau_lead_s,
                profile=args.profile,
                v_eff=args.v_eff,
            )
            out = {
                "ts": datetime.now(timezone.utc).isoformat(),
                "found": True,
                "scan": chosen_scan,
                "plan_preview": plan,
                "diag": diag_notes,
                "overlay_path": str(args.overlay_out),
            }
            _atomic_write_text(args.out_json, json.dumps(out, ensure_ascii=False, indent=2) + "\n")
            _emit_event(
                "DONE",
                f"통 스캔 완료: TAG#{chosen_scan['tag_id']} R={plan.get('R_bin_m')}m",
                tag_id=chosen_scan["tag_id"],
                feasible=bool(plan.get("feasible")),
                overlay_path=str(args.overlay_out),
            )
            print(json.dumps(out, ensure_ascii=False, indent=2))
            return 0 if plan.get("feasible") else 3
    finally:
        node.destroy_node()
        rclpy.shutdown()


def _is_better_tag_obs(cand: dict[str, Any], prev: dict[str, Any]) -> bool:
    c_key = (int(cand["frame_count"]), -float(cand["reproj_px_mean"]), float(cand["min_edge_px"]))
    p_key = (int(prev["frame_count"]), -float(prev["reproj_px_mean"]), float(prev["min_edge_px"]))
    return c_key > p_key


def run_scan_bins(args) -> int:
    import rclpy

    spec = validate_scan_bins_spec(
        mode=args.mode,
        yaw_deg=args.yaw_deg,
        span_deg=args.span_deg,
        step_deg=args.step_deg,
        pitches=args.pitches,
        target_cls=args.target_cls,
    )
    seq = (
        build_360_scan_poses(step_deg=spec["step_deg"], pitches=spec["pitches"])
        if spec["mode"] == "full360"
        else build_directional_scan_poses(
            yaw_deg=spec["yaw_deg"],
            span_deg=spec["span_deg"],
            pitches=spec["pitches"],
            step_deg=spec["step_deg"],
        )
    )
    target_ids = (
        [CLASS_TAG_IDS[spec["target_cls"]]]
        if spec["target_cls"] != "all"
        else [0, 1, 2]
    )
    target_id_set = set(target_ids)
    cache_dir = Path(args.cache_dir)
    cache_dir.mkdir(parents=True, exist_ok=True)
    try:
        os.chmod(cache_dir, 0o700)
    except OSError:
        pass

    cal = load_verified_calibration(args.cal_dir)
    rclpy.init()
    node = rclpy.create_node("marker_scan_bins")
    try:
        bot = DoosanBenchClient(node, args.ns)
        rec = JointStateRecorder(node, args.ns)
        with LocalDashboardClient(port=args.dashboard_port, pin_file=args.pin_file) as dash:
            job_id = getattr(args, "dashboard_job_id", None)
            preflight_check(bot, dash, dashboard_job_id=job_id)
            _emit_event(
                "PREFLIGHT",
                f"통 탐색 사전 점검 완료 ({spec['mode']})",
                mode=spec["mode"],
                target_cls=spec["target_cls"],
                pose_total=spec["scan_pose_count"],
            )

            q_now0 = bot.get_current_posj()
            if seq:
                for wp in build_safe_j1_transit_waypoints(q_now0[0], seq[0]["posj"][0]):
                    move_joint_settled(bot, rec, node, rclpy, wp, vel=20.0, acc=40.0)

            best_by_tag: dict[int, dict[str, Any]] = {}
            diag_notes: list[dict[str, Any]] = []
            scan_idx = 0
            scan_total = spec["scan_pose_count"]
            cur_j1 = float(q_now0[0])

            for item in seq:
                q_scan = item["posj"]
                if item["transit"]:
                    move_joint_settled(bot, rec, node, rclpy, q_scan, vel=20.0, acc=40.0)
                    cur_j1 = float(q_scan[0])
                    continue

                scan_idx += 1
                found_names = sorted(TAG_ID_TO_CLASS[tid] for tid in best_by_tag if tid in TAG_ID_TO_CLASS)
                _emit_event(
                    "SCAN",
                    f"통 탐색 {scan_idx}/{scan_total}: J1={item['yaw_deg']:.0f}° ({item['pitch']})",
                    pose_idx=scan_idx,
                    pose_total=scan_total,
                    pose_name=item["name"],
                    yaw_deg=item["yaw_deg"],
                    pitch=item["pitch"],
                    found_bins=found_names,
                )
                move_joint_settled(bot, rec, node, rclpy, q_scan, vel=20.0, acc=40.0)
                time.sleep(0.35)
                q_now = bot.get_current_posj()
                cur_j1 = float(q_now[0])
                px_now = bot.get_current_posx()
                pos_err, rot_err = check_posx_vs_fk(px_now, q_now)
                T_base_ee = posx_to_T(px_now)
                T_base_cam = T_base_ee @ cal["T_ee_cam"]

                st_f = dash.wait_fresh_state(min_advances=2, timeout_s=4.0)
                frames = dash.grab_distinct_raw_frames(n=10, min_frame_id=int(st_f["vision"]["frame_id"]), timeout_s=6.0)
                q_after = bot.get_current_posj()
                drift = max(abs(a - b) for a, b in zip(q_now, q_after))
                if drift > 0.5:
                    raise RuntimeError(f"탐색 중 관절 흔들림 감지: {drift:.2f} deg")

                per_id: dict[int, list[dict[str, Any]]] = {}
                for _, img in frames:
                    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
                    dets = detect_apriltag_36h11(gray, cal["K"], cal["dist"], tag_size_m=args.tag_size_m)
                    for d in dets:
                        per_id.setdefault(d["id"], []).append(d)

                counts = {str(k): len(v) for k, v in per_id.items()}
                diag_notes.append({"pose": item["name"], "yaw_deg": item["yaw_deg"], "pitch": item["pitch"], "apriltag_counts": counts})

                for tid, obs_list in per_id.items():
                    if tid not in target_id_set or len(obs_list) < 8:
                        continue
                    T_cm_list = [d["T_cam_marker"] for d in obs_list]
                    T_cm_fused, stats = fuse_poses(T_cm_list)
                    T_base_marker = T_base_cam @ T_cm_fused
                    T_base_mouth = T_base_marker @ marker_to_mouth_T(args.mouth_dy_m, args.mouth_dz_m)
                    reproj_mean = float(np.mean([d["reproj_px"] for d in obs_list]))
                    edge_min = float(np.min([d["min_edge_px"] for d in obs_list]))
                    margin_min = float(np.min([d["min_margin_px"] for d in obs_list]))
                    cand = {
                        "pose_name": item["name"],
                        "pose_posj_deg": q_now,
                        "pose_posx_mm_deg": px_now,
                        "px_vs_fk_err": {"pos_mm": round(pos_err, 3), "rot_deg": round(rot_err, 3)},
                        "tag_id": tid,
                        "frame_count": len(obs_list),
                        "all_detected_counts": counts,
                        "tag_size_m": float(args.tag_size_m),
                        "mouth_dy_m": float(args.mouth_dy_m),
                        "mouth_dz_m": float(args.mouth_dz_m),
                        "fuse_stats": stats,
                        "reproj_px_mean": round(reproj_mean, 3),
                        "min_edge_px": round(edge_min, 1),
                        "min_margin_px": round(margin_min, 1),
                        "marker_up_z": round(float(T_base_marker[2, 1]), 4),
                        "marker_normal_base": [round(float(x), 4) for x in T_base_marker[:3, 2]],
                        "marker_pos_base_m": [round(float(x), 4) for x in T_base_marker[:3, 3]],
                        "T_base_cam": T_base_cam.tolist(),
                        "T_base_marker": T_base_marker.tolist(),
                        "T_base_mouth": T_base_mouth.tolist(),
                        "g_xyz_m": [round(float(x), 4) for x in T_base_mouth[:3, 3]],
                        "overlay_img": draw_bin_overlay(
                            frames[-1][1], cal["K"], cal["dist"], T_base_cam, T_base_marker, T_base_mouth, tid, args.tag_size_m
                        ),
                    }
                    prev = best_by_tag.get(tid)
                    if prev is None or _is_better_tag_obs(cand, prev):
                        best_by_tag[tid] = cand

                # Early exit when single target is sharply captured, or all 3 tags captured cleanly.
                if spec["target_cls"] != "all":
                    tid_want = CLASS_TAG_IDS[spec["target_cls"]]
                    if tid_want in best_by_tag and float(best_by_tag[tid_want]["reproj_px_mean"]) <= 2.5:
                        break
                elif len(best_by_tag) == len(target_id_set) and all(
                    float(best_by_tag[t]["reproj_px_mean"]) <= 2.5 for t in target_id_set
                ):
                    break

            _emit_event("RETURN_HOME", "HOME 자세 복귀 중", found_bins=sorted(TAG_ID_TO_CLASS[t] for t in best_by_tag if t in TAG_ID_TO_CLASS))
            for wp in build_safe_j1_transit_waypoints(cur_j1, 0.0):
                move_joint_settled(bot, rec, node, rclpy, wp, vel=20.0, acc=40.0)
            move_joint_settled(bot, rec, node, rclpy, HOME_POSJ, vel=20.0, acc=40.0)

            now_iso = datetime.now(timezone.utc).isoformat()
            per_bin: dict[str, Any] = {}
            found_bins: list[str] = []
            missing_bins: list[str] = []
            for tid in target_ids:
                cls_name = TAG_ID_TO_CLASS[tid]
                obs = best_by_tag.get(tid)
                if obs is None:
                    missing_bins.append(cls_name)
                    per_bin[cls_name] = {"found": False, "tag_id": tid}
                    continue
                found_bins.append(cls_name)
                ov_path = cache_dir / f"scan_{cls_name}_overlay.png"
                sc_path = cache_dir / f"scan_{cls_name}_result.json"
                sa_path = cache_dir / f"stage_a_{cls_name}_result.json"
                ov_img = obs.pop("overlay_img")
                cv2.imwrite(str(ov_path), ov_img)
                phys = BIN_DEFAULT_PHYSICS[cls_name]
                plan = plan_whip_throw(
                    obs["g_xyz_m"],
                    k_drag=phys["k_drag"],
                    tau_lead_s=phys["tau_lead_s"],
                    profile=phys["profile"],
                    v_eff=phys["v_eff"],
                )
                doc = {
                    "ts": now_iso,
                    "found": True,
                    "scan": obs,
                    "plan_preview": plan,
                    "diag": diag_notes,
                    "overlay_path": str(ov_path),
                }
                _atomic_write_text(sc_path, json.dumps(doc, ensure_ascii=False, indent=2) + "\n")
                try:
                    os.chmod(sc_path, 0o600)
                except OSError:
                    pass
                if sa_path.exists():
                    try:
                        sa_path.unlink()
                    except OSError:
                        pass
                per_bin[cls_name] = {
                    "found": True,
                    "tag_id": tid,
                    "pose_name": obs["pose_name"],
                    "reproj_px_mean": obs["reproj_px_mean"],
                    "g_xyz_m": obs["g_xyz_m"],
                    "j1_throw_deg": plan.get("j1_throw_deg"),
                    "throw_feasible": bool(plan.get("feasible")),
                    "reason": plan.get("detail") or plan.get("reason"),
                    "overlay_path": str(ov_path),
                }

            status = "no_detection" if not found_bins else ("completed" if not missing_bins else "partial")
            summary = {
                "ts": now_iso,
                "mode": spec["mode"],
                "status": status,
                "found_bins": found_bins,
                "missing_bins": missing_bins,
                "per_bin": per_bin,
                "diag": diag_notes,
            }
            if args.out_json is not None:
                _atomic_write_text(Path(args.out_json), json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
            _emit_event(
                "DONE",
                f"통 탐색 완료 ({len(found_bins)}/{len(target_ids)} 발견): {', '.join(b.upper() for b in found_bins) or '없음'}",
                ok=True,
                status=status,
                found_bins=found_bins,
                missing_bins=missing_bins,
                per_bin=per_bin,
                pose_idx=scan_idx,
                pose_total=scan_total,
            )
            print(json.dumps(summary, ensure_ascii=False, indent=2))
            return 0
    finally:
        node.destroy_node()
        rclpy.shutdown()


def run_stage_a(args) -> int:
    import rclpy

    scan_raw = args.scan_json.read_text(encoding="utf-8")
    scan_sha256 = hashlib.sha256(scan_raw.encode("utf-8")).hexdigest()
    scan_doc = json.loads(scan_raw)
    if not scan_doc.get("found"):
        raise RuntimeError("scan-bin 결과에 마커 검출 성공 기록이 없습니다.")
    scan = scan_doc["scan"]
    T_base_marker = np.array(scan["T_base_marker"], dtype=np.float64)
    dy = scan["mouth_dy_m"] if args.mouth_dy_m is None else float(args.mouth_dy_m)
    dz = scan["mouth_dz_m"] if args.mouth_dz_m is None else float(args.mouth_dz_m)
    T_base_mouth = T_base_marker @ marker_to_mouth_T(dy, dz)
    g_xyz = [float(x) for x in T_base_mouth[:3, 3]]

    plan = plan_whip_throw(g_xyz, k_drag=args.k_drag, tau_lead_s=args.tau_lead_s, profile=args.profile, v_eff=args.v_eff)
    if not plan.get("feasible"):
        _emit_event("FAILED", "Stage A 초기 계획 불가", reason=plan.get("reason"))
        print(json.dumps({"ok": False, "plan": plan}, ensure_ascii=False, indent=2))
        return 3

    rclpy.init()
    node = rclpy.create_node("marker_stage_a")
    try:
        bot = DoosanBenchClient(node, args.ns)
        rec = JointStateRecorder(node, args.ns)
        with LocalDashboardClient(port=args.dashboard_port, pin_file=args.pin_file) as dash:
            preflight_check(bot, dash, dashboard_job_id=getattr(args, "dashboard_job_id", None))
            _emit_event("PREFLIGHT", f"Stage A 빈손 보정 시작: TAG#{scan['tag_id']}", tag_id=scan["tag_id"])
            wps = plan["waypoints"]
            move_joint_settled(bot, rec, node, rclpy, wps["p_mid_trans"], vel=20.0, acc=40.0)
            move_joint_settled(bot, rec, node, rclpy, wps["p_pre_start"], vel=20.0, acc=40.0)
            move_joint_settled(bot, rec, node, rclpy, wps["p_start"], vel=20.0, acc=40.0)

            _emit_event("STAGE_A_SWING", "빈손 보정 스윙 실행 중", profile=plan.get("profile"))
            res = run_whip_swing_drl(bot, rec, node, rclpy, plan, pre_close_pulse=380, label="stageA_empty")
            stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
            csv_path = args.out_dir / f"marker_stageA_empty_{stamp}.csv"
            write_joint_csv(csv_path, res["times_rel"], res["posj"])

            _emit_event("RETURN_HOME", "HOME 자세 복귀 중")
            if plan.get("profile") == "long":
                move_joint_settled(bot, rec, node, rclpy, wps["p_return_mid"], vel=20.0, acc=40.0)
            else:
                move_joint_settled(bot, rec, node, rclpy, wps["p_pre_start"], vel=20.0, acc=40.0)
            move_joint_settled(bot, rec, node, rclpy, wps["p_mid_trans"], vel=20.0, acc=40.0)
            move_joint_settled(bot, rec, node, rclpy, HOME_POSJ, vel=20.0, acc=40.0)

            if not validate_stage_a_outcome(res, max_flange_speed_mps=MAX_FLANGE_SPEED_MPS):
                raise RuntimeError(
                    f"Stage A 검증 실패: marker={res['marker']}, fired={res['fired']}, "
                    f"final_pulse={res['final_pos_pulse']}, v_fl={res['v_flange_peak_mps']}"
                )

            refined = refine_plan_from_stage_a(
                plan,
                res["times_rel"],
                res["posj"],
                res["q_fire_j5_drl"],
                g_xyz,
                k_drag=args.k_drag,
                tau_gripper_s=args.tau_gripper_s,
                v_eff=args.v_eff,
            )
            out = {
                "ts": datetime.now(timezone.utc).isoformat(),
                "scan_ts": scan_doc.get("ts"),
                "scan_sha256": scan_sha256,
                "ok": bool(refined.get("feasible")),
                "scan_pose_name": scan["pose_name"],
                "scan_pose_posj_deg": scan["pose_posj_deg"],
                "tag_id": scan["tag_id"],
                "mouth_dy_m": dy,
                "mouth_dz_m": dz,
                "g_xyz_m": [round(v, 4) for v in g_xyz],
                "marker_pos_base_m": scan.get("marker_pos_base_m"),
                "marker_normal_base": scan.get("marker_normal_base"),
                "T_base_mouth": T_base_mouth.tolist(),
                "initial_plan": plan,
                "stage_a": {k: v for k, v in res.items() if k not in ("times_rel", "posj")},
                "stage_a_csv": str(csv_path),
                "refined_plan": refined,
            }
            _atomic_write_text(args.out_json, json.dumps(out, ensure_ascii=False, indent=2) + "\n")
            _emit_event(
                "DONE" if refined.get("feasible") else "FAILED",
                f"Stage A 완료: vel_scale={refined.get('vel_scale')} trig_j5={refined.get('trig_j5_deg')}",
                tag_id=scan["tag_id"],
                feasible=bool(refined.get("feasible")),
                vel_scale=refined.get("vel_scale"),
                trig_j5_deg=refined.get("trig_j5_deg"),
            )
            print(json.dumps(out, ensure_ascii=False, indent=2))
            return 0 if refined.get("feasible") else 3
    finally:
        node.destroy_node()
        rclpy.shutdown()


def run_pick_and_throw(args) -> int:
    import rclpy

    cal = load_verified_calibration(args.cal_dir)
    target_cls_arg = str(getattr(args, "target_cls", "can"))
    target_xy_raw = getattr(args, "target_xy_mm", None)
    target_xy_mm = (float(target_xy_raw[0]), float(target_xy_raw[1])) if target_xy_raw is not None else None
    if target_xy_mm is not None and target_cls_arg == "auto":
        raise RuntimeError("--target-xy-mm 사용 시 --target-cls는 auto가 아닌 단일 클래스여야 합니다.")

    grasp_ma = int(args.grasp_current_ma)
    if not (100 <= grasp_ma <= 400):
        raise RuntimeError(f"grasp_current_ma 범위 오류: {grasp_ma} (100..400 mA)")
    open_ma = int(args.open_current_ma)
    if not (150 <= open_ma <= 660):
        raise RuntimeError(f"open_current_ma 범위 오류: {open_ma} (150..660 mA)")
    nominal_h_mm = float(getattr(args, "nominal_height_mm", NOMINAL_CAN_HEIGHT_MM))
    grasp_z_ov = getattr(args, "grasp_z_override", None)
    if grasp_z_ov is not None and not (135.0 <= float(grasp_z_ov) <= 260.0):
        raise RuntimeError(f"grasp_z_override 범위 오류: {grasp_z_ov} (135..260 mm)")
    require_vision = bool(getattr(args, "require_vision_verify", False))
    no_landing_cam = bool(getattr(args, "no_landing_cam", False))
    match_radius_mm = float(getattr(args, "target_match_radius_mm", 125.0))

    ready_docs: dict[str, tuple[dict[str, Any], dict[str, Any]]] = {}
    sa_doc: dict[str, Any] | None = None
    plan: dict[str, Any] | None = None
    if target_cls_arg == "auto":
        for cls_name, attr in (("pet", "stage_a_pet"), ("can", "stage_a_can"), ("other", "stage_a_other")):
            p = getattr(args, attr, None)
            if p is None or not Path(p).is_file():
                continue
            try:
                doc_c, plan_c = _load_validated_stage_a(Path(p), expected_tag_id=CLASS_TAG_IDS[cls_name])
                ready_docs[cls_name] = (doc_c, plan_c)
            except Exception as exc:
                print(f"SKIP CACHE {cls_name}: {exc}", flush=True)
        if not ready_docs:
            raise RuntimeError("auto 모드에 사용 가능한 보정 완료(stage-a) 통 캐시가 없습니다.")
    else:
        single_override = getattr(args, f"stage_a_{target_cls_arg}", None)
        sa_path = Path(single_override) if single_override is not None else Path(args.stage_a_json)
        sa_doc, base_plan = _load_validated_stage_a(sa_path, expected_tag_id=None)
        plan = _apply_plan_overrides(base_plan, args)

    rclpy.init()
    node = rclpy.create_node("marker_pick_and_throw")
    try:
        bot = DoosanBenchClient(node, args.ns)
        rec = JointStateRecorder(node, args.ns)
        with LocalDashboardClient(port=args.dashboard_port, pin_file=args.pin_file) as dash:
            preflight_check(bot, dash, dashboard_job_id=getattr(args, "dashboard_job_id", None))
            _emit_event("PREFLIGHT", "사전 점검 완료", target_cls=target_cls_arg, target_xy_mm=list(target_xy_mm) if target_xy_mm else None)

            _emit_event("HOME", "HOME 자세 이동")
            move_joint_settled(bot, rec, node, rclpy, HOME_POSJ, vel=20.0, acc=40.0)
            time.sleep(0.35)
            q_home = bot.get_current_posj()
            px_home = bot.get_current_posx()
            check_posx_vs_fk(px_home, q_home)
            home_ori = list(px_home[3:6])

            _emit_event("VERIFY", "VERIFY 자세 이동 및 대상 탐색")
            verify_px = [VERIFY_FLANGE_XYZ_MM[0], VERIFY_FLANGE_XYZ_MM[1], VERIFY_FLANGE_XYZ_MM[2], *home_ori]
            if not move_line(bot, verify_px, vel=(60.0, 20.0), acc=(120.0, 40.0)):
                raise RuntimeError("VERIFY_POSE 이동 실패")
            time.sleep(0.35)
            px_ver = bot.get_current_posx()
            check_posx_vs_fk(px_ver, bot.get_current_posj())
            T_bc_ver = posx_to_T(px_ver) @ cal["T_ee_cam"]
            st_ver = dash.wait_fresh_state(min_advances=3, timeout_s=8.0)
            _, img_ver_before = dash.grab_raw_snapshot()
            cv2.imwrite("/tmp/can_verify_before.jpg", img_ver_before)

            try:
                if target_xy_mm is not None:
                    target = select_target_near_xy(
                        st_ver["vision"]["detections"],
                        target_xy_mm,
                        cal["K"],
                        cal["dist"],
                        T_bc_ver,
                        z_est_mm=DEFAULT_Z_TABLE_MM + nominal_h_mm,
                        target_cls=target_cls_arg,
                        max_dist_mm=match_radius_mm,
                    )
                    target_cls = target_cls_arg
                elif target_cls_arg == "auto":
                    target = select_isolated_target(
                        st_ver["vision"]["detections"],
                        cal["K"],
                        cal["dist"],
                        T_bc_ver,
                        allowed_classes=tuple(ready_docs.keys()),
                        nominal_heights_mm=CLASS_NOMINAL_HEIGHT_MM,
                    )
                    target_cls = str(target["cls_name"])
                    sa_doc, base_plan = ready_docs[target_cls]
                    plan = _apply_plan_overrides(base_plan, args)
                    nominal_h_mm = float(CLASS_NOMINAL_HEIGHT_MM.get(target_cls, nominal_h_mm))
                else:
                    target = select_isolated_can(
                        st_ver["vision"]["detections"],
                        cal["K"],
                        cal["dist"],
                        T_bc_ver,
                        z_est_mm=DEFAULT_Z_TABLE_MM + nominal_h_mm,
                        target_cls=target_cls_arg,
                    )
                    target_cls = target_cls_arg
            except NoTargetFoundError as exc:
                _emit_event("NO_TARGET", str(exc))
                move_joint_settled(bot, rec, node, rclpy, HOME_POSJ, vel=20.0, acc=40.0)
                return 6
            except AmbiguousTargetError as exc:
                _emit_event("AMBIGUOUS_TARGET", str(exc))
                move_joint_settled(bot, rec, node, rclpy, HOME_POSJ, vel=20.0, acc=40.0)
                return 7

            assert sa_doc is not None and plan is not None
            print("SELECTED CAN:", json.dumps(target, ensure_ascii=False))
            ver_uv = (target["cx"], target["cy"])
            _emit_event(
                "VERIFY",
                f"대상 선정: {target_cls} ({target['X_est_mm']:.1f}, {target['Y_est_mm']:.1f}) mm → TAG#{sa_doc['tag_id']}",
                target_cls=target_cls,
                tag_id=sa_doc["tag_id"],
                X_est_mm=target["X_est_mm"],
                Y_est_mm=target["Y_est_mm"],
            )
            print(f"VERIFY_POSE before: ({round(ver_uv[0],1)}, {round(ver_uv[1],1)})")

            _emit_event("VIEW2", "View 2 정밀 재검출 중", target_cls=target_cls)
            tx1, ty1 = target["X_est_mm"], target["Y_est_mm"]
            v2_flange_x = float(np.clip(tx1 - 21.5, 220.0, 580.0))
            v2_flange_y = float(np.clip(ty1 - 43.3, -260.0, 280.0))
            view2_px = [v2_flange_x, v2_flange_y, 460.0, *home_ori]
            if not move_line(bot, view2_px, vel=(60.0, 20.0), acc=(120.0, 40.0)):
                raise RuntimeError("View 2 이동 실패")
            time.sleep(0.35)
            px_v2 = bot.get_current_posx()
            check_posx_vs_fk(px_v2, bot.get_current_posj())
            T_bc_v2 = posx_to_T(px_v2) @ cal["T_ee_cam"]
            st_v2 = dash.wait_fresh_state(min_advances=3, timeout_s=8.0)
            _, img_v2 = dash.grab_raw_snapshot()
            try:
                m_v2 = pick_matching_can(
                    st_v2["vision"]["detections"],
                    (tx1, ty1),
                    (DEFAULT_Z_TABLE_MM + nominal_h_mm) / 1000.0,
                    cal["K"], cal["dist"], T_bc_v2,
                    target_cls=target_cls,
                    require_unique=(target_xy_mm is not None),
                )
            except AmbiguousTargetError as exc:
                _emit_event("AMBIGUOUS_TARGET", str(exc))
                move_joint_settled(bot, rec, node, rclpy, HOME_POSJ, vel=20.0, acc=40.0)
                return 7
            if m_v2 is None:
                raise RuntimeError(f"View 2 중앙 시점에서 대상 {target_cls} 재검출 실패")

            _emit_event("STEREO", "스테레오 높이 계산 중", target_cls=target_cls)
            baseline_ver = float(np.linalg.norm(T_bc_v2[:2, 3] - T_bc_ver[:2, 3]) * 1000.0)
            stereo_pair = ("VERIFY", T_bc_ver, target["cx"], target["cy"])
            if baseline_ver < 75.0:
                lat_dx = -90.0 if v2_flange_x > 480.0 else 90.0
                lat_x = float(np.clip(v2_flange_x + lat_dx, 220.0, 600.0))
                view3_px = [lat_x, v2_flange_y, 460.0, *home_ori]
                if move_line(bot, view3_px, vel=(60.0, 20.0), acc=(120.0, 40.0)):
                    time.sleep(0.35)
                    px_v3 = bot.get_current_posx()
                    T_bc_v3 = posx_to_T(px_v3) @ cal["T_ee_cam"]
                    st_v3 = dash.wait_fresh_state(min_advances=3, timeout_s=8.0)
                    try:
                        m_v3 = pick_matching_can(
                            st_v3["vision"]["detections"],
                            (m_v2["X_mm"], m_v2["Y_mm"]),
                            (DEFAULT_Z_TABLE_MM + nominal_h_mm) / 1000.0,
                            cal["K"], cal["dist"], T_bc_v3,
                            target_cls=target_cls,
                            require_unique=(target_xy_mm is not None),
                        )
                    except AmbiguousTargetError as exc:
                        _emit_event("AMBIGUOUS_TARGET", str(exc))
                        move_joint_settled(bot, rec, node, rclpy, HOME_POSJ, vel=20.0, acc=40.0)
                        return 7
                    if m_v3 is not None:
                        stereo_pair = ("VIEW3_LAT", T_bc_v3, m_v3["cx"], m_v3["cy"])

            o1, d1 = pixel_ray_base(stereo_pair[2], stereo_pair[3], cal["K"], cal["dist"], stereo_pair[1])
            o2, d2 = pixel_ray_base(m_v2["cx"], m_v2["cy"], cal["K"], cal["dist"], T_bc_v2)
            z_top_mm, z_top_source, h_est_mm_log, skew_mm = estimate_can_stereo_z_top_mm(
                o1,
                d1,
                o2,
                d2,
                stereo_pair[0],
                nominal_height_mm=nominal_h_mm,
                apply_sidewall_boost=(target_cls == "can"),
            )

            p_can = project_pixel_to_z(m_v2["cx"], m_v2["cy"], z_top_mm / 1000.0, cal["K"], cal["dist"], T_bc_v2)
            X_can_mm, Y_can_mm = float(p_can[0] * 1000.0), float(p_can[1] * 1000.0)
            x1, y1, x2, y2 = [float(v) for v in m_v2["det"]["xyxy"]]
            p_l = project_pixel_to_z(x1, m_v2["cy"], z_top_mm / 1000.0, cal["K"], cal["dist"], T_bc_v2)
            p_r = project_pixel_to_z(x2, m_v2["cy"], z_top_mm / 1000.0, cal["K"], cal["dist"], T_bc_v2)
            d_can_mm = float(np.linalg.norm(p_r - p_l) * 1000.0)
            max_d_mm = 90.0 if target_cls == "can" else 130.0
            if not (35.0 <= d_can_mm <= max_d_mm):
                raise RuntimeError(f"View 2 {target_cls} 직경 이상: {d_can_mm:.1f} mm (35..{max_d_mm:.0f} mm)")

            vis_v2 = draw_can_view2_overlay(
                img_v2, (x1, y1, x2, y2), (m_v2["cx"], m_v2["cy"]),
                X_can_mm, Y_can_mm, z_top_mm, z_top_source, d_can_mm,
            )
            cv2.imwrite("/tmp/can_view2.jpg", vis_v2)

            z_flange_grasp = float(grasp_z_ov) if grasp_z_ov is not None else clamp_grasp_z_flange_mm(z_top_mm, offset_mm=110.0)
            can_loc = {
                "X_can_mm": round(X_can_mm, 2),
                "Y_can_mm": round(Y_can_mm, 2),
                "z_top_mm": round(z_top_mm, 2),
                "z_top_source": z_top_source,
                "stereo_h_est_mm": h_est_mm_log,
                "stereo_skew_mm": skew_mm,
                "d_can_mm": round(d_can_mm, 1),
                "z_flange_grasp_mm": round(z_flange_grasp, 2),
                "view2_conf": m_v2["det"]["conf"],
            }
            print("CAN LOCATED:", json.dumps(can_loc, ensure_ascii=False))

            _emit_event("PREOPEN", "그리퍼 사전 개방 중")
            preopen = run_gripper_drl(bot, OPEN_PULSE, 450, wait_s=1.4, context="preopen")
            if preopen["pos_pulse"] > 25:
                raise RuntimeError(f"완전 개방 실패: pos_pulse={preopen['pos_pulse']}")

            _emit_event("GRASP", f"접근 및 파지 중 ({target_cls}, Z={z_flange_grasp:.1f}mm)")
            approach_px = [X_can_mm, Y_can_mm, min(485.0, z_top_mm + 240.0), *home_ori]
            grasp_px = [X_can_mm, Y_can_mm, z_flange_grasp, *home_ori]
            if not move_line(bot, approach_px, vel=(60.0, 20.0), acc=(120.0, 40.0)):
                raise RuntimeError("approach 이동 실패")
            if not move_line(bot, grasp_px, vel=(30.0, 15.0), acc=(60.0, 30.0)):
                raise RuntimeError("descend 이동 실패")

            grasp = run_gripper_drl(
                bot,
                GRASP_TARGET_PULSE,
                grasp_ma,
                wait_s=(3.8 if grasp_ma <= 220 else 3.0),
                context="grasp",
            )
            pulse_ok = 150 <= grasp["pos_pulse"] <= 620
            cur_ok = abs(grasp["cur_ma"]) >= 80
            print(f"GRASP: pulse={grasp['pos_pulse']} (ok={pulse_ok}), cur={grasp['cur_ma']}mA (ok={cur_ok})")

            _emit_event("GRASP_VERIFY", "리프트 유지 및 영상 파지 검증 중")
            lift_px = [X_can_mm, Y_can_mm, 485.0, *home_ori]
            if not move_line(bot, lift_px, vel=(40.0, 15.0), acc=(80.0, 30.0)):
                raise RuntimeError("lift 이동 실패")
            lift_read = run_gripper_drl(bot, GRASP_TARGET_PULSE, grasp_ma, wait_s=0.45, context="lift_hold_check")

            if not move_line(bot, verify_px, vel=(60.0, 20.0), acc=(120.0, 40.0)):
                raise RuntimeError("VERIFY_POSE 복귀 이동 실패")
            time.sleep(0.35)
            st_ver_after = dash.wait_fresh_state(min_advances=3, timeout_s=8.0)
            _, img_ver_after = dash.grab_raw_snapshot()
            cv2.imwrite("/tmp/can_verify_after.jpg", img_ver_after)

            gv, passed = evaluate_grasp_verify(
                grasp,
                lift_read,
                st_ver_after["vision"]["detections"],
                ver_uv,
                target_cls=target_cls,
                require_vision=require_vision,
            )
            print("GRASP_VERIFY:", json.dumps(gv, ensure_ascii=False))

            if not passed:
                _emit_event("ABORTED", "파지 검증 실패로 안전 중단", target_cls=target_cls, grasp_verify=gv)
                print("GRASP_VERIFY FAILED — safely aborting throw.")
                if 150 <= lift_read["pos_pulse"] <= 620:
                    move_line(bot, lift_px, vel=(50.0, 20.0), acc=(100.0, 40.0))
                    abort_descend_px = [
                        grasp_px[0],
                        grasp_px[1],
                        max(grasp_px[2] + 15.0, 155.0),
                        *grasp_px[3:6],
                    ]
                    move_line(bot, abort_descend_px, vel=(30.0, 15.0), acc=(60.0, 30.0))
                    run_gripper_drl(bot, OPEN_PULSE, 400, wait_s=1.0, context="abort_release")
                    move_line(bot, lift_px, vel=(40.0, 15.0), acc=(80.0, 30.0))
                else:
                    run_gripper_drl(bot, OPEN_PULSE, 400, wait_s=1.0, context="abort_release")
                move_joint_settled(bot, rec, node, rclpy, HOME_POSJ, vel=20.0, acc=40.0)
                return 4

            _emit_event("THROW", f"투척 실행 중 ({target_cls} → TAG#{sa_doc['tag_id']})", target_cls=target_cls, tag_id=sa_doc["tag_id"])
            wps = plan["waypoints"]
            move_joint_settled(bot, rec, node, rclpy, wps["p_mid_trans"], vel=20.0, acc=40.0)
            move_joint_settled(bot, rec, node, rclpy, wps["p_pre_start"], vel=20.0, acc=40.0)
            move_joint_settled(bot, rec, node, rclpy, wps["p_start"], vel=20.0, acc=40.0)

            stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
            if no_landing_cam:
                rec_cam = None
                cam_started = False
            else:
                rec_cam = LandingCamRecorder(args.landing_cam, rotate_deg=args.landing_cam_rotate)
                cam_started = rec_cam.start()
                if cam_started:
                    time.sleep(0.35)
            try:
                throw_res = run_whip_swing_drl(
                    bot, rec, node, rclpy, plan, pre_close_pulse=None, label="stageB_live_can",
                    grasp_current_ma=grasp_ma,
                    open_current_ma=open_ma,
                )
            finally:
                if rec_cam is not None:
                    landing_cam_info = rec_cam.stop_and_save(args.out_dir, stamp, post_tail_s=0.8)
                else:
                    landing_cam_info = {"active": False, "reason": "disabled_by_flag"}
            args.out_dir.mkdir(parents=True, exist_ok=True)
            csv_path = args.out_dir / f"marker_{target_cls}_throw_{stamp}.csv"
            json_path = args.out_dir / f"marker_{target_cls}_throw_{stamp}.json"
            write_joint_csv(csv_path, throw_res["times_rel"], throw_res["posj"])

            _emit_event("POST_VERIFY", "투척 후 통·작업대 영상 확인 중")
            scan_pose = sa_doc.get("scan_pose_posj_deg")
            if plan.get("profile") == "long":
                move_joint_settled(bot, rec, node, rclpy, wps["p_return_mid"], vel=20.0, acc=40.0)
                cur_post_j1 = float(wps["p_return_mid"][0])
            else:
                move_joint_settled(bot, rec, node, rclpy, wps["p_pre_start"], vel=20.0, acc=40.0)
                cur_post_j1 = float(wps["p_pre_start"][0])
            if isinstance(scan_pose, list) and len(scan_pose) == 6 and 40.0 <= float(scan_pose[0]) <= 140.0:
                move_joint_settled(bot, rec, node, rclpy, scan_pose, vel=20.0, acc=40.0)
                cur_post_j1 = float(scan_pose[0])
                time.sleep(0.45)
                st_pb = dash.wait_fresh_state(min_advances=2, timeout_s=4.0)
                _, img_bin = dash.grab_raw_snapshot()
                cv2.imwrite("/tmp/post_throw_bin.jpg", img_bin)
            else:
                st_pb = dash.wait_fresh_state(min_advances=1, timeout_s=4.0)

            _emit_event("RETURN_HOME", "HOME 자세 복귀 중")
            for wp in build_safe_j1_transit_waypoints(cur_post_j1, 0.0):
                move_joint_settled(bot, rec, node, rclpy, wp, vel=20.0, acc=40.0)
            move_joint_settled(bot, rec, node, rclpy, HOME_POSJ, vel=20.0, acc=40.0)
            time.sleep(0.45)
            dash.wait_fresh_state(min_advances=2, timeout_s=4.0)
            _, img_tbl = dash.grab_raw_snapshot()
            cv2.imwrite("/tmp/post_throw_table.jpg", img_tbl)

            record = {
                "ts": datetime.now(timezone.utc).isoformat(),
                "target_cls": target_cls,
                "tag_id": sa_doc["tag_id"],
                "g_xyz_m": sa_doc["g_xyz_m"],
                "plan_used": plan,
                "can_location": can_loc,
                "grasp_current_ma": grasp_ma,
                "open_current_ma": open_ma,
                "preopen": preopen,
                "grasp": grasp,
                "grasp_verify": gv,
                "landing_cam": landing_cam_info,
                "throw": {k: v for k, v in throw_res.items() if k not in ("times_rel", "posj")},
                "csv_path": str(csv_path),
                "json_path": str(json_path),
                "post_bin_frame_id": st_pb["vision"]["frame_id"],
            }
            _atomic_write_text(json_path, json.dumps(record, ensure_ascii=False, indent=2) + "\n")
            ok_throw = bool(throw_res["marker"] == 250 and throw_res["fired"] == 1 and throw_res["final_pos_pulse"] <= 25)
            _emit_event(
                "DONE" if ok_throw else "FAILED",
                f"투척 완료: {target_cls} → TAG#{sa_doc['tag_id']} v={throw_res['v_flange_peak_mps']}m/s fired={throw_res['fired']}",
                ok=ok_throw,
                target_cls=target_cls,
                tag_id=sa_doc["tag_id"],
                v_flange_peak_mps=throw_res["v_flange_peak_mps"],
                fired=throw_res["fired"],
                final_pos_pulse=throw_res["final_pos_pulse"],
                grasp_verify=gv,
                landing_cam=landing_cam_info,
                json_path=str(json_path),
            )
            print(json.dumps(record, ensure_ascii=False, indent=2))
            return 0 if ok_throw else 5
    finally:
        node.destroy_node()
        rclpy.shutdown()
