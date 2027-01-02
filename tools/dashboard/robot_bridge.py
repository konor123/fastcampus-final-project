#!/usr/bin/env python3
"""Isolated ROS 2 Jazzy bridge for E0509 + RH-P12-RN(A).

Runs under system /usr/bin/python3 with ROS 2 Jazzy and doosan_ws sourced.
Exposes a token-protected Unix domain socket (default, mode 0600) or localhost
TCP endpoint to server.py. All rclpy calls live strictly inside one dedicated
SingleThreadedExecutor thread; HTTP threads communicate via GuardCondition.
"""
from __future__ import annotations

import argparse
import collections
import hashlib
import hmac
import json
import math
import os
import secrets
import signal
import socketserver
import stat
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler
from pathlib import Path
from typing import Any

# Allow importing pure helpers from tools/throw_bench/common.py and src/sort_*
_REPO_ROOT = Path(__file__).resolve().parents[2]
for _p in (
    _REPO_ROOT,
    _REPO_ROOT / "src" / "sort_motion",
    _REPO_ROOT / "src" / "sort_perception",
    _REPO_ROOT / "src" / "sort_task",
):
    _ps = str(_p)
    if _ps not in sys.path:
        sys.path.insert(0, _ps)

from sort_motion.core.kinematics import fk_e0509_joint_points_mm  # noqa: E402
from sort_motion.core.planner import plan_whip_throw  # noqa: E402
from sort_task.bench.poses import (  # noqa: E402
    build_360_scan_poses,
    build_directional_scan_poses,
    validate_scan_bins_spec,
)
from tools.throw_bench.common import (  # noqa: E402
    DEFAULT_TCP_Z_OFFSET_M,
    DRL_IDLE_STATES,
    ROBOT_STATE_STANDBY,
    _DRL_MODBUS_HELPER,
    fk_e0509,
    render_read_config_drl,
    validate_drl_code,
    validate_waypoints_deg,
)

JOINT_VEL_MIN = 5.0
JOINT_VEL_MAX = 30.0
JOINT_ACC_MIN = 10.0
JOINT_ACC_MAX = 60.0
JOG_JOINT_MAX_DEG = 15.0
JOG_CART_MAX_MM = 50.0
WORKSPACE_BOX_MM = {
    "x": (180.0, 680.0),
    "y": (-450.0, 450.0),
    "z": (180.0, 750.0),
}
GRIPPER_PULSE_MIN = 0
GRIPPER_PULSE_MAX = 700
GRIPPER_CURRENT_MIN = 100
GRIPPER_CURRENT_MAX = 650
HOME_POSJ = [0.0, 0.0, 90.0, 0.0, 90.0, 0.0]
SERVER_WATCHDOG_S = 10.0
STABLE_SAMPLES_REQUIRED = 3
STABLE_JOINT_DELTA_DEG = 0.05
STOP_TIMEOUT_S = 6.0

CLASS_TAG_IDS: dict[str, int] = {"pet": 0, "can": 1, "other": 2}
CLASS_NOMINAL_HEIGHT_MM: dict[str, float] = {"can": 105.0, "pet": 68.0, "other": 70.0}
BIN_DEFAULT_PHYSICS: dict[str, dict[str, Any]] = {
    "pet": {"profile": "long", "k_drag": 0.25, "v_eff": 0.96, "tau_lead_s": 0.305},
    "can": {"profile": "long", "k_drag": 0.32, "v_eff": 0.93, "tau_lead_s": 0.310},
    "other": {"profile": "auto", "k_drag": 0.25, "v_eff": 0.96, "tau_lead_s": 0.305},
}
_MOCK_WORLD_BINS: dict[str, dict[str, Any]] = {
    "pet": {"g_xyz_m": [-0.408, 1.255, -0.365], "yaw_deg": 108.0},
    "can": {"g_xyz_m": [0.101, 1.446, -0.375], "yaw_deg": 86.0},
    "other": {"g_xyz_m": [0.554, 1.042, -0.360], "yaw_deg": 62.0},
}
SORT_MIN_VEL_SCALE = 0.22
SORT_MAX_VEL_SCALE = 0.76
SORT_LONG_MIN_VEL_SCALE = 0.45
SORT_LONG_MAX_VEL_SCALE = 0.88


def _make_mock_mouth_transform(g_xyz_m: list[float], j1_deg: float) -> tuple[list[list[float]], list[float], list[float]]:
    az = math.radians(float(j1_deg))
    rx, ry = -math.sin(az), math.cos(az)
    yx, yy = math.cos(az), math.sin(az)
    gx, gy, gz = [float(v) for v in g_xyz_m]
    T = [
        [round(rx, 5), round(yx, 5), 0.0, round(gx, 4)],
        [round(ry, 5), round(yy, 5), 0.0, round(gy, 4)],
        [0.0, 0.0, 1.0, round(gz, 4)],
        [0.0, 0.0, 0.0, 1.0],
    ]
    marker_pos = [round(gx - 0.12 * yx, 4), round(gy - 0.12 * yy, 4), round(gz + 0.125, 4)]
    marker_normal = [round(-yx, 4), round(-yy, 4), 0.0]
    return T, marker_pos, marker_normal


def _trim_plan_for_status(plan: dict[str, Any] | None) -> dict[str, Any] | None:
    if not isinstance(plan, dict):
        return None
    keys = (
        "feasible", "reason", "detail", "mode", "profile",
        "vel_scale", "trig_j5_deg", "u_rel", "u_fire",
        "rel_r_m", "rel_z_m", "rel_v_mps", "rel_elev_deg",
        "k_drag", "v_eff", "tau_lead_s", "R_bin_m", "j1_throw_deg",
        "T_ref_76_s", "T_ref_88_s", "v_gain", "com_z_offset_m",
        "pred_R_land_m", "pred_err_mm", "flight_time_s",
        "v_flange_est_mps", "stage_a_measured",
    )
    return {k: plan[k] for k in keys if k in plan}


def _safe_fk_joint_points_mm(posj_deg: list[float] | None) -> list[list[float]] | None:
    if not posj_deg or len(posj_deg) != 6:
        return None
    try:
        return fk_e0509_joint_points_mm(posj_deg, tcp_z_offset_m=DEFAULT_TCP_Z_OFFSET_M)
    except Exception:
        return None


def _angle_diff_180(a: float, b: float) -> float:
    d = ((float(a) - float(b) + 180.0) % 360.0) - 180.0
    return abs(d)


def _read_safe_json(path: Path) -> dict[str, Any] | None:
    try:
        st = os.lstat(path)
    except OSError:
        return None
    if not stat.S_ISREG(st.st_mode):
        return None
    if st.st_uid != os.getuid():
        return None
    try:
        parsed = json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        return None
    return parsed if isinstance(parsed, dict) else None


def _atomic_write_json(path: Path, data: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fp:
            fp.write(json.dumps(data, ensure_ascii=False, indent=2) + "\n")
        os.chmod(tmp_name, 0o600)
        os.replace(tmp_name, path)
    except Exception:
        try:
            os.unlink(tmp_name)
        except OSError:
            pass
        raise


def _parse_iso_ts(raw: Any) -> float | None:
    if not raw:
        return None
    try:
        s = str(raw).replace("Z", "+00:00")
        return datetime.fromisoformat(s).timestamp()
    except Exception:
        return None


def _validate_vel_scale_for_profile(val: float, profile: str) -> None:
    lo, hi = (SORT_LONG_MIN_VEL_SCALE, SORT_LONG_MAX_VEL_SCALE) if profile == "long" else (SORT_MIN_VEL_SCALE, SORT_MAX_VEL_SCALE)
    if not math.isfinite(val) or not (lo <= val <= hi):
        raise BridgeError(400, "vel_scale_range", f"vel_scale({val})가 {profile} 범위 [{lo}, {hi}] 밖입니다.")


def _validate_sort_float(raw: Any, name: str, lo: float, hi: float) -> float:
    try:
        val = float(raw)
    except (TypeError, ValueError) as exc:
        raise BridgeError(400, "invalid_param", f"{name} 값이 숫자가 아닙니다.") from exc
    if not math.isfinite(val) or not (lo <= val <= hi):
        raise BridgeError(400, "param_out_of_range", f"{name}={val} 값이 허용 범위 [{lo}, {hi}] 밖입니다.")
    return val


def utc_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"


class BridgeError(Exception):
    def __init__(self, status: int, code: str, message: str):
        super().__init__(message)
        self.status = status
        self.code = code
        self.message = message


def validate_joint_speed(vel_dps: float | None, acc_dps2: float | None) -> tuple[float, float]:
    vel = 15.0 if vel_dps is None else float(vel_dps)
    acc = 30.0 if acc_dps2 is None else float(acc_dps2)
    if not math.isfinite(vel) or not JOINT_VEL_MIN <= vel <= JOINT_VEL_MAX:
        raise BridgeError(400, "vel_out_of_range", f"관절 속도는 {JOINT_VEL_MIN:.0f}..{JOINT_VEL_MAX:.0f} °/s 범위여야 합니다.")
    if not math.isfinite(acc) or not JOINT_ACC_MIN <= acc <= JOINT_ACC_MAX:
        raise BridgeError(400, "acc_out_of_range", f"관절 가속도는 {JOINT_ACC_MIN:.0f}..{JOINT_ACC_MAX:.0f} °/s² 범위여야 합니다.")
    return vel, acc


def validate_workspace_xyz_mm(x: float, y: float, z: float) -> None:
    vals = {"x": x, "y": y, "z": z}
    for axis, v in vals.items():
        lo, hi = WORKSPACE_BOX_MM[axis]
        if not math.isfinite(v) or not lo <= v <= hi:
            raise BridgeError(
                400,
                "workspace_limit",
                f"목표 플랜지 {axis.upper()}={v:.1f} mm가 허용 안전 박스 [{lo:.0f}, {hi:.0f}] mm 밖입니다.",
            )


def validate_gripper_params(pulse: int, current_ma: int) -> tuple[int, int]:
    p = int(pulse)
    c = int(current_ma)
    if not GRIPPER_PULSE_MIN <= p <= GRIPPER_PULSE_MAX:
        raise BridgeError(400, "gripper_pulse_range", f"그리퍼 펄스는 {GRIPPER_PULSE_MIN}..{GRIPPER_PULSE_MAX} 범위여야 합니다.")
    if not GRIPPER_CURRENT_MIN <= c <= GRIPPER_CURRENT_MAX:
        raise BridgeError(400, "gripper_current_range", f"그리퍼 전류는 {GRIPPER_CURRENT_MIN}..{GRIPPER_CURRENT_MAX} mA 범위여야 합니다.")
    return p, c


def render_gripper_move_drl(pulse: int, current_ma: int, read_timeout_s: float = 0.4) -> str:
    validate_gripper_params(pulse, current_ma)
    code = f"""# RH-P12-RN(A) bounded move + readback (registers 15..22).
READ_TIMEOUT = {repr(float(read_timeout_s))}
{_DRL_MODBUS_HELPER}
set_output_register_int(15, 0)
flange_serial_open(baudrate=57600, bytesize=DR_EIGHTBITS, parity=DR_PARITY_NONE, stopbits=DR_STOPBITS_ONE)
flange_serial_read(READ_TIMEOUT)
if not write_current_checked({int(current_ma)}):
    set_output_register_int(15, 241)
    flange_serial_close()
    exit()
wait(0.15)
if not write_pos_checked({int(pulse)}):
    set_output_register_int(15, 242)
    flange_serial_close()
    exit()
wait(0.90)
st = read_words(287, 5)
if st is not None:
    set_output_register_int(17, (st[3] >> 8) & 255)
    set_output_register_int(18, st[3] & 255)
    set_output_register_int(19, (st[4] >> 8) & 255)
    set_output_register_int(20, st[4] & 255)
    set_output_register_int(21, (st[0] >> 8) & 255)
    set_output_register_int(22, st[0] & 255)
    set_output_register_int(15, 250)
else:
    set_output_register_int(15, 244)
flange_serial_close()
"""
    return validate_drl_code(code)


def _load_or_create_token(token_file: Path | None, env_var: str = "BRIDGE_TOKEN") -> str:
    env_tok = os.environ.get(env_var, "").strip()
    if env_tok:
        return env_tok
    if token_file is not None:
        if token_file.exists():
            val = token_file.read_text(encoding="utf-8").strip()
            if val:
                return val
        token = secrets.token_urlsafe(32)
        token_file.parent.mkdir(parents=True, exist_ok=True)
        fd = os.open(str(token_file), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "w", encoding="utf-8") as fp:
            fp.write(token + "\n")
        os.chmod(token_file, 0o600)
        return token
    return secrets.token_urlsafe(32)


def _decode_i16(word: int) -> int:
    w = int(word) & 0xFFFF
    return w - 0x10000 if w >= 0x8000 else w


def _compute_fk_mm(posj_deg: list[float]) -> list[float]:
    p_flange, _ = fk_e0509(posj_deg, tcp_z_offset_m=0.0)
    p_tcp, _ = fk_e0509(posj_deg, tcp_z_offset_m=DEFAULT_TCP_Z_OFFSET_M)
    return [
        round(float(p_flange[0] * 1000.0), 1),
        round(float(p_flange[1] * 1000.0), 1),
        round(float(p_flange[2] * 1000.0), 1),
        round(float(p_tcp[0] * 1000.0), 1),
        round(float(p_tcp[1] * 1000.0), 1),
        round(float(p_tcp[2] * 1000.0), 1),
    ]


class BaseRobotBackend:
    def __init__(
        self,
        control_mode: str,
        alarm_log_path: Path,
        ros_cmd_enabled: bool | None = None,
        ros_domain_id: int = 0,
        ros_peers_hint: list[str] | None = None,
        project_root: Path | None = None,
        runtime_dir: Path | None = None,
        dashboard_port: int = 8090,
        pin_file: Path | None = None,
        allow_tmp_fallback: bool = True,
    ):
        self.control_mode = control_mode
        self.alarm_log_path = alarm_log_path
        self.alarm_log_path.parent.mkdir(parents=True, exist_ok=True)
        self.project_root = Path(project_root) if project_root else _REPO_ROOT
        self.runtime_dir = Path(runtime_dir) if runtime_dir else self.alarm_log_path.parent
        self.dashboard_port = int(dashboard_port)
        self.pin_file = Path(pin_file) if pin_file else (self.runtime_dir / "pin.txt")
        self.allow_tmp_fallback = bool(allow_tmp_fallback)
        self.sort_cache_dir = self.runtime_dir / "sort_cache"
        self.sort_cache_dir.mkdir(parents=True, exist_ok=True)
        try:
            os.chmod(self.sort_cache_dir, 0o700)
        except OSError:
            pass
        self._lock = threading.Lock()
        self._alarms: collections.deque[dict[str, Any]] = collections.deque(maxlen=100)
        self._ros_cmd_log: collections.deque[dict[str, Any]] = collections.deque(maxlen=50)
        self.ros_domain_id = int(ros_domain_id)
        self.ros_peers_hint = list(ros_peers_hint or [])
        if ros_cmd_enabled is None:
            self._ros_cmd_enabled = control_mode == "live"
        else:
            self._ros_cmd_enabled = bool(ros_cmd_enabled) and control_mode == "live"
        self._generation = 1
        self._armed = False
        self._stop_latched = False
        self._busy = False
        self._active_cmd_id: str | None = None
        self._cmd_history: dict[str, dict[str, Any]] = {}
        self._server_alive_mono = time.monotonic()
        self._stop_mono: float = 0.0
        self._active_job_id: str | None = None
        self._active_job_token: str | None = None
        self._job_generation: int = 0
        self._job_proc: subprocess.Popen[str] | None = None
        self._job_pgid: int | None = None
        self._job_reaped: bool = True
        self._job_cancel_event = threading.Event()
        self._job_thread: threading.Thread | None = None
        self._sort_job: dict[str, Any] = {
            "running": False,
            "job_id": None,
            "kind": None,
            "bin_cls": None,
            "target_cls": None,
            "dest_bin_cls": None,
            "target_xy_mm": None,
            "phase": "IDLE",
            "message": "대기 중",
            "started_at": None,
            "finished_at": None,
            "exit_code": None,
            "ok": None,
            "error": None,
            "result": None,
            "scan_progress": None,
            "log_tail": [],
            "params": {},
        }
        self._sort_artifacts: dict[str, Any] = {}
        self._stop_state: dict[str, Any] = {
            "accepted": False,
            "arm_stopped": True,
            "drl_idle": True,
            "gripper_verified": False,
            "child_reaped": True,
            "actor": None,
            "reason": None,
            "requested_at": None,
            "error": None,
        }
        self._gripper: dict[str, Any] = {
            "pulse": None,
            "current_ma": None,
            "hw_error": None,
            "mode": None,
            "firmware": None,
            "updated_at": None,
            "status_code": None,
        }

    def set_ros_cmd_enabled(self, enabled: bool) -> dict[str, Any]:
        with self._lock:
            if enabled and self.control_mode != "live":
                raise BridgeError(403, "readonly_mode", "관측 전용 모드에서는 ROS 원격 명령을 켤 수 없습니다.")
            self._ros_cmd_enabled = bool(enabled)
            return {"ok": True, "ros_cmd_enabled": self._ros_cmd_enabled}

    def record_ros_cmd(self, op: str, ok: bool, detail: str = "", req_id: str | None = None) -> None:
        entry = {
            "ts": utc_iso(),
            "op": str(op)[:40],
            "ok": bool(ok),
            "req_id": str(req_id)[:40] if req_id else None,
            "detail": str(detail)[:180],
        }
        with self._lock:
            self._ros_cmd_log.append(entry)

    def _ros_meta_locked(self) -> dict[str, Any]:
        return {
            "ros_cmd_enabled": self._ros_cmd_enabled,
            "ros_domain_id": self.ros_domain_id,
            "ros_peers_hint": list(self.ros_peers_hint),
            "recent_ros_cmds": list(self._ros_cmd_log)[-15:],
        }

    def _sort_cache_paths(self, bin_cls: str) -> tuple[Path, Path, Path]:
        return (
            self.sort_cache_dir / f"scan_{bin_cls}_result.json",
            self.sort_cache_dir / f"stage_a_{bin_cls}_result.json",
            self.sort_cache_dir / f"scan_{bin_cls}_overlay.png",
        )

    def _resolve_bin_cache_file(self, bin_cls: str, kind: str) -> Path | None:
        p_cache = self.sort_cache_dir / f"{kind}_{bin_cls}_result.json"
        if p_cache.exists():
            return p_cache
        if self.allow_tmp_fallback:
            p_tmp = Path(f"/tmp/{kind}_{bin_cls}_result.json")
            if p_tmp.exists():
                return p_tmp
        return None

    def get_sort_bins_status(self) -> dict[str, dict[str, Any]]:
        out: dict[str, dict[str, Any]] = {}
        for bin_cls, tag_id in CLASS_TAG_IDS.items():
            scan_path = self._resolve_bin_cache_file(bin_cls, "scan")
            sa_path = self._resolve_bin_cache_file(bin_cls, "stage_a")
            scan_doc = _read_safe_json(scan_path) if scan_path else None
            sa_doc = _read_safe_json(sa_path) if sa_path else None

            scan_ready = False
            scan_ts = None
            r_bin_m = None
            j1_deg = None
            scan_overlay = None
            scan_sha = None
            g_xyz_m = None
            marker_pos_base_m = None
            marker_normal_base = None
            t_base_mouth = None
            scan_pose_name = None
            reproj_px_mean = None
            scan_plan_prev = None
            err = None
            if scan_doc is not None and scan_doc.get("found"):
                scan_obj = scan_doc.get("scan") or {}
                plan_prev = scan_doc.get("plan_preview") or {}
                try:
                    if int(scan_obj.get("tag_id")) == tag_id:
                        scan_ready = True
                        scan_ts = scan_doc.get("ts")
                        r_bin_m = plan_prev.get("R_bin_m")
                        j1_deg = plan_prev.get("j1_throw_deg")
                        g_xyz_m = scan_obj.get("g_xyz_m") or plan_prev.get("g_xyz_m")
                        marker_pos_base_m = scan_obj.get("marker_pos_base_m")
                        marker_normal_base = scan_obj.get("marker_normal_base")
                        t_base_mouth = scan_obj.get("T_base_mouth")
                        scan_pose_name = scan_obj.get("pose_name")
                        reproj_px_mean = scan_obj.get("reproj_px_mean")
                        if isinstance(g_xyz_m, list) and len(g_xyz_m) == 3:
                            gx_v, gy_v = float(g_xyz_m[0]), float(g_xyz_m[1])
                            if r_bin_m is None:
                                r_bin_m = round(math.hypot(gx_v, gy_v), 4)
                            if j1_deg is None:
                                j1_deg = round(math.degrees(math.atan2(gy_v, gx_v)), 3)
                        scan_plan_prev = _trim_plan_for_status(plan_prev)
                        ov_raw = scan_doc.get("overlay_path")
                        if ov_raw and Path(str(ov_raw)).is_file():
                            scan_overlay = str(ov_raw)
                        try:
                            scan_sha = hashlib.sha256(scan_path.read_bytes()).hexdigest()
                        except OSError:
                            scan_sha = None
                except (TypeError, ValueError):
                    err = "scan tag_id 오류"

            sa_ready = False
            stale_sa = False
            sa_ts = None
            profile = None
            vel_scale = None
            trig_j5 = None
            sa_refined_plan = None
            if sa_doc is not None:
                try:
                    doc_tid = int(sa_doc.get("tag_id"))
                    plan = sa_doc.get("refined_plan") or {}
                    vs = float(plan.get("vel_scale"))
                    prof = str(plan.get("profile") or "c45")
                    lo, hi = (SORT_LONG_MIN_VEL_SCALE, SORT_LONG_MAX_VEL_SCALE) if prof == "long" else (SORT_MIN_VEL_SCALE, SORT_MAX_VEL_SCALE)
                    if not scan_ready:
                        stale_sa = True
                        sa_ready = False
                        err = "스캔 캐시 없음(stage-a 단독 불가)"
                    elif sa_doc.get("ok") and doc_tid == tag_id and plan.get("feasible") and math.isfinite(vs) and lo <= vs <= hi:
                        sa_ready = True
                        sa_ts = sa_doc.get("ts")
                        profile = prof
                        vel_scale = round(vs, 4)
                        trig_j5 = plan.get("trig_j5_deg")
                        sa_refined_plan = _trim_plan_for_status(plan)
                        if r_bin_m is None:
                            r_bin_m = plan.get("R_bin_m")
                        if j1_deg is None:
                            j1_deg = plan.get("j1_throw_deg")
                        if sa_doc.get("g_xyz_m") is not None:
                            g_xyz_m = sa_doc.get("g_xyz_m")
                        if sa_doc.get("T_base_mouth") is not None:
                            t_base_mouth = sa_doc.get("T_base_mouth")
                        if sa_doc.get("marker_pos_base_m") is not None:
                            marker_pos_base_m = sa_doc.get("marker_pos_base_m")
                        if sa_doc.get("marker_normal_base") is not None:
                            marker_normal_base = sa_doc.get("marker_normal_base")
                        t_sa = _parse_iso_ts(sa_ts)
                        t_sc = _parse_iso_ts(scan_ts)
                        if t_sa is not None and t_sc is not None and t_sa < t_sc:
                            stale_sa = True
                            sa_ready = False
                        elif sa_doc.get("scan_sha256") and scan_sha and sa_doc.get("scan_sha256") != scan_sha:
                            stale_sa = True
                            sa_ready = False
                    else:
                        err = "stage-a 검증 불일치"
                except (TypeError, ValueError):
                    err = "stage-a 파싱 오류"

            if scan_overlay is None:
                cand_ov = self.sort_cache_dir / f"scan_{bin_cls}_overlay.png"
                if cand_ov.is_file():
                    scan_overlay = str(cand_ov)
                elif self.allow_tmp_fallback and Path(f"/tmp/scan_{bin_cls}_overlay.png").is_file():
                    scan_overlay = f"/tmp/scan_{bin_cls}_overlay.png"

            active_plan = sa_refined_plan if sa_ready else (scan_plan_prev if scan_ready else None)
            plan_source = "stage_a" if sa_ready else ("scan_preview" if scan_ready else "none")
            in_throw_sector = False
            if j1_deg is not None:
                try:
                    j1_f = float(j1_deg)
                    in_throw_sector = math.isfinite(j1_f) and (40.0 <= j1_f <= 140.0)
                except (TypeError, ValueError):
                    in_throw_sector = False
            throw_feasible = bool(active_plan.get("feasible")) if isinstance(active_plan, dict) else False
            plan_detail = (
                (active_plan.get("detail") or active_plan.get("reason"))
                if isinstance(active_plan, dict)
                else None
            )

            out[bin_cls] = {
                "tag_id": tag_id,
                "scan_ready": scan_ready,
                "scan_path": str(scan_path) if scan_ready and scan_path else None,
                "scan_ts": scan_ts,
                "scan_pose_name": scan_pose_name,
                "reproj_px_mean": reproj_px_mean,
                "R_bin_m": r_bin_m,
                "j1_throw_deg": j1_deg,
                "g_xyz_m": g_xyz_m,
                "marker_pos_base_m": marker_pos_base_m,
                "marker_normal_base": marker_normal_base,
                "T_base_mouth": t_base_mouth,
                "in_throw_sector": in_throw_sector,
                "throw_feasible": throw_feasible,
                "plan_detail": plan_detail,
                "plan_source": plan_source,
                "active_plan": active_plan,
                "scan_overlay_path": scan_overlay,
                "stage_a_ready": sa_ready,
                "stage_a_path": str(sa_path) if sa_ready and sa_path else None,
                "stage_a_ts": sa_ts,
                "stale_stage_a": stale_sa,
                "profile": profile or (active_plan.get("profile") if isinstance(active_plan, dict) else None),
                "vel_scale": vel_scale if vel_scale is not None else (active_plan.get("vel_scale") if isinstance(active_plan, dict) else None),
                "trig_j5_deg": trig_j5 if trig_j5 is not None else (active_plan.get("trig_j5_deg") if isinstance(active_plan, dict) else None),
                "error": err,
            }
        return out

    def _invalidate_stage_a_cache(self, bin_cls: str) -> None:
        p = self.sort_cache_dir / f"stage_a_{bin_cls}_result.json"
        if p.exists():
            try:
                p.unlink()
            except OSError:
                pass
        if self.allow_tmp_fallback:
            p_tmp = Path(f"/tmp/stage_a_{bin_cls}_result.json")
            if p_tmp.exists():
                try:
                    st = os.lstat(p_tmp)
                    if stat.S_ISREG(st.st_mode) and st.st_uid == os.getuid():
                        p_tmp.unlink()
                except OSError:
                    pass

    def _sort_meta_locked(self) -> dict[str, Any]:
        sj = dict(self._sort_job)
        sj["log_tail"] = list(self._sort_job.get("log_tail") or [])
        return {
            "sort_job": sj,
            "sort_artifacts": dict(self._sort_artifacts),
        }

    def _append_job_log_locked(self, line: str) -> None:
        text = str(line or "").rstrip()
        if not text:
            return
        if "SORT_DASHBOARD_JOB_TOKEN" in text:
            return
        tail = list(self._sort_job.get("log_tail") or [])
        tail.append(text[:280])
        self._sort_job["log_tail"] = tail[-50:]

    def _handle_sort_event_locked(self, ev: dict[str, Any]) -> None:
        phase = str(ev.get("phase") or "")
        msg = str(ev.get("message") or "")
        if phase:
            self._sort_job["phase"] = phase[:40]
        if msg:
            self._sort_job["message"] = msg[:240]
        if ev.get("landing_cam") and isinstance(ev["landing_cam"], dict):
            lc = ev["landing_cam"]
            for src_k, dst_k in (
                ("contact_sheet_path", "landing_contact"),
                ("post_path", "landing_post"),
                ("pre_path", "landing_pre"),
            ):
                if lc.get(src_k):
                    self._sort_artifacts[dst_k] = str(lc[src_k])
        if ev.get("pose_idx") is not None or ev.get("pose_total") is not None or ev.get("found_bins") is not None:
            self._sort_job["scan_progress"] = {
                "pose_idx": ev.get("pose_idx"),
                "pose_total": ev.get("pose_total"),
                "yaw_deg": ev.get("yaw_deg"),
                "pitch": ev.get("pitch"),
                "found_bins": list(ev.get("found_bins") or []),
            }
        if ev.get("overlay_path"):
            bcls = self._sort_job.get("bin_cls")
            if bcls in CLASS_TAG_IDS:
                self._sort_artifacts[f"scan_{bcls}"] = str(ev["overlay_path"])
        if phase in ("DONE", "FAILED", "ABORTED", "NO_TARGET", "AMBIGUOUS_TARGET"):
            self._sort_job["result"] = {
                k: v for k, v in ev.items() if k not in ("ts", "phase", "message")
            }

    def _reap_job_proc(self, timeout_s: float = 1.5) -> None:
        with self._lock:
            proc = self._job_proc
        if proc is not None:
            try:
                proc.wait(timeout=timeout_s)
            except Exception:
                pass
            if proc.poll() is not None:
                with self._lock:
                    self._job_reaped = True
                    self._stop_state["child_reaped"] = True

    def _kill_job_proc_group(self, wait_reap: bool = True) -> None:
        with self._lock:
            pgid = self._job_pgid
            self._job_cancel_event.set()
        if pgid is not None:
            try:
                os.killpg(pgid, signal.SIGKILL)
            except (ProcessLookupError, PermissionError, OSError):
                pass
        if wait_reap:
            self._reap_job_proc(timeout_s=1.5)

    def verify_sort_job(self, job_id: str, job_token: str) -> dict[str, Any]:
        with self._lock:
            active_id = self._active_job_id
            active_tok = self._active_job_token
        if not active_id or not active_tok or not job_id or not job_token:
            return {"ok": False, "code": "invalid_job_token"}
        id_ok = hmac.compare_digest(str(job_id).encode("utf-8"), str(active_id).encode("utf-8"))
        tok_ok = hmac.compare_digest(str(job_token).encode("utf-8"), str(active_tok).encode("utf-8"))
        if id_ok and tok_ok:
            return {"ok": True, "job_id": active_id}
        return {"ok": False, "code": "invalid_job_token"}

    def _validate_sort_request(self, payload: dict[str, Any]) -> tuple[str, dict[str, Any], dict[str, Any]]:
        kind = str(payload.get("kind") or "").strip().lower()
        if kind not in ("scan_bin", "scan_bins", "stage_a", "calibrate_bin", "pick_and_throw"):
            raise BridgeError(400, "invalid_sort_kind", f"지원하지 않는 작업 종류입니다: {kind}")

        bins = self.get_sort_bins_status()
        spec: dict[str, Any] = {"kind": kind}

        if kind == "scan_bins":
            try:
                parsed = validate_scan_bins_spec(
                    mode=payload.get("mode", "directional"),
                    yaw_deg=payload.get("yaw_deg", 90.0),
                    span_deg=payload.get("span_deg", 44.0),
                    step_deg=payload.get("step_deg", 30.0),
                    pitches=payload.get("pitches", ("mid", "down")),
                    target_cls=payload.get("target_cls", "all"),
                )
            except ValueError as exc:
                raise BridgeError(400, "invalid_scan_spec", str(exc)) from exc
            spec.update(parsed)
            return kind, spec, bins

        if kind in ("scan_bin", "stage_a", "calibrate_bin"):
            bin_cls = str(payload.get("bin_cls") or "").strip().lower()
            if bin_cls not in CLASS_TAG_IDS:
                raise BridgeError(400, "invalid_bin_cls", "bin_cls는 pet/can/other 중 하나여야 합니다.")
            profile = str(payload.get("profile") or ("long" if bin_cls in ("can", "pet") else "auto")).strip().lower()
            if profile not in ("auto", "c45", "long"):
                raise BridgeError(400, "invalid_profile", "profile은 auto/c45/long 중 하나여야 합니다.")
            default_k_drag = 0.32 if bin_cls == "can" else (0.25 if bin_cls == "pet" else 0.25)
            default_v_eff = 0.93 if bin_cls == "can" else 0.96
            default_tau_lead = 0.310 if bin_cls == "can" else 0.305
            default_tau_grip = 0.280 if bin_cls == "can" else 0.255
            k_drag = _validate_sort_float(payload.get("k_drag", default_k_drag), "k_drag", 0.0, 1.0)
            v_eff = _validate_sort_float(payload.get("v_eff", default_v_eff), "v_eff", 0.5, 1.5)
            tau_lead_s = _validate_sort_float(payload.get("tau_lead_s", default_tau_lead), "tau_lead_s", 0.05, 0.80)
            tau_gripper_s = _validate_sort_float(payload.get("tau_gripper_s", default_tau_grip), "tau_gripper_s", 0.05, 0.80)
            if kind == "stage_a" and not bins[bin_cls]["scan_ready"]:
                raise BridgeError(409, "scan_missing", f"{bin_cls.upper()} 통 스캔 결과가 없습니다. 먼저 통 스캔을 실행하세요.")
            spec.update({
                "bin_cls": bin_cls,
                "tag_id": CLASS_TAG_IDS[bin_cls],
                "profile": profile,
                "k_drag": k_drag,
                "v_eff": v_eff,
                "tau_lead_s": tau_lead_s,
                "tau_gripper_s": tau_gripper_s,
            })
            return kind, spec, bins

        target_cls = str(payload.get("target_cls") or "auto").strip().lower()
        if target_cls not in ("auto", "pet", "can", "other"):
            raise BridgeError(400, "invalid_target_cls", "target_cls는 auto/pet/can/other 중 하나여야 합니다.")
        dest_raw = str(payload.get("dest_bin_cls") or "").strip().lower()
        dest_bin_cls = None if dest_raw in ("", "auto") else dest_raw
        if dest_bin_cls is not None:
            if dest_bin_cls not in CLASS_TAG_IDS:
                raise BridgeError(400, "invalid_dest_bin", "dest_bin_cls는 pet/can/other 중 하나여야 합니다.")
            if target_cls == "auto":
                raise BridgeError(400, "dest_override_requires_class", "목적지 통 오버라이드는 단일 클래스 선택 시에만 가능합니다.")

        target_xy_raw = payload.get("target_xy_mm")
        target_xy_mm = None
        if target_xy_raw is not None:
            if target_cls == "auto":
                raise BridgeError(400, "xy_requires_class", "좌표 지정 투척은 단일 클래스 선택 시에만 가능합니다.")
            if not isinstance(target_xy_raw, list) or len(target_xy_raw) != 2:
                raise BridgeError(400, "invalid_target_xy", "target_xy_mm는 [x, y] 배열이어야 합니다.")
            tx = _validate_sort_float(target_xy_raw[0], "target_x_mm", 200.0, 620.0)
            ty = _validate_sort_float(target_xy_raw[1], "target_y_mm", -280.0, 320.0)
            target_xy_mm = [round(tx, 2), round(ty, 2)]

        grasp_ma = int(_validate_sort_float(payload.get("grasp_current_ma", 300), "grasp_current_ma", 100, 400))
        open_ma = int(_validate_sort_float(payload.get("open_current_ma", 300), "open_current_ma", 150, 660))
        grasp_z_ov = None
        if payload.get("grasp_z_override") not in (None, ""):
            grasp_z_ov = _validate_sort_float(payload["grasp_z_override"], "grasp_z_override", 145.0, 260.0)
        nominal_h = None
        if payload.get("nominal_height_mm") not in (None, ""):
            nominal_h = _validate_sort_float(payload["nominal_height_mm"], "nominal_height_mm", 25.0, 180.0)
        elif target_cls in CLASS_NOMINAL_HEIGHT_MM:
            nominal_h = CLASS_NOMINAL_HEIGHT_MM[target_cls]
        trig_j5_ov = None
        if payload.get("trig_j5_override") not in (None, ""):
            trig_j5_ov = _validate_sort_float(payload["trig_j5_override"], "trig_j5_override", -120.0, 10.0)
        vel_scale_ov = None
        if payload.get("vel_scale_override") not in (None, ""):
            vel_scale_ov = _validate_sort_float(payload["vel_scale_override"], "vel_scale_override", SORT_MIN_VEL_SCALE, SORT_LONG_MAX_VEL_SCALE)
        match_radius_mm = _validate_sort_float(payload.get("target_match_radius_mm", 125.0), "target_match_radius_mm", 40.0, 200.0)
        landing_rot = int(payload.get("landing_cam_rotate", 0))
        if landing_rot not in (0, 90, 180, 270):
            raise BridgeError(400, "invalid_landing_rotate", "landing_cam_rotate는 0/90/180/270 중 하나여야 합니다.")
        landing_cam_enabled = bool(payload.get("landing_cam_enabled", True))
        require_vision_verify = bool(payload.get("require_vision_verify", True))

        if target_cls == "auto":
            ready_cls = [c for c, info in bins.items() if info["stage_a_ready"]]
            if not ready_cls:
                raise BridgeError(409, "no_calibrated_bin", "보정 완료된(stage-a) 통이 하나도 없습니다. 먼저 통 스캔 및 빈손 보정을 실행하세요.")
            if vel_scale_ov is not None:
                _validate_vel_scale_for_profile(vel_scale_ov, "long")
                _validate_vel_scale_for_profile(vel_scale_ov, "c45")
            effective_bin = None
        else:
            effective_bin = dest_bin_cls or target_cls
            if not bins[effective_bin]["stage_a_ready"]:
                raise BridgeError(
                    409,
                    "bin_not_calibrated",
                    f"{effective_bin.upper()} (TAG#{CLASS_TAG_IDS[effective_bin]}) 통의 Stage A 보정이 완료되지 않았습니다.",
                )
            if vel_scale_ov is not None:
                _validate_vel_scale_for_profile(vel_scale_ov, str(bins[effective_bin]["profile"] or "c45"))

        spec.update({
            "target_cls": target_cls,
            "dest_bin_cls": effective_bin,
            "target_xy_mm": target_xy_mm,
            "target_match_radius_mm": match_radius_mm,
            "grasp_current_ma": grasp_ma,
            "open_current_ma": open_ma,
            "grasp_z_override": grasp_z_ov,
            "nominal_height_mm": nominal_h,
            "trig_j5_override": trig_j5_ov,
            "vel_scale_override": vel_scale_ov,
            "landing_cam_rotate": landing_rot,
            "landing_cam_enabled": landing_cam_enabled,
            "require_vision_verify": require_vision_verify,
        })
        return kind, spec, bins

    def _begin_sort_job_locked(self, kind: str, spec: dict[str, Any], payload: dict[str, Any]) -> tuple[str, str, int]:
        if self.control_mode != "live":
            raise BridgeError(403, "readonly_mode", "관측 전용 모드에서는 분리배출 작업을 실행할 수 없습니다.")
        if not self._job_reaped or self._active_job_id is not None:
            raise BridgeError(409, "robot_busy", "이전 분리배출 작업이 아직 종료되지 않았습니다.")
        cmd_id, gen = self._precheck_motion_locked(payload)
        job_id = cmd_id
        job_token = secrets.token_urlsafe(24)
        self._busy = True
        self._active_cmd_id = job_id
        self._active_job_id = job_id
        self._active_job_token = job_token
        self._job_generation = gen
        self._job_reaped = False
        self._job_cancel_event.clear()
        self._sort_job = {
            "running": True,
            "job_id": job_id,
            "kind": kind,
            "bin_cls": spec.get("bin_cls"),
            "target_cls": spec.get("target_cls"),
            "dest_bin_cls": spec.get("dest_bin_cls"),
            "target_xy_mm": spec.get("target_xy_mm"),
            "phase": "STARTING",
            "message": "작업 프로세스 시작 중...",
            "started_at": utc_iso(),
            "finished_at": None,
            "exit_code": None,
            "ok": None,
            "error": None,
            "result": None,
            "scan_progress": None,
            "log_tail": [],
            "params": dict(spec),
        }
        return job_id, job_token, gen

    def _finish_sort_job_locked(self, job_id: str, exit_code: int | None, ok: bool, error: str | None = None, msg: str | None = None) -> None:
        if self._active_job_id != job_id:
            return
        self._sort_job["running"] = False
        self._sort_job["exit_code"] = exit_code
        self._sort_job["ok"] = bool(ok)
        self._sort_job["finished_at"] = utc_iso()
        if error:
            self._sort_job["error"] = str(error)[:240]
        if msg:
            self._sort_job["message"] = str(msg)[:240]
        elif ok:
            self._sort_job["phase"] = "DONE"
        elif self._stop_latched:
            self._sort_job["phase"] = "STOPPED"
        elif self._sort_job.get("phase") not in ("NO_TARGET", "AMBIGUOUS_TARGET", "ABORTED"):
            self._sort_job["phase"] = "FAILED"
        self._active_job_id = None
        self._active_job_token = None
        self._job_proc = None
        self._job_pgid = None
        self._job_reaped = True
        self._stop_state["child_reaped"] = True
        self._busy = False
        if self._active_cmd_id == job_id:
            self._active_cmd_id = None
        self._cmd_history[job_id] = {"cmd_id": job_id, "state": "done" if ok else f"exit_{exit_code}", "ts": utc_iso()}

    def start_sort_job(self, payload: dict[str, Any]) -> dict[str, Any]:
        raise NotImplementedError

    def _record_alarm(self, level: int, group: int, index: int, msg: str = "", source: str = "topic") -> None:
        entry = {
            "ts": utc_iso(),
            "level": int(level),
            "group": int(group),
            "index": int(index),
            "msg": str(msg)[:240],
            "source": source,
        }
        with self._lock:
            self._alarms.append(entry)
        try:
            with self.alarm_log_path.open("a", encoding="utf-8") as fp:
                fp.write(json.dumps(entry, ensure_ascii=False) + "\n")
        except Exception:
            pass

    def heartbeat(self, generation: int | None = None, armed: bool | None = None) -> dict[str, Any]:
        now = time.monotonic()
        trigger_reason: str | None = None
        with self._lock:
            self._server_alive_mono = now
            if self._active_job_id is not None:
                if armed is False:
                    trigger_reason = "sort_job_disarmed"
                elif generation is not None and int(generation) != self._job_generation:
                    trigger_reason = "sort_job_generation_changed"
            if trigger_reason is None:
                if generation is not None and int(generation) > self._generation:
                    self._generation = int(generation)
                if armed is not None and not self._stop_latched and self.control_mode == "live":
                    self._armed = bool(armed)
                elif self._stop_latched or self.control_mode != "live":
                    self._armed = False
                snap = {"ok": True, "generation": self._generation, "armed": self._armed, "stop_latched": self._stop_latched}
        if trigger_reason is not None:
            self.estop("dashboard_deadman", trigger_reason)
            with self._lock:
                return {"ok": True, "generation": self._generation, "armed": False, "stop_latched": True, "estop_reason": trigger_reason}
        return snap

    def _check_watchdog_locked(self, now: float) -> bool:
        if self._armed and (now - self._server_alive_mono) > SERVER_WATCHDOG_S:
            self._armed = False
            self._generation += 1
            if self._active_job_id is not None:
                return True
        return False

    def _precheck_motion_locked(self, payload: dict[str, Any]) -> tuple[str, int]:
        if self.control_mode != "live":
            raise BridgeError(403, "readonly_mode", "브리지에 관측 전용(--control-mode readonly) 모드가 적용되어 있습니다.")
        if self._check_watchdog_locked(time.monotonic()):
            raise BridgeError(409, "watchdog_expired", "서버 감시 시간이 초과되어 무장 해제되었습니다.")
        deadline_mono = payload.get("deadline_mono")
        if deadline_mono is not None and time.monotonic() > float(deadline_mono):
            raise BridgeError(408, "command_expired", "명령 기한이 만료되어 실행하지 않았습니다.")
        ros_source = bool(payload.get("ros_source", False))
        if ros_source:
            if not self._ros_cmd_enabled:
                raise BridgeError(403, "ros_cmd_disabled", "웹 대시보드에서 ROS 원격 토픽 명령이 차단되어 있습니다.")
            if self._armed or self._active_job_id is not None:
                raise BridgeError(409, "web_operator_armed", "웹 작업자가 ARM 또는 분리배출 실행 중입니다.")
        else:
            req_gen = payload.get("generation")
            if req_gen is not None and int(req_gen) < self._generation:
                raise BridgeError(409, "stale_generation", "이전 제어권 세대의 명령은 거부됩니다.")
            if not payload.get("armed", False) or not self._armed:
                raise BridgeError(403, "not_armed", "ARM 상태가 비활성화되어 있습니다.")
        if self._stop_latched:
            raise BridgeError(409, "stop_latched", "정지 잠금 상태입니다. 현장 확인 후 정지 해제가 필요합니다.")
        cmd_id = str(payload.get("cmd_id") or uuid.uuid4().hex[:12])
        if cmd_id in self._cmd_history:
            raise BridgeError(200, "duplicate_cmd", json.dumps(self._cmd_history[cmd_id]))
        if self._busy or self._active_job_id is not None:
            raise BridgeError(409, "robot_busy", "이전 로봇/그리퍼/분리배출 작업이 완료될 때까지 새 명령을 받을 수 없습니다.")
        req_gen = payload.get("generation")
        if not ros_source and req_gen is not None:
            self._generation = max(self._generation, int(req_gen))
        return cmd_id, self._generation

    def get_status(self) -> dict[str, Any]:
        raise NotImplementedError

    def estop(self, actor: str, reason: str) -> dict[str, Any]:
        raise NotImplementedError

    def reset_stop(self, actor: str) -> dict[str, Any]:
        raise NotImplementedError

    def move_joint(self, payload: dict[str, Any]) -> dict[str, Any]:
        raise NotImplementedError

    def jog_joint(self, payload: dict[str, Any]) -> dict[str, Any]:
        raise NotImplementedError

    def jog_cartesian(self, payload: dict[str, Any]) -> dict[str, Any]:
        raise NotImplementedError

    def preset(self, payload: dict[str, Any]) -> dict[str, Any]:
        raise NotImplementedError

    def gripper(self, payload: dict[str, Any]) -> dict[str, Any]:
        raise NotImplementedError

    def start(self) -> None:
        pass

    def stop(self) -> None:
        pass


def handle_ros_joint_state(
    backend: BaseRobotBackend,
    names: list[str],
    positions_rad: list[float],
    velocities_rad_s: list[float] | None = None,
    req_id: str | None = None,
) -> dict[str, Any]:
    """Validate SI JointState (rad, strict joint_1..joint_6 names) and dispatch move_joint."""
    if not names or len(names) < 6 or len(positions_rad) < 6 or len(names) != len(positions_rad):
        backend.record_ros_cmd("move_joint", False, "missing_joints", req_id)
        return {"ok": False, "op": "move_joint", "req_id": req_id, "code": "invalid_joint_state", "message": "joint_1..joint_6 이름과 6개 position(rad)이 필요합니다."}
    name_to_deg = {str(n): math.degrees(float(p)) for n, p in zip(names, positions_rad)}
    ordered: list[float] = []
    for idx in range(1, 7):
        key = f"joint_{idx}"
        if key not in name_to_deg:
            backend.record_ros_cmd("move_joint", False, f"missing_{key}", req_id)
            return {"ok": False, "op": "move_joint", "req_id": req_id, "code": "missing_joint_name", "message": f"{key} 이름이 누락되었습니다."}
        ordered.append(name_to_deg[key])

    vel_dps = 15.0
    if velocities_rad_s and len(velocities_rad_s) >= 1 and float(velocities_rad_s[0]) > 0.0:
        vel_dps = math.degrees(float(velocities_rad_s[0]))
    acc_dps2 = min(JOINT_ACC_MAX, max(JOINT_ACC_MIN, vel_dps * 2.0))
    return handle_ros_cmd_dict(
        backend,
        {"op": "move_joint", "req_id": req_id, "posj_deg": ordered, "vel_dps": vel_dps, "acc_dps2": acc_dps2},
    )


def handle_ros_cmd_dict(backend: BaseRobotBackend, data: dict[str, Any]) -> dict[str, Any]:
    """Route a standard-topic ROS JSON command through bridge safety checks."""
    op = str(data.get("op", "")).strip().lower()
    req_id = str(data["req_id"])[:40] if data.get("req_id") is not None else None
    try:
        if op == "ping":
            st = backend.get_status()
            res = {
                "ok": True,
                "op": "ping",
                "req_id": req_id,
                "pong": True,
                "robot_state": st.get("robot_state"),
                "drl_state": st.get("drl_state"),
                "busy": st.get("busy"),
                "stop_latched": st.get("stop_latched"),
                "ros_cmd_enabled": st.get("ros_cmd_enabled"),
            }
            backend.record_ros_cmd("ping", True, f"state={st.get('robot_state')}", req_id)
            return res
        if op == "stop":
            res = backend.estop("ros_topic", str(data.get("reason") or "ros_remote_stop")[:80])
            backend.record_ros_cmd("stop", True, "stop_requested", req_id)
            return {"ok": True, "op": "stop", "req_id": req_id, **res}

        fwd = {**data, "ros_source": True}
        if op == "reset_stop":
            with backend._lock:
                if not backend._ros_cmd_enabled:
                    raise BridgeError(403, "ros_cmd_disabled", "ROS 원격 명령이 차단되어 있습니다.")
            res = backend.reset_stop("ros_topic")
        elif op == "move_joint":
            res = backend.move_joint(fwd)
        elif op == "jog_joint":
            res = backend.jog_joint(fwd)
        elif op == "jog_cartesian":
            res = backend.jog_cartesian(fwd)
        elif op == "preset":
            res = backend.preset(fwd)
        elif op == "gripper":
            res = backend.gripper(fwd)
        elif op == "sort_start":
            raise BridgeError(403, "sort_ros_forbidden", "분리배출 작업은 웹 대시보드에서만 실행할 수 있습니다.")
        else:
            raise BridgeError(400, "unknown_op", f"지원하지 않는 op입니다: {op}")
        backend.record_ros_cmd(op, True, str(res.get("cmd_id") or "ok"), req_id)
        return {"ok": True, "op": op, "req_id": req_id, **res}
    except BridgeError as exc:
        if exc.code == "duplicate_cmd":
            parsed = json.loads(exc.message)
            return {"ok": True, "op": op, "req_id": req_id, **parsed}
        backend.record_ros_cmd(op or "invalid", False, f"{exc.code}: {exc.message}", req_id)
        return {"ok": False, "op": op, "req_id": req_id, "code": exc.code, "status": exc.status, "message": exc.message}
    except Exception as exc:
        backend.record_ros_cmd(op or "invalid", False, str(exc)[:120], req_id)
        return {"ok": False, "op": op, "req_id": req_id, "code": "bad_request", "message": str(exc)[:180]}


class MockRobotBackend(BaseRobotBackend):
    """Deterministic in-memory mock for offline testing."""

    def __init__(
        self,
        control_mode: str = "live",
        alarm_log_path: Path | None = None,
        ros_cmd_enabled: bool | None = None,
        ros_domain_id: int = 0,
        ros_peers_hint: list[str] | None = None,
        project_root: Path | None = None,
        runtime_dir: Path | None = None,
        dashboard_port: int = 8090,
        pin_file: Path | None = None,
        allow_tmp_fallback: bool = False,
    ):
        super().__init__(
            control_mode,
            alarm_log_path or Path("/tmp/final-project-dashboard/mock_alarms.jsonl"),
            ros_cmd_enabled=ros_cmd_enabled,
            ros_domain_id=ros_domain_id,
            ros_peers_hint=ros_peers_hint,
            project_root=project_root,
            runtime_dir=runtime_dir,
            dashboard_port=dashboard_port,
            pin_file=pin_file,
            allow_tmp_fallback=allow_tmp_fallback,
        )
        self._posj = list(HOME_POSJ)
        self._posx = [373.0, 0.0, 405.0, 0.0, 180.0, 0.0]
        self._robot_state = ROBOT_STATE_STANDBY
        self._robot_mode = 1
        self._drl_state = 1
        self._motion_timer: threading.Timer | None = None
        self._gripper.update({"pulse": 0, "current_ma": 150, "hw_error": 0, "mode": 5, "firmware": 15, "updated_at": utc_iso()})

    def get_status(self) -> dict[str, Any]:
        wd_estop = False
        with self._lock:
            wd_estop = self._check_watchdog_locked(time.monotonic())
        if wd_estop:
            self.estop("server_watchdog", "서버 감시 시간 초과로 자동 정지")
        with self._lock:
            fk_vals = _compute_fk_mm(self._posj)
            sort_meta = self._sort_meta_locked()
            snap = {
                "connected": True,
                "mock": True,
                "control_mode": self.control_mode,
                "generation": self._generation,
                "armed": self._armed,
                "busy": bool(self._busy or self._active_job_id is not None),
                "active_cmd_id": self._active_cmd_id,
                "stop_latched": self._stop_latched,
                "stop_state": dict(self._stop_state),
                "robot_state": self._robot_state,
                "robot_mode": self._robot_mode,
                "drl_state": self._drl_state,
                "posj_deg": [round(v, 3) for v in self._posj],
                "posj_age_s": 0.02,
                "posx_mm_deg": [round(v, 2) for v in self._posx],
                "fk_flange_mm": fk_vals[:3],
                "fk_tcp_mm": fk_vals[3:],
                "fk_joint_points_mm": _safe_fk_joint_points_mm(self._posj),
                "tcp_offset_mm": round(DEFAULT_TCP_Z_OFFSET_M * 1000.0, 1),
                "alarm": self._alarms[-1] if self._alarms else {"level": 0, "group": 0, "index": 0, "msg": ""},
                "recent_alarms": list(self._alarms)[-10:],
                "gripper": dict(self._gripper),
                "workspace_box_mm": WORKSPACE_BOX_MM,
                **self._ros_meta_locked(),
                **sort_meta,
            }
        snap["sort_bins"] = self.get_sort_bins_status()
        return snap

    def _schedule_finish(self, cmd_id: str, gen: int, new_posj: list[float] | None = None, new_posx: list[float] | None = None, new_pulse: int | None = None, delay_s: float = 0.25) -> None:
        def _done() -> None:
            with self._lock:
                if gen != self._generation or self._stop_latched:
                    return
                if new_posj is not None:
                    self._posj = list(new_posj)
                if new_posx is not None:
                    self._posx = list(new_posx)
                if new_pulse is not None:
                    self._gripper["pulse"] = int(new_pulse)
                    self._gripper["updated_at"] = utc_iso()
                self._robot_state = ROBOT_STATE_STANDBY
                self._drl_state = 1
                self._busy = False
                self._active_cmd_id = None
                self._cmd_history[cmd_id] = {"cmd_id": cmd_id, "state": "done", "ts": utc_iso()}

        t = threading.Timer(delay_s, _done)
        t.daemon = True
        self._motion_timer = t
        t.start()

    def estop(self, actor: str, reason: str) -> dict[str, Any]:
        with self._lock:
            self._generation += 1
            self._stop_latched = True
            self._armed = False
            self._stop_mono = time.monotonic()
            self._job_cancel_event.set()
            if self._motion_timer is not None:
                self._motion_timer.cancel()
                self._motion_timer = None
            had_job = self._active_job_id is not None
            if not had_job:
                self._busy = False
                self._active_cmd_id = None
            self._robot_state = ROBOT_STATE_STANDBY
            self._drl_state = 1
            self._stop_state = {
                "accepted": True,
                "arm_stopped": True,
                "drl_idle": True,
                "gripper_verified": True,
                "child_reaped": not had_job,
                "actor": actor,
                "reason": reason,
                "requested_at": utc_iso(),
                "error": None,
            }
        if had_job:
            with self._lock:
                jt = self._job_thread
            if jt is not None and jt is not threading.current_thread():
                jt.join(timeout=1.5)
            with self._lock:
                if self._active_job_id is not None:
                    self._finish_sort_job_locked(self._active_job_id, -9, False, error=f"STOP: {reason}", msg="정지 요청으로 중단됨")
                self._stop_state["child_reaped"] = self._job_reaped
        with self._lock:
            return {"ok": True, "generation": self._generation, "stop_state": dict(self._stop_state)}

    def reset_stop(self, actor: str) -> dict[str, Any]:
        with self._lock:
            if self._active_job_id is not None or not self._job_reaped or self._busy:
                raise BridgeError(409, "robot_busy", "동작 중이거나 작업 종료 확인 전에는 정지 잠금을 해제할 수 없습니다.")
            self._stop_latched = False
            self._armed = False
            self._generation += 1
            self._stop_state["accepted"] = False
            return {"ok": True, "generation": self._generation, "stop_latched": False}

    def start_sort_job(self, payload: dict[str, Any]) -> dict[str, Any]:
        kind, spec, _bins = self._validate_sort_request(payload)
        if kind in ("scan_bin", "stage_a", "calibrate_bin"):
            self._invalidate_stage_a_cache(spec["bin_cls"])
        with self._lock:
            job_id, _job_token, gen = self._begin_sort_job_locked(kind, spec, payload)
            self._robot_state = 2
            self._drl_state = 0

        def _sim() -> None:
            orig_posj = list(self._posj)
            try:
                if kind == "scan_bins":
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
                    scan_items = [it for it in seq if not it["transit"]]
                    target_filter = (
                        [spec["target_cls"]] if spec["target_cls"] != "all" else ["pet", "can", "other"]
                    )
                    found_set: set[str] = set()
                    total_p = len(scan_items)
                    with self._lock:
                        self._sort_job["phase"] = "PREFLIGHT"
                        self._sort_job["message"] = f"통 탐색 사전 점검 ({spec['mode']}, Mock)"
                    for idx_p, item in enumerate(scan_items, start=1):
                        if self._job_cancel_event.wait(timeout=0.04):
                            with self._lock:
                                self._posj = list(orig_posj)
                                self._finish_sort_job_locked(job_id, -9, False, error="STOP requested", msg="정지 요청으로 중단됨")
                            return
                        yaw_now = float(item["yaw_deg"])
                        for bcls in target_filter:
                            if bcls in found_set:
                                continue
                            if _angle_diff_180(yaw_now, _MOCK_WORLD_BINS[bcls]["yaw_deg"]) <= 28.0:
                                found_set.add(bcls)
                        with self._lock:
                            if self._active_job_id != job_id:
                                return
                            self._posj = list(item["posj"])
                            self._handle_sort_event_locked({
                                "phase": "SCAN",
                                "message": f"통 탐색 {idx_p}/{total_p}: J1={yaw_now:.0f}° ({item['pitch']})",
                                "pose_idx": idx_p,
                                "pose_total": total_p,
                                "yaw_deg": yaw_now,
                                "pitch": item["pitch"],
                                "found_bins": sorted(found_set),
                            })
                            self._append_job_log_locked(
                                f"SORT_EVENT SCAN: {idx_p}/{total_p} yaw={yaw_now:.0f} found={sorted(found_set)}"
                            )
                        if spec["target_cls"] != "all" and spec["target_cls"] in found_set:
                            break
                        if len(found_set) == len(target_filter) and spec["mode"] != "full360":
                            break

                    now_ts = utc_iso()
                    per_bin: dict[str, Any] = {}
                    for bcls in target_filter:
                        if bcls not in found_set:
                            per_bin[bcls] = {"found": False, "tag_id": CLASS_TAG_IDS[bcls]}
                            continue
                        sc_path, _, _ = self._sort_cache_paths(bcls)
                        self._invalidate_stage_a_cache(bcls)
                        bw = _MOCK_WORLD_BINS[bcls]
                        g_xyz = list(bw["g_xyz_m"])
                        T_mouth, m_pos, m_norm = _make_mock_mouth_transform(g_xyz, bw["yaw_deg"])
                        phys = BIN_DEFAULT_PHYSICS[bcls]
                        plan_prev = plan_whip_throw(
                            g_xyz,
                            k_drag=phys["k_drag"],
                            tau_lead_s=phys["tau_lead_s"],
                            profile=phys["profile"],
                            v_eff=phys["v_eff"],
                        )
                        _atomic_write_json(sc_path, {
                            "ts": now_ts,
                            "found": True,
                            "scan": {
                                "tag_id": CLASS_TAG_IDS[bcls],
                                "pose_name": f"MOCK_SCAN_{bcls.upper()}",
                                "pose_posj_deg": [bw["yaw_deg"], -15.0, 80.0, 0.0, 45.0, 90.0],
                                "reproj_px_mean": 0.85,
                                "g_xyz_m": g_xyz,
                                "marker_pos_base_m": m_pos,
                                "marker_normal_base": m_norm,
                                "T_base_mouth": T_mouth,
                            },
                            "plan_preview": plan_prev,
                        })
                        per_bin[bcls] = {
                            "found": True,
                            "tag_id": CLASS_TAG_IDS[bcls],
                            "g_xyz_m": g_xyz,
                            "j1_throw_deg": plan_prev.get("j1_throw_deg"),
                            "throw_feasible": bool(plan_prev.get("feasible")),
                        }
                    found_list = sorted(found_set)
                    missing_list = [b for b in target_filter if b not in found_set]
                    status = "no_detection" if not found_list else ("completed" if not missing_list else "partial")
                    with self._lock:
                        self._posj = list(HOME_POSJ)
                        if self._active_job_id == job_id:
                            self._robot_state = ROBOT_STATE_STANDBY
                            self._drl_state = 1
                            self._handle_sort_event_locked({
                                "phase": "DONE",
                                "message": f"통 탐색 완료 ({len(found_list)}/{len(target_filter)} 발견, Mock)",
                                "ok": True,
                                "status": status,
                                "found_bins": found_list,
                                "missing_bins": missing_list,
                                "per_bin": per_bin,
                                "pose_idx": total_p,
                                "pose_total": total_p,
                            })
                            self._finish_sort_job_locked(job_id, 0, True, msg=f"Mock scan_bins 완료 ({len(found_list)}/{len(target_filter)})")
                    return

                if kind == "pick_and_throw":
                    phases = [
                        ("PREFLIGHT", "사전 점검 완료 (Mock)"),
                        ("VERIFY", f"대상 확인 중 ({spec.get('target_cls')})"),
                        ("VIEW2", "View 2 정밀 재검출 (Mock)"),
                        ("GRASP", "파지 실행 (Mock)"),
                        ("THROW", f"투척 실행 → {spec.get('dest_bin_cls') or 'auto'} (Mock)"),
                        ("RETURN_HOME", "HOME 복귀 중 (Mock)"),
                    ]
                elif kind == "scan_bin":
                    phases = [("PREFLIGHT", "통 스캔 사전 점검 (Mock)"), ("SCAN", f"{spec['bin_cls'].upper()} 통 스캔 중 (Mock)")]
                elif kind == "stage_a":
                    phases = [("PREFLIGHT", "Stage A 사전 점검 (Mock)"), ("STAGE_A_SWING", f"{spec['bin_cls'].upper()} 빈손 보정 중 (Mock)")]
                else:
                    phases = [
                        ("PREFLIGHT", "스캔+보정 사전 점검 (Mock)"),
                        ("SCAN", f"{spec['bin_cls'].upper()} 통 스캔 중 (Mock)"),
                        ("STAGE_A_SWING", f"{spec['bin_cls'].upper()} 빈손 보정 중 (Mock)"),
                    ]
                for ph, msg in phases:
                    if self._job_cancel_event.wait(timeout=0.18):
                        with self._lock:
                            self._finish_sort_job_locked(job_id, -9, False, error="STOP requested", msg="정지 요청으로 중단됨")
                        return
                    with self._lock:
                        if self._active_job_id != job_id:
                            return
                        self._sort_job["phase"] = ph
                        self._sort_job["message"] = msg
                        self._append_job_log_locked(f"SORT_EVENT {ph}: {msg}")

                if kind in ("scan_bin", "calibrate_bin"):
                    bcls = spec["bin_cls"]
                    sc_path, _, _ = self._sort_cache_paths(bcls)
                    bw = _MOCK_WORLD_BINS.get(bcls, {"g_xyz_m": [0.101, 1.446, -0.375], "yaw_deg": 86.0})
                    g_xyz = list(bw["g_xyz_m"])
                    T_mouth, m_pos, m_norm = _make_mock_mouth_transform(g_xyz, bw["yaw_deg"])
                    plan_prev = plan_whip_throw(
                        g_xyz,
                        k_drag=spec["k_drag"],
                        tau_lead_s=spec["tau_lead_s"],
                        profile=spec["profile"],
                        v_eff=spec["v_eff"],
                    )
                    _atomic_write_json(sc_path, {
                        "ts": utc_iso(),
                        "found": True,
                        "scan": {
                            "tag_id": CLASS_TAG_IDS[bcls],
                            "pose_name": "MOCK_SCAN",
                            "pose_posj_deg": [bw["yaw_deg"], -15.0, 80.0, 0.0, 45.0, 90.0],
                            "reproj_px_mean": 0.8,
                            "g_xyz_m": g_xyz,
                            "marker_pos_base_m": m_pos,
                            "marker_normal_base": m_norm,
                            "T_base_mouth": T_mouth,
                        },
                        "plan_preview": plan_prev,
                    })
                if kind in ("stage_a", "calibrate_bin"):
                    bcls = spec["bin_cls"]
                    sc_path, sa_path, _ = self._sort_cache_paths(bcls)
                    scan_sha = hashlib.sha256(sc_path.read_bytes()).hexdigest() if sc_path.is_file() else None
                    bw = _MOCK_WORLD_BINS.get(bcls, {"g_xyz_m": [0.101, 1.446, -0.375], "yaw_deg": 86.0})
                    g_xyz = list(bw["g_xyz_m"])
                    T_mouth, m_pos, m_norm = _make_mock_mouth_transform(g_xyz, bw["yaw_deg"])
                    refined = plan_whip_throw(
                        g_xyz,
                        k_drag=spec["k_drag"],
                        tau_lead_s=spec["tau_lead_s"],
                        profile=spec["profile"],
                        v_eff=spec["v_eff"],
                    )
                    _atomic_write_json(sa_path, {
                        "ts": utc_iso(),
                        "scan_sha256": scan_sha,
                        "ok": bool(refined.get("feasible")),
                        "tag_id": CLASS_TAG_IDS[bcls],
                        "g_xyz_m": g_xyz,
                        "marker_pos_base_m": m_pos,
                        "marker_normal_base": m_norm,
                        "T_base_mouth": T_mouth,
                        "refined_plan": refined,
                    })
                with self._lock:
                    if self._active_job_id == job_id:
                        self._robot_state = ROBOT_STATE_STANDBY
                        self._drl_state = 1
                        self._handle_sort_event_locked({
                            "phase": "DONE",
                            "message": f"Mock {kind} 완료",
                            "ok": True,
                            "target_cls": spec.get("target_cls") or spec.get("bin_cls"),
                            "fired": 1 if kind == "pick_and_throw" else 0,
                            "v_flange_peak_mps": 1.80 if kind == "pick_and_throw" else None,
                        })
                        self._finish_sort_job_locked(job_id, 0, True, msg=f"Mock {kind} 완료")
            except Exception as exc:
                with self._lock:
                    self._posj = list(HOME_POSJ)
                    self._robot_state = ROBOT_STATE_STANDBY
                    self._drl_state = 1
                    self._finish_sort_job_locked(job_id, 1, False, error=str(exc), msg=f"Mock 오류: {exc}")

        t = threading.Thread(target=_sim, name=f"mock_sort_{job_id}", daemon=True)
        with self._lock:
            self._job_thread = t
        t.start()
        return {"ok": True, "accepted": True, "job_id": job_id, "generation": gen, "kind": kind}

    def stop(self) -> None:
        self._job_cancel_event.set()
        with self._lock:
            jt = self._job_thread
        if jt is not None:
            jt.join(timeout=1.5)

    def move_joint(self, payload: dict[str, Any]) -> dict[str, Any]:
        posj = payload.get("posj_deg")
        if not isinstance(posj, list) or len(posj) != 6:
            raise BridgeError(400, "invalid_posj", "posj_deg는 6개 관절 값 리스트여야 합니다.")
        target = [float(v) for v in posj]
        try:
            validate_waypoints_deg([target])
        except ValueError as exc:
            raise BridgeError(400, "joint_limit", str(exc)) from exc
        vel, acc = validate_joint_speed(payload.get("vel_dps"), payload.get("acc_dps2"))
        with self._lock:
            cmd_id, gen = self._precheck_motion_locked(payload)
            self._busy = True
            self._active_cmd_id = cmd_id
            self._robot_state = 2
            self._cmd_history[cmd_id] = {"cmd_id": cmd_id, "state": "accepted", "vel_dps": vel, "acc_dps2": acc}
            fk = _compute_fk_mm(target)
            new_posx = [fk[0], fk[1], fk[2], self._posx[3], self._posx[4], self._posx[5]]
            self._schedule_finish(cmd_id, gen, new_posj=target, new_posx=new_posx)
            return {"ok": True, "accepted": True, "cmd_id": cmd_id, "generation": gen, "target_posj": target}

    def jog_joint(self, payload: dict[str, Any]) -> dict[str, Any]:
        j_idx = int(payload.get("j_idx", -1))
        delta = float(payload.get("delta_deg", 0.0))
        if not 0 <= j_idx <= 5:
            raise BridgeError(400, "invalid_joint", "j_idx는 0..5 정수여야 합니다.")
        if not math.isfinite(delta) or abs(delta) > JOG_JOINT_MAX_DEG or abs(delta) < 0.05:
            raise BridgeError(400, "jog_delta_limit", f"관절 조그 크기는 ±{JOG_JOINT_MAX_DEG:.0f}° 이내여야 합니다.")
        with self._lock:
            target = list(self._posj)
        target[j_idx] += delta
        return self.move_joint({**payload, "posj_deg": target})

    def jog_cartesian(self, payload: dict[str, Any]) -> dict[str, Any]:
        dx = float(payload.get("dx_mm", 0.0))
        dy = float(payload.get("dy_mm", 0.0))
        dz = float(payload.get("dz_mm", 0.0))
        for axis, v in (("dx", dx), ("dy", dy), ("dz", dz)):
            if not math.isfinite(v) or abs(v) > JOG_CART_MAX_MM:
                raise BridgeError(400, "cart_delta_limit", f"{axis}는 ±{JOG_CART_MAX_MM:.0f} mm 이내여야 합니다.")
        with self._lock:
            new_posx = list(self._posx)
            new_posx[0] += dx
            new_posx[1] += dy
            new_posx[2] += dz
            validate_workspace_xyz_mm(new_posx[0], new_posx[1], new_posx[2])
            cmd_id, gen = self._precheck_motion_locked(payload)
            self._busy = True
            self._active_cmd_id = cmd_id
            self._robot_state = 2
            self._cmd_history[cmd_id] = {"cmd_id": cmd_id, "state": "accepted"}
            self._schedule_finish(cmd_id, gen, new_posx=new_posx)
            return {"ok": True, "accepted": True, "cmd_id": cmd_id, "generation": gen, "target_posx": new_posx}

    def preset(self, payload: dict[str, Any]) -> dict[str, Any]:
        name = str(payload.get("name", "")).strip()
        if name != "home":
            raise BridgeError(400, "unknown_preset", "사전 검증된 기본 자세는 'home'만 허용됩니다.")
        return self.move_joint({**payload, "posj_deg": HOME_POSJ})

    def gripper(self, payload: dict[str, Any]) -> dict[str, Any]:
        action = str(payload.get("action", "")).strip().lower()
        if action == "read":
            with self._lock:
                if self._active_job_id is not None:
                    raise BridgeError(409, "robot_busy", "분리배출 작업 실행 중에는 그리퍼 조회를 할 수 없습니다.")
                self._gripper["updated_at"] = utc_iso()
                return {"ok": True, "action": "read", "gripper": dict(self._gripper)}
        if action == "open":
            pulse, cur = validate_gripper_params(int(payload.get("pulse", 0)), int(payload.get("current_ma", 450)))
        elif action == "close":
            pulse, cur = validate_gripper_params(int(payload.get("pulse", 610)), int(payload.get("current_ma", 250)))
        else:
            raise BridgeError(400, "invalid_gripper_action", "그리퍼 action은 read/open/close 중 하나여야 합니다.")
        with self._lock:
            cmd_id, gen = self._precheck_motion_locked(payload)
            self._busy = True
            self._active_cmd_id = cmd_id
            self._drl_state = 0
            self._cmd_history[cmd_id] = {"cmd_id": cmd_id, "state": "accepted", "pulse": pulse, "current_ma": cur}
            self._schedule_finish(cmd_id, gen, new_pulse=pulse, delay_s=0.2)
            return {"ok": True, "accepted": True, "cmd_id": cmd_id, "generation": gen, "pulse": pulse, "current_ma": cur}


class RosRobotBackend(BaseRobotBackend):
    """Single-thread rclpy executor backend for Doosan E0509 + RH-P12-RN(A)."""

    def __init__(
        self,
        namespace: str,
        control_mode: str,
        alarm_log_path: Path,
        ros_cmd_enabled: bool | None = None,
        ros_domain_id: int = 0,
        ros_peers_hint: list[str] | None = None,
        project_root: Path | None = None,
        runtime_dir: Path | None = None,
        dashboard_port: int = 8090,
        pin_file: Path | None = None,
        allow_tmp_fallback: bool = True,
    ):
        super().__init__(
            control_mode,
            alarm_log_path,
            ros_cmd_enabled=ros_cmd_enabled,
            ros_domain_id=ros_domain_id,
            ros_peers_hint=ros_peers_hint,
            project_root=project_root,
            runtime_dir=runtime_dir,
            dashboard_port=dashboard_port,
            pin_file=pin_file,
            allow_tmp_fallback=allow_tmp_fallback,
        )
        self.ns = namespace.rstrip("/")
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None
        self._ros_pub_status = None
        self._ros_pub_result = None
        self._ros_str_cls = None
        self._result_queue: collections.deque[dict[str, Any]] = collections.deque(maxlen=64)
        self._result_lock = threading.Lock()

        self._posj: list[float] | None = None
        self._posj_mono: float = 0.0
        self._prev_posj: list[float] | None = None
        self._stable_count: int = 0
        self._posx: list[float] | None = None
        self._robot_state: int | None = None
        self._robot_mode: int | None = None
        self._drl_state: int | None = None
        self._drl_state_mono: float = 0.0
        self._connected: bool = False
        self._last_error: str | None = None
        self._inflight: dict[str, bool] = {}

        self._cmd_slot_lock = threading.Lock()
        self._pending_stop: dict[str, Any] | None = None
        self._pending_cmd: dict[str, Any] | None = None
        self._wake_gc = None
        self._node = None
        self._clients: dict[str, Any] = {}
        self._srv_types: dict[str, Any] = {}
        self._drl_mode: str | None = None
        self._drl_active_cmd_id: str | None = None

    def start(self) -> None:
        self._thread = threading.Thread(target=self._ros_main, name="ros_bridge_exec", daemon=True)
        self._thread.start()

    def stop(self) -> None:
        self._kill_job_proc_group()
        self._stop_event.set()
        if self._wake_gc is not None:
            try:
                self._wake_gc.trigger()
            except Exception:
                pass
        if self._thread is not None:
            self._thread.join(timeout=4.0)

    def _wake(self) -> None:
        if self._wake_gc is not None:
            try:
                self._wake_gc.trigger()
            except Exception:
                pass

    def _ros_main(self) -> None:
        import rclpy
        from dsr_msgs2.msg import RobotError
        from dsr_msgs2.srv import (
            DrlStart,
            DrlStop,
            GetCurrentPosx,
            GetDrlState,
            GetLastAlarm,
            GetOutputRegisterInt,
            GetRobotMode,
            GetRobotState,
            MoveJoint,
            MoveLine,
            MoveStop,
            SetRobotMode,
        )
        from rclpy.executors import SingleThreadedExecutor
        from rclpy.node import Node
        from sensor_msgs.msg import JointState
        from std_msgs.msg import Empty, String

        rclpy.init(args=None)
        node = Node("dashboard_robot_bridge")
        self._node = node
        self._ros_str_cls = String

        srv_specs = {
            "robot_state": (GetRobotState, f"{self.ns}/system/get_robot_state"),
            "robot_mode": (GetRobotMode, f"{self.ns}/system/get_robot_mode"),
            "drl_state": (GetDrlState, f"{self.ns}/drl/get_drl_state"),
            "last_alarm": (GetLastAlarm, f"{self.ns}/system/get_last_alarm"),
            "posx": (GetCurrentPosx, f"{self.ns}/aux_control/get_current_posx"),
            "set_mode": (SetRobotMode, f"{self.ns}/system/set_robot_mode"),
            "move_joint": (MoveJoint, f"{self.ns}/motion/move_joint"),
            "move_line": (MoveLine, f"{self.ns}/motion/move_line"),
            "move_stop": (MoveStop, f"{self.ns}/motion/move_stop"),
            "drl_start": (DrlStart, f"{self.ns}/drl/drl_start"),
            "drl_stop": (DrlStop, f"{self.ns}/drl/drl_stop"),
            "get_reg": (GetOutputRegisterInt, f"{self.ns}/plc/get_output_register_int"),
        }
        for key, (stype, name) in srv_specs.items():
            self._srv_types[key] = stype
            self._clients[key] = node.create_client(stype, name)

        node.create_subscription(JointState, f"{self.ns}/joint_states", self._on_joint_states, 20)
        try:
            node.create_subscription(RobotError, f"{self.ns}/error", self._on_robot_error, 50)
        except Exception as exc:
            self._last_error = f"error_sub_failed: {exc}"

        # Standard-message remote gateway topics (no dsr_msgs2 required on teammate PCs).
        self._ros_pub_status = node.create_publisher(String, "/e0509_remote/status", 10)
        self._ros_pub_result = node.create_publisher(String, "/e0509_remote/result", 10)
        node.create_subscription(Empty, "/e0509_remote/stop", self._on_remote_stop, 10)
        node.create_subscription(JointState, "/e0509_remote/move_joint", self._on_remote_move_joint, 10)
        node.create_subscription(String, "/e0509_remote/cmd_json", self._on_remote_cmd_json, 10)

        self._wake_gc = node.create_guard_condition(self._process_pending)
        node.create_timer(0.5, self._poll_tick)

        executor = SingleThreadedExecutor()
        executor.add_node(node)
        try:
            while rclpy.ok() and not self._stop_event.is_set():
                executor.spin_once(timeout_sec=0.1)
        finally:
            try:
                executor.remove_node(node)
                node.destroy_node()
            except Exception:
                pass
            try:
                rclpy.shutdown()
            except Exception:
                pass

    def _on_joint_states(self, msg) -> None:
        if not msg.name or len(msg.position) < 6:
            return
        name_to_deg = {n: math.degrees(float(p)) for n, p in zip(msg.name, msg.position)}
        ordered = []
        for idx in range(1, 7):
            key = f"joint_{idx}"
            if key not in name_to_deg:
                # Strict name requirement: never silently assume order.
                return
            ordered.append(name_to_deg[key])
        now = time.monotonic()
        with self._lock:
            if self._prev_posj is not None:
                delta = max(abs(a - b) for a, b in zip(ordered, self._prev_posj))
                if delta <= STABLE_JOINT_DELTA_DEG:
                    self._stable_count += 1
                else:
                    self._stable_count = 0
            else:
                self._stable_count = 0
            self._prev_posj = ordered
            self._posj = ordered
            self._posj_mono = now
            self._connected = True
            self._check_settle_locked(now)

    def _check_settle_locked(self, now: float) -> None:
        arm_settled = (
            self._robot_state == ROBOT_STATE_STANDBY
            and self._stable_count >= STABLE_SAMPLES_REQUIRED
            and self._posj_mono > self._stop_mono
            and (now - self._posj_mono) < 1.0
        )
        drl_idle = (
            self._drl_state in DRL_IDLE_STATES
            and self._drl_state_mono > self._stop_mono
            if self._drl_state is not None
            else False
        )
        if self._stop_latched and self._stop_state.get("accepted"):
            if arm_settled:
                self._stop_state["arm_stopped"] = True
            if drl_idle:
                self._stop_state["drl_idle"] = True
            self._stop_state["child_reaped"] = self._job_reaped
        if self._active_job_id is not None:
            # Never clear busy via intermediate settles while a sort_task subprocess owns the robot.
            return
        if self._busy and self._drl_mode is None and arm_settled and drl_idle:
            self._busy = False
            if self._active_cmd_id and self._active_cmd_id in self._cmd_history:
                self._cmd_history[self._active_cmd_id]["state"] = "done"
            self._active_cmd_id = None

    def _queue_remote_result(self, payload: dict[str, Any]) -> None:
        with self._result_lock:
            self._result_queue.append(payload)
        self._wake()

    def _drain_remote_results(self) -> None:
        if self._ros_pub_result is None or self._ros_str_cls is None:
            return
        items: list[dict[str, Any]] = []
        with self._result_lock:
            while self._result_queue:
                items.append(self._result_queue.popleft())
        for item in items:
            try:
                self._ros_pub_result.publish(self._ros_str_cls(data=json.dumps(item, ensure_ascii=False)))
            except Exception:
                pass

    def _on_remote_stop(self, _msg) -> None:
        # Offload to worker thread to avoid blocking the single executor thread.
        def _run() -> None:
            res = handle_ros_cmd_dict(self, {"op": "stop", "reason": "ros_topic_stop"})
            self._queue_remote_result(res)

        threading.Thread(target=_run, daemon=True).start()

    def _on_remote_move_joint(self, msg) -> None:
        names = list(msg.name)
        pos = [float(v) for v in msg.position]
        vel = [float(v) for v in msg.velocity] if msg.velocity else None

        def _run() -> None:
            res = handle_ros_joint_state(self, names, pos, vel)
            self._queue_remote_result(res)

        threading.Thread(target=_run, daemon=True).start()

    def _on_remote_cmd_json(self, msg) -> None:
        raw = str(msg.data)

        def _run() -> None:
            try:
                parsed = json.loads(raw)
                if not isinstance(parsed, dict):
                    raise ValueError("JSON object required")
            except Exception as exc:
                self.record_ros_cmd("invalid_json", False, str(exc)[:120])
                self._queue_remote_result({"ok": False, "code": "invalid_json", "message": str(exc)[:160]})
                return
            res = handle_ros_cmd_dict(self, parsed)
            self._queue_remote_result(res)

        threading.Thread(target=_run, daemon=True).start()

    def _on_robot_error(self, msg) -> None:
        self._record_alarm(
            getattr(msg, "level", 0),
            getattr(msg, "group", 0),
            getattr(msg, "code", 0),
            f"{getattr(msg, 'msg1', '')} {getattr(msg, 'msg2', '')} {getattr(msg, 'msg3', '')}".strip(),
            source="topic",
        )

    def _call_async_once(self, key: str, req, cb) -> bool:
        cli = self._clients.get(key)
        if cli is None or not cli.service_is_ready():
            return False
        if self._inflight.get(key):
            return False
        self._inflight[key] = True
        fut = cli.call_async(req)

        def _wrap(f) -> None:
            self._inflight[key] = False
            cb(f)

        fut.add_done_callback(_wrap)
        return True

    def _poll_tick(self) -> None:
        now = time.monotonic()
        wd_estop = False
        with self._lock:
            wd_estop = self._check_watchdog_locked(now)
            if self._posj_mono and (now - self._posj_mono) > 3.0:
                self._connected = False
        if wd_estop:
            self.estop("server_watchdog", "서버 감시 시간 초과로 자동 정지")

        if not self._clients["robot_state"].service_is_ready():
            with self._lock:
                self._connected = False
            return

        self._call_async_once("robot_state", self._srv_types["robot_state"].Request(), self._cb_robot_state)
        self._call_async_once("robot_mode", self._srv_types["robot_mode"].Request(), self._cb_robot_mode)
        self._call_async_once("drl_state", self._srv_types["drl_state"].Request(), self._cb_drl_state)
        self._call_async_once("posx", self._srv_types["posx"].Request(ref=0), self._cb_posx)
        self._call_async_once("last_alarm", self._srv_types["last_alarm"].Request(), self._cb_last_alarm)

        with self._lock:
            drl_mode = self._drl_mode
            drl_state = self._drl_state
            job_running = self._active_job_id is not None
        if not job_running and drl_mode is not None and drl_state in DRL_IDLE_STATES:
            self._call_async_once(
                "get_reg",
                self._srv_types["get_reg"].Request(address=15, timeout_ms=500),
                self._cb_drl_done_marker,
            )

        if self._ros_pub_status is not None and self._ros_str_cls is not None:
            try:
                st = self.get_status()
                self._ros_pub_status.publish(self._ros_str_cls(data=json.dumps(st, ensure_ascii=False)))
            except Exception:
                pass
        self._drain_remote_results()

    def _cb_robot_state(self, fut) -> None:
        try:
            res = fut.result()
            if res is not None:
                with self._lock:
                    self._robot_state = int(res.robot_state)
                    self._connected = True
                    self._check_settle_locked(time.monotonic())
        except Exception as exc:
            self._last_error = str(exc)[:180]

    def _cb_robot_mode(self, fut) -> None:
        try:
            res = fut.result()
            if res is not None:
                with self._lock:
                    self._robot_mode = int(res.robot_mode)
        except Exception:
            pass

    def _cb_drl_state(self, fut) -> None:
        try:
            res = fut.result()
            if res is not None:
                with self._lock:
                    self._drl_state = int(res.drl_state)
                    self._drl_state_mono = time.monotonic()
                    self._check_settle_locked(time.monotonic())
        except Exception:
            pass

    def _cb_posx(self, fut) -> None:
        try:
            res = fut.result()
            if res is not None and res.task_pos_info:
                data = [float(v) for v in res.task_pos_info[0].data[:6]]
                with self._lock:
                    self._posx = data
        except Exception:
            pass

    def _cb_last_alarm(self, fut) -> None:
        try:
            res = fut.result()
            if res is None:
                return
            alm = res.log_alarm
            lvl, grp, idx = int(alm.level), int(alm.group), int(alm.index)
            if lvl == 0 and grp == 0 and idx == 0:
                return
            with self._lock:
                last = self._alarms[-1] if self._alarms else None
                same = last and last["level"] == lvl and last["group"] == grp and last["index"] == idx
            if not same:
                self._record_alarm(lvl, grp, idx, "", source="poll")
        except Exception:
            pass

    def _cb_drl_done_marker(self, fut) -> None:
        try:
            res = fut.result()
            if res is None or not res.success:
                return
            marker = (int(res.value) >> 24) & 0xFF
            if marker in (240, 241, 242, 244, 250):
                with self._lock:
                    if self._active_job_id is not None:
                        return
                    self._gripper["status_code"] = marker
                    self._gripper["updated_at"] = utc_iso()
                    self._drl_mode = None
                    if self._drl_active_cmd_id and self._drl_active_cmd_id in self._cmd_history:
                        self._cmd_history[self._drl_active_cmd_id]["state"] = "done" if marker == 250 else f"err_{marker}"
                    self._drl_active_cmd_id = None
                    self._busy = False
                    self._active_cmd_id = None
        except Exception:
            pass

    def _process_pending(self) -> None:
        self._drain_remote_results()
        # Always handle STOP first, firing MoveStop and DrlStop independently.
        with self._cmd_slot_lock:
            stop_req = self._pending_stop
            self._pending_stop = None
            cmd_req = self._pending_cmd
            self._pending_cmd = None

        if stop_req is not None:
            called_any = False
            cli_ms = self._clients.get("move_stop")
            if cli_ms is not None and cli_ms.service_is_ready():
                cli_ms.call_async(self._srv_types["move_stop"].Request(stop_mode=1))
                called_any = True
            cli_ds = self._clients.get("drl_stop")
            if cli_ds is not None and cli_ds.service_is_ready():
                cli_ds.call_async(self._srv_types["drl_stop"].Request(stop_mode=1))
                called_any = True
            with self._lock:
                self._drl_mode = None
                self._drl_active_cmd_id = None
                self._stop_state["accepted"] = called_any
                self._stop_state["error"] = None if called_any else "stop_services_not_ready"
            stop_req["event"].set()
            return

        if cmd_req is None:
            return
        event: threading.Event = cmd_req["event"]
        with self._lock:
            if self._stop_latched or cmd_req["gen"] != self._generation or time.monotonic() > cmd_req["deadline"]:
                cmd_req["error"] = BridgeError(409, "stale_or_stopped", "명령 발행 직전 세대/정지 검증에서 중단되었습니다.")
                self._busy = False
                self._active_cmd_id = None
                event.set()
                return

        kind = cmd_req["kind"]
        try:
            if kind == "move_joint":
                req = self._srv_types["move_joint"].Request(
                    pos=cmd_req["posj"],
                    vel=cmd_req["vel"],
                    acc=cmd_req["acc"],
                    time=0.0,
                    radius=0.0,
                    mode=0,
                    blend_type=0,
                    sync_type=1,  # Async to keep callback group unblocked for drl_stop.
                )
                fut = self._clients["move_joint"].call_async(req)
                fut.add_done_callback(lambda f, cid=cmd_req["cmd_id"]: self._cb_dispatch_result(cid, f))
                cmd_req["ok"] = True
            elif kind == "move_line":
                req = self._srv_types["move_line"].Request(
                    pos=cmd_req["posx"],
                    vel=[40.0, 15.0],
                    acc=[80.0, 30.0],
                    time=0.0,
                    radius=0.0,
                    ref=0,
                    mode=0,
                    blend_type=0,
                    sync_type=1,
                )
                fut = self._clients["move_line"].call_async(req)
                fut.add_done_callback(lambda f, cid=cmd_req["cmd_id"]: self._cb_dispatch_result(cid, f))
                cmd_req["ok"] = True
            elif kind == "drl":
                req = self._srv_types["drl_start"].Request(robot_system=0, code=cmd_req["code"])
                fut = self._clients["drl_start"].call_async(req)
                fut.add_done_callback(lambda f, cid=cmd_req["cmd_id"]: self._cb_drl_start_result(cid, f))
                cmd_req["ok"] = True
        except Exception as exc:
            with self._lock:
                self._busy = False
                self._active_cmd_id = None
                self._drl_mode = None
            cmd_req["error"] = BridgeError(503, "dispatch_failed", str(exc)[:180])
        finally:
            event.set()

    def _cb_dispatch_result(self, cmd_id: str, fut) -> None:
        try:
            res = fut.result()
            if res is None or not getattr(res, "success", False):
                with self._lock:
                    self._busy = False
                    self._active_cmd_id = None
                    if cmd_id in self._cmd_history:
                        self._cmd_history[cmd_id]["state"] = "failed"
        except Exception as exc:
            with self._lock:
                self._busy = False
                self._active_cmd_id = None
                self._last_error = str(exc)[:180]

    def _cb_drl_start_result(self, cmd_id: str, fut) -> None:
        try:
            res = fut.result()
            if res is None or not getattr(res, "success", False):
                with self._lock:
                    self._busy = False
                    self._active_cmd_id = None
                    self._drl_mode = None
                    self._drl_active_cmd_id = None
                    if cmd_id in self._cmd_history:
                        self._cmd_history[cmd_id]["state"] = "drl_start_failed"
        except Exception as exc:
            with self._lock:
                self._busy = False
                self._active_cmd_id = None
                self._drl_mode = None
                self._drl_active_cmd_id = None
                self._last_error = str(exc)[:180]

    def _enqueue(self, cmd_req: dict[str, Any], timeout_s: float = 2.0) -> None:
        event = threading.Event()
        cmd_req["event"] = event
        with self._cmd_slot_lock:
            self._pending_cmd = cmd_req
        self._wake()
        if not event.wait(timeout=timeout_s):
            with self._lock:
                self._busy = False
                self._active_cmd_id = None
            raise BridgeError(504, "bridge_exec_timeout", "ROS 2 실행 스레드 응답 대기 시간 초과")
        if "error" in cmd_req:
            raise cmd_req["error"]

    def get_status(self) -> dict[str, Any]:
        wd_estop = False
        with self._lock:
            now = time.monotonic()
            wd_estop = self._check_watchdog_locked(now)
        if wd_estop:
            self.estop("server_watchdog", "서버 감시 시간 초과로 자동 정지")
        with self._lock:
            now = time.monotonic()
            posj = [round(v, 3) for v in self._posj] if self._posj is not None else None
            posj_age = round(now - self._posj_mono, 2) if self._posj_mono else None
            fk_vals = _compute_fk_mm(self._posj) if self._posj is not None else None
            sort_meta = self._sort_meta_locked()
            snap = {
                "connected": self._connected,
                "mock": False,
                "control_mode": self.control_mode,
                "generation": self._generation,
                "armed": self._armed,
                "busy": bool(self._busy or self._active_job_id is not None),
                "active_cmd_id": self._active_cmd_id,
                "stop_latched": self._stop_latched,
                "stop_state": dict(self._stop_state),
                "robot_state": self._robot_state,
                "robot_mode": self._robot_mode,
                "drl_state": self._drl_state,
                "posj_deg": posj,
                "posj_age_s": posj_age,
                "posx_mm_deg": [round(v, 2) for v in self._posx] if self._posx is not None else None,
                "fk_flange_mm": fk_vals[:3] if fk_vals else None,
                "fk_tcp_mm": fk_vals[3:] if fk_vals else None,
                "fk_joint_points_mm": _safe_fk_joint_points_mm(self._posj),
                "tcp_offset_mm": round(DEFAULT_TCP_Z_OFFSET_M * 1000.0, 1),
                "alarm": self._alarms[-1] if self._alarms else {"level": 0, "group": 0, "index": 0, "msg": ""},
                "recent_alarms": list(self._alarms)[-10:],
                "gripper": dict(self._gripper),
                "workspace_box_mm": WORKSPACE_BOX_MM,
                "last_error": self._last_error,
                **self._ros_meta_locked(),
                **sort_meta,
            }
        snap["sort_bins"] = self.get_sort_bins_status()
        return snap

    def estop(self, actor: str, reason: str) -> dict[str, Any]:
        with self._lock:
            self._generation += 1
            self._stop_latched = True
            self._armed = False
            self._stable_count = 0
            self._stop_mono = time.monotonic()
            self._stop_state = {
                "accepted": False,
                "arm_stopped": False,
                "drl_idle": False,
                "gripper_verified": False,
                "child_reaped": self._job_reaped,
                "actor": actor,
                "reason": reason,
                "requested_at": utc_iso(),
                "error": None,
            }
        # Fire non-blocking process-group kill first, dispatch MoveStop+DrlStop immediately, then reap child.
        self._kill_job_proc_group(wait_reap=False)
        event = threading.Event()
        with self._cmd_slot_lock:
            self._pending_cmd = None
            self._pending_stop = {"event": event}
        self._wake()
        event.wait(timeout=1.5)
        self._reap_job_proc(timeout_s=1.5)
        with self._lock:
            self._stop_state["child_reaped"] = self._job_reaped
            return {"ok": True, "generation": self._generation, "stop_state": dict(self._stop_state)}

    def reset_stop(self, actor: str) -> dict[str, Any]:
        with self._lock:
            if self._active_job_id is not None or not self._job_reaped:
                raise BridgeError(409, "job_still_running", "분리배출 프로세스 종료 확인 전에는 정지 잠금을 해제할 수 없습니다.")
            if self._busy:
                raise BridgeError(409, "robot_busy", "동작 중에는 정지 잠금을 해제할 수 없습니다.")
            if self._robot_state is not None and self._robot_state != ROBOT_STATE_STANDBY:
                raise BridgeError(409, "robot_not_standby", "로봇이 STANDBY 상태가 아닙니다. 펜던트를 먼저 확인하세요.")
            if self._connected and self._stop_state.get("accepted"):
                if not (self._stop_state.get("arm_stopped") and self._stop_state.get("drl_idle")):
                    raise BridgeError(409, "stop_not_verified", "정지 이후 새 STANDBY·관절 안정·DRL 유휴 확인 대기 중입니다.")
            self._stop_latched = False
            self._armed = False
            self._generation += 1
            self._stop_state["accepted"] = False
            return {"ok": True, "generation": self._generation, "stop_latched": False}

    def _require_idle_ready_locked(self) -> None:
        if not self._connected:
            raise BridgeError(503, "robot_disconnected", "E0509 드라이버에 연결되지 않았습니다.")
        if self._robot_state != ROBOT_STATE_STANDBY:
            raise BridgeError(409, "not_standby", f"로봇 상태가 STANDBY(1)가 아닙니다: {self._robot_state}")
        if self._drl_state not in DRL_IDLE_STATES:
            raise BridgeError(409, "drl_not_idle", f"DRL이 유휴 상태가 아닙니다(drl_state={self._drl_state}).")

    def move_joint(self, payload: dict[str, Any]) -> dict[str, Any]:
        posj = payload.get("posj_deg")
        if not isinstance(posj, list) or len(posj) != 6:
            raise BridgeError(400, "invalid_posj", "posj_deg는 6개 관절 값 리스트여야 합니다.")
        target = [float(v) for v in posj]
        try:
            validate_waypoints_deg([target])
        except ValueError as exc:
            raise BridgeError(400, "joint_limit", str(exc)) from exc
        vel, acc = validate_joint_speed(payload.get("vel_dps"), payload.get("acc_dps2"))
        with self._lock:
            cmd_id, gen = self._precheck_motion_locked(payload)
            self._require_idle_ready_locked()
            self._busy = True
            self._active_cmd_id = cmd_id
            self._cmd_history[cmd_id] = {"cmd_id": cmd_id, "state": "accepted"}
        self._enqueue(
            {
                "kind": "move_joint",
                "cmd_id": cmd_id,
                "gen": gen,
                "deadline": float(payload.get("deadline_mono") or (time.monotonic() + 5.0)),
                "posj": target,
                "vel": vel,
                "acc": acc,
            }
        )
        return {"ok": True, "accepted": True, "cmd_id": cmd_id, "generation": gen, "target_posj": target}

    def jog_joint(self, payload: dict[str, Any]) -> dict[str, Any]:
        j_idx = int(payload.get("j_idx", -1))
        delta = float(payload.get("delta_deg", 0.0))
        if not 0 <= j_idx <= 5:
            raise BridgeError(400, "invalid_joint", "j_idx는 0..5 정수여야 합니다.")
        if not math.isfinite(delta) or abs(delta) > JOG_JOINT_MAX_DEG or abs(delta) < 0.05:
            raise BridgeError(400, "jog_delta_limit", f"관절 조그 크기는 ±{JOG_JOINT_MAX_DEG:.0f}° 이내여야 합니다.")
        with self._lock:
            if self._posj is None or (time.monotonic() - self._posj_mono) > 1.0:
                raise BridgeError(503, "stale_joint_state", "최신 관절 상태 표본이 없습니다.")
            target = list(self._posj)
        target[j_idx] += delta
        return self.move_joint({**payload, "posj_deg": target})

    def jog_cartesian(self, payload: dict[str, Any]) -> dict[str, Any]:
        dx = float(payload.get("dx_mm", 0.0))
        dy = float(payload.get("dy_mm", 0.0))
        dz = float(payload.get("dz_mm", 0.0))
        for axis, v in (("dx", dx), ("dy", dy), ("dz", dz)):
            if not math.isfinite(v) or abs(v) > JOG_CART_MAX_MM:
                raise BridgeError(400, "cart_delta_limit", f"{axis}는 ±{JOG_CART_MAX_MM:.0f} mm 이내여야 합니다.")
        with self._lock:
            if self._posx is None:
                raise BridgeError(503, "missing_posx", "현재 플랜지 좌표(posx)가 없습니다.")
            new_posx = list(self._posx)
            new_posx[0] += dx
            new_posx[1] += dy
            new_posx[2] += dz
            validate_workspace_xyz_mm(new_posx[0], new_posx[1], new_posx[2])
            cmd_id, gen = self._precheck_motion_locked(payload)
            self._require_idle_ready_locked()
            self._busy = True
            self._active_cmd_id = cmd_id
            self._cmd_history[cmd_id] = {"cmd_id": cmd_id, "state": "accepted"}
        self._enqueue(
            {
                "kind": "move_line",
                "cmd_id": cmd_id,
                "gen": gen,
                "deadline": float(payload.get("deadline_mono") or (time.monotonic() + 5.0)),
                "posx": new_posx,
            }
        )
        return {"ok": True, "accepted": True, "cmd_id": cmd_id, "generation": gen, "target_posx": new_posx}

    def preset(self, payload: dict[str, Any]) -> dict[str, Any]:
        name = str(payload.get("name", "")).strip()
        if name != "home":
            raise BridgeError(400, "unknown_preset", "사전 검증된 기본 자세는 'home'만 허용됩니다.")
        return self.move_joint({**payload, "posj_deg": HOME_POSJ})

    def _build_sort_commands(self, kind: str, spec: dict[str, Any], bins: dict[str, dict[str, Any]], job_id: str) -> list[tuple[str, list[str]]]:
        base = [
            sys.executable, "-u", "-m", "sort_task",
            "--ns", self.ns,
            "--dashboard-port", str(self.dashboard_port),
            "--pin-file", str(self.pin_file),
            "--dashboard-job-id", job_id,
        ]
        if kind == "scan_bins":
            summary_path = self.sort_cache_dir / "scan_bins_summary.json"
            return [("scan-bins", [
                *base, "scan-bins",
                "--mode", str(spec["mode"]),
                "--yaw-deg", str(spec["yaw_deg"]),
                "--span-deg", str(spec["span_deg"]),
                "--step-deg", str(spec["step_deg"]),
                "--pitches", ",".join(spec["pitches"]),
                "--target-cls", str(spec["target_cls"]),
                "--cache-dir", str(self.sort_cache_dir),
                "--out-json", str(summary_path),
            ])]
        if kind in ("scan_bin", "stage_a", "calibrate_bin"):
            bcls = spec["bin_cls"]
            sc_path, sa_path, ov_path = self._sort_cache_paths(bcls)
            cmds: list[tuple[str, list[str]]] = []
            if kind in ("scan_bin", "calibrate_bin"):
                cmds.append(("scan-bin", [
                    *base, "scan-bin",
                    "--target-tag-id", str(spec["tag_id"]),
                    "--profile", str(spec["profile"]),
                    "--k-drag", str(spec["k_drag"]),
                    "--v-eff", str(spec["v_eff"]),
                    "--tau-lead-s", str(spec["tau_lead_s"]),
                    "--out-json", str(sc_path),
                    "--overlay-out", str(ov_path),
                ]))
            if kind in ("stage_a", "calibrate_bin"):
                in_scan = str(sc_path) if kind == "calibrate_bin" else str(bins[bcls]["scan_path"])
                cmds.append(("stage-a", [
                    *base, "stage-a",
                    "--scan-json", in_scan,
                    "--profile", str(spec["profile"]),
                    "--k-drag", str(spec["k_drag"]),
                    "--v-eff", str(spec["v_eff"]),
                    "--tau-lead-s", str(spec["tau_lead_s"]),
                    "--tau-gripper-s", str(spec["tau_gripper_s"]),
                    "--out-json", str(sa_path),
                ]))
            return cmds

        tcls = spec["target_cls"]
        cmd = [*base, "pick-and-throw", "--target-cls", tcls]
        if tcls == "auto":
            for c_name in ("pet", "can", "other"):
                p = bins[c_name].get("stage_a_path")
                if p and bins[c_name]["stage_a_ready"]:
                    cmd.extend([f"--stage-a-{c_name}", str(p)])
        else:
            eff = spec["dest_bin_cls"] or tcls
            cmd.extend(["--stage-a-json", str(bins[eff]["stage_a_path"])])
        if spec.get("target_xy_mm") is not None:
            cmd.extend(["--target-xy-mm", str(spec["target_xy_mm"][0]), str(spec["target_xy_mm"][1])])
            cmd.extend(["--target-match-radius-mm", str(spec["target_match_radius_mm"])])
        cmd.extend(["--grasp-current-ma", str(spec["grasp_current_ma"])])
        cmd.extend(["--open-current-ma", str(spec["open_current_ma"])])
        if spec.get("nominal_height_mm") is not None:
            cmd.extend(["--nominal-height-mm", str(spec["nominal_height_mm"])])
        if spec.get("grasp_z_override") is not None:
            cmd.extend(["--grasp-z-override", str(spec["grasp_z_override"])])
        if spec.get("trig_j5_override") is not None:
            cmd.extend(["--trig-j5-override", str(spec["trig_j5_override"])])
        if spec.get("vel_scale_override") is not None:
            cmd.extend(["--vel-scale-override", str(spec["vel_scale_override"])])
        cmd.extend(["--landing-cam-rotate", str(spec["landing_cam_rotate"])])
        if not spec.get("landing_cam_enabled", True):
            cmd.append("--no-landing-cam")
        if spec.get("require_vision_verify", True):
            cmd.append("--require-vision-verify")
        return [("pick-and-throw", cmd)]

    def start_sort_job(self, payload: dict[str, Any]) -> dict[str, Any]:
        kind, spec, bins = self._validate_sort_request(payload)
        with self._lock:
            self._require_idle_ready_locked()
            job_id, job_token, gen = self._begin_sort_job_locked(kind, spec, payload)
        if kind in ("scan_bin", "stage_a", "calibrate_bin"):
            self._invalidate_stage_a_cache(spec["bin_cls"])
        cmds = self._build_sort_commands(kind, spec, bins, job_id)
        sort_py_parts = [
            str(self.project_root / "src" / "sort_motion"),
            str(self.project_root / "src" / "sort_perception"),
            str(self.project_root / "src" / "sort_task"),
        ]
        child_env = dict(os.environ)
        existing_pp = child_env.get("PYTHONPATH", "")
        child_env["PYTHONPATH"] = ":".join(sort_py_parts + ([existing_pp] if existing_pp else []))
        child_env["SORT_DASHBOARD_JOB_TOKEN"] = job_token
        child_env["PYTHONUNBUFFERED"] = "1"

        def _runner() -> None:
            rc = 1
            err_msg: str | None = None
            try:
                for step_name, cmd in cmds:
                    if self._job_cancel_event.is_set():
                        rc = -9
                        err_msg = "정지 요청으로 중단됨"
                        break
                    with self._lock:
                        self._sort_job["message"] = f"{step_name} 실행 중..."
                    proc = subprocess.Popen(
                        cmd,
                        stdout=subprocess.PIPE,
                        stderr=subprocess.STDOUT,
                        text=True,
                        bufsize=1,
                        env=child_env,
                        cwd=str(self.project_root),
                        start_new_session=True,
                    )
                    with self._lock:
                        self._job_proc = proc
                        self._job_pgid = proc.pid
                    assert proc.stdout is not None
                    for raw_line in proc.stdout:
                        line = raw_line.rstrip()
                        if line.startswith("SORT_EVENT "):
                            try:
                                ev = json.loads(line[len("SORT_EVENT "):])
                                with self._lock:
                                    self._handle_sort_event_locked(ev)
                            except Exception:
                                pass
                        with self._lock:
                            self._append_job_log_locked(line)
                    proc.wait(timeout=10.0)
                    rc = int(proc.returncode)
                    if rc != 0:
                        err_msg = f"{step_name} 종료 코드 {rc}"
                        break
            except Exception as exc:
                rc = 1
                err_msg = str(exc)[:220]
            finally:
                with self._lock:
                    if rc != 0 and self._job_proc is not None and self._job_proc.poll() is None:
                        try:
                            os.killpg(self._job_proc.pid, signal.SIGKILL)
                        except OSError:
                            pass
                        try:
                            self._job_proc.wait(timeout=1.0)
                        except Exception:
                            pass
                    self._finish_sort_job_locked(job_id, rc, ok=(rc == 0), error=err_msg)

        t = threading.Thread(target=_runner, name=f"sort_job_{job_id}", daemon=True)
        with self._lock:
            self._job_thread = t
        t.start()
        return {"ok": True, "accepted": True, "job_id": job_id, "generation": gen, "kind": kind}

    def gripper(self, payload: dict[str, Any]) -> dict[str, Any]:
        action = str(payload.get("action", "")).strip().lower()
        if action == "read":
            code = render_read_config_drl(read_timeout_s=0.4, page_hold_s=0.2)
            with self._lock:
                if self._active_job_id is not None:
                    raise BridgeError(409, "robot_busy", "분리배출 작업 실행 중에는 그리퍼 조회를 할 수 없습니다.")
                self._require_idle_ready_locked()
                if self._busy:
                    raise BridgeError(409, "robot_busy", "다른 작업이 진행 중입니다.")
                cmd_id = str(payload.get("cmd_id") or uuid.uuid4().hex[:12])
                gen = self._generation
                self._busy = True
                self._active_cmd_id = cmd_id
                self._drl_mode = "read"
                self._drl_active_cmd_id = cmd_id
                self._cmd_history[cmd_id] = {"cmd_id": cmd_id, "state": "accepted"}
            self._enqueue(
                {
                    "kind": "drl",
                    "cmd_id": cmd_id,
                    "gen": gen,
                    "deadline": time.monotonic() + 5.0,
                    "code": code,
                }
            )
            return {"ok": True, "accepted": True, "cmd_id": cmd_id, "action": "read"}
        if action == "open":
            pulse, cur = validate_gripper_params(int(payload.get("pulse", 0)), int(payload.get("current_ma", 450)))
        elif action == "close":
            pulse, cur = validate_gripper_params(int(payload.get("pulse", 610)), int(payload.get("current_ma", 250)))
        else:
            raise BridgeError(400, "invalid_gripper_action", "그리퍼 action은 read/open/close 중 하나여야 합니다.")
        code = render_gripper_move_drl(pulse, cur)
        with self._lock:
            cmd_id, gen = self._precheck_motion_locked(payload)
            self._require_idle_ready_locked()
            self._busy = True
            self._active_cmd_id = cmd_id
            self._drl_mode = action
            self._drl_active_cmd_id = cmd_id
            self._cmd_history[cmd_id] = {"cmd_id": cmd_id, "state": "accepted", "pulse": pulse, "current_ma": cur}
        self._enqueue(
            {
                "kind": "drl",
                "cmd_id": cmd_id,
                "gen": gen,
                "deadline": float(payload.get("deadline_mono") or (time.monotonic() + 5.0)),
                "code": code,
            }
        )
        return {"ok": True, "accepted": True, "cmd_id": cmd_id, "generation": gen, "pulse": pulse, "current_ma": cur}


def make_handler(backend: BaseRobotBackend, token: str):
    class BridgeHandler(BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:
            return

        def address_string(self) -> str:
            if isinstance(self.client_address, tuple) and self.client_address:
                return str(self.client_address[0])
            return "unix"

        def _send_json(self, status: int, body: dict[str, Any]) -> None:
            raw = json.dumps(body, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def _authorized(self) -> bool:
            supplied = (self.headers.get("X-Bridge-Token") or "").strip()
            return bool(supplied) and hmac.compare_digest(supplied.encode("utf-8"), token.encode("utf-8"))

        def _read_json(self) -> dict[str, Any]:
            length = int(self.headers.get("Content-Length") or "0")
            if length > 65536:
                raise BridgeError(413, "payload_too_large", "요청 본문이 너무 큽니다.")
            if length <= 0:
                return {}
            data = self.rfile.read(length)
            return json.loads(data.decode("utf-8"))

        def do_GET(self) -> None:
            if not self._authorized():
                return self._send_json(401, {"ok": False, "code": "unauthorized"})
            if self.path.split("?", 1)[0] == "/status":
                return self._send_json(200, backend.get_status())
            return self._send_json(404, {"ok": False, "code": "not_found"})

        def do_POST(self) -> None:
            if not self._authorized():
                return self._send_json(401, {"ok": False, "code": "unauthorized"})
            path = self.path.split("?", 1)[0]
            try:
                payload = self._read_json()
                if path == "/heartbeat":
                    return self._send_json(200, backend.heartbeat(payload.get("generation"), payload.get("armed")))
                if path == "/estop":
                    return self._send_json(
                        200,
                        backend.estop(str(payload.get("actor", "unknown")), str(payload.get("reason", "web_stop"))),
                    )
                if path == "/reset_stop":
                    return self._send_json(200, backend.reset_stop(str(payload.get("actor", "unknown"))))
                if path == "/ros_cmd_mode":
                    return self._send_json(200, backend.set_ros_cmd_enabled(bool(payload.get("enabled", False))))
                if path == "/move_joint":
                    return self._send_json(202, backend.move_joint(payload))
                if path == "/jog_joint":
                    return self._send_json(202, backend.jog_joint(payload))
                if path == "/jog_cartesian":
                    return self._send_json(202, backend.jog_cartesian(payload))
                if path == "/preset":
                    return self._send_json(202, backend.preset(payload))
                if path == "/gripper":
                    return self._send_json(202, backend.gripper(payload))
                if path == "/sort/start":
                    return self._send_json(202, backend.start_sort_job(payload))
                if path == "/sort/verify_job":
                    res = backend.verify_sort_job(str(payload.get("job_id", "")), str(payload.get("job_token", "")))
                    return self._send_json(200 if res.get("ok") else 403, res)
                return self._send_json(404, {"ok": False, "code": "not_found"})
            except BridgeError as exc:
                if exc.code == "duplicate_cmd":
                    return self._send_json(200, json.loads(exc.message))
                return self._send_json(exc.status, {"ok": False, "code": exc.code, "message": exc.message})
            except Exception as exc:
                return self._send_json(400, {"ok": False, "code": "bad_request", "message": str(exc)[:200]})

    return BridgeHandler


class ThreadingUnixHTTPServer(socketserver.ThreadingMixIn, socketserver.UnixStreamServer):
    daemon_threads = True
    allow_reuse_address = True


class ThreadingTCPHTTPServer(socketserver.ThreadingMixIn, socketserver.TCPServer):
    daemon_threads = True
    allow_reuse_address = True


def main() -> int:
    ap = argparse.ArgumentParser(description="E0509 ROS 2 bridge for dashboard")
    ap.add_argument("--unix-socket", default="", help="Unix domain socket path (preferred, chmod 0600)")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8091)
    ap.add_argument("--namespace", default="/dsr01")
    ap.add_argument("--control-mode", choices=["live", "readonly"], default="live")
    ap.add_argument("--ros-cmd-enabled", action="store_true", default=None)
    ap.add_argument("--no-ros-cmd", action="store_true")
    ap.add_argument("--ros-domain-id", type=int, default=int(os.environ.get("ROS_DOMAIN_ID", "0")))
    ap.add_argument("--ros-peers-hint", default="192.168.204.91,100.85.179.22")
    ap.add_argument("--token-file", default="/tmp/final-project-dashboard/bridge_token")
    ap.add_argument("--alarm-log", default="/tmp/final-project-dashboard/alarms.jsonl")
    ap.add_argument("--project-root", default=str(_REPO_ROOT))
    ap.add_argument("--runtime-dir", default="/tmp/final-project-dashboard")
    ap.add_argument("--dashboard-port", type=int, default=8090)
    ap.add_argument("--pin-file", default="/tmp/final-project-dashboard/pin.txt")
    ap.add_argument("--mock", action="store_true")
    args = ap.parse_args()

    ros_cmd_enabled = False if args.no_ros_cmd else args.ros_cmd_enabled
    peers_hint = [p.strip() for p in args.ros_peers_hint.split(",") if p.strip()]
    token = _load_or_create_token(Path(args.token_file) if args.token_file else None)
    alarm_log = Path(args.alarm_log)
    backend: BaseRobotBackend = (
        MockRobotBackend(
            control_mode=args.control_mode,
            alarm_log_path=alarm_log,
            ros_cmd_enabled=ros_cmd_enabled,
            ros_domain_id=args.ros_domain_id,
            ros_peers_hint=peers_hint,
            project_root=Path(args.project_root),
            runtime_dir=Path(args.runtime_dir),
            dashboard_port=args.dashboard_port,
            pin_file=Path(args.pin_file),
            allow_tmp_fallback=False,
        )
        if args.mock
        else RosRobotBackend(
            namespace=args.namespace,
            control_mode=args.control_mode,
            alarm_log_path=alarm_log,
            ros_cmd_enabled=ros_cmd_enabled,
            ros_domain_id=args.ros_domain_id,
            ros_peers_hint=peers_hint,
            project_root=Path(args.project_root),
            runtime_dir=Path(args.runtime_dir),
            dashboard_port=args.dashboard_port,
            pin_file=Path(args.pin_file),
            allow_tmp_fallback=True,
        )
    )
    backend.start()

    handler = make_handler(backend, token)
    if args.unix_socket:
        sock_path = Path(args.unix_socket)
        sock_path.parent.mkdir(parents=True, exist_ok=True)
        if sock_path.exists():
            sock_path.unlink()
        httpd = ThreadingUnixHTTPServer(str(sock_path), handler)
        os.chmod(sock_path, 0o600)
        print(f"robot_bridge listening unix://{sock_path} mode={args.control_mode} mock={args.mock}", flush=True)
    else:
        httpd = ThreadingTCPHTTPServer((args.host, args.port), handler)
        print(f"robot_bridge listening http://{args.host}:{args.port} mode={args.control_mode} mock={args.mock}", flush=True)

    def _sig_handler(*_a: Any) -> None:
        threading.Thread(target=httpd.shutdown, daemon=True).start()

    signal.signal(signal.SIGTERM, _sig_handler)
    signal.signal(signal.SIGINT, _sig_handler)
    try:
        httpd.serve_forever()
    finally:
        backend.stop()
        if args.unix_socket:
            try:
                Path(args.unix_socket).unlink()
            except Exception:
                pass
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
