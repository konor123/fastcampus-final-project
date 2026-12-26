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
import hmac
import json
import math
import os
import secrets
import signal
import socketserver
import sys
import threading
import time
import uuid
from datetime import datetime, timezone
from http.server import BaseHTTPRequestHandler
from pathlib import Path
from typing import Any

# Allow importing pure helpers from tools/throw_bench/common.py
_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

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
    ):
        self.control_mode = control_mode
        self.alarm_log_path = alarm_log_path
        self.alarm_log_path.parent.mkdir(parents=True, exist_ok=True)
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
        self._stop_state: dict[str, Any] = {
            "accepted": False,
            "arm_stopped": True,
            "drl_idle": True,
            "gripper_verified": False,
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
        with self._lock:
            self._server_alive_mono = now
            if generation is not None and int(generation) > self._generation:
                self._generation = int(generation)
            if armed is not None and not self._stop_latched and self.control_mode == "live":
                self._armed = bool(armed)
            elif self._stop_latched or self.control_mode != "live":
                self._armed = False
            return {"ok": True, "generation": self._generation, "armed": self._armed, "stop_latched": self._stop_latched}

    def _check_watchdog_locked(self, now: float) -> None:
        if self._armed and (now - self._server_alive_mono) > SERVER_WATCHDOG_S:
            self._armed = False
            self._generation += 1

    def _precheck_motion_locked(self, payload: dict[str, Any]) -> tuple[str, int]:
        if self.control_mode != "live":
            raise BridgeError(403, "readonly_mode", "브리지에 관측 전용(--control-mode readonly) 모드가 적용되어 있습니다.")
        self._check_watchdog_locked(time.monotonic())
        deadline_mono = payload.get("deadline_mono")
        if deadline_mono is not None and time.monotonic() > float(deadline_mono):
            raise BridgeError(408, "command_expired", "명령 기한이 만료되어 실행하지 않았습니다.")
        ros_source = bool(payload.get("ros_source", False))
        if ros_source:
            if not self._ros_cmd_enabled:
                raise BridgeError(403, "ros_cmd_disabled", "웹 대시보드에서 ROS 원격 토픽 명령이 차단되어 있습니다.")
            if self._armed:
                raise BridgeError(409, "web_operator_armed", "웹 작업자가 ARM 상태입니다. 먼저 무장 해제 후 ROS 명령을 보내세요.")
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
        if self._busy:
            raise BridgeError(409, "robot_busy", "이전 로봇/그리퍼 명령이 완료될 때까지 새 명령을 받을 수 없습니다.")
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
    ):
        super().__init__(
            control_mode,
            alarm_log_path or Path("/tmp/final-project-dashboard/mock_alarms.jsonl"),
            ros_cmd_enabled=ros_cmd_enabled,
            ros_domain_id=ros_domain_id,
            ros_peers_hint=ros_peers_hint,
        )
        self._posj = list(HOME_POSJ)
        self._posx = [420.0, 0.0, 405.0, 0.0, 180.0, 0.0]
        self._robot_state = ROBOT_STATE_STANDBY
        self._robot_mode = 1
        self._drl_state = 1
        self._motion_timer: threading.Timer | None = None
        self._gripper.update({"pulse": 0, "current_ma": 150, "hw_error": 0, "mode": 5, "firmware": 15, "updated_at": utc_iso()})

    def get_status(self) -> dict[str, Any]:
        with self._lock:
            self._check_watchdog_locked(time.monotonic())
            fk_vals = _compute_fk_mm(self._posj)
            return {
                "connected": True,
                "mock": True,
                "control_mode": self.control_mode,
                "generation": self._generation,
                "armed": self._armed,
                "busy": self._busy,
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
                "tcp_offset_mm": round(DEFAULT_TCP_Z_OFFSET_M * 1000.0, 1),
                "alarm": self._alarms[-1] if self._alarms else {"level": 0, "group": 0, "index": 0, "msg": ""},
                "recent_alarms": list(self._alarms)[-10:],
                "gripper": dict(self._gripper),
                "workspace_box_mm": WORKSPACE_BOX_MM,
                **self._ros_meta_locked(),
            }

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
            self._busy = False
            self._active_cmd_id = None
            if self._motion_timer is not None:
                self._motion_timer.cancel()
                self._motion_timer = None
            self._robot_state = ROBOT_STATE_STANDBY
            self._drl_state = 1
            self._stop_state = {
                "accepted": True,
                "arm_stopped": True,
                "drl_idle": True,
                "gripper_verified": True,
                "actor": actor,
                "reason": reason,
                "requested_at": utc_iso(),
                "error": None,
            }
            return {"ok": True, "generation": self._generation, "stop_state": dict(self._stop_state)}

    def reset_stop(self, actor: str) -> dict[str, Any]:
        with self._lock:
            if self._busy:
                raise BridgeError(409, "robot_busy", "동작 중에는 정지 잠금을 해제할 수 없습니다.")
            self._stop_latched = False
            self._armed = False
            self._generation += 1
            self._stop_state["accepted"] = False
            return {"ok": True, "generation": self._generation, "stop_latched": False}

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
    ):
        super().__init__(
            control_mode,
            alarm_log_path,
            ros_cmd_enabled=ros_cmd_enabled,
            ros_domain_id=ros_domain_id,
            ros_peers_hint=ros_peers_hint,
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
            and (now - self._posj_mono) < 1.0
        )
        drl_idle = self._drl_state in DRL_IDLE_STATES if self._drl_state is not None else False
        if self._stop_latched and self._stop_state.get("accepted"):
            if arm_settled:
                self._stop_state["arm_stopped"] = True
            if drl_idle:
                self._stop_state["drl_idle"] = True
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
        with self._lock:
            self._check_watchdog_locked(now)
            if self._posj_mono and (now - self._posj_mono) > 3.0:
                self._connected = False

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
        if drl_mode is not None and drl_state in DRL_IDLE_STATES:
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
            cli_ms = self._clients.get("move_stop")
            if cli_ms is not None and cli_ms.service_is_ready():
                cli_ms.call_async(self._srv_types["move_stop"].Request(stop_mode=1))
            cli_ds = self._clients.get("drl_stop")
            if cli_ds is not None and cli_ds.service_is_ready():
                cli_ds.call_async(self._srv_types["drl_stop"].Request(stop_mode=1))
            with self._lock:
                self._drl_mode = None
                self._drl_active_cmd_id = None
                self._stop_state["accepted"] = True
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
        with self._lock:
            now = time.monotonic()
            self._check_watchdog_locked(now)
            posj = [round(v, 3) for v in self._posj] if self._posj is not None else None
            posj_age = round(now - self._posj_mono, 2) if self._posj_mono else None
            fk_vals = _compute_fk_mm(self._posj) if self._posj is not None else None
            return {
                "connected": self._connected,
                "mock": False,
                "control_mode": self.control_mode,
                "generation": self._generation,
                "armed": self._armed,
                "busy": self._busy,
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
                "tcp_offset_mm": round(DEFAULT_TCP_Z_OFFSET_M * 1000.0, 1),
                "alarm": self._alarms[-1] if self._alarms else {"level": 0, "group": 0, "index": 0, "msg": ""},
                "recent_alarms": list(self._alarms)[-10:],
                "gripper": dict(self._gripper),
                "workspace_box_mm": WORKSPACE_BOX_MM,
                "last_error": self._last_error,
                **self._ros_meta_locked(),
            }

    def estop(self, actor: str, reason: str) -> dict[str, Any]:
        with self._lock:
            self._generation += 1
            self._stop_latched = True
            self._armed = False
            self._stop_state = {
                "accepted": True,
                "arm_stopped": False,
                "drl_idle": False,
                "gripper_verified": False,
                "actor": actor,
                "reason": reason,
                "requested_at": utc_iso(),
                "error": None,
            }
        event = threading.Event()
        with self._cmd_slot_lock:
            self._pending_cmd = None
            self._pending_stop = {"event": event}
        self._wake()
        event.wait(timeout=1.5)
        with self._lock:
            return {"ok": True, "generation": self._generation, "stop_state": dict(self._stop_state)}

    def reset_stop(self, actor: str) -> dict[str, Any]:
        with self._lock:
            if self._busy:
                raise BridgeError(409, "robot_busy", "동작 중에는 정지 잠금을 해제할 수 없습니다.")
            if self._robot_state is not None and self._robot_state != ROBOT_STATE_STANDBY:
                raise BridgeError(409, "robot_not_standby", "로봇이 STANDBY 상태가 아닙니다. 펜던트를 먼저 확인하세요.")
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

    def gripper(self, payload: dict[str, Any]) -> dict[str, Any]:
        action = str(payload.get("action", "")).strip().lower()
        if action == "read":
            code = render_read_config_drl(read_timeout_s=0.4, page_hold_s=0.2)
            with self._lock:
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
        )
        if args.mock
        else RosRobotBackend(
            namespace=args.namespace,
            control_mode=args.control_mode,
            alarm_log_path=alarm_log,
            ros_cmd_enabled=ros_cmd_enabled,
            ros_domain_id=args.ros_domain_id,
            ros_peers_hint=peers_hint,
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
