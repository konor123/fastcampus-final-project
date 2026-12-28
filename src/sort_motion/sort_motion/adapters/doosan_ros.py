"""Lazy-loaded ROS 2 Jazzy client wrappers for doosan-robot2 DRCF v2."""
from __future__ import annotations

import math
import threading
import time
from typing import Any, Callable

from sort_motion.core.limits import DEFAULT_NS, validate_waypoints_deg
from sort_motion.core.registers import (
    DRL_IDLE_STATES,
    NORMAL_DRL_STOP_ALARM,
    ROBOT_STATE_STANDBY,
    decode_reg_byte,
    encode_reg_byte,
    validate_reg_addr,
)


class JointStateRecorder:
    """Records `/dsr01/joint_states` 100 Hz samples in an in-memory buffer."""

    def __init__(self, node, ns: str = DEFAULT_NS):
        from sensor_msgs.msg import JointState

        self._lock = threading.Lock()
        self._recording = False
        self._times: list[float] = []
        self._posj: list[list[float]] = []
        self._latest_q: list[float] | None = None
        self._sub = node.create_subscription(JointState, f"{ns.rstrip('/')}/joint_states", self._cb, 50)

    def _cb(self, msg) -> None:
        if len(msg.position) < 6:
            return
        name_to_val = {n: math.degrees(float(p)) for n, p in zip(msg.name, msg.position)}
        ordered = []
        for idx in range(1, 7):
            key = f"joint_{idx}"
            if key in name_to_val:
                ordered.append(name_to_val[key])
        if len(ordered) != 6:
            ordered = [math.degrees(float(p)) for p in msg.position[:6]]
        now = time.monotonic()
        with self._lock:
            self._latest_q = ordered
            if self._recording:
                self._times.append(now)
                self._posj.append(ordered)

    def start(self) -> None:
        with self._lock:
            self._times = []
            self._posj = []
            self._recording = True

    def stop(self) -> tuple[list[float], list[list[float]]]:
        with self._lock:
            self._recording = False
            return list(self._times), [list(row) for row in self._posj]

    def latest_posj(self) -> list[float] | None:
        with self._lock:
            return None if self._latest_q is None else list(self._latest_q)

    def snapshot(self) -> tuple[list[float], list[list[float]]]:
        with self._lock:
            return list(self._times), [list(row) for row in self._posj]


class DoosanBenchClient:
    """`doosan-robot2` DRCF v2 service wrapper."""

    def __init__(self, node, ns: str = DEFAULT_NS):
        self.node = node
        self.ns = ns.rstrip("/")
        self._clients: dict[tuple, object] = {}

    def call(self, srv_type, suffix: str, timeout_s: float = 5.0, **fields):
        import rclpy

        full = f"{self.ns}/{suffix.lstrip('/')}"
        key = (srv_type, full)
        cli = self._clients.get(key)
        if cli is None:
            cli = self.node.create_client(srv_type, full)
            self._clients[key] = cli
        if not cli.wait_for_service(timeout_sec=min(timeout_s, 5.0)):
            raise RuntimeError(f"서비스 대기 시간 초과: {full}")
        fut = cli.call_async(srv_type.Request(**fields))
        rclpy.spin_until_future_complete(self.node, fut, timeout_sec=timeout_s)
        if not fut.done() or fut.result() is None:
            raise RuntimeError(f"서비스 응답 시간 초과: {full}")
        return fut.result()

    def get_status(self) -> dict:
        from dsr_msgs2.srv import GetDrlState, GetLastAlarm, GetRobotMode, GetRobotState

        rs = self.call(GetRobotState, "system/get_robot_state").robot_state
        rm = self.call(GetRobotMode, "system/get_robot_mode").robot_mode
        ds = self.call(GetDrlState, "drl/get_drl_state").drl_state
        alm = self.call(GetLastAlarm, "system/get_last_alarm").log_alarm
        return {
            "robot_state": int(rs),
            "robot_mode": int(rm),
            "drl_state": int(ds),
            "alarm_level": int(alm.level),
            "alarm_group": int(alm.group),
            "alarm_index": int(alm.index),
        }

    def ensure_autonomous_mode(self) -> None:
        from dsr_msgs2.srv import SetRobotMode

        st = self.get_status()
        if st["robot_mode"] != 1:
            res = self.call(SetRobotMode, "system/set_robot_mode", robot_mode=1)
            if not res.success:
                raise RuntimeError("AUTONOMOUS 모드 전환 실패")

    def get_current_posj(self) -> list[float]:
        from dsr_msgs2.srv import GetCurrentPosj

        res = self.call(GetCurrentPosj, "aux_control/get_current_posj")
        return [float(v) for v in res.pos[:6]]

    def get_current_posx(self) -> list[float]:
        from dsr_msgs2.srv import GetCurrentPosx

        res = self.call(GetCurrentPosx, "aux_control/get_current_posx", ref=0)
        return [float(v) for v in res.task_pos_info[0].data[:6]]

    def move_joint(
        self,
        posj_deg: list[float],
        vel_dps: float = 20.0,
        acc_dps2: float = 40.0,
        sync_type: int = 0,
    ) -> bool:
        from dsr_msgs2.srv import MoveJoint

        validate_waypoints_deg([posj_deg])
        res = self.call(
            MoveJoint, "motion/move_joint", timeout_s=60.0,
            pos=[float(v) for v in posj_deg],
            vel=float(vel_dps), acc=float(acc_dps2),
            time=0.0, radius=0.0, mode=0, blend_type=0, sync_type=int(sync_type),
        )
        return bool(res.success)

    def move_spline_joint(
        self,
        waypoints_deg: list[list[float]],
        vel_dps: list[float],
        acc_dps2: list[float],
        duration_s: float = 0.0,
        sync_type: int = 1,
    ) -> bool:
        from dsr_msgs2.srv import MoveSplineJoint
        from std_msgs.msg import Float64MultiArray

        validate_waypoints_deg(waypoints_deg)
        arr = [Float64MultiArray(data=[float(v) for v in wp]) for wp in waypoints_deg]
        res = self.call(
            MoveSplineJoint, "motion/move_spline_joint", timeout_s=60.0,
            pos=arr, pos_cnt=int(len(arr)),
            vel=[float(v) for v in vel_dps],
            acc=[float(v) for v in acc_dps2],
            time=float(duration_s), mode=0, sync_type=int(sync_type),
        )
        return bool(res.success)

    def move_stop(self, stop_mode: int = 1) -> bool:
        from dsr_msgs2.srv import MoveStop

        return bool(self.call(MoveStop, "motion/move_stop", stop_mode=int(stop_mode)).success)

    def read_reg_byte(self, address: int) -> int:
        from dsr_msgs2.srv import GetOutputRegisterInt

        validate_reg_addr(address)
        res = self.call(GetOutputRegisterInt, "plc/get_output_register_int", address=int(address), timeout_ms=1000)
        if not res.success:
            raise RuntimeError(f"get_output_register_int({address}) 실패")
        return decode_reg_byte(res.value)

    def write_reg_byte(self, address: int, value: int) -> bool:
        from dsr_msgs2.srv import SetOutputRegisterInt

        validate_reg_addr(address)
        res = self.call(
            SetOutputRegisterInt, "plc/set_output_register_int",
            address=int(address), value=encode_reg_byte(int(value)),
        )
        return bool(res.success)

    def drl_start(self, code: str) -> bool:
        from dsr_msgs2.srv import DrlStart

        res = self.call(DrlStart, "drl/drl_start", timeout_s=10.0, robot_system=0, code=code)
        return bool(res.success)

    def drl_stop(self, stop_mode: int = 1) -> bool:
        from dsr_msgs2.srv import DrlStop

        return bool(self.call(DrlStop, "drl/drl_stop", timeout_s=5.0, stop_mode=int(stop_mode)).success)

    def get_drl_state(self) -> int:
        from dsr_msgs2.srv import GetDrlState

        return int(self.call(GetDrlState, "drl/get_drl_state").drl_state)


def read_u16(bot: DoosanBenchClient, hi_addr: int) -> int:
    return (bot.read_reg_byte(hi_addr) << 8) | bot.read_reg_byte(hi_addr + 1)


def move_line(
    bot: DoosanBenchClient,
    posx_mm_deg: list[float],
    vel: tuple[float, float] = (50.0, 20.0),
    acc: tuple[float, float] = (100.0, 40.0),
    sync_type: int = 0,
    timeout_s: float = 30.0,
) -> bool:
    from dsr_msgs2.srv import MoveLine

    res = bot.call(
        MoveLine,
        "motion/move_line",
        timeout_s=timeout_s,
        pos=[float(v) for v in posx_mm_deg],
        vel=[float(vel[0]), float(vel[1])],
        acc=[float(acc[0]), float(acc[1])],
        time=0.0,
        radius=0.0,
        ref=0,
        mode=0,
        blend_type=0,
        sync_type=int(sync_type),
    )
    return bool(res.success)


def wait_settled(
    recorder: JointStateRecorder,
    target_posj: list[float],
    spin_fn: Callable[[float], None],
    tol_deg: float = 0.5,
    hold_s: float = 0.25,
    timeout_s: float = 8.0,
) -> bool:
    deadline = time.monotonic() + timeout_s
    prev_q: list[float] | None = None
    stable_since: float | None = None
    while time.monotonic() < deadline:
        spin_fn(0.02)
        q = recorder.latest_posj()
        if q is None:
            continue
        err = max(abs(a - b) for a, b in zip(q, target_posj))
        dq = 0.0 if prev_q is None else max(abs(a - b) for a, b in zip(q, prev_q))
        prev_q = q
        if err <= tol_deg and dq <= 0.05:
            if stable_since is None:
                stable_since = time.monotonic()
            elif time.monotonic() - stable_since >= hold_s:
                return True
        else:
            stable_since = None
    return False


def wait_drl_idle(bot: DoosanBenchClient, timeout_s: float = 15.0) -> int:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        ds = bot.get_drl_state()
        if ds in DRL_IDLE_STATES:
            return ds
        time.sleep(0.08)
    raise RuntimeError(f"DRL 종료 대기 시간 초과 (drl_state={bot.get_drl_state()})")


def assert_normal_drl_stop(bot: DoosanBenchClient, context: str) -> dict[str, Any]:
    st = bot.get_status()
    alarm = (st["alarm_level"], st["alarm_group"], st["alarm_index"])
    if st["robot_state"] != ROBOT_STATE_STANDBY:
        raise RuntimeError(f"{context}: robot_state={st['robot_state']} (expected 1 STANDBY), alarm={alarm}")
    if alarm != NORMAL_DRL_STOP_ALARM:
        raise RuntimeError(f"{context}: 비정상 알람 {alarm} (expected {NORMAL_DRL_STOP_ALARM})")
    return st


def move_joint_settled(
    bot: DoosanBenchClient,
    rec: JointStateRecorder,
    node,
    rclpy,
    target: list[float],
    vel: float = 20.0,
    acc: float = 40.0,
) -> None:
    if not bot.move_joint(target, vel_dps=vel, acc_dps2=acc, sync_type=0):
        raise RuntimeError(f"move_joint 실패: {target}")
    if not wait_settled(rec, target, lambda s: rclpy.spin_once(node, timeout_sec=s), timeout_s=12.0):
        raise RuntimeError(f"정착 시간 초과: {target}")
