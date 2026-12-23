#!/usr/bin/env python3
"""tools/throw_bench 오프라인 단위 시험."""
from __future__ import annotations

import ast
import math
import subprocess
import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import common  # noqa: E402


class _RegAddrVisitor(ast.NodeVisitor):
    def __init__(self) -> None:
        self.addrs: list[int] = []

    def visit_Call(self, node: ast.Call) -> None:
        if isinstance(node.func, ast.Name) and node.func.id in (
            "get_output_register_int",
            "set_output_register_int",
        ):
            arg = node.args[0]
            if isinstance(arg, ast.Constant) and isinstance(arg.value, int):
                self.addrs.append(arg.value)
        self.generic_visit(node)


class ThrowBenchTests(unittest.TestCase):
    def test_crc16_known_vector(self) -> None:
        # RH-P12 read holding addr=0, count=1 -> 01 03 00 00 00 01 -> CRC 84 0A
        frame = common.modbus_frame(common.pdu_read_holding(0, 1))
        self.assertEqual(frame, bytes([0x01, 0x03, 0x00, 0x00, 0x00, 0x01, 0x84, 0x0A]))

    def test_drcf_register_encoding_and_bounds(self) -> None:
        for val in (0, 1, 5, 127):
            enc = common.encode_reg_byte(val)
            self.assertEqual(enc, val << 24)
            self.assertEqual(common.decode_reg_byte(enc), val)
        with self.assertRaises(ValueError):
            common.encode_reg_byte(128)
        with self.assertRaises(ValueError):
            common.validate_reg_addr(24)

    def test_e0509_fk_matches_standby(self) -> None:
        pos0, _ = common.fk_e0509([0, 0, 0, 0, 0, 0], tcp_z_offset_m=0.0)
        self.assertAlmostEqual(pos0[2], 1.123, places=4)
        pos_s, rot_s = common.fk_e0509([0, 0, 90, 0, 90, 0], tcp_z_offset_m=0.0)
        self.assertAlmostEqual(pos_s[0], 0.373, places=4)
        self.assertAlmostEqual(pos_s[1], 0.0, places=4)
        self.assertAlmostEqual(pos_s[2], 0.405, places=4)
        self.assertAlmostEqual(rot_s[2, 2], -1.0, places=4)

    def test_swing_metrics_j1_120dps(self) -> None:
        # 100 Hz J1 회전 120 deg/s at radius 0.373 m -> v = 0.7812 m/s
        dt = 0.01
        omega = 120.0
        times = [i * dt for i in range(51)]
        posj = [[omega * t, 0.0, 90.0, 0.0, 90.0, 0.0] for t in times]
        m = common.compute_swing_metrics(times, posj, tcp_z_offset_m=0.0)
        expected_v = math.radians(omega) * 0.373
        self.assertAlmostEqual(m["v_tcp_peak_mps"], expected_v, delta=1e-3)
        self.assertAlmostEqual(m["joint_vel_peak_dps"][0], 120.0, delta=0.1)

    def test_waypoints_and_limits(self) -> None:
        ps, pm, pe, idx, direction = common.build_swing_waypoints([0, 0, 90, 0, 90, 0], "j1", 25.0)
        self.assertEqual((idx, direction), (0, 1))
        self.assertEqual(ps[0], -25.0)
        self.assertEqual(pe[0], 25.0)
        ps_w, _, pe_w, idx_w, dir_w = common.build_swing_waypoints([0, 0, 90, 0, 90, 0], "whip", 20.0)
        self.assertEqual((idx_w, dir_w), (4, -1))
        self.assertLess(pe_w[4], ps_w[4])
        with self.assertRaises(ValueError):
            common.build_swing_waypoints([0, 0, 145, 0, 90, 0], "whip", 20.0)

    def test_all_drl_generators_parse_and_reg_bounds(self) -> None:
        drls = {
            "read": common.render_read_config_drl(),
            "open": common.render_open_bench_drl(profile_vel=1000),
            "open_fire_only": common.render_open_bench_drl(fire_only=True),
            "resident": common.render_resident_throw_drl(no_readback_on_trigger=True),
            "single": common.render_single_drl_throw(
                p_mid=[0, 0, 90, 0, 90, 0],
                p_end=[25, 0, 90, 0, 90, 0],
                vel_dps=[60, 60, 75, 100, 100, 100],
                acc_dps2=[120, 120, 150, 200, 200, 200],
                duration_s=0.0,
                trigger_joint_idx=0,
                trigger_deg=-5.0,
                trigger_dir=1,
                profile_vel=1000,
            ),
        }
        for name, code in drls.items():
            tree = ast.parse(code)
            visitor = _RegAddrVisitor()
            visitor.visit(tree)
            for addr in visitor.addrs:
                self.assertLessEqual(addr, 23, f"{name} used reg {addr} > 23")
            self.assertIn("flange_serial_open(baudrate=57600", code)
        self.assertIn("amovesj(", drls["single"])
        self.assertIn("check_motion()", drls["single"])
        self.assertIn("get_current_posj()", drls["single"])
        self.assertIn("flange_serial_write(open_frame)", drls["single"])

    def test_cli_help_and_dry_run(self) -> None:
        cmds = [
            [sys.executable, str(HERE / "01_gripper_speed.py"), "--help"],
            [sys.executable, str(HERE / "01_gripper_speed.py"), "--read-config", "--dry-run"],
            [sys.executable, str(HERE / "01_gripper_speed.py"), "--open-bench", "--dry-run"],
            [sys.executable, str(HERE / "02_arm_swing_speed.py"), "--help"],
            [sys.executable, str(HERE / "02_arm_swing_speed.py"), "--mock-posj", "0,0,90,0,90,0", "--dry-run"],
            [sys.executable, str(HERE / "03_moving_release.py"), "--help"],
            [sys.executable, str(HERE / "03_moving_release.py"), "--path", "resident", "--mock-posj", "0,0,90,0,90,0", "--dry-run"],
            [sys.executable, str(HERE / "03_moving_release.py"), "--path", "single-drl", "--mock-posj", "0,0,90,0,90,0", "--dry-run"],
        ]
        for cmd in cmds:
            res = subprocess.run(cmd, capture_output=True, text=True, check=False)
            self.assertEqual(res.returncode, 0, f"failed: {cmd}\n{res.stderr}")


if __name__ == "__main__":
    unittest.main()
