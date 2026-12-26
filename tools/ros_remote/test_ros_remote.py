"""Offline unit tests for tools/ros_remote and robot_bridge ROS topic gateway."""
from __future__ import annotations

import math
import sys
import tempfile
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tools.dashboard.robot_bridge import (  # noqa: E402
    MockRobotBackend,
    handle_ros_cmd_dict,
    handle_ros_joint_state,
)
from tools.ros_remote.generate_fastdds_xml import build_fastdds_xml  # noqa: E402


class TestFastDdsProfile(unittest.TestCase):
    def test_whitelist_excludes_robot_link_and_docker(self) -> None:
        xml_text = build_fastdds_xml(["192.168.204.91", "100.85.179.22", "110.120.1.4", "172.17.0.1"])
        root = ET.fromstring(xml_text)
        ns = {"f": "http://www.eprosima.com/XMLSchemas/fastRTPS_Profiles"}
        addrs = [el.text for el in root.findall(".//f:interfaceWhiteList/f:address", ns)]
        self.assertIn("127.0.0.1", addrs)
        self.assertIn("192.168.204.91", addrs)
        self.assertIn("100.85.179.22", addrs)
        self.assertNotIn("110.120.1.4", addrs)
        self.assertNotIn("172.17.0.1", addrs)
        builtin = root.find(".//f:useBuiltinTransports", ns)
        self.assertIsNotNone(builtin)
        self.assertEqual(builtin.text, "false")


class TestRosGateway(unittest.TestCase):
    def setUp(self) -> None:
        self.tmp = tempfile.TemporaryDirectory()
        self.backend = MockRobotBackend(
            control_mode="live",
            alarm_log_path=Path(self.tmp.name) / "alarms.jsonl",
            ros_cmd_enabled=True,
            ros_domain_id=0,
            ros_peers_hint=["192.168.204.91", "100.85.179.22"],
        )

    def tearDown(self) -> None:
        self.backend.stop()
        self.tmp.cleanup()

    def test_ping_and_bounds_and_gating(self) -> None:
        # Read-only ping works even when disarmed/unowned
        pong = handle_ros_cmd_dict(self.backend, {"op": "ping", "req_id": "p1"})
        self.assertTrue(pong["ok"])
        self.assertTrue(pong["pong"])
        self.assertEqual(pong["req_id"], "p1")

        # Out-of-bounds cartesian jog rejected
        oob = handle_ros_cmd_dict(self.backend, {"op": "jog_cartesian", "req_id": "c1", "dz_mm": -500})
        self.assertFalse(oob["ok"])
        self.assertEqual(oob["code"], "cart_delta_limit")

        # Blocked when web operator holds ARM
        self.backend.heartbeat(generation=1, armed=True)
        blocked = handle_ros_cmd_dict(self.backend, {"op": "jog_joint", "req_id": "w1", "j_idx": 0, "delta_deg": 2.0})
        self.assertFalse(blocked["ok"])
        self.assertEqual(blocked["code"], "web_operator_armed")

        # Disarm -> blocked when ros_cmd_enabled is False
        self.backend.heartbeat(generation=2, armed=False)
        self.backend.set_ros_cmd_enabled(False)
        off = handle_ros_cmd_dict(self.backend, {"op": "jog_joint", "req_id": "w2", "j_idx": 0, "delta_deg": 2.0})
        self.assertFalse(off["ok"])
        self.assertEqual(off["code"], "ros_cmd_disabled")

        # Enable -> STOP always works regardless, then reset_stop + jog_joint succeeds
        stopped = handle_ros_cmd_dict(self.backend, {"op": "stop", "req_id": "s1"})
        self.assertTrue(stopped["ok"])
        self.assertTrue(self.backend.get_status()["stop_latched"])
        self.backend.set_ros_cmd_enabled(True)
        self.backend.reset_stop("tester")

        ok_jog = handle_ros_cmd_dict(self.backend, {"op": "jog_joint", "req_id": "j1", "j_idx": 0, "delta_deg": 3.0, "vel_dps": 15.0})
        self.assertTrue(ok_jog["ok"])
        self.assertTrue(ok_jog["accepted"])

    def test_joint_state_strict_names_and_rad_conversion(self) -> None:
        bad = handle_ros_joint_state(self.backend, ["joint_1", "joint_2"], [0.0, 0.0, 0.0, 0.0, 0.0, 0.0], req_id="js-bad")
        self.assertFalse(bad["ok"])
        self.assertEqual(bad["code"], "invalid_joint_state")

        missing = handle_ros_joint_state(
            self.backend,
            ["joint_1", "joint_2", "joint_3", "joint_4", "joint_5", "other"],
            [0.0, 0.0, math.pi / 2, 0.0, math.pi / 2, 0.0],
            req_id="js-miss",
        )
        self.assertFalse(missing["ok"])
        self.assertEqual(missing["code"], "missing_joint_name")

        good = handle_ros_joint_state(
            self.backend,
            ["joint_6", "joint_5", "joint_4", "joint_3", "joint_2", "joint_1"],
            [0.0, math.pi / 2, 0.0, math.pi / 2, 0.0, 0.1],
            [math.radians(15.0)],
            req_id="js-ok",
        )
        self.assertTrue(good["ok"])
        self.assertAlmostEqual(good["target_posj"][0], math.degrees(0.1), places=3)
        self.assertAlmostEqual(good["target_posj"][2], 90.0, places=3)


if __name__ == "__main__":
    unittest.main()
