"""Offline unit & integration tests for tools/dashboard."""
from __future__ import annotations

import http.client
import json
import os
import socket
import stat
import subprocess
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[2]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from tools.dashboard.auth_lock import (  # noqa: E402
    AuditLog,
    AuthError,
    ControlLock,
    PinGuard,
    is_https_request,
    is_local_direct,
    origin_allowed,
    resolve_client_ip,
)
from tools.dashboard.robot_bridge import (  # noqa: E402
    BridgeError,
    MockRobotBackend,
    ThreadingUnixHTTPServer,
    handle_ros_cmd_dict,
    make_handler as make_bridge_handler,
)
from tools.dashboard.server import (  # noqa: E402
    BridgeClient,
    DashboardApp,
    DashboardHTTPServer,
    make_handler as make_server_handler,
)
from tools.dashboard.vision_worker import (  # noqa: E402
    DEFAULT_CONF_THRESH,
    SPEC_CONF_TAU_DEFAULT,
    VisionWorker,
    evaluate_spec300_detections,
)


class _UnixConn(http.client.HTTPConnection):
    def __init__(self, path: str, timeout: float = 3.0):
        super().__init__("localhost", timeout=timeout)
        self._path = path

    def connect(self) -> None:
        s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        s.settimeout(self.timeout)
        s.connect(self._path)
        self.sock = s


class TestAuthAndLock(unittest.TestCase):
    def test_proxy_header_trust(self) -> None:
        # Loopback cloudflared headers are trusted
        hdrs = {"CF-Connecting-IP": "203.0.113.9", "X-Forwarded-Proto": "https"}
        self.assertEqual(resolve_client_ip("127.0.0.1", hdrs), "203.0.113.9")
        self.assertTrue(is_https_request("127.0.0.1", hdrs))
        self.assertFalse(is_local_direct("127.0.0.1", hdrs))

        # Non-loopback LAN clients cannot spoof headers
        self.assertEqual(resolve_client_ip("192.168.1.50", hdrs), "192.168.1.50")
        self.assertFalse(is_https_request("192.168.1.50", hdrs))
        self.assertTrue(is_local_direct("192.168.1.50", hdrs))
        self.assertTrue(is_local_direct("100.85.179.22", {}))
        self.assertFalse(is_local_direct("203.0.113.9", {}))

    def test_origin_check(self) -> None:
        self.assertTrue(origin_allowed(None, "example.com"))
        self.assertTrue(origin_allowed("https://dash.trycloudflare.com", "dash.trycloudflare.com"))
        self.assertFalse(origin_allowed("https://evil.example", "dash.trycloudflare.com"))
        self.assertFalse(origin_allowed("null", "dash.trycloudflare.com"))

    def test_pin_rate_limit(self) -> None:
        pg = PinGuard(pin="123456", max_failures=5, lockout_s=30.0, window_s=60.0)
        t0 = 100.0
        for i in range(4):
            with self.assertRaises(AuthError) as ctx:
                pg.verify("000000", "1.2.3.4", now_mono=t0 + i)
            self.assertEqual(ctx.exception.status, 401)
        with self.assertRaises(AuthError) as ctx:
            pg.verify("000000", "1.2.3.4", now_mono=t0 + 4)
        self.assertEqual(ctx.exception.status, 429)
        # Even correct PIN is rejected while locked out
        with self.assertRaises(AuthError) as ctx:
            pg.verify("123456", "1.2.3.4", now_mono=t0 + 10)
        self.assertEqual(ctx.exception.status, 429)
        # Allowed after lockout expires
        pg.verify("123456", "1.2.3.4", now_mono=t0 + 35)

    def test_persistent_pin_file_preservation_and_mode(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            pfile = Path(td) / "pin.txt"
            pg_created = PinGuard(pin_file=pfile)
            self.assertTrue(pg_created.pin_required)
            self.assertTrue(pfile.is_file())
            self.assertEqual(stat.S_IMODE(os.stat(pfile).st_mode), 0o600)
            initial_val = pfile.read_text(encoding="utf-8").strip()
            self.assertEqual(len(initial_val), 6)

            # Re-instantiating preserves the exact existing PIN unchanged
            pg_reloaded = PinGuard(pin_file=pfile)
            pg_reloaded.verify(initial_val, "127.0.0.1", now_mono=10.0)
            self.assertEqual(pfile.read_text(encoding="utf-8").strip(), initial_val)

            # Explicit fixed PIN file stays intact across restarts
            fixed_file = Path(td) / "fixed_pin.txt"
            fixed_file.write_text("246810\n", encoding="utf-8")
            os.chmod(fixed_file, 0o600)
            pg_fixed = PinGuard(pin_file=fixed_file)
            pg_fixed.verify("246810", "127.0.0.1", now_mono=20.0)
            with self.assertRaises(AuthError):
                pg_fixed.verify("000000", "127.0.0.1", now_mono=21.0)
            self.assertEqual(fixed_file.read_text(encoding="utf-8").strip(), "246810")

    def test_lock_arm_watchdog_and_stop(self) -> None:
        lock = ControlLock(lease_ttl_s=90.0, arm_ttl_s=30.0, audit=AuditLog())
        s1, _ = lock.ensure_session(None, "192.168.0.10", name="Kim", now_mono=0.0)
        s2, _ = lock.ensure_session(None, "192.168.0.11", name="Lee", now_mono=0.0)

        acq = lock.acquire(s1.sid, "Kim", "192.168.0.10", "nonce-1111", now_mono=1.0)
        self.assertTrue(acq["is_holder"])
        self.assertFalse(acq["armed"])
        gen1 = acq["generation"]

        with self.assertRaises(AuthError) as ctx:
            lock.acquire(s2.sid, "Lee", "192.168.0.11", "nonce-2222", now_mono=2.0)
        self.assertEqual(ctx.exception.status, 423)

        # ARM enabled; hidden tab drops ARM immediately
        armed = lock.set_arm(s1.sid, "nonce-1111", True, now_mono=3.0)
        self.assertTrue(armed["armed"])
        hb_hidden = lock.heartbeat(s1.sid, "nonce-1111", visible=False, now_mono=4.0)
        self.assertFalse(hb_hidden["armed"])

        # Re-ARM and verify 30s independent watchdog expires before 90s lease
        lock.set_arm(s1.sid, "nonce-1111", True, now_mono=5.0)
        snap = lock.snapshot(s1.sid, "nonce-1111", now_mono=36.0)
        self.assertTrue(snap["is_holder"])
        self.assertFalse(snap["armed"])

        # Takeover blocked when robot busy
        with self.assertRaises(AuthError) as ctx:
            lock.takeover(s2.sid, "Lee", "192.168.0.11", "nonce-2222", robot_busy=True, now_mono=37.0)
        self.assertEqual(ctx.exception.status, 409)

        # Takeover succeeds when idle, disarms, bumps generation
        tk = lock.takeover(s2.sid, "Lee", "192.168.0.11", "nonce-2222", robot_busy=False, now_mono=38.0)
        self.assertGreater(tk["generation"], gen1)
        self.assertFalse(tk["armed"])

        # Universal STOP works regardless of holder/ARM
        lock.set_arm(s2.sid, "nonce-2222", True, now_mono=39.0)
        stop_gen = lock.trigger_stop("observer", "test", now_mono=40.0)
        self.assertGreater(stop_gen, tk["generation"])
        s_after = lock.snapshot(s2.sid, "nonce-2222", now_mono=40.1)
        self.assertTrue(s_after["stop_latched"])
        self.assertFalse(s_after["armed"])
        self.assertIsNone(s_after["holder_name"])

        # Acquire allowed while stop_latched, but ARM blocked until clear_stop
        lock.acquire(s1.sid, "Kim", "192.168.0.10", "nonce-1111", now_mono=41.0)
        with self.assertRaises(AuthError) as ctx:
            lock.set_arm(s1.sid, "nonce-1111", True, now_mono=41.5)
        self.assertEqual(ctx.exception.status, 409)
        cleared = lock.clear_stop(s1.sid, "nonce-1111", now_mono=42.0)
        self.assertFalse(cleared["stop_latched"])
        self.assertFalse(cleared["armed"])

        # Logout releases lock cleanly
        lock.mark_authenticated(s1.sid, "192.168.0.10", "Kim", "nonce-1111", now_mono=43.0)
        lock.logout(s1.sid, now_mono=44.0)
        self.assertIsNone(lock.snapshot(now_mono=44.1)["holder_name"])


class TestSpec300Diagnostics(unittest.TestCase):
    def test_legacy_4class_hold_reasons(self) -> None:
        depth = np.zeros((800, 1280), dtype=np.uint16)
        depth[300:340, 400:440] = 498
        raw_dets = [
            {"cls_id": 0, "cls_name": "plastic", "conf": 0.575, "xyxy": [382.1, 269.9, 716.3, 602.2], "mask_area_px": 44080},
            {"cls_id": 3, "cls_name": "other", "conf": 0.5015, "xyxy": [383.4, 269.4, 715.1, 604.9], "mask_area_px": 44054},
            {"cls_id": 2, "cls_name": "general", "conf": 0.1275, "xyxy": [637.3, 422.3, 748.6, 529.8], "mask_area_px": 10100},
        ]
        ev = evaluate_spec300_detections(
            raw_dets,
            depth,
            0.001,
            spec_conf_tau=0.75,
            spec_margin_tau=0.15,
            model_names={0: "plastic", 1: "can", 2: "general", 3: "other"},
        )
        self.assertEqual(len(ev), 3)

        pet = ev[0]
        self.assertEqual(pet["cls_name"], "plastic")
        self.assertEqual(pet["schema"], "4class")
        self.assertEqual(pet["overlap_class"], "other")
        self.assertAlmostEqual(pet["overlap_gap"], 0.0735, places=4)
        self.assertEqual(pet["decision"], "HOLD")
        self.assertIn("low_conf", pet["hold_reasons"])
        self.assertIn("narrow_overlap_gap", pet["hold_reasons"])
        self.assertNotIn("depth_sparse", pet["hold_reasons"])
        self.assertNotIn("below_min_z", pet["hold_reasons"])
        self.assertIsNotNone(pet["depth_valid_ratio"])
        self.assertAlmostEqual(pet["depth_median_m"], 0.498, places=3)
        self.assertIn("unfrozen_thresholds_no_5frame_vote", pet["hold_reasons"])

        other = ev[1]
        self.assertEqual(other["first_hold_reason"], "class_other")
        self.assertNotEqual(other["cls_name"], "general")

        paper = ev[2]
        self.assertTrue(paper["diagnostic_only"])
        self.assertEqual(paper["decision"], "HOLD")

    def test_3class_other_eligible_and_unknown_schema_hold(self) -> None:
        depth = np.full((800, 1280), 650, dtype=np.uint16)
        raw_dets = [
            {"cls_id": 2, "cls_name": "other", "conf": 0.88, "xyxy": [200.0, 200.0, 400.0, 400.0], "mask_area_px": 25000},
        ]
        ev3 = evaluate_spec300_detections(
            raw_dets,
            depth,
            0.001,
            spec_conf_tau=0.75,
            spec_margin_tau=0.15,
            thresholds_frozen=False,
            model_names={0: "pet", 1: "can", 2: "other"},
        )
        self.assertEqual(ev3[0]["schema"], "3class")
        self.assertNotIn("class_other", ev3[0]["hold_reasons"])
        self.assertTrue(ev3[0]["would_pass_thresholds"])
        self.assertEqual(ev3[0]["hold_reasons"], ["unfrozen_thresholds_no_5frame_vote"])

        sparse_depth = np.zeros((800, 1280), dtype=np.uint16)
        sparse_depth[250:260, 250:260] = 498
        for test_depth in (sparse_depth, None):
            ev_depth = evaluate_spec300_detections(
                raw_dets,
                test_depth,
                0.001,
                spec_conf_tau=0.75,
                spec_margin_tau=0.15,
                thresholds_frozen=True,
                model_names={0: "pet", 1: "can", 2: "other"},
            )
            self.assertNotIn("depth_sparse", ev_depth[0]["hold_reasons"])
            self.assertNotIn("below_min_z", ev_depth[0]["hold_reasons"])
            self.assertTrue(ev_depth[0]["would_pass_thresholds"])
            self.assertEqual(ev_depth[0]["decision"], "PASS")

        ev_unk = evaluate_spec300_detections(
            [{"cls_id": 0, "cls_name": "mystery", "conf": 0.99, "xyxy": [10, 10, 100, 100]}],
            depth,
            0.001,
            model_names={0: "mystery"},
        )
        self.assertEqual(ev_unk[0]["schema"], "unknown")
        self.assertEqual(ev_unk[0]["first_hold_reason"], "unknown_model_schema")

    def test_mask_geometry_scalar_fields_preserve_hold_contract(self) -> None:
        mask = np.zeros((800, 1280), dtype=bool)
        mask[260:540, 580:660] = True
        color = np.full((800, 1280, 3), 180, dtype=np.uint8)
        raw_dets = [
            {
                "cls_id": 0,
                "cls_name": "pet",
                "conf": 0.90,
                "xyxy": [580.0, 260.0, 660.0, 540.0],
                "mask_area_px": int(mask.sum()),
                "mask_full": mask,
            },
        ]
        ev = evaluate_spec300_detections(
            raw_dets,
            None,
            0.001,
            spec_conf_tau=0.75,
            spec_margin_tau=0.15,
            thresholds_frozen=True,
            model_names={0: "pet", 1: "can", 2: "other"},
            color_bgr=color,
        )
        self.assertEqual(ev[0]["decision"], "PASS")
        self.assertEqual(ev[0]["hold_reasons"], [])
        self.assertTrue(ev[0]["mask_geom_valid"])
        self.assertIn("mask_solidity", ev[0])
        self.assertIn("mask_rectangularity", ev[0])
        self.assertIn("mask_color_chroma_med", ev[0])
        self.assertIn("mask_color_lab_std", ev[0])
        self.assertIn("mask_grasp_uv", ev[0])
        self.assertIn("mask_j6_mode_hint", ev[0])
        self.assertIn("mask_visual_prior", ev[0])
        self.assertNotIn("mask_full", ev[0])
        json.dumps(ev[0])


class TestBridgeAndServerIntegration(unittest.TestCase):
    def setUp(self) -> None:
        self.tmpdir = tempfile.TemporaryDirectory()
        self.tmp = Path(self.tmpdir.name)
        self.sock_path = str(self.tmp / "bridge.sock")
        self.bridge_token = "test-bridge-token-xyz"
        self.backend = MockRobotBackend(
            control_mode="live",
            alarm_log_path=self.tmp / "alarms.jsonl",
            project_root=self.tmp,
            runtime_dir=self.tmp,
            allow_tmp_fallback=False,
        )
        self.backend.start()
        self.bridge_httpd = ThreadingUnixHTTPServer(self.sock_path, make_bridge_handler(self.backend, self.bridge_token))
        os.chmod(self.sock_path, 0o600)
        self.bridge_thread = threading.Thread(target=self.bridge_httpd.serve_forever, daemon=True)
        self.bridge_thread.start()

        self.audit = AuditLog()
        self.pin_guard = PinGuard(pin="654321", max_failures=5, lockout_s=30.0)
        self.lock = ControlLock(audit=self.audit)
        self.bridge_client = BridgeClient(unix_socket=self.sock_path, token=self.bridge_token)
        self.vision = VisionWorker(project_root=self.tmp, mock_camera=True, robot_snapshot_fn=self.bridge_client.cached_status)
        self.app = DashboardApp(self.tmp, self.vision, self.bridge_client, self.pin_guard, self.lock, self.audit)
        self.app.start()

        self.httpd = DashboardHTTPServer(("127.0.0.1", 0), make_server_handler(self.app))
        self.port = self.httpd.server_address[1]
        self.server_thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)
        self.server_thread.start()

        # Wait for first mock frame
        deadline = time.monotonic() + 3.0
        while self.vision.get_latest_bundle() is None and time.monotonic() < deadline:
            time.sleep(0.05)

    def tearDown(self) -> None:
        self.httpd.shutdown()
        self.httpd.server_close()
        self.app.stop()
        self.bridge_httpd.shutdown()
        self.bridge_httpd.server_close()
        self.backend.stop()
        self.tmpdir.cleanup()

    def _req(self, method: str, path: str, body: dict | None = None, headers: dict | None = None):
        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=4.0)
        hdrs = dict(headers or {})
        raw = None
        if body is not None:
            raw = json.dumps(body).encode("utf-8")
            hdrs["Content-Type"] = "application/json"
        conn.request(method, path, body=raw, headers=hdrs)
        resp = conn.getresponse()
        data = resp.read()
        out_hdrs = dict(resp.getheaders())
        conn.close()
        return resp.status, out_hdrs, data

    def test_unix_socket_auth_and_safety_bounds(self) -> None:
        mode = stat.S_IMODE(os.stat(self.sock_path).st_mode)
        self.assertEqual(mode, 0o600)

        # Missing token rejected
        c = _UnixConn(self.sock_path)
        c.request("GET", "/status")
        r = c.getresponse()
        r.read()
        c.close()
        self.assertEqual(r.status, 401)

        # Safety bounds enforced on backend
        self.backend.heartbeat(generation=1, armed=True)
        with self.assertRaises(BridgeError) as ctx:
            self.backend.jog_cartesian({"dx_mm": 0, "dy_mm": 0, "dz_mm": -300, "armed": True, "generation": 1})
        self.assertEqual(ctx.exception.status, 400)
        with self.assertRaises(BridgeError) as ctx:
            self.backend.move_joint({"posj_deg": [0, 0, 90, 0, 90, 0], "vel_dps": 90, "armed": True, "generation": 1})
        self.assertEqual(ctx.exception.status, 400)
        with self.assertRaises(BridgeError) as ctx:
            self.backend.gripper({"action": "close", "pulse": 999, "current_ma": 250, "armed": True, "generation": 1})
        self.assertEqual(ctx.exception.status, 400)

        # First valid move succeeds, second concurrent move gets 409
        res = self.backend.jog_joint({"j_idx": 0, "delta_deg": 5.0, "vel_dps": 15.0, "armed": True, "generation": 1})
        self.assertTrue(res["accepted"])
        with self.assertRaises(BridgeError) as ctx:
            self.backend.jog_joint({"j_idx": 1, "delta_deg": 5.0, "vel_dps": 15.0, "armed": True, "generation": 1})
        self.assertEqual(ctx.exception.status, 409)

        # Priority stop bypasses busy & verifies all flags in mock
        st = self.backend.estop("tester", "unit")
        self.assertTrue(st["stop_state"]["accepted"])
        self.assertTrue(st["stop_state"]["arm_stopped"])
        self.assertTrue(st["stop_state"]["drl_idle"])

    def test_cloudflare_gate_cookie_capture_and_stop(self) -> None:
        # Static & health endpoints are public
        st, _, _ = self._req("GET", "/api/health")
        self.assertEqual(st, 200)
        st, _, body = self._req("GET", "/robots.txt")
        self.assertEqual(st, 200)
        self.assertIn(b"Disallow: /", body)

        cf_hdrs = {"CF-Connecting-IP": "203.0.113.55", "X-Forwarded-Proto": "https", "Host": "demo.trycloudflare.com"}
        # Unauthenticated external request blocked on data and stop
        st, _, _ = self._req("GET", "/api/state", headers=cf_hdrs)
        self.assertEqual(st, 401)
        st, _, _ = self._req("POST", "/api/robot/estop", body={}, headers=cf_hdrs)
        self.assertEqual(st, 401)

        # Login over Cloudflare HTTPS with PIN only sets HttpOnly; SameSite=Strict; Secure
        nonce_a = "aaaa1111bbbb2222"
        st, hdrs, data = self._req(
            "POST",
            "/api/auth/login",
            body={"pin": "654321", "tab_nonce": nonce_a},
            headers={**cf_hdrs, "Origin": "https://demo.trycloudflare.com"},
        )
        self.assertEqual(st, 200)
        sc = hdrs.get("Set-Cookie", "")
        self.assertIn("HttpOnly", sc)
        self.assertIn("SameSite=Strict", sc)
        self.assertIn("Secure", sc)
        cookie_a = sc.split(";", 1)[0]

        auth_a = {"Cookie": cookie_a, "X-Tab-Nonce": nonce_a}

        st, _, html = self._req("GET", "/")
        self.assertEqual(st, 200)
        html_text = html.decode("utf-8")
        self.assertIn('data-view="depth"', html_text)
        self.assertNotIn("depthValidBar", html_text)
        self.assertNotIn("depth-health", html_text)
        self.assertIn('id="confVal" class="mono">0.50</strong>', html_text)
        self.assertIn('id="confSlider" type="range" min="0.05" max="0.95" step="0.05" value="0.50"', html_text)
        self.assertIn('data-conf="0.50"', html_text)

        # State + Snapshot + SSE
        st, _, raw = self._req("GET", "/api/state", headers=auth_a)
        self.assertEqual(st, 200)
        state = json.loads(raw)
        self.assertTrue(state["vision"]["has_frame"])
        self.assertAlmostEqual(DEFAULT_CONF_THRESH, 0.50, places=2)
        self.assertAlmostEqual(state["vision"]["config"]["conf_thresh"], 0.50, places=2)
        self.assertAlmostEqual(state["vision"]["config"]["spec_conf_tau"], SPEC_CONF_TAU_DEFAULT, places=2)
        self.assertNotIn(state["vision"]["first_hold_reason"], ("depth_sparse", "below_min_z"))
        for det in state["vision"]["detections"]:
            self.assertNotIn("depth_sparse", det["hold_reasons"])
            self.assertNotIn("below_min_z", det["hold_reasons"])

        # Updating conf_thresh dynamically still works
        updated = self.vision.update_config({"conf_thresh": 0.25})
        self.assertAlmostEqual(updated["conf_thresh"], 0.25, places=2)
        self.vision.update_config({"conf_thresh": DEFAULT_CONF_THRESH})

        st, hdrs, jpg = self._req("GET", "/api/snapshot?view=overlay", headers=auth_a)
        self.assertEqual(st, 200)
        self.assertEqual(hdrs.get("Content-Type"), "image/jpeg")
        self.assertGreater(len(jpg), 1000)

        st, hdrs, depth_jpg = self._req("GET", "/api/snapshot?view=depth", headers=auth_a)
        self.assertEqual(st, 200)
        self.assertEqual(hdrs.get("Content-Type"), "image/jpeg")
        self.assertGreater(len(depth_jpg), 1000)

        conn = http.client.HTTPConnection("127.0.0.1", self.port, timeout=3.0)
        conn.request("GET", f"/api/events?tab_nonce={nonce_a}", headers={"Cookie": cookie_a})
        sse_resp = conn.getresponse()
        self.assertEqual(sse_resp.status, 200)
        line = sse_resp.fp.readline().decode("utf-8")
        conn.close()
        self.assertTrue(line.startswith("data: "))

        # Freeze-then-commit atomic dataset capture
        st, _, raw = self._req("POST", "/api/dataset/freeze", body={}, headers=auth_a)
        self.assertEqual(st, 200)
        freeze_id = json.loads(raw)["freeze_id"]
        st, _, raw = self._req("POST", "/api/dataset/commit", body={"freeze_id": freeze_id, "label": "pet", "note": "test"}, headers=auth_a)
        self.assertEqual(st, 200)
        saved_dir = Path(json.loads(raw)["saved_path"])
        for fname in ("raw_color.png", "overlay.jpg", "depth_u16.npy", "meta.json"):
            self.assertTrue((saved_dir / fname).is_file(), f"missing {fname}")
        leftover_tmp = [p for p in saved_dir.parent.iterdir() if p.name.startswith(".tmp-")]
        self.assertEqual(leftover_tmp, [])

        # Jog denied before lock/ARM, succeeds after acquire + ARM
        st, _, _ = self._req("POST", "/api/robot/jog_joint", body={"j_idx": 0, "delta_deg": 2.0, "tab_nonce": nonce_a}, headers=auth_a)
        self.assertEqual(st, 403)
        st, _, _ = self._req("POST", "/api/lock/acquire", body={"name": "Alice", "tab_nonce": nonce_a}, headers=auth_a)
        self.assertEqual(st, 200)
        st, _, _ = self._req("POST", "/api/robot/jog_joint", body={"j_idx": 0, "delta_deg": 2.0, "tab_nonce": nonce_a}, headers=auth_a)
        self.assertEqual(st, 403)  # still disarmed
        st, _, raw = self._req("POST", "/api/robot/arm", body={"armed": True, "tab_nonce": nonce_a}, headers=auth_a)
        self.assertEqual(st, 200)
        gen = json.loads(raw)["lock"]["generation"]
        st, _, _ = self._req("POST", "/api/robot/jog_joint", body={"j_idx": 0, "delta_deg": 2.0, "generation": gen, "tab_nonce": nonce_a}, headers=auth_a)
        self.assertEqual(st, 202)

        # Second authenticated viewer (NOT lock holder) can trigger STOP immediately
        nonce_b = "cccc3333dddd4444"
        st, hdrs, _ = self._req("POST", "/api/auth/login", body={"name": "Bob", "pin": "654321", "tab_nonce": nonce_b})
        self.assertEqual(st, 200)
        cookie_b = hdrs["Set-Cookie"].split(";", 1)[0]
        st, _, raw = self._req("POST", "/api/robot/estop", body={"reason": "unit_stop"}, headers={"Cookie": cookie_b, "X-Tab-Nonce": nonce_b})
        self.assertEqual(st, 200)
        res = json.loads(raw)
        self.assertTrue(res["lock"]["stop_latched"])
        self.assertFalse(res["lock"]["armed"])

    def test_sort_job_gating_exclusion_stop_and_cache(self) -> None:
        # Readonly backend blocks sort jobs
        ro_backend = MockRobotBackend(
            control_mode="readonly",
            alarm_log_path=self.tmp / "ro_alarms.jsonl",
            project_root=self.tmp,
            runtime_dir=self.tmp / "ro",
            allow_tmp_fallback=False,
        )
        with self.assertRaises(BridgeError) as ctx:
            ro_backend.start_sort_job({"kind": "scan_bin", "bin_cls": "can", "armed": True, "generation": 1})
        self.assertEqual(ctx.exception.status, 403)

        # Authenticate two users
        nonce_a = "sort-aaaa-1111"
        st, hdrs, _ = self._req("POST", "/api/auth/login", body={"pin": "654321", "name": "Alice", "tab_nonce": nonce_a})
        self.assertEqual(st, 200)
        cookie_a = hdrs["Set-Cookie"].split(";", 1)[0]
        auth_a = {"Cookie": cookie_a, "X-Tab-Nonce": nonce_a}

        nonce_b = "sort-bbbb-2222"
        st, hdrs, _ = self._req("POST", "/api/auth/login", body={"pin": "654321", "name": "Bob", "tab_nonce": nonce_b})
        self.assertEqual(st, 200)
        cookie_b = hdrs["Set-Cookie"].split(";", 1)[0]
        auth_b = {"Cookie": cookie_b, "X-Tab-Nonce": nonce_b}

        # Denied before lock + ARM
        st, _, _ = self._req("POST", "/api/sort/start", body={"kind": "scan_bin", "bin_cls": "can", "tab_nonce": nonce_a}, headers=auth_a)
        self.assertEqual(st, 403)

        st, _, _ = self._req("POST", "/api/lock/acquire", body={"name": "Alice", "tab_nonce": nonce_a}, headers=auth_a)
        self.assertEqual(st, 200)
        st, _, raw = self._req("POST", "/api/robot/arm", body={"armed": True, "tab_nonce": nonce_a}, headers=auth_a)
        self.assertEqual(st, 200)
        gen = json.loads(raw)["lock"]["generation"]

        # Uncalibrated bin and invalid parameter rejected
        st, _, _ = self._req(
            "POST",
            "/api/sort/start",
            body={"kind": "pick_and_throw", "target_cls": "can", "generation": gen, "tab_nonce": nonce_a},
            headers=auth_a,
        )
        self.assertEqual(st, 409)
        st, _, _ = self._req(
            "POST",
            "/api/sort/start",
            body={"kind": "pick_and_throw", "target_cls": "can", "grasp_current_ma": 900, "generation": gen, "tab_nonce": nonce_a},
            headers=auth_a,
        )
        self.assertEqual(st, 400)

        # Start calibrate_bin for can
        st, _, raw = self._req(
            "POST",
            "/api/sort/start",
            body={"kind": "calibrate_bin", "bin_cls": "can", "generation": gen, "tab_nonce": nonce_a},
            headers=auth_a,
        )
        self.assertEqual(st, 202)
        job_id = json.loads(raw)["job_id"]
        job_token = self.backend._active_job_token
        self.assertTrue(job_token)

        # Internal verify endpoint: valid loopback OK, bad token 403, proxy header 403
        st, _, _ = self._req(
            "POST",
            "/api/internal/verify_sort_job",
            body={"job_id": job_id, "job_token": "wrong"},
            headers=auth_a,
        )
        self.assertEqual(st, 403)
        st, _, _ = self._req(
            "POST",
            "/api/internal/verify_sort_job",
            body={"job_id": job_id, "job_token": job_token},
            headers={**auth_a, "CF-Connecting-IP": "203.0.113.55"},
        )
        self.assertEqual(st, 403)
        st, _, _ = self._req(
            "POST",
            "/api/internal/verify_sort_job",
            body={"job_id": job_id, "job_token": job_token},
            headers=auth_a,
        )
        self.assertEqual(st, 200)

        # Mutual exclusion while job runs
        st, _, _ = self._req("POST", "/api/robot/jog_joint", body={"j_idx": 0, "delta_deg": 2.0, "generation": gen, "tab_nonce": nonce_a}, headers=auth_a)
        self.assertEqual(st, 409)
        st, _, _ = self._req("POST", "/api/robot/gripper", body={"action": "read", "tab_nonce": nonce_a}, headers=auth_a)
        self.assertEqual(st, 409)
        st, _, _ = self._req("POST", "/api/sort/start", body={"kind": "scan_bin", "bin_cls": "pet", "generation": gen, "tab_nonce": nonce_a}, headers=auth_a)
        self.assertEqual(st, 409)
        st, _, _ = self._req("POST", "/api/lock/takeover", body={"pin": "654321", "name": "Bob", "tab_nonce": nonce_b}, headers=auth_b)
        self.assertEqual(st, 409)
        ros_res = handle_ros_cmd_dict(self.backend, {"op": "move_joint", "posj_deg": [0, 0, 90, 0, 90, 0]})
        self.assertFalse(ros_res["ok"])

        # Wait for mock calibrate_bin completion
        deadline = time.monotonic() + 3.0
        while self.backend.get_status()["sort_job"]["running"] and time.monotonic() < deadline:
            time.sleep(0.05)
        st_done = self.backend.get_status()
        self.assertFalse(st_done["sort_job"]["running"])
        self.assertTrue(st_done["sort_job"]["ok"])
        self.assertTrue(st_done["sort_bins"]["can"]["stage_a_ready"])
        self.assertFalse(st_done["sort_bins"]["pet"]["stage_a_ready"])
        self.assertFalse(st_done["sort_bins"]["other"]["stage_a_ready"])

        # Starting stage_a invalidates previous stage_a cache immediately; STOP aborts mid-run
        st, _, _ = self._req(
            "POST",
            "/api/sort/start",
            body={"kind": "stage_a", "bin_cls": "can", "generation": gen, "tab_nonce": nonce_a},
            headers=auth_a,
        )
        self.assertEqual(st, 202)
        self.assertFalse(self.backend.get_sort_bins_status()["can"]["stage_a_ready"])
        st, _, raw = self._req("POST", "/api/robot/estop", body={"reason": "test_job_stop"}, headers=auth_b)
        self.assertEqual(st, 200)
        res_stop = json.loads(raw)
        self.assertTrue(res_stop["lock"]["stop_latched"])
        self.assertTrue(res_stop["bridge"]["stop_state"]["child_reaped"])
        self.assertFalse(self.backend.get_status()["sort_job"]["running"])

        # Reset stop, re-calibrate, then test hidden-tab dead-man STOP during pick_and_throw
        self._req("POST", "/api/lock/acquire", body={"name": "Alice", "tab_nonce": nonce_a}, headers=auth_a)
        st, _, _ = self._req("POST", "/api/robot/reset_stop", body={"tab_nonce": nonce_a}, headers=auth_a)
        self.assertEqual(st, 200)
        st, _, raw = self._req("POST", "/api/robot/arm", body={"armed": True, "tab_nonce": nonce_a}, headers=auth_a)
        gen = json.loads(raw)["lock"]["generation"]
        self._req("POST", "/api/sort/start", body={"kind": "calibrate_bin", "bin_cls": "can", "generation": gen, "tab_nonce": nonce_a}, headers=auth_a)
        deadline = time.monotonic() + 3.0
        while self.backend.get_status()["sort_job"]["running"] and time.monotonic() < deadline:
            time.sleep(0.05)
        self.assertTrue(self.backend.get_sort_bins_status()["can"]["stage_a_ready"])

        st, _, _ = self._req(
            "POST",
            "/api/sort/start",
            body={"kind": "pick_and_throw", "target_cls": "auto", "generation": gen, "tab_nonce": nonce_a},
            headers=auth_a,
        )
        self.assertEqual(st, 202)
        st, _, _ = self._req("POST", "/api/lock/heartbeat", body={"visible": False, "tab_nonce": nonce_a}, headers=auth_a)
        self.assertEqual(st, 200)
        self.assertTrue(self.backend.get_status()["stop_latched"])
        self.assertFalse(self.backend.get_status()["sort_job"]["running"])

    def test_click_select_and_artifact_whitelist(self) -> None:
        # Poll once so vision worker gets stationary HOME robot snapshot
        self.bridge_client.poll_status()
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline:
            st_v = self.vision.get_status()
            if st_v.get("table_view_ready") and st_v.get("detections") and st_v["detections"][0].get("est_base_xy_mm"):
                break
            time.sleep(0.06)

        nonce = "sel-nonce-1111"
        st, hdrs, _ = self._req("POST", "/api/auth/login", body={"pin": "654321", "name": "Viewer", "tab_nonce": nonce})
        self.assertEqual(st, 200)
        auth = {"Cookie": hdrs["Set-Cookie"].split(";", 1)[0], "X-Tab-Nonce": nonce}

        # Verify new UI elements exist while preserving legacy assertions
        st, _, html = self._req("GET", "/")
        self.assertEqual(st, 200)
        html_text = html.decode("utf-8")
        for marker in ("videoSelectSvg", "sortCard", "binStatusGrid", "selThrowBtn", "sortAutoRunBtn", "selectedTargetBar"):
            self.assertIn(marker, html_text)

        # Hit-test PET box center [400..690, 290..615]
        st, _, raw = self._req("POST", "/api/sort/select", body={"u": 500, "v": 450}, headers=auth)
        self.assertEqual(st, 200)
        sel = json.loads(raw)["selection"]
        self.assertEqual(sel["cls_name"], "pet")
        self.assertIsNotNone(sel["est_base_xy_mm"])
        self.assertTrue(sel["in_grasp_zone"])

        st, p_hdrs, p_jpg = self._req("GET", sel["preview_url"], headers=auth)
        self.assertEqual(st, 200)
        self.assertEqual(p_hdrs.get("Content-Type"), "image/jpeg")
        self.assertGreater(len(p_jpg), 1000)

        # Select by det_idx (other)
        st, _, raw = self._req("POST", "/api/sort/select", body={"det_idx": 1}, headers=auth)
        self.assertEqual(st, 200)
        self.assertEqual(json.loads(raw)["selection"]["cls_name"], "other")

        # Empty area rejected
        st, _, _ = self._req("POST", "/api/sort/select", body={"u": 50, "v": 50}, headers=auth)
        self.assertEqual(st, 400)

        # Busy robot rejects selection
        with self.backend._lock:
            self.backend._busy = True
        try:
            st, _, _ = self._req("POST", "/api/sort/select", body={"u": 500, "v": 450}, headers=auth)
            self.assertEqual(st, 400)
        finally:
            with self.backend._lock:
                self.backend._busy = False

        # Artifact whitelist enforcement
        st, _, _ = self._req("GET", "/api/sort/artifact/unknown_key", headers=auth)
        self.assertEqual(st, 404)
        st, _, _ = self._req("GET", "/api/sort/artifact/../secret", headers=auth)
        self.assertEqual(st, 404)
        st, _, _ = self._req("GET", "/api/sort/artifact/landing_post", headers=auth)
        self.assertEqual(st, 404)

    def test_scan_bins_ballistics_3d_tracker_and_stop_ordering(self) -> None:
        # Static asset & HTML marker checks for new 3D viz and compass UI
        st, _, html = self._req("GET", "/")
        self.assertEqual(st, 200)
        html_text = html.decode("utf-8")
        for marker in ("viz3dCard", "viz3dCanvas", "binSearchBox", "scanCompassSvg", "scanBinsRunBtn", "tableViewBadge"):
            self.assertIn(marker, html_text)
        st, hdrs, js = self._req("GET", "/viz3d.js")
        self.assertEqual(st, 200)
        self.assertIn("javascript", hdrs.get("Content-Type", ""))
        self.assertIn(b"Workspace3DView", js)

        # Authenticate & acquire/ARM
        nonce = "viz-nonce-1111"
        st, hdrs, _ = self._req("POST", "/api/auth/login", body={"pin": "654321", "name": "Ops", "tab_nonce": nonce})
        self.assertEqual(st, 200)
        auth = {"Cookie": hdrs["Set-Cookie"].split(";", 1)[0], "X-Tab-Nonce": nonce}
        self._req("POST", "/api/lock/acquire", body={"name": "Ops", "tab_nonce": nonce}, headers=auth)
        st, _, raw = self._req("POST", "/api/robot/arm", body={"armed": True, "tab_nonce": nonce}, headers=auth)
        gen = json.loads(raw)["lock"]["generation"]

        # Reject invalid scan_bins payload (bool / NaN / bad mode)
        st, _, _ = self._req(
            "POST", "/api/sort/start",
            body={"kind": "scan_bins", "mode": "directional", "yaw_deg": True, "generation": gen, "tab_nonce": nonce},
            headers=auth,
        )
        self.assertEqual(st, 400)

        # Run directional scan around +Y (90 deg, span 44 deg) -> finds CAN (86 deg) and PET (108 deg), not OTHER (62 deg)
        st, _, raw = self._req(
            "POST", "/api/sort/start",
            body={
                "kind": "scan_bins", "mode": "directional", "yaw_deg": 90.0,
                "span_deg": 44.0, "step_deg": 22.0, "pitches": ["mid"], "target_cls": "all",
                "generation": gen, "tab_nonce": nonce,
            },
            headers=auth,
        )
        self.assertEqual(st, 202)
        deadline = time.monotonic() + 5.0
        while self.backend.get_status()["sort_job"]["running"] and time.monotonic() < deadline:
            time.sleep(0.05)
        st_dir = self.backend.get_status()
        self.assertTrue(st_dir["sort_job"]["ok"])
        self.assertTrue(st_dir["sort_bins"]["can"]["scan_ready"])
        self.assertTrue(st_dir["sort_bins"]["pet"]["scan_ready"])
        self.assertIsInstance(st_dir["sort_bins"]["can"]["T_base_mouth"], list)
        self.assertIsInstance(st_dir["fk_joint_points_mm"], list)
        self.assertEqual(len(st_dir["fk_joint_points_mm"]), 7)

        # Run full360 scan -> discovers all 3 bins (including OTHER at 62 deg)
        st, _, _ = self._req(
            "POST", "/api/sort/start",
            body={
                "kind": "scan_bins", "mode": "full360", "step_deg": 30.0,
                "pitches": ["mid"], "target_cls": "all",
                "generation": gen, "tab_nonce": nonce,
            },
            headers=auth,
        )
        self.assertEqual(st, 202)
        deadline = time.monotonic() + 6.0
        while self.backend.get_status()["sort_job"]["running"] and time.monotonic() < deadline:
            time.sleep(0.05)
        st_360 = self.backend.get_status()
        self.assertTrue(st_360["sort_job"]["ok"])
        for bcls in ("pet", "can", "other"):
            self.assertTrue(st_360["sort_bins"][bcls]["scan_ready"], bcls)
            self.assertTrue(st_360["sort_bins"][bcls]["in_throw_sector"], bcls)

        # Orphaned stage_a without scan file must NOT report stage_a_ready
        orphan_sa = self.backend.sort_cache_dir / "stage_a_pet_result.json"
        orphan_sc = self.backend.sort_cache_dir / "scan_pet_result.json"
        orphan_sc.unlink()
        orphan_sa.write_text(json.dumps({
            "ts": "2027-01-02T00:00:00Z", "ok": True, "tag_id": 0,
            "refined_plan": {"feasible": True, "profile": "long", "vel_scale": 0.62, "trig_j5_deg": -85.0},
        }), encoding="utf-8")
        bins_chk = self.backend.get_sort_bins_status()
        self.assertFalse(bins_chk["pet"]["stage_a_ready"])
        self.assertTrue(bins_chk["pet"]["stale_stage_a"])

        # Wait for vision worker to project mock detections with track_id
        self.bridge_client.poll_status()
        deadline = time.monotonic() + 2.0
        while time.monotonic() < deadline:
            sv = self.vision.get_status()
            if sv.get("detections") and sv["detections"][0].get("track_id") is not None:
                break
            time.sleep(0.05)
        sv = self.vision.get_status()
        pet_det = sv["detections"][0]
        tid = pet_det["track_id"]
        fid = sv["frame_id"]
        self.assertIsNotNone(tid)

        # Select by frame_id + track_id
        st, _, raw = self._req("POST", "/api/sort/select", body={"frame_id": fid, "track_id": tid}, headers=auth)
        self.assertEqual(st, 200)
        sel = json.loads(raw)["selection"]
        self.assertEqual(sel["track_id"], tid)
        self.assertEqual(sel["cls_name"], "pet")

        # 3D ballistics endpoint (works for viewers without ARM, uses destination override)
        st, _, raw = self._req(
            "POST", "/api/sort/ballistics_3d",
            body={"track_id": tid, "dest_bin_cls": "can", "include_jitter": True},
            headers=auth,
        )
        self.assertEqual(st, 200)
        b3 = json.loads(raw)
        self.assertEqual(b3["dest_bin_cls"], "can")
        self.assertTrue(b3["distribution"]["feasible"])
        self.assertGreater(len(b3["distribution"]["nominal_trajectory"]), 5)
        self.assertGreater(len(b3["distribution"]["landing_points_3d"]), 10)
        self.assertIn("ellipse_1sigma_3d", b3["distribution"])
        self.assertIn("radial_density", b3["distribution"])

        # Unscanned bin returns HTTP 200 with feasible=False
        st, _, raw = self._req(
            "POST", "/api/sort/ballistics_3d",
            body={"dest_bin_cls": "pet"},
            headers=auth,
        )
        self.assertEqual(st, 200)
        self.assertFalse(json.loads(raw)["distribution"]["feasible"])

        # Verify RosRobotBackend.estop queues MoveStop+DrlStop BEFORE waiting on child proc reap
        from tools.dashboard.robot_bridge import RosRobotBackend

        rb = RosRobotBackend("/dsr01", "live", self.tmp / "ros_alm.jsonl", runtime_dir=self.tmp / "rb", allow_tmp_fallback=False)
        events: list[str] = []

        class _FakeProc:
            def wait(self, timeout=None):
                events.append("reap_wait")
                return 0
            def poll(self):
                return 0

        rb._job_proc = _FakeProc()  # type: ignore[assignment]
        rb._job_reaped = False

        def _fake_wake():
            events.append("wake_ros_stop")
            with rb._cmd_slot_lock:
                ps = rb._pending_stop
                rb._pending_stop = None
            if ps is not None:
                ps["event"].set()

        rb._wake = _fake_wake  # type: ignore[method-assign]
        rb.estop("tester", "order_check")
        self.assertEqual(events[:2], ["wake_ros_stop", "reap_wait"])
        self.assertTrue(rb._stop_state["child_reaped"])


if __name__ == "__main__":
    unittest.main()
