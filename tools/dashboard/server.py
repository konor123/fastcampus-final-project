#!/usr/bin/env python3
"""Multi-user workbench dashboard HTTP server (D455F + YOLO + E0509 bridge).

Serves static UI, MJPEG streams, SSE telemetry, freeze-then-confirm field
dataset capture, team session/PIN authentication, generation-fenced control
lock, and universal STOP routing. Works behind Cloudflare Tunnel HTTPS as well
as direct LAN / Tailscale HTTP.
"""
from __future__ import annotations

import argparse
import collections
import http.client
import json
import math
import mimetypes
import os
import signal
import socket
import stat
import sys
import threading
import time
import urllib.parse
import uuid
from http import cookies
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parents[2]
for _p in (_REPO_ROOT, _REPO_ROOT / "src" / "sort_motion", _REPO_ROOT / "src" / "sort_perception"):
    _ps = str(_p)
    if _ps not in sys.path:
        sys.path.insert(0, _ps)

from sort_motion.core.ballistics_viz import compute_ballistic_distribution  # noqa: E402
from tools.dashboard.auth_lock import (  # noqa: E402
    AuditLog,
    AuthError,
    ControlLock,
    PinGuard,
    is_https_request,
    is_local_direct,
    is_loopback_ip,
    origin_allowed,
    resolve_client_ip,
    sanitize_name,
)
from tools.dashboard.vision_worker import DATASET_LABELS, VisionWorker  # noqa: E402

STATIC_DIR = Path(__file__).resolve().parent / "static"
SESSION_COOKIE = "fp_dash_sid"
MAX_MJPEG_CLIENTS = 12
MAX_SSE_CLIENTS = 24
SSE_INTERVAL_S = 0.25
SSE_HEARTBEAT_S = 5.0
MJPEG_MIN_INTERVAL_S = 0.065  # ~15 fps cap per client


class _UnixHTTPConnection(http.client.HTTPConnection):
    def __init__(self, socket_path: str, timeout: float = 4.0):
        super().__init__("localhost", timeout=timeout)
        self._socket_path = socket_path

    def connect(self) -> None:
        sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        sock.settimeout(self.timeout)
        sock.connect(self._socket_path)
        self.sock = sock


class BridgeClient:
    def __init__(self, unix_socket: str = "", host: str = "127.0.0.1", port: int = 8091, token: str = ""):
        self.unix_socket = unix_socket
        self.host = host
        self.port = port
        self.token = token
        self._cache_lock = threading.Lock()
        self._cached_status: dict[str, Any] = {
            "connected": False,
            "bridge_online": False,
            "control_mode": "unknown",
            "busy": False,
            "stop_latched": False,
        }

    def _request(self, method: str, path: str, body: dict[str, Any] | None = None, timeout: float = 3.5) -> tuple[int, dict[str, Any]]:
        conn = (
            _UnixHTTPConnection(self.unix_socket, timeout=timeout)
            if self.unix_socket
            else http.client.HTTPConnection(self.host, self.port, timeout=timeout)
        )
        try:
            headers = {"X-Bridge-Token": self.token}
            data = None
            if body is not None:
                data = json.dumps(body).encode("utf-8")
                headers["Content-Type"] = "application/json"
            conn.request(method, path, body=data, headers=headers)
            resp = conn.getresponse()
            raw = resp.read()
            parsed = json.loads(raw.decode("utf-8")) if raw else {}
            return resp.status, parsed
        finally:
            conn.close()

    def poll_status(self) -> dict[str, Any]:
        try:
            st, body = self._request("GET", "/status", timeout=2.0)
            if st == 200:
                body["bridge_online"] = True
                with self._cache_lock:
                    self._cached_status = body
                return body
        except Exception as exc:
            with self._cache_lock:
                fallback = dict(self._cached_status)
                fallback["bridge_online"] = False
                fallback["connected"] = False
                fallback["bridge_error"] = str(exc)[:160]
                self._cached_status = fallback
                return fallback
        return self.cached_status()

    def cached_status(self) -> dict[str, Any]:
        with self._cache_lock:
            return dict(self._cached_status)

    def send_heartbeat(self, generation: int, armed: bool) -> None:
        try:
            self._request("POST", "/heartbeat", {"generation": generation, "armed": armed}, timeout=1.5)
        except Exception:
            pass

    def post(self, path: str, body: dict[str, Any], timeout: float = 4.0) -> tuple[int, dict[str, Any]]:
        try:
            return self._request("POST", path, body, timeout=timeout)
        except Exception as exc:
            return 503, {"ok": False, "code": "bridge_unavailable", "message": f"로봇 브리지 통신 실패: {exc}"}


_CLASS_DEFAULT_PRIOR: dict[str, dict[str, float]] = {
    "pet": {"k_drag_lo": 0.14, "k_drag_est": 0.25, "k_drag_hi": 0.40, "half_w_mm": 34.0},
    "can": {"k_drag_lo": 0.20, "k_drag_est": 0.32, "k_drag_hi": 0.48, "half_w_mm": 33.0},
    "other": {"k_drag_lo": 0.14, "k_drag_est": 0.25, "k_drag_hi": 0.44, "half_w_mm": 38.0},
}


def _opt_finite_float(raw: Any, name: str, lo: float, hi: float) -> float | None:
    if raw is None or raw == "":
        return None
    if isinstance(raw, bool):
        raise AuthError(400, "invalid_param", f"{name} 값이 bool일 수 없습니다.")
    try:
        val = float(raw)
    except (TypeError, ValueError) as exc:
        raise AuthError(400, "invalid_param", f"{name} 값이 숫자가 아닙니다.") from exc
    if not math.isfinite(val) or not (lo <= val <= hi):
        raise AuthError(400, "param_out_of_range", f"{name}={val} 값이 허용 범위 [{lo}, {hi}] 밖입니다.")
    return val


class DashboardApp:
    def __init__(
        self,
        project_root: Path,
        vision: VisionWorker,
        bridge: BridgeClient,
        pin_guard: PinGuard,
        lock: ControlLock,
        audit: AuditLog,
    ):
        self.project_root = project_root
        self.vision = vision
        self.bridge = bridge
        self.pin_guard = pin_guard
        self.lock = lock
        self.audit = audit
        self.mjpeg_sem = threading.BoundedSemaphore(MAX_MJPEG_CLIENTS)
        self.sse_sem = threading.BoundedSemaphore(MAX_SSE_CLIENTS)
        self._stop_event = threading.Event()
        self._bg_thread: threading.Thread | None = None
        self._ballistics_cache_lock = threading.Lock()
        self._ballistics_cache: collections.OrderedDict[str, dict[str, Any]] = collections.OrderedDict()

    def start(self) -> None:
        self.vision.start()
        self._bg_thread = threading.Thread(target=self._bridge_loop, name="bridge_poll", daemon=True)
        self._bg_thread.start()

    def stop(self) -> None:
        self._stop_event.set()
        self.vision.stop()
        if self._bg_thread is not None:
            self._bg_thread.join(timeout=2.0)

    def _bridge_loop(self) -> None:
        while not self._stop_event.is_set():
            snap = self.lock.snapshot()
            self.bridge.send_heartbeat(int(snap["generation"]), bool(snap["armed"]))
            st = self.bridge.poll_status()
            if st.get("stop_latched"):
                self.lock.sync_stop_latched(True)
            elif not st.get("bridge_online", False):
                self.lock.force_disarm("로봇 브리지 연결이 끊어져 자동 무장 해제되었습니다.")
            time.sleep(0.5)

    def compute_ballistics_3d(self, payload: dict[str, Any]) -> dict[str, Any]:
        robot_st = self.bridge.cached_status()
        bins = robot_st.get("sort_bins") or {}
        if not bins and robot_st.get("bridge_online"):
            robot_st = self.bridge.poll_status()
            bins = robot_st.get("sort_bins") or {}

        # Resolve target detection (prefer track_id in current bundle)
        track_id = payload.get("track_id")
        det_idx = payload.get("det_idx")
        bundle = self.vision.get_latest_bundle()
        det_match: dict[str, Any] | None = None
        if bundle is not None:
            if track_id is not None:
                try:
                    tid_w = int(track_id)
                    det_match = next((d for d in bundle.detections if int(d.get("track_id", -1)) == tid_w), None)
                except (TypeError, ValueError):
                    det_match = None
            elif det_idx is not None:
                try:
                    didx_w = int(det_idx)
                    det_match = next((d for d in bundle.detections if int(d.get("det_idx", -1)) == didx_w), None)
                except (TypeError, ValueError):
                    det_match = None

        raw_tcls = str(payload.get("target_cls") or "").strip().lower()
        target_cls = (
            str(det_match.get("cls_name")).lower()
            if det_match is not None and det_match.get("cls_name")
            else (raw_tcls if raw_tcls in _CLASS_DEFAULT_PRIOR else "")
        )
        raw_dest = str(payload.get("dest_bin_cls") or "").strip().lower()
        if raw_dest in ("pet", "can", "other"):
            dest_bin_cls = raw_dest
        elif target_cls in ("pet", "can", "other"):
            dest_bin_cls = target_cls
        else:
            dest_bin_cls = next(
                (c for c in ("can", "pet", "other") if (bins.get(c) or {}).get("stage_a_ready")),
                next((c for c in ("can", "pet", "other") if (bins.get(c) or {}).get("scan_ready")), "can"),
            )

        if target_cls not in _CLASS_DEFAULT_PRIOR:
            target_cls = dest_bin_cls

        bin_info = bins.get(dest_bin_cls) or {}
        bins_3d: dict[str, Any] = {}
        for bcls in ("pet", "can", "other"):
            bi = bins.get(bcls) or {}
            bins_3d[bcls] = {
                "tag_id": bi.get("tag_id"),
                "scan_ready": bool(bi.get("scan_ready")),
                "stage_a_ready": bool(bi.get("stage_a_ready")),
                "stale_stage_a": bool(bi.get("stale_stage_a")),
                "in_throw_sector": bool(bi.get("in_throw_sector")),
                "throw_feasible": bool(bi.get("throw_feasible")),
                "plan_source": bi.get("plan_source") or "none",
                "plan_detail": bi.get("plan_detail"),
                "R_bin_m": bi.get("R_bin_m"),
                "j1_throw_deg": bi.get("j1_throw_deg"),
                "g_xyz_m": bi.get("g_xyz_m"),
                "marker_pos_base_m": bi.get("marker_pos_base_m"),
                "marker_normal_base": bi.get("marker_normal_base"),
                "T_base_mouth": bi.get("T_base_mouth"),
            }

        vs_ov = _opt_finite_float(payload.get("vel_scale_override"), "vel_scale_override", 0.22, 0.88)
        tj_ov = _opt_finite_float(payload.get("trig_j5_override"), "trig_j5_override", -120.0, 10.0)
        kd_ov = _opt_finite_float(payload.get("k_drag_override"), "k_drag_override", 0.0, 1.0)
        ve_ov = _opt_finite_float(payload.get("v_eff_override"), "v_eff_override", 0.5, 1.5)
        include_jitter = bool(payload.get("include_jitter", True))

        defaults = _CLASS_DEFAULT_PRIOR[target_cls]
        pp = (det_match or {}).get("physical_prior") if det_match else None
        if isinstance(pp, dict) and pp.get("valid"):
            k_lo = float(pp.get("k_drag_lo", defaults["k_drag_lo"]))
            k_nom = float(pp.get("k_drag_est", defaults["k_drag_est"]))
            k_hi = float(pp.get("k_drag_hi", defaults["k_drag_hi"]))
            dp = pp.get("density_posterior") if isinstance(pp.get("density_posterior"), dict) else {}
            k_samples = dp.get("k_quadrature_samples")
            k_weights = dp.get("k_quadrature_weights")
            dims = pp.get("dims_mm") if isinstance(pp.get("dims_mm"), dict) else {}
            w_vis = det_match.get("mask_w_vis_mm") if det_match else None
            obj_half_w = (
                0.5 * float(w_vis)
                if w_vis is not None and float(w_vis) > 0
                else (0.5 * float(dims["D"]) if dims.get("D") else defaults["half_w_mm"])
            )
            prior_source = "physical_prior"
            needs_palp_prior = bool(pp.get("needs_palpation_for_throw", False))
            prior_info = {
                "source": prior_source,
                "material_profile": pp.get("material_profile"),
                "mass_est_g": pp.get("mass_est_g"),
                "k_drag_lo": round(k_lo, 4),
                "k_drag_est": round(k_nom, 4),
                "k_drag_hi": round(k_hi, 4),
                "needs_palpation_for_throw": needs_palp_prior,
            }
        else:
            k_lo = defaults["k_drag_lo"]
            k_nom = defaults["k_drag_est"]
            k_hi = defaults["k_drag_hi"]
            k_samples = None
            k_weights = None
            obj_half_w = defaults["half_w_mm"]
            prior_source = "class_default"
            needs_palp_prior = target_cls == "pet"
            prior_info = {
                "source": prior_source,
                "material_profile": f"{target_cls}_default",
                "mass_est_g": None,
                "k_drag_lo": k_lo,
                "k_drag_est": k_nom,
                "k_drag_hi": k_hi,
                "needs_palpation_for_throw": needs_palp_prior,
            }

        g_xyz = bin_info.get("g_xyz_m")
        plan = bin_info.get("active_plan")
        if not bin_info.get("scan_ready") or not (isinstance(g_xyz, list) and len(g_xyz) == 3):
            return {
                "ok": True,
                "dest_bin_cls": dest_bin_cls,
                "target_cls": target_cls,
                "track_id": det_match.get("track_id") if det_match else None,
                "object_assumed": det_match is None,
                "prior": prior_info,
                "bin_status": bins_3d[dest_bin_cls],
                "bins_3d": bins_3d,
                "distribution": {
                    "feasible": False,
                    "reason": "BIN_NOT_SCANNED",
                    "detail": f"{dest_bin_cls.upper()} 통 스캔 결과가 없습니다.",
                    "in_bin_prob_drag": 0.0,
                    "in_bin_prob_3d": None,
                    "needs_palpation_narrowing": False,
                },
            }

        cache_key = json.dumps(
            {
                "bin": dest_bin_cls,
                "scan_ts": bin_info.get("scan_ts"),
                "sa_ts": bin_info.get("stage_a_ts"),
                "src": bin_info.get("plan_source"),
                "tcls": target_cls,
                "k": [round(k_lo, 4), round(k_nom, 4), round(k_hi, 4)],
                "ks": len(k_samples) if k_samples else 0,
                "hw": round(obj_half_w, 1),
                "ov": [vs_ov, tj_ov, kd_ov, ve_ov, include_jitter],
                "tid": det_match.get("track_id") if det_match else None,
                "psrc": prior_source,
            },
            sort_keys=True,
        )
        with self._ballistics_cache_lock:
            cached = self._ballistics_cache.get(cache_key)
            if cached is not None:
                self._ballistics_cache.move_to_end(cache_key)
                return {**cached, "bins_3d": bins_3d}

        dist = compute_ballistic_distribution(
            g_xyz,
            plan,
            T_base_mouth=bin_info.get("T_base_mouth"),
            k_drag_lo=k_lo,
            k_drag_nom=k_nom,
            k_drag_hi=k_hi,
            k_samples=k_samples,
            k_weights=k_weights,
            obj_half_width_mm=obj_half_w,
            include_jitter=include_jitter,
            vel_scale_override=vs_ov,
            trig_j5_override=tj_ov,
            k_drag_override=kd_ov,
            v_eff_override=ve_ov,
        )
        if needs_palp_prior and dist.get("feasible") and not dist.get("within_bin_envelope"):
            dist["needs_palpation_narrowing"] = True

        result = {
            "ok": True,
            "dest_bin_cls": dest_bin_cls,
            "target_cls": target_cls,
            "track_id": det_match.get("track_id") if det_match else None,
            "object_assumed": det_match is None,
            "prior": prior_info,
            "bin_status": bins_3d[dest_bin_cls],
            "bins_3d": bins_3d,
            "distribution": dist,
        }
        with self._ballistics_cache_lock:
            self._ballistics_cache[cache_key] = result
            while len(self._ballistics_cache) > 32:
                self._ballistics_cache.popitem(last=False)
        return result

    def build_state(self, viewer_sid: str | None = None, viewer_nonce: str | None = None) -> dict[str, Any]:
        return {
            "ts": time.time(),
            "vision": self.vision.get_status(),
            "robot": self.bridge.cached_status(),
            "lock": self.lock.snapshot(viewer_sid=viewer_sid, viewer_nonce=viewer_nonce),
            "dataset": self.vision.dataset_stats(),
            "audit": self.audit.recent(35),
            "pin_required": self.pin_guard.pin_required,
        }


class DashboardHTTPServer(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True


def make_handler(app: DashboardApp):
    class Handler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: Any) -> None:
            return

        def setup(self) -> None:
            super().setup()
            try:
                self.connection.settimeout(10.0)
            except Exception:
                pass

        def _peer_ip(self) -> str:
            return str(self.client_address[0]) if self.client_address else ""

        def _client_ip(self) -> str:
            return resolve_client_ip(self._peer_ip(), self.headers)

        def _is_https(self) -> bool:
            return is_https_request(self._peer_ip(), self.headers)

        def _is_local_direct(self) -> bool:
            return is_local_direct(self._peer_ip(), self.headers)

        def _get_sid(self) -> str | None:
            raw = self.headers.get("Cookie")
            if not raw:
                return None
            jar = cookies.SimpleCookie()
            try:
                jar.load(raw)
            except Exception:
                return None
            morsel = jar.get(SESSION_COOKIE)
            return morsel.value if morsel else None

        def _cookie_header(self, sid: str, max_age: int = 86400) -> str:
            parts = [f"{SESSION_COOKIE}={sid}", "Path=/", "HttpOnly", "SameSite=Strict", f"Max-Age={max_age}"]
            if self._is_https():
                parts.append("Secure")
            return "; ".join(parts)

        def _common_headers(self) -> None:
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("X-Frame-Options", "DENY")
            self.send_header("Referrer-Policy", "same-origin")

        def _send_bytes(self, status: int, data: bytes, ctype: str, extra_headers: dict[str, str] | None = None) -> None:
            self.send_response(status)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(data)))
            self._common_headers()
            if extra_headers:
                for k, v in extra_headers.items():
                    self.send_header(k, v)
            self.end_headers()
            self.wfile.write(data)

        def _send_json(self, status: int, body: dict[str, Any], set_cookie: str | None = None) -> None:
            extra = {"Cache-Control": "no-store"}
            if set_cookie:
                extra["Set-Cookie"] = set_cookie
            self._send_bytes(status, json.dumps(body, ensure_ascii=False).encode("utf-8"), "application/json; charset=utf-8", extra)

        def _read_json(self) -> dict[str, Any]:
            length = int(self.headers.get("Content-Length") or "0")
            if length > 131072:
                raise AuthError(413, "payload_too_large", "요청 본문이 너무 큽니다.")
            if length <= 0:
                return {}
            return json.loads(self.rfile.read(length).decode("utf-8"))

        def _check_origin(self) -> None:
            if not origin_allowed(self.headers.get("Origin"), self.headers.get("Host")):
                raise AuthError(403, "origin_rejected", "허용되지 않은 Origin 요청입니다.")

        def _require_auth(self) -> str | None:
            sid = self._get_sid()
            if not app.pin_guard.pin_required:
                sess, _ = app.lock.ensure_session(sid, self._client_ip())
                return sess.sid
            if not app.lock.is_authenticated(sid):
                raise AuthError(401, "auth_required", "팀 PIN 로그인이 필요합니다.")
            app.lock.touch_session(sid)
            return sid

        def _serve_static(self, rel_name: str) -> None:
            fpath = (STATIC_DIR / rel_name).resolve()
            if not str(fpath).startswith(str(STATIC_DIR.resolve())) or not fpath.is_file():
                return self._send_json(404, {"ok": False, "code": "not_found"})
            ctype = mimetypes.guess_type(str(fpath))[0] or "application/octet-stream"
            if ctype.startswith("text/") or ctype in ("application/javascript",):
                ctype += "; charset=utf-8"
            self._send_bytes(200, fpath.read_bytes(), ctype, {"Cache-Control": "no-cache"})

        def do_GET(self) -> None:
            parsed = urllib.parse.urlparse(self.path)
            path = parsed.path
            qs = urllib.parse.parse_qs(parsed.query)

            if path == "/robots.txt":
                return self._send_bytes(200, b"User-agent: *\nDisallow: /\n", "text/plain; charset=utf-8")
            if path == "/api/health":
                return self._send_json(200, {"ok": True})
            if path in ("/", "/index.html"):
                return self._serve_static("index.html")
            if path in ("/style.css", "/app.js", "/viz3d.js"):
                return self._serve_static(path.lstrip("/"))
            if path == "/api/auth/status":
                sid = self._get_sid()
                authed = (not app.pin_guard.pin_required) or app.lock.is_authenticated(sid)
                sess = app.lock.get_session(sid) if authed else None
                return self._send_json(
                    200,
                    {
                        "ok": True,
                        "pin_required": app.pin_guard.pin_required,
                        "authenticated": authed,
                        "name": sess.name if sess else None,
                    },
                )

            try:
                sid = self._require_auth()
            except AuthError as exc:
                return self._send_json(exc.status, {"ok": False, "code": exc.code, "message": exc.message})

            nonce = (qs.get("tab_nonce") or [self.headers.get("X-Tab-Nonce", "")])[0]

            if path == "/api/state":
                return self._send_json(200, app.build_state(viewer_sid=sid, viewer_nonce=nonce))
            if path == "/api/dataset/stats":
                return self._send_json(200, app.vision.dataset_stats())
            if path.startswith("/api/dataset/preview/"):
                fid = path.rsplit("/", 1)[-1]
                jpg = app.vision.get_frozen_preview(fid)
                if jpg is None:
                    return self._send_json(404, {"ok": False, "code": "preview_not_found"})
                return self._send_bytes(200, jpg, "image/jpeg", {"Cache-Control": "no-store"})
            if path.startswith("/api/sort/select_preview/"):
                sel_id = path.rsplit("/", 1)[-1]
                jpg = app.vision.get_selection_preview(sel_id)
                if jpg is None:
                    return self._send_json(404, {"ok": False, "code": "preview_not_found"})
                return self._send_bytes(200, jpg, "image/jpeg", {"Cache-Control": "no-store"})
            if path.startswith("/api/sort/artifact/"):
                key = path.rsplit("/", 1)[-1]
                return self._serve_sort_artifact(key)
            if path == "/api/snapshot":
                view = (qs.get("view") or ["overlay"])[0]
                if view not in ("overlay", "raw", "depth"):
                    view = "overlay"
                bundle = app.vision.get_latest_bundle()
                if bundle is None:
                    return self._send_json(503, {"ok": False, "code": "no_frame", "message": "카메라 첫 프레임을 대기 중입니다."})
                age = time.monotonic() - bundle.t_capture_mono
                jpg = bundle.raw_jpeg if view == "raw" else (bundle.depth_jpeg if view == "depth" else bundle.overlay_jpeg)
                extra = {
                    "Cache-Control": "no-store, no-cache, must-revalidate",
                    "X-Frame-Id": str(bundle.frame_id),
                    "X-Frame-Stale": "1" if age > 2.0 else "0",
                }
                return self._send_bytes(200, jpg, "image/jpeg", extra)
            if path in ("/stream/overlay.mjpg", "/stream/raw.mjpg", "/stream/depth.mjpg"):
                view = path.split("/")[-1].replace(".mjpg", "")
                return self._handle_mjpeg(view)
            if path == "/api/events":
                return self._handle_sse(sid, nonce)
            return self._send_json(404, {"ok": False, "code": "not_found"})

        def _serve_sort_artifact(self, key: str) -> None:
            st_robot = app.bridge.cached_status()
            bins = st_robot.get("sort_bins") or {}
            arts = st_robot.get("sort_artifacts") or {}
            tmp_map = {
                "view2": Path("/tmp/can_view2.jpg"),
                "verify_after": Path("/tmp/can_verify_after.jpg"),
                "post_bin": Path("/tmp/post_throw_bin.jpg"),
                "post_table": Path("/tmp/post_throw_table.jpg"),
            }
            fpath: Path | None = None
            is_record_file = False
            if key in tmp_map:
                fpath = tmp_map[key]
            elif key in ("scan_pet", "scan_can", "scan_other"):
                bcls = key.split("_", 1)[1]
                raw_p = arts.get(key) or (bins.get(bcls) or {}).get("scan_overlay_path")
                if raw_p:
                    fpath = Path(str(raw_p))
            elif key in ("landing_contact", "landing_post", "landing_pre"):
                raw_p = arts.get(key)
                if raw_p:
                    fpath = Path(str(raw_p))
                    is_record_file = True
            else:
                return self._send_json(404, {"ok": False, "code": "artifact_not_found"})

            if fpath is None:
                return self._send_json(404, {"ok": False, "code": "artifact_missing"})
            try:
                lst = os.lstat(fpath)
            except OSError:
                return self._send_json(404, {"ok": False, "code": "artifact_missing"})
            if not stat.S_ISREG(lst.st_mode):
                return self._send_json(403, {"ok": False, "code": "artifact_rejected"})
            real_p = fpath.resolve()
            if is_record_file:
                allowed_dir = (app.project_root / "records" / "bench" / "throw_bench").resolve()
                if not str(real_p).startswith(str(allowed_dir) + os.sep):
                    return self._send_json(403, {"ok": False, "code": "artifact_outside_records"})
            elif lst.st_uid != os.getuid():
                return self._send_json(403, {"ok": False, "code": "artifact_owner_mismatch"})
            ctype = "image/png" if real_p.suffix.lower() == ".png" else "image/jpeg"
            self._send_bytes(200, real_p.read_bytes(), ctype, {"Cache-Control": "no-store"})

        def _handle_mjpeg(self, view: str) -> None:
            if not app.mjpeg_sem.acquire(blocking=False):
                return self._send_json(503, {"ok": False, "code": "stream_limit", "message": "동시 영상 접속 한도를 초과했습니다."})
            try:
                bundle = app.vision.get_latest_bundle()
                if bundle is None:
                    return self._send_json(503, {"ok": False, "code": "no_frame", "message": "카메라 첫 프레임 대기 중"})
                self.send_response(200)
                self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
                self.send_header("Cache-Control", "no-store, no-cache, must-revalidate")
                self.send_header("Pragma", "no-cache")
                self.send_header("X-Accel-Buffering", "no")
                self.send_header("Connection", "close")
                self._common_headers()
                self.end_headers()
                last_id = -1
                while not app._stop_event.is_set():
                    t0 = time.monotonic()
                    fid, jpg, stale = app.vision.wait_next_jpeg(view, last_id, timeout_s=2.0)
                    if stale or jpg is None:
                        continue
                    last_id = fid
                    header = (
                        b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
                        + str(len(jpg)).encode("ascii")
                        + b"\r\n\r\n"
                    )
                    self.wfile.write(header + jpg + b"\r\n")
                    self.wfile.flush()
                    elapsed = time.monotonic() - t0
                    if elapsed < MJPEG_MIN_INTERVAL_S:
                        time.sleep(MJPEG_MIN_INTERVAL_S - elapsed)
            except (BrokenPipeError, ConnectionResetError, TimeoutError, OSError):
                pass
            finally:
                app.mjpeg_sem.release()

        def _handle_sse(self, sid: str | None, nonce: str) -> None:
            if not app.sse_sem.acquire(blocking=False):
                return self._send_json(503, {"ok": False, "code": "sse_limit", "message": "동시 이벤트 구독 한도를 초과했습니다."})
            try:
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                self.send_header("Cache-Control", "no-store, no-cache, must-revalidate")
                self.send_header("X-Accel-Buffering", "no")
                self.send_header("Connection", "keep-alive")
                self._common_headers()
                self.end_headers()
                last_ping = 0.0
                while not app._stop_event.is_set():
                    state = app.build_state(viewer_sid=sid, viewer_nonce=nonce)
                    chunk = f"data: {json.dumps(state, ensure_ascii=False)}\n\n".encode("utf-8")
                    self.wfile.write(chunk)
                    now = time.monotonic()
                    if now - last_ping >= SSE_HEARTBEAT_S:
                        self.wfile.write(b": ping\n\n")
                        last_ping = now
                    self.wfile.flush()
                    time.sleep(SSE_INTERVAL_S)
            except (BrokenPipeError, ConnectionResetError, TimeoutError, OSError):
                pass
            finally:
                app.sse_sem.release()

        def do_POST(self) -> None:
            path = urllib.parse.urlparse(self.path).path
            try:
                self._check_origin()
                payload = self._read_json()
                client_ip = self._client_ip()

                if path == "/api/auth/login":
                    app.pin_guard.verify(payload.get("pin"), client_ip)
                    sess = app.lock.mark_authenticated(
                        self._get_sid(),
                        client_ip,
                        name=payload.get("name"),
                        tab_nonce=payload.get("tab_nonce"),
                    )
                    return self._send_json(
                        200,
                        {"ok": True, "name": sess.name, "authenticated": True},
                        set_cookie=self._cookie_header(sess.sid),
                    )

                if path == "/api/auth/logout":
                    app.lock.logout(self._get_sid())
                    return self._send_json(
                        200,
                        {"ok": True, "authenticated": False},
                        set_cookie=self._cookie_header("deleted", max_age=0),
                    )

                # Universal STOP: allowed for ANY authenticated viewer OR direct LAN/Tailscale/local caller.
                if path == "/api/robot/estop":
                    sid = self._get_sid()
                    authed = (not app.pin_guard.pin_required) or app.lock.is_authenticated(sid)
                    if not authed and not self._is_local_direct():
                        raise AuthError(401, "auth_required", "외부 경로 정지 요청은 로그인된 팀원만 가능합니다.")
                    sess = app.lock.get_session(sid) if sid else None
                    actor = sanitize_name(payload.get("actor") or (sess.name if sess else None), f"ip-{client_ip}")
                    reason = str(payload.get("reason") or "web_stop_request")[:80]
                    gen = app.lock.trigger_stop(actor, reason=reason)
                    b_status, b_body = app.bridge.post("/estop", {"actor": actor, "reason": reason, "generation": gen}, timeout=2.5)
                    return self._send_json(
                        200 if b_status < 500 else 503,
                        {"ok": b_status < 500, "generation": gen, "bridge": b_body, "lock": app.lock.snapshot(sid, payload.get("tab_nonce"))},
                    )

                sid = self._require_auth()
                nonce = str(payload.get("tab_nonce") or self.headers.get("X-Tab-Nonce") or "")
                sess = app.lock.get_session(sid)
                actor_name = sess.name if sess else f"ip-{client_ip}"

                if path == "/api/lock/acquire":
                    snap = app.lock.acquire(sid, str(payload.get("name") or actor_name), client_ip, nonce)
                    return self._send_json(200, {"ok": True, "lock": snap})
                if path == "/api/lock/heartbeat":
                    visible = bool(payload.get("visible", True))
                    snap = app.lock.heartbeat(sid, nonce, visible=visible)
                    if not visible and app.bridge.cached_status().get("sort_job", {}).get("running"):
                        app.bridge.send_heartbeat(int(snap["generation"]), bool(snap["armed"]))
                    return self._send_json(200, {"ok": True, "lock": snap})
                if path == "/api/lock/release":
                    snap = app.lock.release(sid, nonce)
                    if app.bridge.cached_status().get("sort_job", {}).get("running"):
                        app.bridge.send_heartbeat(int(snap["generation"]), False)
                    return self._send_json(200, {"ok": True, "lock": snap})
                if path == "/api/lock/takeover":
                    app.pin_guard.verify(payload.get("pin"), client_ip)
                    fresh = app.bridge.poll_status()
                    busy = bool(fresh.get("busy", False) or (fresh.get("sort_job") or {}).get("running", False))
                    snap = app.lock.takeover(sid, str(payload.get("name") or actor_name), client_ip, nonce, robot_busy=busy)
                    return self._send_json(200, {"ok": True, "lock": snap})
                if path == "/api/robot/arm":
                    armed = bool(payload.get("armed", False))
                    ext_latched = bool(app.bridge.cached_status().get("stop_latched", False))
                    snap = app.lock.set_arm(sid, nonce, armed, external_stop_latched=ext_latched)
                    app.bridge.send_heartbeat(int(snap["generation"]), bool(snap["armed"]))
                    return self._send_json(200, {"ok": True, "lock": snap})
                if path == "/api/internal/verify_sort_job":
                    peer_ip = self._peer_ip()
                    has_proxy = bool(
                        self.headers.get("CF-Connecting-IP")
                        or self.headers.get("CF-Ray")
                        or self.headers.get("X-Forwarded-For")
                    )
                    if not is_loopback_ip(peer_ip) or has_proxy:
                        raise AuthError(403, "loopback_only", "내부 작업 검증은 로컬 루프백에서만 가능합니다.")
                    b_status, b_body = app.bridge.post(
                        "/sort/verify_job",
                        {"job_id": str(payload.get("job_id", "")), "job_token": str(payload.get("job_token", ""))},
                        timeout=3.0,
                    )
                    return self._send_json(b_status, b_body)
                if path == "/api/sort/select":
                    fresh_robot = app.bridge.poll_status()
                    try:
                        sel = app.vision.select_detection_at_pixel(
                            u=payload.get("u"),
                            v=payload.get("v"),
                            det_idx=payload.get("det_idx"),
                            frame_id=payload.get("frame_id"),
                            track_id=payload.get("track_id"),
                            tol_px=float(payload.get("tol_px", 28.0)),
                            robot_snapshot=fresh_robot,
                        )
                    except ValueError as exc:
                        raise AuthError(400, "select_rejected", str(exc)) from exc
                    return self._send_json(200, {"ok": True, "selection": sel})
                if path == "/api/sort/ballistics_3d":
                    res = app.compute_ballistics_3d(payload)
                    return self._send_json(200, res)
                if path == "/api/sort/start":
                    meta = app.lock.validate_command(
                        sid,
                        nonce,
                        expected_generation=payload.get("generation"),
                        require_armed=True,
                    )
                    cmd_id = str(payload.get("cmd_id") or uuid.uuid4().hex[:12])
                    fwd = {
                        **payload,
                        "cmd_id": cmd_id,
                        "generation": meta["generation"],
                        "armed": True,
                        "deadline_mono": time.monotonic() + 5.0,
                    }
                    app.bridge.send_heartbeat(meta["generation"], True)
                    b_status, b_body = app.bridge.post("/sort/start", fwd, timeout=5.0)
                    level = "info" if b_status < 400 else "warn"
                    app.audit.add(
                        level,
                        actor_name,
                        "sort_start",
                        json.dumps({k: v for k, v in payload.items() if k != "tab_nonce"}, ensure_ascii=False)[:180],
                    )
                    return self._send_json(b_status, b_body)
                if path == "/api/robot/reset_stop":
                    snap_now = app.lock.snapshot(sid, nonce)
                    if not snap_now["is_holder"]:
                        raise AuthError(403, "not_lock_holder", "제어권 보유자만 정지 잠금을 해제할 수 있습니다.")
                    b_status, b_body = app.bridge.post("/reset_stop", {"actor": actor_name})
                    if b_status >= 400:
                        return self._send_json(b_status, b_body)
                    snap = app.lock.clear_stop(sid, nonce)
                    return self._send_json(200, {"ok": True, "lock": snap, "bridge": b_body})

                if path == "/api/robot/ros_cmd_mode":
                    snap_now = app.lock.snapshot(sid, nonce)
                    if snap_now["holder_name"] is not None and not snap_now["is_holder"]:
                        raise AuthError(423, "lock_held", f"제어권 보유자('{snap_now['holder_name']}')만 ROS 원격 허용을 바꿀 수 있습니다.")
                    enabled = bool(payload.get("enabled", False))
                    b_status, b_body = app.bridge.post("/ros_cmd_mode", {"enabled": enabled})
                    if b_status < 400:
                        app.audit.add("warn", actor_name, "ros_cmd_mode", f"enabled={enabled}")
                    return self._send_json(b_status, b_body)

                if path == "/api/vision/config":
                    snap_now = app.lock.snapshot(sid, nonce)
                    if snap_now["holder_name"] is not None and not snap_now["is_holder"]:
                        raise AuthError(423, "lock_held", f"제어권 보유자('{snap_now['holder_name']}')만 비전 설정을 변경할 수 있습니다.")
                    try:
                        cfg = app.vision.update_config(payload)
                    except ValueError as exc:
                        raise AuthError(400, "invalid_config", str(exc)) from exc
                    app.audit.add("info", actor_name, "vision_config", json.dumps(cfg, ensure_ascii=False))
                    return self._send_json(200, {"ok": True, "config": cfg})

                if path == "/api/dataset/freeze":
                    info = app.vision.freeze_current(robot_snapshot=app.bridge.cached_status())
                    return self._send_json(200, {"ok": True, **info})
                if path == "/api/dataset/commit":
                    label = str(payload.get("label", "unlabeled"))
                    if label not in DATASET_LABELS:
                        raise AuthError(400, "invalid_label", f"허용되지 않는 라벨: {label}")
                    try:
                        res = app.vision.commit_freeze(str(payload.get("freeze_id", "")), label, str(payload.get("note", "")), actor_name)
                    except KeyError as exc:
                        raise AuthError(404, "freeze_missing", str(exc)) from exc
                    app.audit.add("info", actor_name, "dataset_saved", f"{label} ({res['folder']})")
                    return self._send_json(200, {"ok": True, **res})
                if path == "/api/dataset/capture":
                    label = str(payload.get("label", "unlabeled"))
                    if label not in DATASET_LABELS:
                        raise AuthError(400, "invalid_label", f"허용되지 않는 라벨: {label}")
                    res = app.vision.capture_now(label, str(payload.get("note", "")), actor_name, robot_snapshot=app.bridge.cached_status())
                    app.audit.add("info", actor_name, "dataset_saved", f"{label} ({res['folder']})")
                    return self._send_json(200, {"ok": True, **res})

                # Gated robot / gripper commands: require lock, generation, not stop_latched, and ARM.
                bridge_routes = {
                    "/api/robot/move_joint": "/move_joint",
                    "/api/robot/jog_joint": "/jog_joint",
                    "/api/robot/jog_cartesian": "/jog_cartesian",
                    "/api/robot/preset": "/preset",
                    "/api/robot/gripper": "/gripper",
                }
                if path in bridge_routes:
                    is_gripper_read = path == "/api/robot/gripper" and str(payload.get("action", "")).lower() == "read"
                    if is_gripper_read:
                        snap_now = app.lock.snapshot(sid, nonce)
                        if snap_now["holder_name"] is not None and not snap_now["is_holder"]:
                            raise AuthError(403, "not_lock_holder", "제어권 보유자만 그리퍼 조회를 실행할 수 있습니다.")
                        b_status, b_body = app.bridge.post("/gripper", {"action": "read"})
                        return self._send_json(b_status, b_body)
                    meta = app.lock.validate_command(
                        sid,
                        nonce,
                        expected_generation=payload.get("generation"),
                        require_armed=True,
                    )
                    cmd_id = str(payload.get("cmd_id") or uuid.uuid4().hex[:12])
                    fwd = {
                        **payload,
                        "cmd_id": cmd_id,
                        "generation": meta["generation"],
                        "armed": True,
                        "deadline_mono": time.monotonic() + 5.0,
                    }
                    app.bridge.send_heartbeat(meta["generation"], True)
                    b_status, b_body = app.bridge.post(bridge_routes[path], fwd, timeout=4.0)
                    level = "info" if b_status < 400 else "warn"
                    app.audit.add(level, actor_name, path.rsplit("/", 1)[-1], json.dumps({k: v for k, v in b_body.items() if k != "bridge"}, ensure_ascii=False)[:180])
                    return self._send_json(b_status, b_body)

                return self._send_json(404, {"ok": False, "code": "not_found"})
            except AuthError as exc:
                return self._send_json(exc.status, {"ok": False, "code": exc.code, "message": exc.message})
            except Exception as exc:
                return self._send_json(400, {"ok": False, "code": "bad_request", "message": str(exc)[:200]})

    return Handler


def main() -> int:
    ap = argparse.ArgumentParser(description="E0509 + D455F multi-user dashboard server")
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=8090)
    ap.add_argument("--project-root", default=str(_REPO_ROOT))
    ap.add_argument("--bridge-unix-socket", default="")
    ap.add_argument("--bridge-host", default="127.0.0.1")
    ap.add_argument("--bridge-port", type=int, default=8091)
    ap.add_argument("--bridge-token-file", default="/tmp/final-project-dashboard/bridge_token")
    ap.add_argument("--pin-file", default="/tmp/final-project-dashboard/pin.txt")
    ap.add_argument("--allow-no-pin", action="store_true")
    ap.add_argument("--mock-camera", action="store_true")
    args = ap.parse_args()

    token = os.environ.get("BRIDGE_TOKEN", "").strip()
    if not token and args.bridge_token_file and Path(args.bridge_token_file).exists():
        token = Path(args.bridge_token_file).read_text(encoding="utf-8").strip()

    audit = AuditLog()
    pin_guard = PinGuard(pin_file=args.pin_file, allow_no_pin=args.allow_no_pin)
    lock = ControlLock(audit=audit)
    bridge = BridgeClient(
        unix_socket=args.bridge_unix_socket,
        host=args.bridge_host,
        port=args.bridge_port,
        token=token,
    )
    vision = VisionWorker(
        project_root=Path(args.project_root),
        mock_camera=args.mock_camera,
        robot_snapshot_fn=bridge.cached_status,
    )
    app = DashboardApp(Path(args.project_root), vision, bridge, pin_guard, lock, audit)
    app.start()

    httpd = DashboardHTTPServer((args.host, args.port), make_handler(app))
    print(f"dashboard server listening http://{args.host}:{args.port} mock_camera={args.mock_camera} pin_required={pin_guard.pin_required}", flush=True)

    def _sig_handler(*_a: Any) -> None:
        threading.Thread(target=httpd.shutdown, daemon=True).start()

    signal.signal(signal.SIGTERM, _sig_handler)
    signal.signal(signal.SIGINT, _sig_handler)
    try:
        httpd.serve_forever()
    finally:
        app.stop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
