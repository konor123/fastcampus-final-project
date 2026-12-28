"""Local dashboard HTTP client for live 1280x800 snapshots and YOLO detections."""
from __future__ import annotations

import http.client
import json
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np

DEFAULT_PIN_FILE = Path("/tmp/final-project-dashboard/pin.txt")


class LocalDashboardClient:
    """Reads live 1280x800 frames and YOLO detections from local dashboard."""

    def __init__(self, host: str = "127.0.0.1", port: int = 8090, pin_file: Path = DEFAULT_PIN_FILE):
        self.host = host
        self.port = int(port)
        self.pin_file = Path(pin_file)
        self._cookie: str | None = None

    def _conn(self, timeout: float = 5.0) -> http.client.HTTPConnection:
        return http.client.HTTPConnection(self.host, self.port, timeout=timeout)

    def login(self) -> None:
        pin = self.pin_file.read_text(encoding="utf-8").strip()
        conn = self._conn()
        try:
            body = json.dumps({"pin": pin, "name": "throw-agent"}).encode("utf-8")
            conn.request(
                "POST",
                "/api/auth/login",
                body=body,
                headers={"Content-Type": "application/json", "Origin": f"http://{self.host}:{self.port}"},
            )
            resp = conn.getresponse()
            raw = resp.read()
            if resp.status != 200:
                raise RuntimeError(f"대시보드 로컬 로그인 실패: HTTP {resp.status}")
            ck = resp.getheader("Set-Cookie", "")
            self._cookie = ck.split(";", 1)[0]
            _ = raw
        finally:
            conn.close()

    def close(self) -> None:
        if not self._cookie:
            return
        conn = self._conn(timeout=3.0)
        try:
            conn.request(
                "POST",
                "/api/auth/logout",
                body=b"{}",
                headers={
                    "Content-Type": "application/json",
                    "Cookie": self._cookie,
                    "Origin": f"http://{self.host}:{self.port}",
                },
            )
            conn.getresponse().read()
        except Exception:
            pass
        finally:
            self._cookie = None
            conn.close()

    def __enter__(self) -> "LocalDashboardClient":
        self.login()
        return self

    def __exit__(self, *args) -> None:
        self.close()

    def get_state(self) -> dict[str, Any]:
        last_err: Exception | None = None
        for attempt in range(3):
            conn = self._conn()
            try:
                conn.request("GET", "/api/state", headers={"Cookie": self._cookie or ""})
                resp = conn.getresponse()
                data = resp.read()
                if resp.status == 401 and attempt < 2:
                    conn.close()
                    self.login()
                    continue
                if resp.status != 200:
                    raise RuntimeError(f"/api/state 실패: HTTP {resp.status}")
                return json.loads(data.decode("utf-8"))
            except (ConnectionError, http.client.HTTPException, OSError) as exc:
                last_err = exc
                if attempt < 2:
                    time.sleep(0.2)
                    try:
                        self.login()
                    except Exception:
                        pass
            finally:
                try:
                    conn.close()
                except Exception:
                    pass
        raise RuntimeError(f"/api/state 연결 실패: {last_err}")

    def wait_fresh_state(self, min_frame_id: int = 0, min_advances: int = 3, timeout_s: float = 5.0) -> dict[str, Any]:
        start_fid = min_frame_id
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            st = self.get_state()
            vis = st.get("vision", {})
            fid = int(vis.get("frame_id") or 0)
            if start_fid == 0 and fid > 0:
                start_fid = fid
            if fid >= start_fid + min_advances and not vis.get("stale", False):
                return st
            time.sleep(0.08)
        raise RuntimeError("대시보드 신규 프레임 대기 시간 초과")

    def grab_raw_snapshot(self) -> tuple[int, np.ndarray]:
        last_err: Exception | None = None
        for attempt in range(3):
            conn = self._conn()
            try:
                conn.request("GET", "/api/snapshot?view=raw", headers={"Cookie": self._cookie or ""})
                resp = conn.getresponse()
                data = resp.read()
                if resp.status == 401 and attempt < 2:
                    conn.close()
                    self.login()
                    continue
                if resp.status != 200:
                    raise RuntimeError(f"/api/snapshot 실패: HTTP {resp.status}")
                fid = int(resp.getheader("X-Frame-Id") or "0")
                stale = resp.getheader("X-Frame-Stale") == "1"
                if stale:
                    raise RuntimeError("카메라 프레임 stale")
                arr = np.frombuffer(data, dtype=np.uint8)
                img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
                if img is None:
                    raise RuntimeError("JPEG 디코딩 실패")
                return fid, img
            except (ConnectionError, http.client.HTTPException, OSError) as exc:
                last_err = exc
                if attempt < 2:
                    time.sleep(0.2)
                    try:
                        self.login()
                    except Exception:
                        pass
            finally:
                try:
                    conn.close()
                except Exception:
                    pass
        raise RuntimeError(f"/api/snapshot 연결 실패: {last_err}")

    def grab_distinct_raw_frames(self, n: int = 10, min_frame_id: int = 0, timeout_s: float = 6.0) -> list[tuple[int, np.ndarray]]:
        frames: list[tuple[int, np.ndarray]] = []
        last_fid = int(min_frame_id)
        deadline = time.monotonic() + timeout_s
        while len(frames) < n and time.monotonic() < deadline:
            fid, img = self.grab_raw_snapshot()
            if fid > last_fid:
                frames.append((fid, img))
                last_fid = fid
            else:
                time.sleep(0.04)
        if len(frames) < n:
            raise RuntimeError(f"프레임 {n}장 수집 실패 ({len(frames)}장)")
        return frames

    def verify_sort_job(self, job_id: str, job_token: str) -> bool:
        """Verify one-time bridge-issued sort job credentials over loopback."""
        if not job_id or not job_token:
            return False
        conn = self._conn(timeout=4.0)
        try:
            body = json.dumps({"job_id": str(job_id), "job_token": str(job_token)}).encode("utf-8")
            conn.request(
                "POST",
                "/api/internal/verify_sort_job",
                body=body,
                headers={
                    "Content-Type": "application/json",
                    "Cookie": self._cookie or "",
                    "Origin": f"http://{self.host}:{self.port}",
                },
            )
            resp = conn.getresponse()
            raw = resp.read()
            if resp.status != 200:
                return False
            parsed = json.loads(raw.decode("utf-8")) if raw else {}
            return bool(parsed.get("ok"))
        except Exception:
            return False
        finally:
            conn.close()
