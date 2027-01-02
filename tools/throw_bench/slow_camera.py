#!/usr/bin/env python3
"""Run sort_task scan-bin / stage-a without the dashboard, for a D455F on a slow USB 2 link.

On a bad link the camera delivers a few sharp frames after each start and then stalls, so this
restarts the stream until enough frames are collected. The robot stands still meanwhile.

  ~/doosan_ws/.venv_cal/bin/python tools/throw_bench/slow_camera.py camera-test
  ~/doosan_ws/.venv_cal/bin/python tools/throw_bench/slow_camera.py scan-bin --profile long_late ...
"""
from __future__ import annotations

import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
for _p in ("sort_motion", "sort_perception", "sort_task"):
    sys.path.insert(0, str(ROOT / "src" / _p))

import numpy as np  # noqa: E402

SERIAL = "341522302478"
STALL_S = 2.5
WARMUP_FRAMES = 1  # the first frame after a start can still have the wrong exposure
COLLECT_TIMEOUT_S = 150.0


def realsense_burst(max_frames: int) -> list[np.ndarray]:
    """One stream start: 1280x800 colour frames until the stream stalls or max_frames is reached."""
    import pyrealsense2 as rs

    pipe, cfg = rs.pipeline(), rs.config()
    cfg.enable_device(SERIAL)
    cfg.enable_stream(rs.stream.color, 1280, 800, rs.format.bgr8, 8)
    cfg.enable_stream(rs.stream.depth, 640, 480, rs.format.z16, 5)
    frames: list[np.ndarray] = []
    seen: set[int] = set()
    pipe.start(cfg)
    try:
        last = time.monotonic()
        while time.monotonic() - last < STALL_S and len(frames) < max_frames:
            ok, fs = pipe.try_wait_for_frames(500)
            cf = fs.get_color_frame() if ok else None
            if cf and cf.get_frame_number() not in seen:
                seen.add(cf.get_frame_number())
                frames.append(np.asanyarray(cf.get_data()).copy())
                last = time.monotonic()
    finally:
        pipe.stop()
    return frames


def camera_connected() -> bool:
    import pyrealsense2 as rs

    ctx = rs.context()
    for _ in range(10):
        if any(d.get_info(rs.camera_info.serial_number) == SERIAL for d in ctx.query_devices()):
            return True
        time.sleep(0.5)
    return False


class SlowCamera:
    """Stands in for LocalDashboardClient in scan-bin and stage-a."""

    burst = staticmethod(realsense_burst)
    connected = staticmethod(camera_connected)

    def __init__(self, *_args, **_kw) -> None:
        self._fid = 0

    def __enter__(self) -> "SlowCamera":
        return self

    def __exit__(self, *_exc) -> None:
        pass

    def get_state(self) -> dict:
        ok = self.connected()
        return {"lock": {}, "robot": {}, "vision": {"connected": ok, "serial_ok": ok, "frame_id": self._fid}}

    def wait_fresh_state(self, **_kw) -> dict:
        return {"vision": {"frame_id": self._fid}}

    def grab_distinct_raw_frames(self, n: int = 10, min_frame_id: int = 0, timeout_s: float = 0.0):
        """n frames, all captured after this call (the slow link needs more than the caller's timeout)."""
        out: list[tuple[int, np.ndarray]] = []
        end = time.monotonic() + COLLECT_TIMEOUT_S
        while len(out) < n:
            if time.monotonic() > end:
                raise RuntimeError(f"카메라 사진 부족: {COLLECT_TIMEOUT_S:.0f}초 동안 {len(out)}/{n}장")
            try:
                got = self.burst(n - len(out) + WARMUP_FRAMES)[WARMUP_FRAMES:]
            except RuntimeError as exc:
                print(f"  카메라 다시 시작: {exc}", flush=True)
                time.sleep(1.0)
                continue
            for img in got:
                self._fid += 1
                out.append((self._fid, img))
            print(f"  사진 {len(out)}/{n}", flush=True)
        return out


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv[:1] == ["camera-test"]:
        t0 = time.monotonic()
        frames = SlowCamera().grab_distinct_raw_frames(n=10)
        print(f"사진 {len(frames)}장, {time.monotonic() - t0:.0f}초")
        return 0
    if not {"scan-bin", "stage-a"} & set(argv) or "pick-and-throw" in argv:
        raise SystemExit("scan-bin, stage-a, camera-test만 지원합니다.")
    from sort_task import cli
    from sort_task.bench import workflows

    workflows.LocalDashboardClient = SlowCamera
    # The floor bins are seen from SCAN_Y_DOWN; starting there saves two minutes of slow photos.
    workflows.SCAN_Y_POSES = sorted(workflows.SCAN_Y_POSES, key=lambda p: p[0] != "SCAN_Y_DOWN")
    return int(cli.main(argv) or 0)


if __name__ == "__main__":
    sys.exit(main())
