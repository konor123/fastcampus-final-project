"""Offline checks for slow_camera.py (no camera, no robot)."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import slow_camera as sc  # noqa: E402


def _cam(bursts):
    cam = sc.SlowCamera()
    it = iter(bursts)

    def burst(max_frames):
        b = next(it)
        if isinstance(b, Exception):
            raise b
        return [np.full((2, 2), v) for v in b][:max_frames]

    cam.burst = burst
    return cam


def test_collects_over_restarts_and_drops_first_frame_of_each_start(monkeypatch):
    monkeypatch.setattr(sc.time, "sleep", lambda s: None)
    got = _cam([[0, 1, 2], [], RuntimeError("io"), [0, 3], [0, 4, 5, 6]]).grab_distinct_raw_frames(n=5)
    assert [int(im[0, 0]) for _, im in got] == [1, 2, 3, 4, 5]
    assert [fid for fid, _ in got] == [1, 2, 3, 4, 5]


def test_gives_up_when_no_frames(monkeypatch):
    monkeypatch.setattr(sc, "COLLECT_TIMEOUT_S", 0.0)
    with pytest.raises(RuntimeError, match="사진 부족"):
        _cam([[]] * 9).grab_distinct_raw_frames(n=10)


def test_preflight_sees_missing_camera():
    from sort_task.core.guards import evaluate_preflight_dashboard

    cam = sc.SlowCamera()
    cam.connected = lambda: True
    evaluate_preflight_dashboard(cam.get_state())
    cam.connected = lambda: False
    with pytest.raises(RuntimeError):
        evaluate_preflight_dashboard(cam.get_state())


def test_refuses_real_throws():
    with pytest.raises(SystemExit):
        sc.main(["pick-and-throw"])
