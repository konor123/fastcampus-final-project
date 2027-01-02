"""Offline checks for empty_swing.py (no ROS, no robot)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import empty_swing as es  # noqa: E402


@pytest.mark.parametrize("profile", ["long", "long_late", "long_opt"])
def test_slow_plan_keeps_path_and_scales_time(profile):
    full = es.build_plan(profile, [0.0, 1.45, -0.02], 100.0)
    half = es.build_plan(profile, [0.0, 1.45, -0.02], 50.0)
    assert full["v_flange_est_mps"] <= 2.38
    assert half["waypoints"] == full["waypoints"] and half["trig_j5_deg"] == full["trig_j5_deg"]
    assert half["T_est_s"] == pytest.approx(2 * full["T_est_s"], rel=1e-3)
    for vh, vf, ah, af in zip(half["vel_dps"], full["vel_dps"], half["acc_dps2"], full["acc_dps2"]):
        assert vh == pytest.approx(vf / 2, abs=0.01) and ah == pytest.approx(af / 4, abs=0.01)


def test_rejects_unsafe_input():
    for speed in (0.0, 20.0, 101.0):
        with pytest.raises(ValueError):
            es.build_plan("long_late", [0.0, 1.45, -0.02], speed)
    with pytest.raises(ValueError):
        es.build_plan("long_late", [0.0, 2.5, -0.02], 50.0)
    with pytest.raises(RuntimeError):
        es.check_at_home([0.0, 0.0, 90.0, 0.0, 86.0, 0.0])
    es.check_at_home([0.0, 0.0, 90.0, 0.0, 89.0, 0.0])


def test_scan_json_sets_direction(tmp_path, capsys):
    f = tmp_path / "scan.json"
    f.write_text('{"scan": {"g_xyz_m": [0.18, 1.6155, -0.3957]}}')
    assert es.main(["--scan-json", str(f)]) == 0
    assert "J1 84" in capsys.readouterr().out


def test_default_connects_to_nothing(capsys):
    assert es.main([]) == 0
    assert "연결하지 않았습니다" in capsys.readouterr().out
    assert "rclpy" not in sys.modules


def test_flange_peak_ignores_arrival_jitter():
    import math

    import numpy as np

    n = 200
    posj = [[0.0, 0.0, 90.0, 0.0, 90.0, 0.0] for _ in range(n)]
    for i in range(n):
        posj[i][0] = 0.5 * i  # 50 deg/s about J1, flange radius 0.373 m
    t = np.arange(n) * 0.01
    t[50:58] = t[57] + np.arange(-7, 1) * 0.0007  # a late bunch
    assert es.flange_peak_even(t.tolist(), posj) == pytest.approx(math.radians(50) * 0.373, rel=0.01)
    assert es.flange_peak_even((t * 1.1).tolist(), posj) is None


def test_preflight_rejects_robot_not_ready():
    class Bot:
        def __init__(self, **kw):
            self.st = {"robot_state": 1, "robot_mode": 1, "drl_state": 1, "alarm_level": 0,
                       "alarm_group": 0, "alarm_index": 0, **kw}

        def get_status(self):
            return self.st

    assert es.preflight(Bot(), change_mode=False)["robot_state"] == 1
    for bad in ({"robot_state": 3}, {"alarm_level": 3}, {"drl_state": 0}):
        with pytest.raises(RuntimeError):
            es.preflight(Bot(**bad), change_mode=False)


def test_history_add_takes_numbers_from_the_log_once(tmp_path):
    import history

    (tmp_path / "history.json").write_text('{"tests": []}', encoding="utf-8")
    log = tmp_path / "s.json"
    log.write_text(json.dumps({"ts": "2027-01-02T04:19:58+00:00", "plan": {"profile": "long_late", "v_flange_est_mps": 1.0, "open_delay_s": 0.9},
                               "swing": {"T_move_s": 2.0, "drl_lag_s": 0.0501, "q_fire_j5_drl": -71}}), encoding="utf-8")
    log.with_suffix(".csv").write_text("t,j1,j2,j3,j4,j5,j6\n" + "".join(f"{i * 0.01},0,0,90,0,{90 + i * 0.5},0\n" for i in range(50)), encoding="utf-8")
    t = history.add(log, tmp_path, title="t", outcome="ok")
    assert (t["time"], t["kind"], t["release"], t["lag_ms"], t["fire_j5_deg"]) == ("2027-01-02 13:19", "swing", "time", None, -71)
    assert t["speed_mps"] > 0
    with pytest.raises(ValueError, match="이미"):
        history.add(log, tmp_path, title="t")
