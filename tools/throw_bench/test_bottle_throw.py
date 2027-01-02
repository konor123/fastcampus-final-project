import json
import sys
import types
from pathlib import Path

import cv2
import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bottle_throw as bt  # noqa: E402
import empty_swing as es  # noqa: E402
from sort_motion.core.kinematics import fk_e0509  # noqa: E402
from sort_motion.core.limits import WHIP_S_GRID, WHIP_U_GRID  # noqa: E402
from sort_motion.motion_adapter import posx_to_T  # noqa: E402
from sort_perception.core.calibration import find_default_cal_dir, load_verified_calibration  # noqa: E402
from sort_task.bench import workflows as wf  # noqa: E402

G_PET = [-0.108, 1.588, -0.386]
HOME_PX = [373.0, 0.0, 404.5, 0.0, 180.0, 0.0]


@pytest.fixture
def stage_json(tmp_path):
    plan = {**es.build_plan("long_late", G_PET, 100.0), "g_xyz_m": G_PET}
    a, b = np.array(plan["waypoints"]["p_start"]), np.array(plan["waypoints"]["p_end"])
    t = np.arange(0, plan["T_est_s"] + 0.4, 0.01)
    s = np.interp((t - 0.1) / plan["T_est_s"], WHIP_U_GRID, WHIP_S_GRID)
    lines = ["t,j1,j2,j3,j4,j5,j6"] + [",".join(map(str, [ti, *(a + si * (b - a))])) for ti, si in zip(t, s)]
    (tmp_path / "swing.csv").write_text("\n".join(lines))
    (tmp_path / "swing.json").write_text(json.dumps({"ok": True, "plan": plan, "swing": {"q_fire_j5_drl": -84}}))
    (tmp_path / "scan.json").write_text(json.dumps(
        {"scan": {"tag_id": 0, "g_xyz_m": G_PET, "pose_posj_deg": [90.0, -15.0, 75.0, 0.0, 65.0, 90.0]}}))
    bt.prepare(tmp_path / "scan.json", tmp_path / "swing.json", tmp_path / "plan.json", 90)
    return tmp_path / "plan.json"


def test_prepare_flips_wrist_only(stage_json):
    p = json.loads(stage_json.read_text())["refined_plan"]
    assert p["waypoints"]["p_start"][5] == p["waypoints"]["p_end"][5] == 90.0
    assert p["com_z_offset_m"] == pytest.approx(0.1447)
    assert p["v_flange_est_mps"] < 2.39
    for name in ("p_start", "p_end"):
        q = p["waypoints"][name]
        assert np.allclose(fk_e0509(q)[0], fk_e0509([*q[:5], -90.0])[0])


def test_prepare_rejects_other_bin(tmp_path):
    (tmp_path / "s.json").write_text(json.dumps({"scan": {"tag_id": 1}}))
    with pytest.raises(ValueError, match="PET"):
        bt.prepare(tmp_path / "s.json", tmp_path / "x.json", tmp_path / "o.json", 90)


class World:
    """Robot and camera stand-ins: a bottle lying at a known place, seen through the real calibration."""

    def __init__(self, monkeypatch, others=(), slips=False, soft=()):
        self.px, self.held, self.threw, self.log, self.slips = list(HOME_PX), False, False, [], slips
        self.bottle, self.first_uv = np.array([400.0, 30.0]), None
        self.objects = [("pet", 400.0, 30.0, 90.0), *others]  # class, x, y, direction of the long axis; the first one gets picked
        self.soft = list(soft)  # finger positions read while holding
        self.plan = None
        self.cal = load_verified_calibration(find_default_cal_dir())
        monkeypatch.setitem(sys.modules, "rclpy", types.SimpleNamespace(
            init=lambda: None, shutdown=lambda: None,
            create_node=lambda _n: types.SimpleNamespace(destroy_node=lambda: None)))
        status = {"robot_state": 1, "robot_mode": 1, "drl_state": 3, "alarm_level": 0, "alarm_group": 0, "alarm_index": 0}
        bot = types.SimpleNamespace(
            get_status=lambda: status, get_current_posj=lambda: [0, 0, 90, 0, 90, 0], get_current_posx=lambda: list(self.px))
        monkeypatch.setattr(wf, "DoosanBenchClient", lambda *_a: bot)
        monkeypatch.setattr(wf, "JointStateRecorder", lambda *_a: None)
        monkeypatch.setattr(wf, "LocalDashboardClient", wf.LocalDashboardClient)
        monkeypatch.setattr(wf, "check_posx_vs_fk", lambda *_a: (0.0, 0.0))
        monkeypatch.setattr(wf.time, "sleep", lambda _s: None)
        monkeypatch.setattr(wf, "move_joint_settled", self.move_joint)
        monkeypatch.setattr(wf, "move_line", self.move_line)
        monkeypatch.setattr(wf, "run_gripper_drl", self.gripper)
        monkeypatch.setattr(wf, "run_whip_swing_drl", self.swing)
        monkeypatch.setattr(bt.SlowCamera, "burst", staticmethod(lambda n: [np.full((800, 1280, 3), 205, np.uint8)] * n))
        monkeypatch.setattr(bt.SlowCamera, "connected", staticmethod(lambda: True))

    def move_joint(self, _b, _r, _n, _rc, q, **_kw):
        self.px = list(HOME_PX)
        self.log.append(("joint", tuple(q)))

    def move_line(self, _b, px, **_kw):
        self.px = list(px)
        self.log.append(("line", tuple(px)))
        return True

    def gripper(self, _b, pulse, ma, context="", **_kw):
        self.log.append(("grip", context))
        self.ma = {**getattr(self, "ma", {}), context: ma}
        if context == "grasp":
            self.held = not self.slips and np.hypot(*(np.array(self.px[:2]) - self.bottle)) < 15
        elif pulse < 300:
            self.held = False
            self.opened = pulse
        now = self.soft.pop(0) if self.held and self.soft else 400
        return {"pos_pulse": (now if self.held else 680) if pulse >= 300 else pulse, "cur_ma": 250 if self.held else 20}

    def swing(self, *a, **kw):
        self.plan, self.hold = a[4], kw["pre_close_pulse"]
        self.threw = True
        self.held = False
        return {"marker": 250, "fired": 1, "final_pos_pulse": 0, "v_flange_peak_mps": 2.1, "times_rel": [0.0], "posj": [[0] * 6]}

    def detect(self, _img):
        out = []
        for k, (cls, x, y, deg) in enumerate(self.objects):
            m = np.zeros((800, 1280), np.uint8)
            if k == 0 and self.threw:
                continue
            if k == 0 and self.held:  # as in the first real pick: the held bottle fills the view near its old pixel
                u, v = self.first_uv
                m[max(0, int(v - 280)):int(v + 393), max(0, int(u - 180)):int(u + 267)] = 1
            else:
                T = np.linalg.inv(posx_to_T(self.px) @ self.cal["T_ee_cam"])
                a = np.radians(deg)
                ax, n = np.array([np.cos(a), np.sin(a)]), np.array([-np.sin(a), np.cos(a)])
                c = np.array([[*(np.array([x, y]) + sx * n * 36 + sy * ax * 110), 10.3]
                              for sx, sy in ((-1, -1), (1, -1), (1, 1), (-1, 1))]) / 1000
                uv = cv2.projectPoints(c, cv2.Rodrigues(T[:3, :3])[0], T[:3, 3], self.cal["K"], self.cal["dist"])[0]
                cv2.fillConvexPoly(m, uv.reshape(-1, 2).astype(np.int32), 1)
            ys, xs = np.nonzero(m)
            if len(xs) < 500:
                continue
            if k == 0 and self.first_uv is None:
                self.first_uv = ((xs.min() + xs.max()) / 2, (ys.min() + ys.max()) / 2)
            out.append({"cls_name": cls, "conf": 0.94 - 0.01 * k, "mask": m, "xyxy": [float(xs.min()), float(ys.min()), float(xs.max()), float(ys.max())]})
        return out


def grasp_xyz(w):
    i = w.log.index(("grip", "grasp"))
    return np.array(w.log[i - 1][1][:3])


def grasp_turn(w):
    """Gripper turn about base z at the grasp, compared with the HOME orientation."""
    i = w.log.index(("grip", "grasp"))
    return w.log[i - 1][1][3] - HOME_PX[3]


def test_pick_puts_the_bottle_back(monkeypatch, tmp_path, stage_json):
    w = World(monkeypatch)
    assert bt.run(stage_json, False, tmp_path, w.detect) == 0
    assert not w.threw and not w.held
    assert np.hypot(*(grasp_xyz(w)[:2] - w.bottle)) < 8.0
    assert grasp_xyz(w)[2] == bt.GRASP_Z_MM
    assert ("grip", "abort_release") in w.log
    assert w.log[-1] == ("joint", (0.0, 0.0, 90.0, 0.0, 90.0, 0.0))


def test_throw_swings_after_a_good_grasp(monkeypatch, tmp_path, stage_json):
    w = World(monkeypatch)
    assert bt.run(stage_json, True, tmp_path, w.detect) == 0
    assert w.threw


def test_lighter_grip_is_used_for_grasp_and_lift(monkeypatch, tmp_path, stage_json):
    w = World(monkeypatch)
    assert bt.run(stage_json, True, tmp_path, w.detect, 150) == 0
    assert w.ma["grasp"] == w.ma["lift_hold_check"] == 150


def test_missed_grasp_never_throws(monkeypatch, tmp_path, stage_json):
    w = World(monkeypatch, slips=True)
    assert bt.run(stage_json, True, tmp_path, w.detect) == 4
    assert not w.threw


@pytest.mark.parametrize("deg", [0.0, 35.0, 90.0, 140.0])
def test_gripper_turns_to_the_bottle(monkeypatch, tmp_path, stage_json, deg):
    w = World(monkeypatch)
    w.objects[0] = ("pet", 400.0, 30.0, deg)
    assert bt.run(stage_json, True, tmp_path, w.detect) == 0
    turned = (deg - 90.0 + 90.0) % 180.0 - 90.0  # 90 deg needs no turn
    off = (grasp_turn(w) - turned + 90.0) % 180.0 - 90.0
    assert abs(off) < 3 and abs(grasp_turn(w)) <= 91
    assert np.hypot(*(grasp_xyz(w)[:2] - w.bottle)) < 8.0
    assert w.threw


def test_picks_the_free_bottle_among_others(monkeypatch, tmp_path, stage_json):
    w = World(monkeypatch, others=[("can", 300.0, -150.0, 40.0), ("pet", 520.0, -190.0, 0.0), ("pet", 520.0, -115.0, 0.0)])
    assert bt.run(stage_json, True, tmp_path, w.detect) == 0
    assert np.hypot(*(grasp_xyz(w)[:2] - w.bottle)) < 8.0


@pytest.mark.parametrize("gap, code", [(50.0, 0), (30.0, 0), (12.0, 6)])
def test_neighbour_only_blocks_when_the_fingers_do_not_fit(monkeypatch, tmp_path, stage_json, gap, code):
    """Free space beside 72 mm bottles: fully open needs about 42 mm, just wide enough about 34 mm."""
    w = World(monkeypatch, others=[("pet", 400.0 + 72.0 + gap + 7.0, 30.0, 90.0)])
    assert bt.run(stage_json, False, tmp_path, w.detect) == code
    if gap == 30.0:  # opened just enough for the bottle
        assert 120 < w.opened < 230
    elif code == 0:
        assert w.opened == 0


def test_crowded_table_goes_home_without_grasping(monkeypatch, tmp_path, stage_json):
    w = World(monkeypatch, others=[("pet", 475.0, 30.0, 90.0)])
    assert bt.run(stage_json, True, tmp_path, w.detect) == 6
    assert ("grip", "grasp") not in w.log and not w.threw
    assert w.log[-1] == ("joint", (0.0, 0.0, 90.0, 0.0, 90.0, 0.0))


def test_cap_pointing_up_turns_the_wrist_the_other_way(monkeypatch, tmp_path, stage_json):
    real = wf.add_grasp_plans

    def with_cap(side):
        def plans(*a, **kw):
            out = real(*a, **kw)
            for d in out:
                if "grasp" in d:
                    d["grasp"]["cap_side"] = side
            return out
        return plans

    j6 = []
    for side in (1, -1):
        w = World(monkeypatch)
        monkeypatch.setattr(wf, "add_grasp_plans", with_cap(side))
        assert bt.run(stage_json, True, tmp_path, w.detect) == 0
        j6.append({q[5] for q in (w.plan["waypoints"][k] for k in ("p_start", "p_end"))})
    assert j6 == [{90.0}, {-90.0}]


@pytest.mark.parametrize("reads, code", [([390, 440, 442], 0), ([390, 440, 470], 4), ([390, 480, 500], 4)])
def test_soft_bottle_is_thrown_only_when_the_fingers_stopped(monkeypatch, tmp_path, stage_json, reads, code):
    w = World(monkeypatch, soft=reads)
    assert bt.run(stage_json, True, tmp_path, w.detect) == code
    assert w.threw == (code == 0)


def test_bottle_left_on_the_table_is_still_noticed(monkeypatch, tmp_path, stage_json):
    w = World(monkeypatch)
    seen = []

    def detect(img):
        seen.append(w.detect(img) if not seen else seen[0])
        return [dict(d) for d in (seen[0] if w.held else w.detect(img))]

    assert bt.run(stage_json, True, tmp_path, detect) == 4
    assert not w.threw


def test_prepare_from_a_real_throw_slows_down_for_less_drag(tmp_path, stage_json):
    swing = json.loads((tmp_path / "swing.json").read_text())
    swing["plan"].pop("speed_percent")
    (tmp_path / "throw.json").write_text(json.dumps(
        {"plan_used": swing["plan"], "throw": {"marker": 250, "fired": 1, **swing["swing"]}}))
    (tmp_path / "throw.csv").write_text((tmp_path / "swing.csv").read_text())
    args = (tmp_path / "scan.json", tmp_path / "throw.json", tmp_path / "o.json", 90)
    slow, fast = bt.prepare(*args)["refined_plan"], bt.prepare(*args, 0.25, 0.96)["refined_plan"]
    assert slow["vel_scale"] < fast["vel_scale"] - 0.02
    assert slow["waypoints"]["p_start"][5] == 90.0


def test_timed_plan_slows_the_same_path(stage_json):
    doc = json.loads(stage_json.read_text())
    p = bt.timed_plan(doc, 0.45, 0.95, -65.0)["refined_plan"]
    assert p["waypoints"] == doc["refined_plan"]["waypoints"]
    assert p["v_flange_est_mps"] < doc["refined_plan"]["v_flange_est_mps"]
    assert p["open_delay_s"] == 0.95 and "pred_R_land_m" not in p
    with pytest.raises(ValueError, match="vel_scale"):
        bt.timed_plan(doc, 0.95, 0.95, -65.0)


def test_signal_timing_reads_j5_at_the_signal():
    t = [i * 0.01 for i in range(300)]
    posj = [[0, 0, 0, 0, -120 + max(0.0, ti - 1.0) * 100, 0] for ti in t]
    r = es.signal_timing(t, posj, {"10": 0.95, "101": 1.5})
    assert r["j5_at_signal_deg"] == pytest.approx(-70, abs=1)
    assert r["signal_after_cmd_s"] == 0.55 and r["onset_after_cmd_s"] == pytest.approx(0.05, abs=0.02)


def test_push_plan_keeps_hand_above_table_and_leaves_old_plan(tmp_path, stage_json):
    before = stage_json.read_text()
    out = tmp_path / "push.json"
    assert bt.main(["push-plan", "--stage-json", str(stage_json), "--out-json", str(out), "--vel-scale", "0.87", "--open-delay-s", "0.46"]) == 0
    assert stage_json.read_text() == before
    p = json.loads(out.read_text())["refined_plan"]
    assert p["profile"] == "long_push" and p["open_delay_s"] == 0.46 and p["v_flange_est_mps"] < 2.45
    a, b = (np.array(p["waypoints"][k]) for k in ("p_start", "p_end"))
    assert a[5] == b[5] == 90.0
    tip = np.array([es.fk_e0509(a + s * (b - a), 0.2)[0] for s in np.linspace(0, 1, 50)])
    assert tip[:, 2].min() > 0.10


def test_only_the_named_bottle_is_picked(monkeypatch, tmp_path, stage_json):
    others = [("pet", 400.0, -170.0, 90.0)]
    w = World(monkeypatch, others)
    assert bt.run(stage_json, True, tmp_path, w.detect, only_at=(400.0, 30.0)) == 0
    assert w.threw and np.hypot(*(grasp_xyz(w)[:2] - w.bottle)) < 8.0
    w = World(monkeypatch, others)
    assert bt.run(stage_json, True, tmp_path, w.detect, only_at=(300.0, 150.0)) == 6
    assert not w.threw and ("grip", "grasp") not in w.log


def test_look_only_takes_a_photo(monkeypatch, tmp_path, stage_json):
    w = World(monkeypatch)
    assert bt.run(stage_json, False, tmp_path, w.detect, look=True) == 0
    assert ("grip", "grasp") not in w.log and not w.threw
    assert w.log[-1] == ("joint", (0.0, 0.0, 90.0, 0.0, 90.0, 0.0))
    assert list(tmp_path.glob("choose_*_1.jpg"))


@pytest.mark.parametrize("margin, hold", [(None, None), (20, 420)])
def test_closing_target_moves_next_to_the_fingers_before_the_swing(monkeypatch, tmp_path, stage_json, margin, hold):
    doc = json.loads(stage_json.read_text())
    if margin is not None:
        doc["refined_plan"]["hold_margin_pulse"] = margin
    stage_json.write_text(json.dumps(doc))
    w = World(monkeypatch)
    assert bt.run(stage_json, True, tmp_path, w.detect) == 0
    assert w.hold == hold


from sort_motion.core.drl import render_whip_throw_drl  # noqa: E402


def test_fast_plan_scales_speed_and_stays_clear(stage_json):
    doc = json.loads(stage_json.read_text())
    g = np.array(doc["g_xyz_m"])
    at = lambda r: {**doc, "g_xyz_m": [*(g[:2] * r / np.hypot(*g[:2])).tolist(), float(g[2])]}  # noqa: E731
    for r, speed in ((1.40, 0.9), (1.75, 0.9), (1.59, 1.0), (1.59, 0.3)):
        with pytest.raises(ValueError):
            bt.fast_plan(at(r), speed, 0.31, -90.0)
    full, half = (bt.fast_plan(at(1.59), s, 0.31, -90.0)["refined_plan"] for s in (0.9, 0.45))
    assert full["profile"] == "long_fast" and full["v_flange_est_mps"] < 2.38 and full["acc_dps2"][4] == 729.0
    assert half["T_est_s"] == pytest.approx(2 * full["T_est_s"], abs=1e-3) and half["acc_dps2"][4] == pytest.approx(182.2, abs=0.1)
    path = [full["waypoints"][k] for k in ("p_mid_trans", "p_pre_start", "p_start", "p_end", "p_return_mid")]
    for a, b in zip(path, path[1:]):
        a, b = np.array(a), np.array(b)
        tip = np.array([es.fk_e0509(a + s * (b - a), 0.25)[0] for s in np.linspace(0, 1, 50)])
        assert tip[:, 2].min() > 0.15
    code = render_whip_throw_drl(full["waypoints"]["p_end"], full["vel_dps"], full["acc_dps2"], -90.0, open_delay_s=0.31)
    assert "wait(0.310)" in code
