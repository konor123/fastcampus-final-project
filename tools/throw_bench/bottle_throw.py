#!/usr/bin/env python3
"""Pick a lying PET bottle and throw it into the PET bin, with the slow camera and no dashboard.

  prepare  compute the throw from a PET bin scan and a measured 100 % empty swing; connects to nothing
  timed    from that plan, make one with a given speed that opens the gripper at a fixed time; connects to nothing
  swing    run the plan with an empty hand and measure when the gripper signal really went out
  pick     find the bottle, grasp, lift, check, then put it back (no throw)
  open-test  close and open the gripper on the lying bottle, arm still, and record how fast the fingers open
  throw    the same as pick, but throws instead of putting it back

Source ROS first, then run with ~/doosan_ws/.venv_cal/bin/python. The motion itself is sort_task pick-and-throw.
Objects may lie in any direction and several may be on the table: the one with the most free space is picked first.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
import shutil
import subprocess
import sys
import tempfile
from datetime import datetime, timezone
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import empty_swing as es  # noqa: E402  (also puts the sort_* packages on sys.path)
import open_test  # noqa: E402
from slow_camera import SlowCamera  # noqa: E402

from sort_motion.core.limits import E0509_DEFAULT_ACC_DPS2, E0509_MAX_VEL_DPS, J1_SECTOR_BOUNDS  # noqa: E402
from sort_motion.core.profiles import build_whip_waypoints, flip_wrist  # noqa: E402
from sort_perception.core.can_locator import CLASS_TAG_IDS, DEFAULT_Z_TABLE_MM  # noqa: E402

# The dashboard PET values (0.25, 0.96) sent this bottle over the bin on the first real throw (2027-01-02).
K_DRAG, V_EFF = 0.10, 1.0
TAU_GRIPPER_S = 0.255
GRASP_Z_MM = 155.0  # flange height: fingertips 15 mm above the table, about 20 mm below the bottle axis
BOTTLE_DIAMETER_MM = 72.0
GRASP_MA = 280
ONLY_AT_RADIUS_MM = 40.0
# long_fast at speed 1.0: times the default acceleration; time and flange speed from empty swings at 50 and 75 % (2027-01-02).
FAST_ACC, FAST_T_S, FAST_FLANGE_MPS, FAST_MAX_SPEED = 2.0, 0.60, 2.53, 0.93  # 2.53 m/s would trip the 2.5 m/s safety stop
OPEN_MA = 550  # 280/550 mA with J6=+90 is the setting that released the bottle without snagging (pet_t6)
YOLO_PYTHON = Path.home() / "vision_workspace/.venv/bin/python"
MODEL = es.ROOT / "models/yolo11s_seg_3class_pet_can_other/best.pt"
LOG_DIR = Path.home() / "throw_logs"


def prepare(scan_json: Path, swing_json: Path, out: Path, j6: int, k_drag: float = K_DRAG, v_eff: float = V_EFF) -> dict:
    scan = json.loads(scan_json.read_text(encoding="utf-8"))["scan"]
    if scan["tag_id"] != CLASS_TAG_IDS["pet"]:
        raise ValueError(f"PET 통 스캔이 아닙니다 (tag {scan['tag_id']})")
    swing = json.loads(swing_json.read_text(encoding="utf-8"))
    if "plan_used" in swing:  # record of a real throw: the same arm motion, measured with the bottle in the hand
        t = swing["throw"]
        swing = {"ok": t["marker"] == 250 and t["fired"] == 1, "plan": {"speed_percent": 100.0, **swing["plan_used"]}, "swing": t}
    if not swing["ok"] or swing["plan"]["speed_percent"] != 100.0:
        raise ValueError("정상으로 끝난 100% 빈손 스윙 기록이 필요합니다.")
    with swing_json.with_suffix(".csv").open(encoding="utf-8") as fp:
        rows = [[float(v) for v in r] for r in list(csv.reader(fp))[1:]]
    # The bottle is held lower in the hand than a standing can, so its centre moves slower for the same swing.
    com_m = (GRASP_Z_MM - (DEFAULT_Z_TABLE_MM + BOTTLE_DIAMETER_MM / 2)) / 1000.0
    plan = es.refine_plan_from_stage_a(
        {**swing["plan"], "com_z_offset_m": com_m}, es.even_times([r[0] for r in rows]), [r[1:] for r in rows],
        swing["swing"]["q_fire_j5_drl"], scan["g_xyz_m"], tau_gripper_s=TAU_GRIPPER_S, k_drag=k_drag, v_eff=v_eff,
    )
    if not plan.get("feasible"):
        raise ValueError(f"계획 불가: {plan.get('detail') or plan.get('reason')}")
    doc = {
        "ts": datetime.now(timezone.utc).isoformat(), "ok": True, "tag_id": scan["tag_id"], "g_xyz_m": scan["g_xyz_m"],
        "scan_pose_posj_deg": scan["pose_posj_deg"], "swing_json": str(swing_json),
        "refined_plan": flip_wrist(plan) if j6 > 0 else plan,
    }
    out.write_text(json.dumps(doc, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return doc


def timed_plan(doc: dict, vel_scale: float, open_delay_s: float, trig_j5_deg: float) -> dict:
    """Same path at vel_scale, gripper opened open_delay_s after the swing command. trig_j5_deg is only the expected J5."""
    lo, hi = es.vel_scale_range(doc["refined_plan"]["profile"])
    if not lo <= vel_scale <= hi:
        raise ValueError(f"vel_scale 범위 오류: {vel_scale} ({lo}..{hi})")
    p = dict(doc["refined_plan"])
    ratio = vel_scale / p["vel_scale"]
    vel, acc = es.long_vel_acc_for_scale(vel_scale)
    # Landing predictions of the planner do not hold for this bottle, so do not carry them over.
    p = {k: v for k, v in p.items() if not k.startswith(("pred_", "rel_", "release_", "flight")) and k != "stage_a_measured"}
    p.update(vel_scale=vel_scale, vel_dps=vel, acc_dps2=acc, open_delay_s=open_delay_s, trig_j5_deg=trig_j5_deg,
             T_est_s=round(p["T_est_s"] / ratio, 4), v_flange_est_mps=round(p["v_flange_est_mps"] * ratio, 3))
    return {**doc, "refined_plan": p}


def push_plan(doc: dict, vel_scale: float, open_delay_s: float, trig_j5_deg: float) -> dict:
    """Swing long_push for the bin of doc. The planner's search is for cans, so speed and signal time are given by hand."""
    plan = es.plan_whip_throw(doc["g_xyz_m"], tau_lead_s=es.TAU_LEAD_S, profile="long_push", k_drag=K_DRAG, v_eff=V_EFF)
    if not plan.get("feasible"):
        raise ValueError(f"계획 불가: {plan.get('detail') or plan.get('reason')}")
    plan["com_z_offset_m"] = doc["refined_plan"]["com_z_offset_m"]
    return timed_plan({**doc, "swing_json": None, "note": "long_push", "refined_plan": flip_wrist(plan)}, vel_scale, open_delay_s, trig_j5_deg)


def fast_plan(doc: dict, speed: float, open_delay_s: float, trig_j5_deg: float) -> dict:
    """Swing long_fast for the bin of doc. Lower speed is the same path slower."""
    if not 0.4 <= speed <= FAST_MAX_SPEED:
        raise ValueError(f"speed 범위 오류: {speed} (0.4..{FAST_MAX_SPEED})")
    r = math.hypot(*doc["g_xyz_m"][:2])
    if not 1.50 <= r <= 1.68:
        raise ValueError(f"통 거리 {r:.2f} m: long_fast는 1.50~1.68 m에서만 씁니다.")
    j1 = math.degrees(math.atan2(doc["g_xyz_m"][1], doc["g_xyz_m"][0]))
    lo, hi = J1_SECTOR_BOUNDS
    if not lo <= j1 <= hi:
        raise ValueError(f"통 방향 J1 {j1:.0f}° ({lo}..{hi})")
    old = doc["refined_plan"]
    plan = {
        "g_xyz_m": doc["g_xyz_m"], "R_bin_m": round(r, 4), "j1_throw_deg": round(j1, 3), "profile": "long_fast", "mode": "long_fast",
        "feasible": True, "reason": "OK", "com_z_offset_m": old["com_z_offset_m"], "k_drag": old["k_drag"], "v_eff": old["v_eff"],
        "vel_scale": round(es.vel_scale_range("long_fast")[1] * speed, 4),
        "vel_dps": [round(v * speed, 1) for v in E0509_MAX_VEL_DPS],
        "acc_dps2": [round(FAST_ACC * a * speed**2, 1) for a in E0509_DEFAULT_ACC_DPS2],
        "T_est_s": round(FAST_T_S / speed, 4), "v_flange_est_mps": round(FAST_FLANGE_MPS * speed, 3),
        "open_delay_s": open_delay_s, "trig_j5_deg": trig_j5_deg,
        "waypoints": build_whip_waypoints(j1, profile="long_fast"),
    }
    return {**doc, "swing_json": None, "note": "long_fast", "refined_plan": flip_wrist(plan)}


class Yolo:
    def __init__(self) -> None:
        self.proc = subprocess.Popen(
            [str(YOLO_PYTHON), str(Path(__file__).with_name("yolo_worker.py")), str(MODEL)],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, text=True,
        )
        self._read("READY")
        self.tmp = Path(tempfile.mkdtemp(prefix="bottle_yolo_")) / "frame.png"

    def _read(self, prefix: str) -> str:
        for line in self.proc.stdout:
            if line.startswith(prefix):
                return line[len(prefix):]
        raise RuntimeError("YOLO 프로그램이 종료되었습니다.")

    def __call__(self, img) -> list[dict]:
        cv2.imwrite(str(self.tmp), img)
        self.proc.stdin.write(f"{self.tmp}\n")
        self.proc.stdin.flush()
        dets = json.loads(self._read("DET "))
        with np.load(self.tmp.with_suffix(".npz")) as z:
            return [{**d, "mask": z[f"m{i}"]} for i, d in enumerate(dets)]

    def close(self) -> None:
        self.proc.stdin.close()
        self.proc.wait(timeout=10)
        shutil.rmtree(self.tmp.parent)


def make_camera(detect, log_dir: Path, stamp: str):
    class BottleCamera(SlowCamera):
        shots = 0

        def wait_fresh_state(self, **_kw) -> dict:
            fid, self._img = self.grab_distinct_raw_frames(n=2)[-1]
            dets = detect(self._img)
            cv2.imwrite(str(log_dir / f"bottle_{stamp}_{self.shots}.jpg"), self._img)
            print(f"  인식 {self.shots}: " + ", ".join(f"{d['cls_name']} {d['conf']:.2f}" for d in dets), flush=True)
            self.shots += 1
            return {"vision": {"frame_id": fid, "detections": dets}}

        def grab_raw_snapshot(self):
            return self._fid, self._img

    return BottleCamera


def choose_only(real, only_at, photo: Path):
    """add_grasp_plans that leaves only the object at only_at (x, y in mm) pickable, or nothing for only_at=None (look)."""
    views = []

    def plans(dets, img, *a, **kw):
        out = real(dets, img, *a, **kw)
        views.append(1)
        if len(views) > 2:  # after the lift: nothing is chosen any more
            return out
        pic = img.copy()
        for n, d in enumerate([d for d in out if "grasp" in d], 1):
            g = d["grasp"]
            hit = only_at is not None and np.hypot(g["X_mm"] - only_at[0], g["Y_mm"] - only_at[1]) <= ONLY_AT_RADIUS_MM
            print(f"  {n}번: x {g['X_mm']:.0f}, y {g['Y_mm']:.0f} mm{' <- 이 물체만 집음' if hit else ''}", flush=True)
            u, v = (int(c) for c in g["grasp_uv"])
            cv2.circle(pic, (u, v), 34, (0, 200, 0) if hit else (0, 0, 255), -1)
            cv2.putText(pic, str(n), (u - 16, v + 18), cv2.FONT_HERSHEY_SIMPLEX, 1.6, (255, 255, 255), 4)
            if not hit:
                d["cls_name"] = "blocked"
                d.pop("grasp")
        cv2.imwrite(str(photo.with_name(f"{photo.stem}_{len(views)}.jpg")), pic)
        return out

    return plans


def run(stage_json: Path, throw: bool, log_dir: Path, detect, grasp_ma: int = GRASP_MA, only_at=None, look: bool = False,
        open_currents: list[int] | None = None) -> int:
    from sort_task import cli
    from sort_task.bench import workflows as wf

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    wf.LocalDashboardClient = make_camera(detect, log_dir, stamp)
    grasp_ok: list[bool] = []
    real_verify = wf.evaluate_grasp_verify

    def verify(grasp, lift, dets, uv, **kw):
        # The held bottle hangs in view near its old pixel, but looks too wide to pick, so it is "blocked" by now.
        gv, ok = real_verify(grasp, lift, dets, uv, **kw)
        grasp_ok.append(ok)
        if not throw:
            print(f"집기 {'성공' if ok else '실패'}. 던지지 않고 제자리에 내려놓습니다.", flush=True)
        return gv, ok and throw  # a failed check makes the workflow put the object back and return HOME

    wf.evaluate_grasp_verify = verify
    real_gripper, tests = wf.run_gripper_drl, []
    if open_currents:
        path = log_dir / f"open_test_{stamp}.json"
        wf.run_gripper_drl = open_test.make_gripper(
            real_gripper, open_currents, tests, lambda: path.write_text(json.dumps(tests, indent=1), encoding="utf-8"))
    real_plans = wf.add_grasp_plans
    if look or only_at is not None:
        wf.add_grasp_plans = choose_only(real_plans, None if look else only_at, log_dir / f"choose_{stamp}.jpg")
    try:
        code = cli.main([
            "--out-dir", str(log_dir), "pick-and-throw", "--stage-a-json", str(stage_json), "--target-cls", "pet",
            "--nominal-height-mm", str(BOTTLE_DIAMETER_MM), "--grasp-z-override", str(GRASP_Z_MM), "--grasp-current-ma", str(grasp_ma),
            "--open-current-ma", str(OPEN_MA), "--no-landing-cam", "--require-vision-verify",
        ])
    finally:
        wf.evaluate_grasp_verify = real_verify
        wf.add_grasp_plans = real_plans
        wf.run_gripper_drl = real_gripper
    if open_currents:
        return 0 if code == 4 and len(tests) == len(open_currents) else code or 1
    if look and code == 6:  # nothing was allowed to be picked: the arm only looked and went HOME
        return 0
    if not throw and code == 4:
        return 0 if grasp_ok == [True] else 4
    return code


def empty_swing(stage_json: Path, log_dir: Path) -> int:
    import rclpy

    plan = json.loads(stage_json.read_text(encoding="utf-8"))["refined_plan"]
    plan = {**plan, "speed_percent": 100.0 * plan["vel_scale"] / es.vel_scale_range(plan["profile"])[1]}
    rclpy.init()
    node = rclpy.create_node("bottle_empty_swing")
    try:
        bot = es.DoosanBenchClient(node, es.DEFAULT_NS)
        es.preflight(bot, change_mode=True)
        es.check_at_home(bot.get_current_posj())
        out = es.execute(bot, es.JointStateRecorder(node, es.DEFAULT_NS), node, rclpy, plan, log_dir)
        s = out["swing"]
        print(f"결과 {'정상' if out['ok'] else '확인 필요'}: 스윙 {s['T_move_s']:.2f} s, {s['v_flange_peak_mps']:.2f} m/s, {out.get('signal_timing')}")
        return 0 if out["ok"] else 3
    except BaseException:
        print("중단: 로봇 정지 명령을 보냅니다.", flush=True)
        node.destroy_node()
        stop_robot()
        raise
    finally:
        if rclpy.ok():
            node.destroy_node()
            rclpy.shutdown()


def stop_robot() -> None:
    import rclpy

    if not rclpy.ok():
        rclpy.init()
    node = rclpy.create_node("bottle_throw_stop")
    bot = es.DoosanBenchClient(node, es.DEFAULT_NS)
    for stop in (bot.drl_stop, bot.move_stop):
        try:
            stop()
        except Exception as exc:
            print(f"정지 명령 실패: {exc}")
    node.destroy_node()
    rclpy.shutdown()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=("prepare", "timed", "push-plan", "fast-plan", "swing", "look", "pick", "open-test", "throw"))
    ap.add_argument("--scan-json", type=Path, default=LOG_DIR / "scan_pet.json")
    ap.add_argument("--swing-json", type=Path, help="prepare: empty_swing_*_100pct_*.json or marker_pet_throw_*.json")
    ap.add_argument("--k-drag", type=float, default=K_DRAG)
    ap.add_argument("--v-eff", type=float, default=V_EFF)
    ap.add_argument("--stage-json", type=Path, default=LOG_DIR / "pet_throw_plan.json")
    ap.add_argument("--out-json", type=Path, help="timed/push-plan: write here instead of over --stage-json")
    ap.add_argument("--vel-scale", type=float, default=0.45, help="fast-plan: share of the full speed, 0.4..0.93")
    ap.add_argument("--open-delay-s", type=float)
    ap.add_argument("--hold-margin", type=int, choices=range(10, 101), metavar="10..100",
                    help="timed/push-plan: closing target this far past the fingers before the swing, so they open at once")
    ap.add_argument("--trig-j5-deg", type=float, default=-65.0, help="timed: J5 expected at the signal")
    ap.add_argument("--grasp-ma", type=int, default=GRASP_MA, help="pick/throw: lower squeezes the bottle less, so it comes free sooner")
    ap.add_argument("--open-currents", type=int, nargs="+", default=[550, 650] * 5, help="open-test: one opening per value (mA)")
    ap.add_argument("--only-at", type=float, nargs=2, metavar=("X_MM", "Y_MM"), help="pick/throw: only the object lying here (see look)")
    ap.add_argument("--j6", type=int, choices=(-90, 90), default=90)
    args = ap.parse_args(argv)
    if args.cmd == "prepare":
        if args.swing_json is None:
            ap.error("prepare에는 --swing-json이 필요합니다.")
        p = prepare(args.scan_json, args.swing_json, args.stage_json, args.j6, args.k_drag, args.v_eff)["refined_plan"]
        print(f"{p['profile']}: 통 {p['R_bin_m']:.2f} m, 손목 끝 최고 {p['v_flange_est_mps']:.2f} m/s, "
              f"그리퍼 신호 J5 {p['trig_j5_deg']:.1f}°, 50 ms 오차 시 {p['release_err_50ms_worst_mm']:.0f} mm")
        return 0
    if args.cmd in ("timed", "push-plan", "fast-plan"):
        if args.open_delay_s is None:
            ap.error(f"{args.cmd}에는 --open-delay-s가 필요합니다.")
        make = {"timed": timed_plan, "push-plan": push_plan, "fast-plan": fast_plan}[args.cmd]
        doc = make(json.loads(args.stage_json.read_text(encoding="utf-8")), args.vel_scale, args.open_delay_s, args.trig_j5_deg)
        if args.hold_margin is not None:
            doc["refined_plan"]["hold_margin_pulse"] = args.hold_margin
        (args.out_json or args.stage_json).write_text(json.dumps(doc, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
        p = doc["refined_plan"]
        print(f"{p['profile']}: 스윙 {p['T_est_s']:.2f} s, 손목 끝 최고 {p['v_flange_est_mps']:.2f} m/s, 명령 {p['open_delay_s']:.3f} s 뒤 개방")
        return 0
    if args.cmd == "swing":
        return empty_swing(args.stage_json, LOG_DIR)
    yolo = Yolo()
    try:
        return run(args.stage_json, args.cmd == "throw", LOG_DIR, yolo, args.grasp_ma, args.only_at, args.cmd == "look",
                   args.open_currents if args.cmd == "open-test" else None)
    except BaseException:
        print("중단: 로봇 정지 명령을 보냅니다. 로봇은 그 자리에 멈춰 있습니다.", flush=True)
        stop_robot()
        raise
    finally:
        yolo.close()


if __name__ == "__main__":
    sys.exit(main())
