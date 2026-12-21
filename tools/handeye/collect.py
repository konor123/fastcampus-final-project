#!/usr/bin/env python3
"""Eye-in-hand data collection: E0509 + wrist D455F + 6 ArUco (4X4_50) markers on the table.

Moves the flange through poses that orbit a pivot point near the marker sheet,
starting from the CURRENT pose (taken as home). At each pose it saves the color
image and the measured flange pose. No TCP is assumed: posx is read with no TCP set.

  python3 collect.py --dry-run        # print planned poses only, no motion
  python3 collect.py --out data/run1  # move and capture
"""
import argparse, json, os, sys, time

import numpy as np
import cv2
import pyrealsense2 as rs
import rclpy
from rclpy.node import Node
from scipy.spatial.transform import Rotation as R
from dsr_msgs2.srv import MoveLine, GetCurrentPosx, MoveStop

NS = '/dsr01'
VEL = [50.0, 15.0]     # mm/s, deg/s
ACC = [100.0, 30.0]
PIVOT_DIST = 420.0     # mm along tool z from flange to pivot (near the sheet)
MAX_DROP = 0.0         # flange may never go lower than home z - MAX_DROP (mm)
MAX_XY = 160.0         # mm from home in x and y
MIN_X = 250.0          # keep the flange away from the robot base (mm)
ARUCO = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
IDS = set(range(6, 12))


def posx_to_T(p):
    T = np.eye(4)
    T[:3, :3] = R.from_euler('ZYZ', p[3:6], degrees=True).as_matrix()
    T[:3, 3] = p[:3]
    return T


def T_to_posx(T):
    e = R.from_matrix(T[:3, :3]).as_euler('ZYZ', degrees=True)
    return [*T[:3, 3].tolist(), *e.tolist()]


def plan(home):
    Th = posx_to_T(home)
    pivot = Th[:3, :3] @ np.array([0, 0, PIVOT_DIST]) + Th[:3, 3]
    deltas = [(0, 0, 0, 0)]
    for tilt in (12, 20):
        for az in range(0, 360, 45 if tilt == 20 else 90):
            deltas.append((tilt, az, 0, 0))
    for spin in (-30, 30):
        deltas.append((0, 0, spin, 0))
        deltas.append((15, 45 + (spin > 0) * 180, spin, 0))
    for back in (60, 120):  # farther away along tool -z
        deltas.append((0, 0, 0, back))
        deltas.append((20, 135 + (back > 60) * 180, 0, back))
    poses = []
    for tilt, az, spin, back in deltas:
        axis = np.array([np.cos(np.radians(az)), np.sin(np.radians(az)), 0.0])
        Rd = R.from_rotvec(np.radians(tilt) * axis).as_matrix()
        Rn = Rd @ Th[:3, :3] @ R.from_euler('z', spin, degrees=True).as_matrix()
        dist = PIVOT_DIST + back
        pos = pivot - Rn @ np.array([0, 0, dist])
        if pos[2] < home[2] - MAX_DROP:  # back off along tool -z until high enough
            zdir = -(Rn @ np.array([0, 0, 1.0]))
            pos = pos + zdir * ((home[2] - MAX_DROP - pos[2]) / zdir[2])
        T = np.eye(4); T[:3, :3] = Rn; T[:3, 3] = pos
        p = T_to_posx(T)
        ok = abs(p[0] - home[0]) <= MAX_XY and abs(p[1] - home[1]) <= MAX_XY and p[0] >= MIN_X
        poses.append((p, ok, (tilt, az, spin, back)))
    return poses


class Robot(Node):
    def __init__(self):
        super().__init__('handeye_collect')
        self.ml = self.create_client(MoveLine, f'{NS}/motion/move_line')
        self.gp = self.create_client(GetCurrentPosx, f'{NS}/aux_control/get_current_posx')
        self.st = self.create_client(MoveStop, f'{NS}/motion/move_stop')
        for c in (self.ml, self.gp, self.st):
            if not c.wait_for_service(timeout_sec=5):
                sys.exit(f'service {c.srv_name} not available: is the driver running?')

    def call(self, cli, req, timeout=60):
        f = cli.call_async(req)
        rclpy.spin_until_future_complete(self, f, timeout_sec=timeout)
        if not f.done():
            raise RuntimeError(f'{cli.srv_name} timed out')
        return f.result()

    def posx(self):
        r = self.call(self.gp, GetCurrentPosx.Request(ref=0), 5)
        return list(r.task_pos_info[0].data[:6])

    def move(self, p):
        req = MoveLine.Request(pos=p, vel=VEL, acc=ACC, ref=0, mode=0, sync_type=0)
        if not self.call(self.ml, req).success:
            raise RuntimeError('move_line failed')

    def stop(self):
        try:
            self.call(self.st, MoveStop.Request(stop_mode=1), 3)
        except Exception:
            pass


def camera():
    p = rs.pipeline(); c = rs.config()
    c.enable_stream(rs.stream.color, 1280, 800, rs.format.bgr8, 30)
    prof = p.start(c)
    i = prof.get_stream(rs.stream.color).as_video_stream_profile().get_intrinsics()
    dev = prof.get_device()
    K = [[i.fx, 0, i.ppx], [0, i.fy, i.ppy], [0, 0, 1]]
    meta = dict(serial=dev.get_info(rs.camera_info.serial_number), width=i.width, height=i.height,
                K=K, dist=list(i.coeffs), model=str(i.model))
    return p, meta


def grab(pipe, n=8):
    for _ in range(n):
        f = pipe.wait_for_frames().get_color_frame()
    return np.asanyarray(f.get_data()).copy()


def detect(img):
    c, ids, _ = cv2.aruco.detectMarkers(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), ARUCO,
                                        parameters=cv2.aruco.DetectorParameters_create())
    return [] if ids is None else [int(i) for i in ids.ravel() if int(i) in IDS]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--dry-run', action='store_true')
    ap.add_argument('--out', default='data/run1')
    a = ap.parse_args()

    rclpy.init()
    rob = Robot()
    home = rob.posx()
    poses = plan(home)
    print('home', np.round(home, 1))
    for k, (p, ok, d) in enumerate(poses):
        print(f'{k:2d} {"OK " if ok else "SKIP"} tilt/az/spin/back={d} ->', np.round(p, 1))
    if a.dry_run:
        return

    os.makedirs(a.out, exist_ok=True)
    pipe, meta = camera()
    json.dump(meta, open(os.path.join(a.out, 'camera.json'), 'w'), indent=1)
    rec = []
    try:
        for k, (p, ok, d) in enumerate(poses):
            if not ok:
                continue
            print(f'[{k}] moving ...', flush=True)
            rob.move(p)
            time.sleep(0.8)
            img = grab(pipe)
            meas = rob.posx()
            ids = detect(img)
            name = f'{k:02d}.png'
            cv2.imwrite(os.path.join(a.out, name), img)
            rec.append(dict(i=k, image=name, flange_posx=meas, cmd_posx=p, ids=ids))
            print(f'[{k}] markers {ids}', flush=True)
        print('returning home')
        rob.move(home)
    except BaseException as e:
        print('ABORT:', e)
        rob.stop()
        raise
    finally:
        json.dump(dict(home=home, poses=rec), open(os.path.join(a.out, 'poses.json'), 'w'), indent=1)
        pipe.stop()
    print(f'saved {len(rec)} samples to {a.out}')


if __name__ == '__main__':
    main()
