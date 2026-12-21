#!/usr/bin/env python3
"""Solve eye-in-hand T_flange_cam from data saved by collect.py.

1. Per image: pose of each ArUco (60 mm, IPPE) in the camera.
2. Board layout: each marker's pose relative to marker 6, averaged over all images.
3. Per image: board pose by PnP on all visible corners (LM refined).
4. cv2.calibrateHandEye with several methods; pick the one with the smallest
   spread of the board pose in the base frame (board is fixed on the table).

  python3 calibrate.py data/run1
"""
import json, os, sys
import numpy as np, cv2
from scipy.spatial.transform import Rotation as R

MARKER = 0.060
REF_ID = 6
DICT = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
H = MARKER / 2
OBJ = np.array([[-H, H, 0], [H, H, 0], [H, -H, 0], [-H, -H, 0]], np.float64)  # aruco corner order


def posx_to_T(p):
    T = np.eye(4)
    T[:3, :3] = R.from_euler('ZYZ', p[3:6], degrees=True).as_matrix()
    T[:3, 3] = np.array(p[:3]) / 1000.0
    return T


def rt(rv, tv):
    T = np.eye(4); T[:3, :3] = cv2.Rodrigues(rv)[0]; T[:3, 3] = tv.ravel(); return T


def avg_T(Ts):
    q = R.from_matrix([T[:3, :3] for T in Ts]).mean().as_matrix()
    T = np.eye(4); T[:3, :3] = q; T[:3, 3] = np.median([T[:3, 3] for T in Ts], axis=0); return T


def main(d):
    cam = json.load(open(os.path.join(d, 'camera.json')))
    K = np.array(cam['K']); D = np.array(cam['dist'])
    rec = json.load(open(os.path.join(d, 'poses.json')))['poses']
    params = cv2.aruco.DetectorParameters_create()
    params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    samples = []
    for r in rec:
        img = cv2.imread(os.path.join(d, r['image']), cv2.IMREAD_GRAYSCALE)
        cs, ids, _ = cv2.aruco.detectMarkers(img, DICT, parameters=params)
        if ids is None:
            continue
        m = {}
        for c, i in zip(cs, ids.ravel()):
            if 6 <= i <= 11:
                ok, rv, tv = cv2.solvePnP(OBJ, c[0].astype(np.float64), K, D, flags=cv2.SOLVEPNP_IPPE_SQUARE)
                m[int(i)] = (c[0].astype(np.float64), rt(rv, tv))
        samples.append((r, m))

    # board layout relative to REF_ID
    rel = {}
    for _, m in samples:
        if REF_ID in m:
            Tref_inv = np.linalg.inv(m[REF_ID][1])
            for i, (_, T) in m.items():
                rel.setdefault(i, []).append(Tref_inv @ T)
    layout = {i: avg_T(v) for i, v in rel.items()}
    print('layout (mm, rel. to id 6):', {i: np.round(T[:3, 3] * 1000, 1).tolist() for i, T in layout.items()})

    Rg, tg, Rc, tc, used, reproj = [], [], [], [], [], []
    for r, m in samples:
        obj, img = [], []
        for i, (c, _) in m.items():
            if i in layout:
                P = (layout[i][:3, :3] @ OBJ.T).T + layout[i][:3, 3]
                obj.append(P); img.append(c)
        if len(obj) < 3:
            continue
        obj = np.vstack(obj); img = np.vstack(img)
        ok, rv, tv = cv2.solvePnP(obj, img, K, D, flags=cv2.SOLVEPNP_SQPNP)
        rv, tv = cv2.solvePnPRefineLM(obj, img, K, D, rv, tv)
        e = np.linalg.norm(cv2.projectPoints(obj, rv, tv, K, D)[0].reshape(-1, 2) - img, axis=1).mean()
        Tg = posx_to_T(r['flange_posx'])
        Rg.append(Tg[:3, :3]); tg.append(Tg[:3, 3]); Rc.append(cv2.Rodrigues(rv)[0]); tc.append(tv.ravel())
        used.append(r['i']); reproj.append(e)
    print(f'samples used: {len(used)}  mean reprojection {np.mean(reproj):.3f} px (max {np.max(reproj):.3f})')

    methods = dict(TSAI=cv2.CALIB_HAND_EYE_TSAI, PARK=cv2.CALIB_HAND_EYE_PARK, HORAUD=cv2.CALIB_HAND_EYE_HORAUD,
                   ANDREFF=cv2.CALIB_HAND_EYE_ANDREFF, DANIILIDIS=cv2.CALIB_HAND_EYE_DANIILIDIS)
    best = None
    for name, f in methods.items():
        Rx, tx = cv2.calibrateHandEye(Rg, tg, Rc, tc, method=f)
        X = np.eye(4); X[:3, :3] = Rx; X[:3, 3] = tx.ravel()
        boards = [np.block([[Rg[k], tg[k][:, None]], [0, 0, 0, 1]]) @ X @ np.block([[Rc[k], tc[k][:, None]], [0, 0, 0, 1]])
                  for k in range(len(Rg))]
        Bm = avg_T(boards)
        pe = np.array([np.linalg.norm(B[:3, 3] - Bm[:3, 3]) for B in boards]) * 1000
        re = np.array([np.degrees(np.linalg.norm(R.from_matrix(Bm[:3, :3].T @ B[:3, :3]).as_rotvec())) for B in boards])
        print(f'{name:10s} t={np.round(X[:3,3]*1000,1)} mm  rpy={np.round(R.from_matrix(Rx).as_euler("xyz",degrees=True),2)}  '
              f'board spread pos mean {pe.mean():.2f} / max {pe.max():.2f} mm, rot mean {re.mean():.3f} / max {re.max():.3f} deg')
        if best is None or pe.mean() < best[2].mean():
            best = (name, X, pe, re, Bm)
    name, X, pe, re, Bm = best
    q = R.from_matrix(X[:3, :3]).as_quat()
    out = dict(method=name, camera_serial=cam['serial'], parent='link_6 (flange)', child='camera_color_optical_frame',
               translation_m=X[:3, 3].tolist(), quaternion_xyzw=q.tolist(), matrix=X.tolist(),
               samples=len(used), reproj_px_mean=float(np.mean(reproj)),
               board_spread_mm_mean=float(pe.mean()), board_spread_mm_max=float(pe.max()),
               board_spread_deg_mean=float(re.mean()), board_spread_deg_max=float(re.max()),
               board_in_base_m=Bm.tolist())
    json.dump(out, open(os.path.join(d, 'T_flange_cam.json'), 'w'), indent=1)
    print('best:', name, '-> saved', os.path.join(d, 'T_flange_cam.json'))
    print('static TF: ros2 run tf2_ros static_transform_publisher --x %.5f --y %.5f --z %.5f --qx %.6f --qy %.6f --qz %.6f --qw %.6f '
          '--frame-id link_6 --child-frame-id camera_color_optical_frame' % (*X[:3, 3], *q))


if __name__ == '__main__':
    main(sys.argv[1] if len(sys.argv) > 1 else 'data/run1')
