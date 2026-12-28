"""AprilTag 36h11 and ArUco detection isolated across OpenCV 4.6 and 5.x APIs."""
from __future__ import annotations

from typing import Any

import cv2
import numpy as np


def make_aruco_detector(dict_id: int, subpix: bool = True):
    adict = cv2.aruco.getPredefinedDictionary(dict_id)
    if hasattr(cv2.aruco, "ArucoDetector"):
        params = cv2.aruco.DetectorParameters()
        if subpix:
            params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
        return cv2.aruco.ArucoDetector(adict, params), None
    params = cv2.aruco.DetectorParameters_create()
    if subpix:
        params.cornerRefinementMethod = cv2.aruco.CORNER_REFINE_SUBPIX
    return adict, params


def detect_raw_markers(gray: np.ndarray, dict_id: int, subpix: bool = True):
    det, params = make_aruco_detector(dict_id, subpix=subpix)
    if params is None:
        return det.detectMarkers(gray)
    return cv2.aruco.detectMarkers(gray, det, parameters=params)


def detect_apriltag_36h11(
    gray: np.ndarray,
    K: np.ndarray,
    dist: np.ndarray,
    tag_size_m: float = 0.160,
) -> list[dict[str, Any]]:
    h, w = gray.shape[:2]
    corners, ids, _ = detect_raw_markers(gray, cv2.aruco.DICT_APRILTAG_36H11, subpix=True)
    if ids is None or len(ids) == 0:
        return []
    half = float(tag_size_m) / 2.0
    obj_pts = np.array(
        [[-half, half, 0.0], [half, half, 0.0], [half, -half, 0.0], [-half, -half, 0.0]],
        dtype=np.float64,
    )
    out: list[dict[str, Any]] = []
    for c, mid in zip(corners, ids.ravel()):
        pts_raw = c[0].astype(np.float64)
        # Official AprilTag 36h11 orientation requires [2, 3, 0, 1] reorder for OpenCV.
        pts_pnp = pts_raw[[2, 3, 0, 1]]
        ok, rvec, tvec = cv2.solvePnP(obj_pts, pts_pnp, K, dist, flags=cv2.SOLVEPNP_IPPE_SQUARE)
        if not ok:
            continue
        if hasattr(cv2, "solvePnPRefineLM"):
            try:
                rvec, tvec = cv2.solvePnPRefineLM(obj_pts, pts_pnp, K, dist, rvec, tvec)
            except cv2.error:
                pass
        R_cm, _ = cv2.Rodrigues(rvec)
        T_cm = np.eye(4, dtype=np.float64)
        T_cm[:3, :3] = R_cm
        T_cm[:3, 3] = tvec.ravel()
        proj, _ = cv2.projectPoints(obj_pts, rvec, tvec, K, dist)
        reproj_px = float(np.mean(np.linalg.norm(proj.reshape(-1, 2) - pts_pnp, axis=1)))
        edges = [float(np.linalg.norm(pts_pnp[(k + 1) % 4] - pts_pnp[k])) for k in range(4)]
        margins = [
            float(np.min(pts_pnp[:, 0])),
            float(np.min(pts_pnp[:, 1])),
            float(w - 1 - np.max(pts_pnp[:, 0])),
            float(h - 1 - np.max(pts_pnp[:, 1])),
        ]
        out.append(
            {
                "id": int(mid),
                "corners_raw": pts_raw.tolist(),
                "corners_canonical": pts_pnp.tolist(),
                "T_cam_marker": T_cm,
                "rvec": rvec.ravel().tolist(),
                "tvec": tvec.ravel().tolist(),
                "distance_m": float(np.linalg.norm(tvec)),
                "reproj_px": reproj_px,
                "min_edge_px": min(edges),
                "min_margin_px": min(margins),
            }
        )
    return out


def detect_aruco_diag(gray: np.ndarray) -> list[int]:
    _, ids, _ = detect_raw_markers(gray, cv2.aruco.DICT_4X4_50, subpix=False)
    if ids is None:
        return []
    return [int(x) for x in ids.ravel().tolist()]
