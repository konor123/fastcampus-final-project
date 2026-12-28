"""USB landing camera recorder and motion contact-sheet generator."""
from __future__ import annotations

import shutil
import threading
import time
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from sort_task.core.records import DEFAULT_LANDING_CAM


def rotate_frame(frame: np.ndarray, rotate_deg: int) -> np.ndarray:
    deg = int(rotate_deg)
    if deg == 0:
        return frame
    if deg == 90:
        return cv2.rotate(frame, cv2.ROTATE_90_CLOCKWISE)
    if deg == 180:
        return cv2.rotate(frame, cv2.ROTATE_180)
    if deg == 270:
        return cv2.rotate(frame, cv2.ROTATE_90_COUNTERCLOCKWISE)
    raise ValueError(f"지원하지 않는 회전 각도: {rotate_deg}")


def build_motion_contact_sheet(
    frames: list[tuple[float, np.ndarray]],
    pre_frame: np.ndarray,
    out_path: Path,
    max_tiles: int = 12,
) -> dict[str, Any]:
    pre_gray = cv2.resize(cv2.cvtColor(pre_frame, cv2.COLOR_BGR2GRAY), (320, 180))
    scores: list[float] = []
    for _, fr in frames:
        gray = cv2.resize(cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY), (320, 180))
        diff = cv2.absdiff(gray, pre_gray)
        scores.append(0.5 * float(np.mean(diff)) + 0.5 * float(np.percentile(diff, 99.5)))
    if frames:
        peak_idx = int(np.argmax(scores))
        peak_t_s = round(float(frames[peak_idx][0]), 3)
        peak_score = round(float(scores[peak_idx]), 2)
    else:
        peak_idx = -1
        peak_t_s = 0.0
        peak_score = 0.0
    if len(frames) <= max_tiles:
        selected = list(range(len(frames)))
    elif frames:
        start = max(0, min(peak_idx - 3, len(frames) - max_tiles))
        end = min(len(frames), start + max_tiles)
        selected = list(range(start, end))
    else:
        selected = []

    canvas = np.full((180 * 3, 320 * 4, 3), (18, 22, 26), dtype=np.uint8)
    for k, idx in enumerate(selected):
        t_s, fr = frames[idx]
        tile = cv2.resize(fr, (320, 180))
        label = f"#{idx} t={float(t_s):.2f}s m={scores[idx]:.1f}"
        row, col = k // 4, k % 4
        y0, x0 = row * 180, col * 320
        canvas[y0 : y0 + 180, x0 : x0 + 320] = tile
        cv2.putText(canvas, label, (x0 + 8, y0 + 22), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (0, 0, 0), 3)
        cv2.putText(canvas, label, (x0 + 8, y0 + 22), cv2.FONT_HERSHEY_SIMPLEX, 0.50, (80, 255, 140), 1)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    if out_path.suffix.lower() in (".jpg", ".jpeg"):
        cv2.imwrite(str(out_path), canvas, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
    else:
        cv2.imwrite(str(out_path), canvas)
    return {
        "num_frames": len(frames),
        "peak_idx": peak_idx,
        "peak_t_s": peak_t_s,
        "peak_score": peak_score,
        "selected_indices": selected,
        "contact_path": str(out_path),
    }


class LandingCamRecorder:
    def __init__(
        self,
        device: str = DEFAULT_LANDING_CAM,
        rotate_deg: int = 180,
        width: int = 1280,
        height: int = 720,
        fps: float = 30.0,
        max_frames: int = 300,
    ) -> None:
        self.device = device
        self.rotate_deg = int(rotate_deg)
        self.width = int(width)
        self.height = int(height)
        self.fps = float(fps)
        self.max_frames = int(max_frames)
        self.active = False
        self.cap = None
        self.pre_frame: np.ndarray | None = None
        self.frames: list[tuple[float, np.ndarray]] = []
        self._stop = threading.Event()
        self._thread = None
        self._t0 = 0.0
        self.error: str | None = None

    def start(self) -> bool:
        if not self.device or not Path(self.device).exists():
            self.error = "device_missing"
            return False
        cap = cv2.VideoCapture(self.device, cv2.CAP_V4L2)
        if not cap.isOpened():
            self.error = "open_failed"
            cap.release()
            return False
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*"MJPG"))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
        cap.set(cv2.CAP_PROP_FPS, self.fps)
        last = None
        for _ in range(8):
            ok, fr = cap.read()
            if ok and fr is not None:
                last = fr
        if last is None:
            self.error = "warmup_failed"
            cap.release()
            return False
        self.cap = cap
        self.pre_frame = rotate_frame(last, self.rotate_deg)
        self._t0 = time.monotonic()
        self._stop.clear()
        self.frames = []
        self.active = True
        self.error = None
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()
        return True

    def _loop(self) -> None:
        while not self._stop.is_set() and len(self.frames) < self.max_frames:
            cap = self.cap
            if cap is None:
                break
            ok, fr = cap.read()
            if not ok or fr is None:
                time.sleep(0.005)
                continue
            self.frames.append((time.monotonic() - self._t0, rotate_frame(fr, self.rotate_deg)))

    def stop_and_save(self, out_dir: Path, stamp: str, post_tail_s: float = 0.8) -> dict[str, Any]:
        if not self.active and self.cap is None:
            return {"active": False, "error": self.error, "device": self.device}
        try:
            if self.active:
                time.sleep(max(0.0, float(post_tail_s)))
            self._stop.set()
            if self._thread is not None:
                self._thread.join(timeout=3.0)
                self._thread = None
        finally:
            if self.cap is not None:
                self.cap.release()
            self.cap = None
            self.active = False
        if not self.frames:
            return {"active": False, "error": self.error or "no_frames", "device": self.device}

        out_dir.mkdir(parents=True, exist_ok=True)
        dur = max(0.05, self.frames[-1][0] - self.frames[0][0])
        fps_meas = len(self.frames) / dur if len(self.frames) > 1 else self.fps
        fps_write = float(max(10.0, min(30.0, fps_meas)))
        first = self.frames[0][1]
        h, w = first.shape[:2]
        clip_path = out_dir / f"landing_throw_{stamp}.avi"
        writer = cv2.VideoWriter(str(clip_path), cv2.VideoWriter_fourcc(*"MJPG"), fps_write, (w, h))
        for _, fr in self.frames:
            writer.write(fr)
        writer.release()

        pre_img = self.pre_frame if self.pre_frame is not None else first
        pre_path = out_dir / f"landing_throw_{stamp}_pre.jpg"
        post_path = out_dir / f"landing_throw_{stamp}_post.jpg"
        contact_path = out_dir / f"landing_throw_{stamp}_contact.jpg"
        cv2.imwrite(str(pre_path), pre_img, [int(cv2.IMWRITE_JPEG_QUALITY), 92])
        cv2.imwrite(str(post_path), self.frames[-1][1], [int(cv2.IMWRITE_JPEG_QUALITY), 92])
        contact_stats = build_motion_contact_sheet(self.frames, pre_img, contact_path)

        latest_paths = {
            "clip": "/tmp/landing_cam_latest_clip.avi",
            "pre": "/tmp/landing_cam_latest_pre.jpg",
            "post": "/tmp/landing_cam_latest_post.jpg",
            "contact": "/tmp/landing_cam_latest_contact.jpg",
        }
        shutil.copy2(clip_path, latest_paths["clip"])
        shutil.copy2(pre_path, latest_paths["pre"])
        shutil.copy2(post_path, latest_paths["post"])
        shutil.copy2(contact_path, latest_paths["contact"])

        return {
            "active": True,
            "device": self.device,
            "rotate_deg": self.rotate_deg,
            "num_frames": len(self.frames),
            "duration_s": round(float(dur), 3),
            "fps_measured": round(float(fps_meas), 2),
            "fps_written": round(float(fps_write), 2),
            "clip_path": str(clip_path),
            "pre_path": str(pre_path),
            "post_path": str(post_path),
            "contact_path": str(contact_path),
            "latest_paths": latest_paths,
            "contact_stats": contact_stats,
        }
