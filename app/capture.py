"""Threaded V4L2 capture via OpenCV."""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Optional, Tuple

import cv2
import numpy as np


FOURCC_MAP = {
    "MJPG": "MJPG",
    "MJPEG": "MJPG",
    "YUYV": "YUYV",
    "YUY2": "YUYV",
}


@dataclass
class CaptureStats:
    width: int = 0
    height: int = 0
    fourcc: str = ""
    fps_measured: float = 0.0
    frames: int = 0
    drops: int = 0
    opened: bool = False
    error: str = ""


class CaptureWorker:
    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._cap: Optional[cv2.VideoCapture] = None
        self._thread: Optional[threading.Thread] = None
        self._running = False
        self._frame: Optional[np.ndarray] = None
        self._frame_id = 0
        self._stats = CaptureStats()
        self._device = ""
        self._req_w = 1280
        self._req_h = 720
        self._req_fourcc = "MJPG"
        self._writer: Optional[cv2.VideoWriter] = None
        self._record_path: Optional[Path] = None
        self._fps_window_t0 = 0.0
        self._fps_window_n = 0

    @property
    def stats(self) -> CaptureStats:
        with self._lock:
            return CaptureStats(**self._stats.__dict__)

    def is_running(self) -> bool:
        return self._running

    def is_recording(self) -> bool:
        return self._writer is not None

    def open(
        self,
        device: str = "/dev/video0",
        width: int = 1280,
        height: int = 720,
        fourcc: str = "MJPG",
    ) -> Tuple[bool, str]:
        self.close()
        fourcc = FOURCC_MAP.get(fourcc.upper(), fourcc.upper())
        self._device = device
        self._req_w = width
        self._req_h = height
        self._req_fourcc = fourcc

        # Prefer V4L2 backend
        cap = cv2.VideoCapture(device, cv2.CAP_V4L2)
        if not cap.isOpened():
            cap = cv2.VideoCapture(device)
        if not cap.isOpened():
            msg = f"Could not open {device}"
            with self._lock:
                self._stats = CaptureStats(error=msg)
            return False, msg

        # Order matters: fourcc before size for MJPEG high-res
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*fourcc[:4]))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, float(width))
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, float(height))
        cap.set(cv2.CAP_PROP_FPS, 30.0)
        # Reduce buffering latency where supported
        try:
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 2)
        except Exception:
            pass

        ok, frame = cap.read()
        if not ok or frame is None:
            cap.release()
            msg = f"Opened {device} but failed to read a frame at {width}x{height} {fourcc}"
            with self._lock:
                self._stats = CaptureStats(error=msg)
            return False, msg

        actual_w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)) or frame.shape[1]
        actual_h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT)) or frame.shape[0]
        fcc_int = int(cap.get(cv2.CAP_PROP_FOURCC))
        actual_fcc = "".join(chr((fcc_int >> (8 * i)) & 0xFF) for i in range(4)).strip()
        if not actual_fcc.isprintable():
            actual_fcc = fourcc

        with self._lock:
            self._cap = cap
            self._frame = frame
            self._frame_id = 1
            self._stats = CaptureStats(
                width=actual_w,
                height=actual_h,
                fourcc=actual_fcc or fourcc,
                opened=True,
                frames=1,
            )
            self._fps_window_t0 = time.monotonic()
            self._fps_window_n = 1

        self._running = True
        self._thread = threading.Thread(target=self._loop, name="capture", daemon=True)
        self._thread.start()
        return True, ""

    def _loop(self) -> None:
        while self._running:
            cap = self._cap
            if cap is None:
                break
            ok, frame = cap.read()
            now = time.monotonic()
            with self._lock:
                if not ok or frame is None:
                    self._stats.drops += 1
                else:
                    self._frame = frame
                    self._frame_id += 1
                    self._stats.frames += 1
                    self._fps_window_n += 1
                    elapsed = now - self._fps_window_t0
                    if elapsed >= 1.0:
                        self._stats.fps_measured = self._fps_window_n / elapsed
                        self._fps_window_t0 = now
                        self._fps_window_n = 0
                    if self._writer is not None:
                        try:
                            self._writer.write(frame)
                        except Exception:
                            pass
            # tiny yield
            time.sleep(0.001)

    def get_frame(self) -> Tuple[Optional[np.ndarray], int]:
        with self._lock:
            if self._frame is None:
                return None, self._frame_id
            return self._frame.copy(), self._frame_id

    def snapshot(self, directory: Path) -> Path:
        directory.mkdir(parents=True, exist_ok=True)
        frame, _ = self.get_frame()
        if frame is None:
            raise RuntimeError("No frame available for snapshot")
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        path = directory / f"snapshot_{ts}.png"
        # OpenCV uses BGR
        if not cv2.imwrite(str(path), frame):
            raise RuntimeError(f"Failed to write {path}")
        return path

    def start_recording(self, directory: Path, fps: float = 30.0) -> Path:
        if self._writer is not None:
            raise RuntimeError("Already recording")
        frame, _ = self.get_frame()
        if frame is None:
            raise RuntimeError("No frame available to start recording")
        directory.mkdir(parents=True, exist_ok=True)
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        path = directory / f"recording_{ts}.avi"
        h, w = frame.shape[:2]
        fourcc = cv2.VideoWriter_fourcc(*"MJPG")
        writer = cv2.VideoWriter(str(path), fourcc, max(fps, 1.0), (w, h))
        if not writer.isOpened():
            raise RuntimeError(f"Could not open video writer for {path}")
        with self._lock:
            self._writer = writer
            self._record_path = path
        return path

    def stop_recording(self) -> Optional[Path]:
        with self._lock:
            writer = self._writer
            path = self._record_path
            self._writer = None
            self._record_path = None
        if writer is not None:
            writer.release()
        return path

    def close(self) -> None:
        self._running = False
        t = self._thread
        if t is not None and t.is_alive():
            t.join(timeout=2.0)
        self._thread = None
        self.stop_recording()
        with self._lock:
            if self._cap is not None:
                try:
                    self._cap.release()
                except Exception:
                    pass
                self._cap = None
            self._frame = None
            self._stats.opened = False
