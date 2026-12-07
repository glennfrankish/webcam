"""Async YOLO object detection worker and overlay helpers."""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Set, Tuple

import cv2
import numpy as np

# COCO class names (80) — used for filters/labels if model.names unavailable
COCO_NAMES: Tuple[str, ...] = (
    "person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck",
    "boat", "traffic light", "fire hydrant", "stop sign", "parking meter", "bench",
    "bird", "cat", "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra",
    "giraffe", "backpack", "umbrella", "handbag", "tie", "suitcase", "frisbee",
    "skis", "snowboard", "sports ball", "kite", "baseball bat", "baseball glove",
    "skateboard", "surfboard", "tennis racket", "bottle", "wine glass", "cup",
    "fork", "knife", "spoon", "bowl", "banana", "apple", "sandwich", "orange",
    "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch",
    "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse",
    "remote", "keyboard", "cell phone", "microwave", "oven", "toaster", "sink",
    "refrigerator", "book", "clock", "vase", "scissors", "teddy bear", "hair drier",
    "toothbrush",
)

DEFAULT_MODELS = ("yolo11n.pt", "yolov8n.pt")


@dataclass
class Detection:
    xyxy: Tuple[float, float, float, float]  # x1,y1,x2,y2 in original frame coords
    confidence: float
    class_id: int
    label: str


@dataclass
class DetectorStats:
    loaded: bool = False
    model_name: str = ""
    error: str = ""
    running: bool = False
    fps: float = 0.0
    latency_ms: float = 0.0
    object_count: int = 0
    frame_id: int = 0
    inference_count: int = 0


@dataclass
class DetectorConfig:
    model_name: str = "yolo11n.pt"
    conf: float = 0.35
    iou: float = 0.45
    imgsz: int = 640
    max_det: int = 100
    # None / empty = all classes; otherwise set of class ids
    class_ids: Optional[Set[int]] = None
    show_labels: bool = True
    show_conf: bool = True


class YoloWorker:
    """Background YOLO runner. Latest-frame-only queue; never blocks capture/UI."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._cfg = DetectorConfig()
        self._stats = DetectorStats()
        self._detections: List[Detection] = []
        self._model = None
        self._model_key = ""
        self._thread: Optional[threading.Thread] = None
        self._running = False
        self._enabled = False
        # latest frame slot
        self._pending_frame: Optional[np.ndarray] = None
        self._pending_id = 0
        self._wake = threading.Event()
        self._class_names: Dict[int, str] = {i: n for i, n in enumerate(COCO_NAMES)}

    @property
    def enabled(self) -> bool:
        return self._enabled

    def get_config(self) -> DetectorConfig:
        with self._lock:
            cfg = DetectorConfig(
                model_name=self._cfg.model_name,
                conf=self._cfg.conf,
                iou=self._cfg.iou,
                imgsz=self._cfg.imgsz,
                max_det=self._cfg.max_det,
                class_ids=set(self._cfg.class_ids) if self._cfg.class_ids else None,
                show_labels=self._cfg.show_labels,
                show_conf=self._cfg.show_conf,
            )
            return cfg

    def update_config(self, **kwargs) -> None:
        with self._lock:
            for k, v in kwargs.items():
                if hasattr(self._cfg, k):
                    setattr(self._cfg, k, v)

    def stats(self) -> DetectorStats:
        with self._lock:
            return DetectorStats(**self._stats.__dict__)

    def get_detections(self) -> Tuple[List[Detection], DetectorStats]:
        with self._lock:
            return list(self._detections), DetectorStats(**self._stats.__dict__)

    def set_enabled(self, enabled: bool) -> Tuple[bool, str]:
        if enabled:
            ok, err = self._ensure_model()
            if not ok:
                return False, err
            self._enabled = True
            if not self._running:
                self.start()
            return True, ""
        self._enabled = False
        with self._lock:
            self._detections = []
            self._stats.object_count = 0
        return True, ""

    def start(self) -> None:
        if self._running:
            return
        self._running = True
        self._thread = threading.Thread(target=self._loop, name="yolo-worker", daemon=True)
        self._thread.start()
        with self._lock:
            self._stats.running = True

    def stop(self) -> None:
        self._enabled = False
        self._running = False
        self._wake.set()
        t = self._thread
        if t is not None and t.is_alive():
            t.join(timeout=3.0)
        self._thread = None
        with self._lock:
            self._stats.running = False
            self._pending_frame = None

    def submit(self, frame_bgr: np.ndarray, frame_id: int) -> None:
        """Offer a new frame; replaces any pending frame (drop old)."""
        if not self._enabled or not self._running:
            return
        with self._lock:
            self._pending_frame = frame_bgr  # ownership transferred; caller should copy if needed
            self._pending_id = frame_id
        self._wake.set()

    def _ensure_model(self) -> Tuple[bool, str]:
        with self._lock:
            name = self._cfg.model_name
            if self._model is not None and self._model_key == name:
                return True, ""
        try:
            from ultralytics import YOLO
        except Exception as exc:
            msg = f"ultralytics import failed: {exc}"
            with self._lock:
                self._stats.error = msg
                self._stats.loaded = False
            return False, msg
        try:
            model = YOLO(name)
            # warm-up tiny array
            dummy = np.zeros((64, 64, 3), dtype=np.uint8)
            model.predict(dummy, verbose=False, device="cpu", imgsz=64)
            names = getattr(model, "names", None) or {}
            class_names = {int(k): str(v) for k, v in names.items()} if names else {
                i: n for i, n in enumerate(COCO_NAMES)
            }
        except Exception as exc:
            msg = f"Failed to load model {name}: {exc}"
            with self._lock:
                self._stats.error = msg
                self._stats.loaded = False
            return False, msg
        with self._lock:
            self._model = model
            self._model_key = name
            self._class_names = class_names
            self._stats.loaded = True
            self._stats.model_name = name
            self._stats.error = ""
        return True, ""

    def reload_model(self, model_name: Optional[str] = None) -> Tuple[bool, str]:
        with self._lock:
            if model_name:
                self._cfg.model_name = model_name
            self._model = None
            self._model_key = ""
            self._stats.loaded = False
        return self._ensure_model()

    def _loop(self) -> None:
        fps_t0 = time.monotonic()
        fps_n = 0
        while self._running:
            self._wake.wait(timeout=0.5)
            self._wake.clear()
            if not self._running:
                break
            if not self._enabled:
                continue
            with self._lock:
                frame = self._pending_frame
                fid = self._pending_id
                self._pending_frame = None
                cfg = DetectorConfig(
                    model_name=self._cfg.model_name,
                    conf=self._cfg.conf,
                    iou=self._cfg.iou,
                    imgsz=self._cfg.imgsz,
                    max_det=self._cfg.max_det,
                    class_ids=set(self._cfg.class_ids) if self._cfg.class_ids else None,
                )
                model = self._model
                class_names = dict(self._class_names)
            if frame is None or model is None:
                continue
            t0 = time.monotonic()
            try:
                dets = self._infer(model, frame, cfg, class_names)
            except Exception as exc:
                with self._lock:
                    self._stats.error = str(exc)
                continue
            dt = (time.monotonic() - t0) * 1000.0
            fps_n += 1
            now = time.monotonic()
            elapsed = now - fps_t0
            fps = self._stats.fps
            if elapsed >= 1.0:
                fps = fps_n / elapsed
                fps_t0 = now
                fps_n = 0
            with self._lock:
                self._detections = dets
                self._stats.latency_ms = dt
                self._stats.object_count = len(dets)
                self._stats.frame_id = fid
                self._stats.inference_count += 1
                self._stats.fps = fps
                self._stats.error = ""

    def _infer(
        self,
        model,
        frame_bgr: np.ndarray,
        cfg: DetectorConfig,
        class_names: Dict[int, str],
    ) -> List[Detection]:
        kwargs: dict = {
            "verbose": False,
            "device": "cpu",
            "conf": float(cfg.conf),
            "iou": float(cfg.iou),
            "imgsz": int(cfg.imgsz),
            "max_det": int(cfg.max_det),
        }
        if cfg.class_ids:
            kwargs["classes"] = sorted(cfg.class_ids)
        results = model.predict(frame_bgr, **kwargs)
        if not results:
            return []
        r0 = results[0]
        boxes = getattr(r0, "boxes", None)
        if boxes is None or len(boxes) == 0:
            return []
        out: List[Detection] = []
        xyxy = boxes.xyxy.cpu().numpy()
        confs = boxes.conf.cpu().numpy()
        clss = boxes.cls.cpu().numpy().astype(int)
        for i in range(len(xyxy)):
            cid = int(clss[i])
            label = class_names.get(cid, COCO_NAMES[cid] if cid < len(COCO_NAMES) else str(cid))
            x1, y1, x2, y2 = map(float, xyxy[i])
            out.append(
                Detection(
                    xyxy=(x1, y1, x2, y2),
                    confidence=float(confs[i]),
                    class_id=cid,
                    label=label,
                )
            )
        return out


def class_id_for_name(name: str) -> Optional[int]:
    name = name.strip().lower()
    for i, n in enumerate(COCO_NAMES):
        if n.lower() == name:
            return i
    return None


def draw_detections(
    frame_bgr: np.ndarray,
    detections: Sequence[Detection],
    *,
    mirror: bool = False,
    show_labels: bool = True,
    show_conf: bool = True,
) -> np.ndarray:
    """Draw boxes on a copy of frame. If mirror=True, boxes are flipped horizontally to match mirrored image."""
    img = frame_bgr.copy()
    h, w = img.shape[:2]
    for det in detections:
        x1, y1, x2, y2 = det.xyxy
        if mirror:
            x1, x2 = w - x2, w - x1
        p1 = (int(round(x1)), int(round(y1)))
        p2 = (int(round(x2)), int(round(y2)))
        color = _color_for_class(det.class_id)
        cv2.rectangle(img, p1, p2, color, 2)
        if show_labels or show_conf:
            parts = []
            if show_labels:
                parts.append(det.label)
            if show_conf:
                parts.append(f"{det.confidence:.2f}")
            text = " ".join(parts)
            font = cv2.FONT_HERSHEY_SIMPLEX
            scale = 0.55
            thickness = 1
            (tw, th), baseline = cv2.getTextSize(text, font, scale, thickness)
            tx, ty = p1[0], max(0, p1[1] - 4)
            cv2.rectangle(
                img,
                (tx, ty - th - baseline - 2),
                (tx + tw + 4, ty + 2),
                color,
                -1,
            )
            cv2.putText(
                img,
                text,
                (tx + 2, ty - baseline),
                font,
                scale,
                (255, 255, 255),
                thickness,
                cv2.LINE_AA,
            )
    return img


def _color_for_class(class_id: int) -> Tuple[int, int, int]:
    # Stable vivid BGR color from id
    rng = np.random.RandomState(class_id + 17)
    bgr = rng.randint(64, 255, size=3).tolist()
    return int(bgr[0]), int(bgr[1]), int(bgr[2])
