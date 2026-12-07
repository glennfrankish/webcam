"""Main window UI for the webcam feature test app."""

from __future__ import annotations

import json
import time
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional

import cv2
import numpy as np
from PyQt5.QtCore import Qt, QTimer
from PyQt5.QtGui import QImage, QPixmap
from PyQt5.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFormLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QMessageBox,
    QProgressBar,
    QPushButton,
    QScrollArea,
    QSlider,
    QSpinBox,
    QSplitter,
    QStatusBar,
    QTabWidget,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)

from . import __version__
from .audio import MicMonitor
from .capture import CaptureWorker
from .device import (
    PHYSICAL_FEATURES,
    SOFTWARE_FEATURES,
    FormatMode,
    V4LControl,
    device_identity,
    list_audio_input_devices,
    list_controls,
    list_video_devices,
    preferred_audio_device,
    preferred_video_device,
    reset_controls,
    set_control,
)
from .yolo_detect import (
    DEFAULT_MODELS,
    YoloWorker,
    class_id_for_name,
    draw_detections,
)

OUTPUT_DIR = Path(__file__).resolve().parent.parent / "captures"


class LevelBar(QProgressBar):
    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setRange(0, 1000)
        self.setTextVisible(True)
        self.setFormat("%v")
        self.setMinimumHeight(22)

    def set_level(self, peak: float, hold: float) -> None:
        # peak 0..1
        v = int(max(0.0, min(1.0, peak)) * 1000)
        self.setValue(v)
        self.setFormat(f"{peak*100:5.1f}%  (hold {hold*100:5.1f}%)")


class MainWindow(QMainWindow):
    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle(f"EMEET C960 4K Feature Test  v{__version__}")
        self.resize(1280, 800)

        self.capture = CaptureWorker()
        self.mic = MicMonitor()
        self.yolo = YoloWorker()
        self._last_frame_id = -1
        self._mirror = False
        self._overlay_in_saves = True
        self._last_display_frame: Optional[np.ndarray] = None
        self._overlay_writer = None
        self._overlay_record_path = None
        self._ctrl_widgets: Dict[str, QWidget] = {}
        self._ctrl_labels: Dict[str, QLabel] = {}
        self._updating_ctrls = False
        self._video_devices = []
        self._audio_devices = []
        self._formats: List[FormatMode] = []

        self.status = QStatusBar()
        self.setStatusBar(self.status)
        self.status.showMessage("Ready")

        self._build_ui()
        self._refresh_devices()

        self._ui_timer = QTimer(self)
        self._ui_timer.setInterval(33)
        self._ui_timer.timeout.connect(self._on_tick)
        self._ui_timer.start()

    # ----- UI construction -----

    def _build_ui(self) -> None:
        root = QWidget()
        self.setCentralWidget(root)
        layout = QHBoxLayout(root)

        splitter = QSplitter(Qt.Horizontal)
        layout.addWidget(splitter)

        # Preview side
        left = QWidget()
        left_l = QVBoxLayout(left)
        self.preview = QLabel("Preview")
        self.preview.setAlignment(Qt.AlignCenter)
        self.preview.setMinimumSize(640, 360)
        self.preview.setStyleSheet("background:#111; color:#aaa; font-size:16px;")
        self.preview.setScaledContents(False)
        left_l.addWidget(self.preview, stretch=1)

        self.hud = QLabel("")
        self.hud.setStyleSheet("font-family: monospace; padding:4px;")
        left_l.addWidget(self.hud)
        splitter.addWidget(left)

        # Tabs
        tabs = QTabWidget()
        splitter.addWidget(tabs)
        splitter.setStretchFactor(0, 3)
        splitter.setStretchFactor(1, 2)

        tabs.addTab(self._build_video_tab(), "Video")
        tabs.addTab(self._build_detect_tab(), "Detect")
        tabs.addTab(self._build_image_tab(), "Image / UVC")
        tabs.addTab(self._build_audio_tab(), "Audio")
        tabs.addTab(self._build_info_tab(), "Info")

    def _build_video_tab(self) -> QWidget:
        w = QWidget()
        form = QFormLayout(w)

        self.video_combo = QComboBox()
        form.addRow("Camera", self.video_combo)

        self.format_combo = QComboBox()
        form.addRow("Format", self.format_combo)

        btns = QHBoxLayout()
        self.btn_start = QPushButton("Start preview")
        self.btn_stop = QPushButton("Stop")
        self.btn_stop.setEnabled(False)
        btns.addWidget(self.btn_start)
        btns.addWidget(self.btn_stop)
        form.addRow(btns)

        self.chk_mirror = QCheckBox("Mirror preview (app-side)")
        form.addRow(self.chk_mirror)

        self.chk_yolo_video = QCheckBox("YOLO object overlay")
        form.addRow(self.chk_yolo_video)

        snap_row = QHBoxLayout()
        self.btn_snap = QPushButton("Snapshot")
        self.btn_record = QPushButton("Record")
        self.btn_snap.setEnabled(False)
        self.btn_record.setEnabled(False)
        snap_row.addWidget(self.btn_snap)
        snap_row.addWidget(self.btn_record)
        form.addRow(snap_row)

        self.btn_refresh = QPushButton("Refresh devices")
        form.addRow(self.btn_refresh)

        self.btn_start.clicked.connect(self.start_preview)
        self.btn_stop.clicked.connect(self.stop_preview)
        self.btn_snap.clicked.connect(self.take_snapshot)
        self.btn_record.clicked.connect(self.toggle_record)
        self.btn_refresh.clicked.connect(self._refresh_devices)
        self.chk_mirror.toggled.connect(lambda v: setattr(self, "_mirror", v))
        self.chk_yolo_video.toggled.connect(self._on_yolo_enable_toggled)
        self.video_combo.currentIndexChanged.connect(self._on_video_device_changed)

        return w

    def _build_detect_tab(self) -> QWidget:
        w = QWidget()
        form = QFormLayout(w)

        self.chk_yolo_enable = QCheckBox("Enable YOLO overlay")
        form.addRow(self.chk_yolo_enable)

        self.model_combo = QComboBox()
        for m in DEFAULT_MODELS:
            self.model_combo.addItem(m, m)
        form.addRow("Model", self.model_combo)

        self.spin_conf = QDoubleSpinBox()
        self.spin_conf.setRange(0.05, 0.95)
        self.spin_conf.setSingleStep(0.05)
        self.spin_conf.setValue(0.35)
        form.addRow("Confidence", self.spin_conf)

        self.spin_iou = QDoubleSpinBox()
        self.spin_iou.setRange(0.1, 0.9)
        self.spin_iou.setSingleStep(0.05)
        self.spin_iou.setValue(0.45)
        form.addRow("IoU (NMS)", self.spin_iou)

        self.imgsz_combo = QComboBox()
        for s in (320, 480, 640):
            self.imgsz_combo.addItem(str(s), s)
        self.imgsz_combo.setCurrentIndex(2)
        form.addRow("Inference size", self.imgsz_combo)

        self.spin_max_det = QSpinBox()
        self.spin_max_det.setRange(1, 300)
        self.spin_max_det.setValue(100)
        form.addRow("Max detections", self.spin_max_det)

        self.class_filter_combo = QComboBox()
        self.class_filter_combo.addItem("All COCO classes", "all")
        self.class_filter_combo.addItem("Person only", "person")
        self.class_filter_combo.addItem("Person + laptop/phone/cup", "desk")
        form.addRow("Class filter", self.class_filter_combo)

        self.chk_show_labels = QCheckBox("Show labels")
        self.chk_show_labels.setChecked(True)
        self.chk_show_conf = QCheckBox("Show confidence")
        self.chk_show_conf.setChecked(True)
        form.addRow(self.chk_show_labels)
        form.addRow(self.chk_show_conf)

        self.chk_overlay_saves = QCheckBox("Include overlay in snapshot & recording")
        self.chk_overlay_saves.setChecked(True)
        form.addRow(self.chk_overlay_saves)

        self.btn_yolo_reload = QPushButton("Reload model")
        form.addRow(self.btn_yolo_reload)

        self.yolo_status = QLabel("Detection off")
        self.yolo_status.setWordWrap(True)
        self.yolo_status.setStyleSheet("font-family: monospace;")
        form.addRow("Status", self.yolo_status)

        self.chk_yolo_enable.toggled.connect(self._on_yolo_enable_toggled)
        self.model_combo.currentIndexChanged.connect(self._on_yolo_settings_changed)
        self.spin_conf.valueChanged.connect(self._on_yolo_settings_changed)
        self.spin_iou.valueChanged.connect(self._on_yolo_settings_changed)
        self.imgsz_combo.currentIndexChanged.connect(self._on_yolo_settings_changed)
        self.spin_max_det.valueChanged.connect(self._on_yolo_settings_changed)
        self.class_filter_combo.currentIndexChanged.connect(self._on_yolo_settings_changed)
        self.chk_show_labels.toggled.connect(self._on_yolo_settings_changed)
        self.chk_show_conf.toggled.connect(self._on_yolo_settings_changed)
        self.chk_overlay_saves.toggled.connect(
            lambda v: setattr(self, "_overlay_in_saves", v)
        )
        self.btn_yolo_reload.clicked.connect(self._reload_yolo_model)

        return w

    def _build_image_tab(self) -> QWidget:
        w = QWidget()
        outer = QVBoxLayout(w)

        top = QHBoxLayout()
        self.btn_reload_ctrls = QPushButton("Reload controls")
        self.btn_reset_ctrls = QPushButton("Reset defaults")
        top.addWidget(self.btn_reload_ctrls)
        top.addWidget(self.btn_reset_ctrls)
        outer.addLayout(top)

        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        self.ctrl_host = QWidget()
        self.ctrl_form = QFormLayout(self.ctrl_host)
        scroll.setWidget(self.ctrl_host)
        outer.addWidget(scroll)

        self.btn_reload_ctrls.clicked.connect(self.reload_controls)
        self.btn_reset_ctrls.clicked.connect(self.on_reset_controls)
        return w

    def _build_audio_tab(self) -> QWidget:
        w = QWidget()
        form = QFormLayout(w)

        self.audio_combo = QComboBox()
        form.addRow("Microphone", self.audio_combo)

        row = QHBoxLayout()
        self.btn_mic_start = QPushButton("Start meter")
        self.btn_mic_stop = QPushButton("Stop")
        self.btn_mic_stop.setEnabled(False)
        row.addWidget(self.btn_mic_start)
        row.addWidget(self.btn_mic_stop)
        form.addRow(row)

        self.level_l = LevelBar()
        self.level_r = LevelBar()
        form.addRow("Left", self.level_l)
        form.addRow("Right", self.level_r)

        self.btn_peak_reset = QPushButton("Reset peak hold")
        form.addRow(self.btn_peak_reset)

        rec_row = QHBoxLayout()
        self.spin_rec_secs = QSpinBox()
        self.spin_rec_secs.setRange(1, 30)
        self.spin_rec_secs.setValue(5)
        self.btn_mic_rec = QPushButton("Record test WAV")
        self.btn_mic_rec.setEnabled(False)
        rec_row.addWidget(self.spin_rec_secs)
        rec_row.addWidget(QLabel("seconds"))
        rec_row.addWidget(self.btn_mic_rec)
        form.addRow(rec_row)

        self.audio_status = QLabel("")
        form.addRow(self.audio_status)

        self.btn_mic_start.clicked.connect(self.start_mic)
        self.btn_mic_stop.clicked.connect(self.stop_mic)
        self.btn_peak_reset.clicked.connect(self.mic.reset_peaks)
        self.btn_mic_rec.clicked.connect(self.record_mic)
        return w

    def _build_info_tab(self) -> QWidget:
        w = QWidget()
        layout = QVBoxLayout(w)

        self.info_text = QTextEdit()
        self.info_text.setReadOnly(True)
        layout.addWidget(self.info_text)

        row = QHBoxLayout()
        self.btn_info_refresh = QPushButton("Refresh info")
        self.btn_self_test = QPushButton("Run self-test")
        row.addWidget(self.btn_info_refresh)
        row.addWidget(self.btn_self_test)
        layout.addLayout(row)

        self.self_test_log = QTextEdit()
        self.self_test_log.setReadOnly(True)
        self.self_test_log.setPlaceholderText("Self-test output…")
        layout.addWidget(self.self_test_log)

        phys = QGroupBox("Physical features (manual checklist)")
        phys_l = QVBoxLayout(phys)
        self.phys_checks: List[QCheckBox] = []
        for title, desc in PHYSICAL_FEATURES:
            cb = QCheckBox(f"{title} — {desc}")
            self.phys_checks.append(cb)
            phys_l.addWidget(cb)
        layout.addWidget(phys)

        self.btn_info_refresh.clicked.connect(self.refresh_info)
        self.btn_self_test.clicked.connect(self.run_self_test)
        return w

    # ----- device lists -----

    def _refresh_devices(self) -> None:
        self._video_devices = list_video_devices()
        self.video_combo.blockSignals(True)
        self.video_combo.clear()
        for d in self._video_devices:
            label = f"{d.name}  [{d.path}]"
            self.video_combo.addItem(label, d.path)
        pref = preferred_video_device(self._video_devices)
        if pref:
            idx = next(
                (i for i, d in enumerate(self._video_devices) if d.path == pref.path),
                0,
            )
            self.video_combo.setCurrentIndex(idx)
        self.video_combo.blockSignals(False)
        self._on_video_device_changed()

        self._audio_devices = list_audio_input_devices()
        self.audio_combo.clear()
        for a in self._audio_devices:
            extra = f" #{a.index}" if a.index is not None else ""
            self.audio_combo.addItem(f"{a.name}{extra}", a.index)
        pref_a = preferred_audio_device(self._audio_devices)
        if pref_a:
            idx = next(
                (
                    i
                    for i, a in enumerate(self._audio_devices)
                    if a.index == pref_a.index and a.name == pref_a.name
                ),
                0,
            )
            self.audio_combo.setCurrentIndex(idx)

        self.reload_controls()
        self.refresh_info()
        self.status.showMessage(
            f"Found {len(self._video_devices)} camera(s), {len(self._audio_devices)} mic(s)"
        )

    def _on_video_device_changed(self) -> None:
        path = self.video_combo.currentData()
        self._formats = []
        self.format_combo.clear()
        if not path:
            return
        dev = next((d for d in self._video_devices if d.path == path), None)
        formats = list(dev.formats) if dev else []
        if not formats:
            from .device import list_formats

            formats = list_formats(path)
        self._formats = formats
        # Prefer 1080p MJPG as default
        default_idx = 0
        for i, f in enumerate(formats):
            self.format_combo.addItem(f.label, (f.pixel_format, f.width, f.height))
            if f.pixel_format == "MJPG" and f.width == 1920 and f.height == 1080:
                default_idx = i
        if formats:
            self.format_combo.setCurrentIndex(default_idx)
        self.reload_controls()

    def current_video_path(self) -> Optional[str]:
        return self.video_combo.currentData()

    # ----- preview -----

    def start_preview(self) -> None:
        path = self.current_video_path()
        if not path:
            QMessageBox.warning(self, "No camera", "No video device selected.")
            return
        data = self.format_combo.currentData()
        if not data:
            QMessageBox.warning(self, "No format", "No format selected.")
            return
        fourcc, w, h = data
        self.status.showMessage(f"Opening {path} {w}x{h} {fourcc}…")
        ok, err = self.capture.open(path, w, h, fourcc)
        if not ok:
            QMessageBox.critical(self, "Capture failed", err)
            self.status.showMessage(err)
            return
        self.btn_start.setEnabled(False)
        self.btn_stop.setEnabled(True)
        self.btn_snap.setEnabled(True)
        self.btn_record.setEnabled(True)
        self.reload_controls()
        st = self.capture.stats
        self.status.showMessage(
            f"Preview {st.width}x{st.height} {st.fourcc} on {path}"
        )

    def stop_preview(self) -> None:
        if self.capture.is_recording() or self._overlay_writer is not None:
            self._stop_any_recording()
            self.btn_record.setText("Record")
        self.capture.close()
        self._last_display_frame = None
        self.btn_start.setEnabled(True)
        self.btn_stop.setEnabled(False)
        self.btn_snap.setEnabled(False)
        self.btn_record.setEnabled(False)
        self.preview.setText("Preview stopped")
        self.preview.setPixmap(QPixmap())
        self.status.showMessage("Preview stopped")

    def take_snapshot(self) -> None:
        try:
            if self._overlay_in_saves and self.yolo.enabled and self._last_display_frame is not None:
                OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
                ts = datetime.now().strftime("%Y%m%d_%H%M%S")
                path = OUTPUT_DIR / f"snapshot_{ts}.png"
                if not cv2.imwrite(str(path), self._last_display_frame):
                    raise RuntimeError(f"Failed to write {path}")
            else:
                path = self.capture.snapshot(OUTPUT_DIR)
        except Exception as exc:
            QMessageBox.warning(self, "Snapshot failed", str(exc))
            return
        self.status.showMessage(f"Saved {path}")

    def toggle_record(self) -> None:
        if self.capture.is_recording() or getattr(self, "_overlay_writer", None) is not None:
            path = self._stop_any_recording()
            self.btn_record.setText("Record")
            self.status.showMessage(f"Recording saved: {path}")
            return
        try:
            if self._overlay_in_saves and self.yolo.enabled:
                path = self._start_overlay_recording()
            else:
                path = self.capture.start_recording(
                    OUTPUT_DIR, fps=max(1.0, self.capture.stats.fps_measured or 30.0)
                )
        except Exception as exc:
            QMessageBox.warning(self, "Record failed", str(exc))
            return
        self.btn_record.setText("Stop recording")
        self.status.showMessage(f"Recording → {path}")

    def _start_overlay_recording(self) -> Path:
        frame = self._last_display_frame
        if frame is None:
            frame, _ = self.capture.get_frame()
        if frame is None:
            raise RuntimeError("No frame available to start recording")
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        path = OUTPUT_DIR / f"recording_{ts}.avi"
        h, w = frame.shape[:2]
        fps = max(1.0, self.capture.stats.fps_measured or 20.0)
        writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), fps, (w, h))
        if not writer.isOpened():
            raise RuntimeError(f"Could not open video writer for {path}")
        self._overlay_writer = writer
        self._overlay_record_path = path
        return path

    def _stop_any_recording(self) -> Optional[Path]:
        path = None
        if getattr(self, "_overlay_writer", None) is not None:
            try:
                self._overlay_writer.release()
            except Exception:
                pass
            path = getattr(self, "_overlay_record_path", None)
            self._overlay_writer = None
            self._overlay_record_path = None
        if self.capture.is_recording():
            path = self.capture.stop_recording() or path
        return path

    # ----- YOLO -----

    def _class_filter_ids(self) -> Optional[set]:
        mode = self.class_filter_combo.currentData()
        if mode == "person":
            pid = class_id_for_name("person")
            return {pid} if pid is not None else {0}
        if mode == "desk":
            ids = set()
            for name in ("person", "laptop", "cell phone", "cup", "keyboard", "mouse", "book"):
                cid = class_id_for_name(name)
                if cid is not None:
                    ids.add(cid)
            return ids or None
        return None

    def _apply_yolo_settings(self) -> None:
        self.yolo.update_config(
            model_name=self.model_combo.currentData() or "yolo11n.pt",
            conf=float(self.spin_conf.value()),
            iou=float(self.spin_iou.value()),
            imgsz=int(self.imgsz_combo.currentData() or 640),
            max_det=int(self.spin_max_det.value()),
            class_ids=self._class_filter_ids(),
            show_labels=self.chk_show_labels.isChecked(),
            show_conf=self.chk_show_conf.isChecked(),
        )

    def _on_yolo_settings_changed(self, *_args) -> None:
        self._apply_yolo_settings()

    def _on_yolo_enable_toggled(self, checked: bool) -> None:
        # keep both checkboxes in sync
        for box in (self.chk_yolo_enable, self.chk_yolo_video):
            box.blockSignals(True)
            box.setChecked(checked)
            box.blockSignals(False)
        if checked:
            self._apply_yolo_settings()
            self.status.showMessage("Loading YOLO model…")
            ok, err = self.yolo.set_enabled(True)
            if not ok:
                for box in (self.chk_yolo_enable, self.chk_yolo_video):
                    box.blockSignals(True)
                    box.setChecked(False)
                    box.blockSignals(False)
                QMessageBox.warning(self, "YOLO failed", err)
                self.yolo_status.setText(f"Error: {err}")
                self.status.showMessage(err)
                return
            self.status.showMessage("YOLO overlay enabled")
            self.yolo_status.setText("Running…")
        else:
            self.yolo.set_enabled(False)
            self.yolo_status.setText("Detection off")
            self.status.showMessage("YOLO overlay disabled")

    def _reload_yolo_model(self) -> None:
        name = self.model_combo.currentData() or "yolo11n.pt"
        self.status.showMessage(f"Reloading {name}…")
        ok, err = self.yolo.reload_model(name)
        if not ok:
            QMessageBox.warning(self, "Reload failed", err)
            self.yolo_status.setText(f"Error: {err}")
            return
        self._apply_yolo_settings()
        self.status.showMessage(f"Loaded {name}")
        self.yolo_status.setText(f"Loaded {name}")

    # ----- controls -----

    def reload_controls(self) -> None:
        path = self.current_video_path() or "/dev/video0"
        # clear form
        while self.ctrl_form.rowCount():
            self.ctrl_form.removeRow(0)
        self._ctrl_widgets.clear()
        self._ctrl_labels.clear()

        try:
            controls = list_controls(path)
        except Exception as exc:
            self.ctrl_form.addRow(QLabel(f"Failed to list controls: {exc}"))
            return

        if not controls:
            self.ctrl_form.addRow(QLabel("No V4L2 controls found (is v4l-utils installed?)"))
            return

        for ctrl in controls:
            self._add_control_row(path, ctrl)

    def _add_control_row(self, device: str, ctrl: V4LControl) -> None:
        label = QLabel(ctrl.name)
        self._ctrl_labels[ctrl.name] = label

        if ctrl.ctrl_type == "bool":
            w = QCheckBox()
            w.setChecked(bool(ctrl.value))
            w.setEnabled(not ctrl.inactive)
            w.toggled.connect(
                lambda checked, n=ctrl.name, d=device: self._on_bool(d, n, checked)
            )
            self.ctrl_form.addRow(label, w)
            self._ctrl_widgets[ctrl.name] = w
            return

        if ctrl.ctrl_type == "menu":
            w = QComboBox()
            items = ctrl.menu_items or {
                i: str(i) for i in range(ctrl.minimum, ctrl.maximum + 1)
            }
            for key in sorted(items):
                w.addItem(f"{key}: {items[key]}", key)
            # select current
            idx = next((i for i in range(w.count()) if w.itemData(i) == ctrl.value), 0)
            w.setCurrentIndex(idx)
            w.setEnabled(not ctrl.inactive)
            w.currentIndexChanged.connect(
                lambda _i, box=w, n=ctrl.name, d=device: self._on_menu(d, n, box)
            )
            self.ctrl_form.addRow(label, w)
            self._ctrl_widgets[ctrl.name] = w
            return

        # int slider + spin
        wrap = QWidget()
        hl = QHBoxLayout(wrap)
        hl.setContentsMargins(0, 0, 0, 0)
        slider = QSlider(Qt.Horizontal)
        slider.setMinimum(ctrl.minimum)
        slider.setMaximum(ctrl.maximum)
        slider.setSingleStep(ctrl.step or 1)
        slider.setValue(ctrl.value)
        spin = QSpinBox()
        spin.setMinimum(ctrl.minimum)
        spin.setMaximum(ctrl.maximum)
        spin.setSingleStep(ctrl.step or 1)
        spin.setValue(ctrl.value)
        enabled = not ctrl.inactive
        slider.setEnabled(enabled)
        spin.setEnabled(enabled)

        def sync_from_slider(v: int, n=ctrl.name, d=device, s=spin) -> None:
            if self._updating_ctrls:
                return
            s.blockSignals(True)
            s.setValue(v)
            s.blockSignals(False)
            self._apply_ctrl(d, n, v)

        def sync_from_spin(v: int, n=ctrl.name, d=device, s=slider) -> None:
            if self._updating_ctrls:
                return
            s.blockSignals(True)
            s.setValue(v)
            s.blockSignals(False)
            self._apply_ctrl(d, n, v)

        slider.valueChanged.connect(sync_from_slider)
        spin.valueChanged.connect(sync_from_spin)
        hl.addWidget(slider, stretch=1)
        hl.addWidget(spin)
        hint = QLabel(f"default {ctrl.default}")
        hint.setStyleSheet("color:#888; font-size:11px;")
        hl.addWidget(hint)
        self.ctrl_form.addRow(label, wrap)
        self._ctrl_widgets[ctrl.name] = (slider, spin)

    def _on_bool(self, device: str, name: str, checked: bool) -> None:
        if self._updating_ctrls:
            return
        self._apply_ctrl(device, name, 1 if checked else 0)
        # reloading helps enable/disable dependent ctrls (AF, exposure, WB)
        QTimer.singleShot(150, self.reload_controls)

    def _on_menu(self, device: str, name: str, box: QComboBox) -> None:
        if self._updating_ctrls:
            return
        val = box.currentData()
        if val is None:
            return
        self._apply_ctrl(device, name, int(val))
        QTimer.singleShot(150, self.reload_controls)

    def _apply_ctrl(self, device: str, name: str, value: int) -> None:
        ok, msg = set_control(device, name, value)
        if not ok:
            self.status.showMessage(f"Control error {name}: {msg}")
        else:
            self.status.showMessage(f"Set {name}={value}" + (f" ({msg})" if msg else ""))

    def on_reset_controls(self) -> None:
        path = self.current_video_path()
        if not path:
            return
        reset_controls(path)
        self.reload_controls()
        self.status.showMessage("Controls reset to defaults")

    # ----- audio -----

    def start_mic(self) -> None:
        idx = self.audio_combo.currentData()
        dev = None
        if self.audio_combo.currentIndex() >= 0 and self._audio_devices:
            dev = self._audio_devices[self.audio_combo.currentIndex()]
        rate = dev.sample_rate if dev else 48000
        ch = dev.channels if dev else 2
        ok, err = self.mic.start(idx, sample_rate=rate, channels=ch)
        if not ok:
            QMessageBox.warning(self, "Mic failed", err)
            return
        self.btn_mic_start.setEnabled(False)
        self.btn_mic_stop.setEnabled(True)
        self.btn_mic_rec.setEnabled(True)
        self.audio_status.setText(f"Metering device index {idx}")

    def stop_mic(self) -> None:
        self.mic.stop()
        self.btn_mic_start.setEnabled(True)
        self.btn_mic_stop.setEnabled(False)
        self.btn_mic_rec.setEnabled(False)
        self.level_l.set_level(0, 0)
        self.level_r.set_level(0, 0)
        self.audio_status.setText("Mic stopped")

    def record_mic(self) -> None:
        def done(path: Path) -> None:
            QTimer.singleShot(
                0, lambda: self.audio_status.setText(f"Saved mic test: {path}")
            )

        ok, msg = self.mic.start_recording(
            OUTPUT_DIR, seconds=float(self.spin_rec_secs.value()), on_done=done
        )
        if not ok:
            QMessageBox.warning(self, "Mic record failed", msg)
            return
        self.audio_status.setText(f"Recording mic… {msg}")

    # ----- info / self-test -----

    def refresh_info(self) -> None:
        path = self.current_video_path() or "/dev/video0"
        ident = device_identity(path)
        lines = [
            f"App version: {__version__}",
            f"Output dir: {OUTPUT_DIR}",
            "",
            "=== Camera identity ===",
        ]
        for k, v in ident.items():
            lines.append(f"{k}: {v}")
        lines.append("")
        lines.append("=== Formats ===")
        for f in self._formats:
            lines.append(f"  {f.label}")
        lines.append("")
        lines.append("=== V4L2 controls ===")
        for c in list_controls(path):
            flags = f" [{','.join(c.flags)}]" if c.flags else ""
            lines.append(
                f"  {c.name} ({c.ctrl_type}) value={c.value} "
                f"range={c.minimum}..{c.maximum} default={c.default}{flags}"
            )
        lines.append("")
        lines.append("=== Software feature map ===")
        for title, note in SOFTWARE_FEATURES:
            lines.append(f"  • {title}: {note}")
        lines.append("")
        lines.append("=== Audio inputs ===")
        for a in self._audio_devices:
            lines.append(
                f"  [{a.index}] {a.name} ch={a.channels} rate={a.sample_rate} {a.hostapi_name}"
            )
        self.info_text.setPlainText("\n".join(lines))

    def run_self_test(self) -> None:
        path = self.current_video_path()
        if not path:
            QMessageBox.warning(self, "Self-test", "No camera selected")
            return

        was_running = self.capture.is_running()
        if was_running:
            self.stop_preview()

        log: List[str] = []
        results: Dict[str, object] = {"device": path, "tests": []}

        def add(name: str, ok: bool, detail: str = "") -> None:
            status = "PASS" if ok else "FAIL"
            line = f"[{status}] {name}" + (f" — {detail}" if detail else "")
            log.append(line)
            results["tests"].append({"name": name, "ok": ok, "detail": detail})
            self.self_test_log.setPlainText("\n".join(log))
            self.self_test_log.repaint()

        self.self_test_log.setPlainText("Running self-test…")
        QTimer.singleShot(0, lambda: None)

        # Format matrix: key resolutions
        targets = [
            ("MJPG", 1280, 720),
            ("MJPG", 1920, 1080),
            ("MJPG", 2560, 1440),
            ("MJPG", 3840, 2160),
            ("YUYV", 640, 480),
        ]
        available = {(f.pixel_format, f.width, f.height) for f in self._formats}
        # If formats empty, still try targets
        worker = CaptureWorker()
        try:
            for fourcc, w, h in targets:
                if available and (fourcc, w, h) not in available:
                    add(f"format {w}x{h} {fourcc}", False, "not advertised")
                    continue
                ok, err = worker.open(path, w, h, fourcc)
                if not ok:
                    add(f"open {w}x{h} {fourcc}", False, err)
                    continue
                time.sleep(1.2)
                st = worker.stats
                fps_ok = st.fps_measured >= 5.0 or st.frames >= 10
                size_ok = st.width == w and st.height == h
                add(
                    f"preview {w}x{h} {fourcc}",
                    ok and fps_ok,
                    f"got {st.width}x{st.height} fps={st.fps_measured:.1f} frames={st.frames}"
                    + ("" if size_ok else " (size mismatch)"),
                )
                worker.close()
                time.sleep(0.2)

            # Controls smoke
            ctrls = {c.name: c for c in list_controls(path)}
            for cname in (
                "brightness",
                "contrast",
                "focus_automatic_continuous",
                "power_line_frequency",
                "white_balance_automatic",
            ):
                if cname not in ctrls:
                    add(f"control {cname}", False, "missing")
                    continue
                c = ctrls[cname]
                original = c.value
                if c.ctrl_type == "bool":
                    set_control(path, cname, 0 if original else 1)
                    time.sleep(0.05)
                    set_control(path, cname, original)
                elif c.ctrl_type == "menu":
                    # toggle to another menu value if possible
                    alts = [k for k in (c.menu_items or {}) if k != original]
                    if alts:
                        set_control(path, cname, alts[0])
                        time.sleep(0.05)
                    set_control(path, cname, original)
                else:
                    trial = original + (c.step or 1)
                    if trial > c.maximum:
                        trial = original - (c.step or 1)
                    if c.minimum <= trial <= c.maximum and trial != original:
                        set_control(path, cname, trial)
                        time.sleep(0.05)
                    set_control(path, cname, original)
                add(f"control {cname}", True, f"toggled around {original}")

            # Mic
            pref = preferred_audio_device(self._audio_devices)
            if pref and pref.index is not None:
                mok, merr = self.mic.start(pref.index, pref.sample_rate, pref.channels)
                if not mok:
                    add("mic open", False, merr)
                else:
                    time.sleep(1.0)
                    rms = self.mic.levels.rms
                    add(
                        "mic levels",
                        True,
                        f"rms={rms:.4f} peakL={self.mic.levels.left:.3f} peakR={self.mic.levels.right:.3f}",
                    )
                    self.mic.stop()
            else:
                add("mic open", False, "no EMEET/default input found")
        finally:
            worker.close()

        report_path = OUTPUT_DIR / "self_test_report.json"
        OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
        report_path.write_text(json.dumps(results, indent=2))
        log.append(f"\nReport written to {report_path}")
        self.self_test_log.setPlainText("\n".join(log))
        self.status.showMessage("Self-test finished")

        if was_running:
            self.start_preview()

    # ----- frame tick -----

    def _on_tick(self) -> None:
        if self.capture.is_running():
            frame, fid = self.capture.get_frame()
            if frame is not None and fid != self._last_frame_id:
                self._last_frame_id = fid
                if self.yolo.enabled:
                    # submit a copy so capture buffer is not shared
                    self.yolo.submit(frame.copy(), fid)
                self._show_frame(frame)
            st = self.capture.stats
            rec = "  REC" if (
                self.capture.is_recording()
                or getattr(self, "_overlay_writer", None) is not None
            ) else ""
            hud = (
                f"{st.width}x{st.height}  {st.fourcc}  "
                f"{st.fps_measured:5.1f} fps  frames={st.frames}  drops={st.drops}{rec}"
            )
            if self.yolo.enabled:
                ds = self.yolo.stats()
                hud += (
                    f"  |  det={ds.fps:4.1f}fps  {ds.latency_ms:5.0f}ms  "
                    f"{ds.object_count} obj"
                )
                err = f"  ERR {ds.error}" if ds.error else ""
                self.yolo_status.setText(
                    f"{ds.model_name or 'model'}  det={ds.fps:.1f}fps  "
                    f"{ds.latency_ms:.0f}ms  objs={ds.object_count}  "
                    f"inferences={ds.inference_count}{err}"
                )
            self.hud.setText(hud)

        if self.mic.is_running():
            lv = self.mic.levels
            self.level_l.set_level(lv.left, lv.peak_left)
            self.level_r.set_level(lv.right, lv.peak_right)

    def _show_frame(self, frame_bgr: np.ndarray) -> None:
        img = frame_bgr
        dets = []
        show_labels = True
        show_conf = True
        if self.yolo.enabled:
            dets, _st = self.yolo.get_detections()
            cfg = self.yolo.get_config()
            show_labels = cfg.show_labels
            show_conf = cfg.show_conf
            # Draw in unmirrored coords, then mirror whole image so geometry stays correct
            if dets:
                img = draw_detections(
                    img,
                    dets,
                    mirror=False,
                    show_labels=show_labels,
                    show_conf=show_conf,
                )
        if self._mirror:
            img = cv2.flip(img, 1)
        self._last_display_frame = img
        writer = getattr(self, "_overlay_writer", None)
        if writer is not None:
            try:
                writer.write(img)
            except Exception:
                pass
        rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb.shape
        bytes_per_line = ch * w
        qimg = QImage(rgb.data, w, h, bytes_per_line, QImage.Format_RGB888)
        # copy so Qt owns memory
        qimg = qimg.copy()
        pix = QPixmap.fromImage(qimg)
        target = self.preview.size()
        self.preview.setPixmap(
            pix.scaled(target, Qt.KeepAspectRatio, Qt.SmoothTransformation)
        )

    def closeEvent(self, event) -> None:  # noqa: N802
        self._stop_any_recording()
        self.yolo.stop()
        self.capture.close()
        self.mic.stop()
        super().closeEvent(event)
