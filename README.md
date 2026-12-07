# EMEET SmartCam C960 4K — feature test app

Linux desktop app for the **EMEET SmartCam C960 4K** (`/dev/video0` + USB stereo mics).

Features:

- Live preview at every advertised resolution (including **4K MJPEG**)
- Dynamic V4L2 image controls (brightness, AF, exposure, anti-flicker, zoom, …)
- **YOLO object-detection overlay** (Ultralytics nano models, async CPU worker)
- Dual-mic level meter + short WAV test recording
- Snapshots and AVI recordings (optional YOLO annotations)
- Device info + automated self-test report

## Requirements

| Dependency | Notes |
|------------|--------|
| Linux + V4L2 | Camera at `/dev/video*` |
| `v4l-utils` | `sudo apt install v4l-utils` (for `v4l2-ctl` controls) |
| Python 3.10+ | Local `.venv` created by `./run.sh` |
| User in `video` / `audio` groups | Usually already true on desktop installs |

Optional system packages already useful if present: `ffmpeg`.

## Quick start

```bash
cd ~/webcam
./run.sh
```

First run creates `.venv`, installs `requirements.txt`, and launches the GUI.

### Manual setup

```bash
cd ~/webcam
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
# Keep OpenCV headless so it does not fight PyQt5:
.venv/bin/pip uninstall -y opencv-python 2>/dev/null || true
.venv/bin/pip install 'opencv-python-headless>=4.8,<5'
# CPU-only PyTorch (required without an NVIDIA GPU — CUDA wheels can SIGSEGV):
.venv/bin/pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu
.venv/bin/python -m app
```

### Outputs

Everything writable lands in `./captures/`:

- `snapshot_YYYYMMDD_HHMMSS.png`
- `recording_YYYYMMDD_HHMMSS.avi`
- `mic_test_YYYYMMDD_HHMMSS.wav`
- `self_test_report.json`

YOLO weights (e.g. `yolo11n.pt`) download into the project directory on first Detect enable (~5–6 MB). They are gitignored.

---

## Usage by tab

### Video

1. Confirm **Camera** is the EMEET device (`/dev/video0`).
2. Pick a **Format** (prefer **MJPG** for anything above 640p; 4K requires MJPG).
3. Click **Start preview**.
4. Optional: **Mirror preview**, **YOLO object overlay**.
5. **Snapshot** / **Record** — with YOLO on and “include overlay in saves” enabled (Detect tab), files include boxes.

HUD under the preview shows resolution, codec, measured FPS, drops, and (when Detect is on) detection FPS / latency / object count.

**Tip:** For YOLO on CPU, use **1280×720** or **1920×1080** MJPG rather than 4K.

### Detect (YOLO)

1. Start a preview first.
2. Enable **Enable YOLO overlay** (or the Video-tab checkbox — they stay in sync).
3. First enable downloads and loads `yolo11n.pt` (fallback option: `yolov8n.pt`).
4. Tune:
   - **Confidence** — minimum score (default 0.35)
   - **IoU (NMS)** — box suppression (default 0.45)
   - **Inference size** — 320 / 480 / 640 (smaller = faster on CPU)
   - **Max detections**
   - **Class filter** — all COCO, person only, or desk set (person/laptop/phone/cup/…)
   - **Show labels / confidence**
   - **Include overlay in snapshot & recording**
5. **Reload model** after changing the model dropdown if needed.
6. Status line shows model name, detect FPS, latency ms, object count.

Detection runs on a **background thread** with a latest-frame-only queue: the camera preview stays smooth even if inference is slower than 30 FPS.

This host is **CPU-only**. Expect on the order of a few–teen detect FPS with nano weights; lower inference size if the overlay feels laggy.

### Image / UVC

- Lists every V4L2 control the camera exposes (brightness, contrast, saturation, hue, gamma, gain, sharpness, backlight, power-line frequency, white balance, exposure, focus, zoom, …).
- Toggles and sliders write live via `v4l2-ctl`.
- Dependent controls (e.g. manual focus while AF is on) show as inactive until you change the parent mode.
- **Reset defaults** restores firmware defaults.

### Audio

1. Select the **EMEET SmartCam C960 4K** microphone (USB Audio).
2. **Start meter** — stereo peak bars + peak-hold.
3. **Record test WAV** for N seconds (saved under `captures/`).

### Info

- Device identity (USB IDs, serial, driver, bus)
- Full format matrix and control dump
- Software feature map + **physical checklist** (privacy cover, clip, tripod, FoV, LED — not software-controlled)
- **Run self-test** — walks key resolutions, pokes controls, samples the mic, writes `captures/self_test_report.json`

---

## Project layout

```
webcam/
  run.sh              # launcher (venv + headless OpenCV guard)
  requirements.txt
  README.md
  app/
    __main__.py       # python -m app
    main.py
    main_window.py    # PyQt5 UI
    capture.py        # V4L2 capture thread
    device.py         # enumerate formats/controls/audio
    audio.py          # mic meter + WAV
    yolo_detect.py    # YOLO worker + draw helpers
  captures/           # runtime outputs (gitignored)
  .venv/              # local env (gitignored)
```

## Troubleshooting

| Symptom | What to try |
|---------|-------------|
| App aborts on start / Qt plugin errors | Ensure `opencv-python` is **not** installed in the venv; use `opencv-python-headless`. `./run.sh` removes stray `cv2/qt` plugins. |
| Segmentation fault when enabling YOLO | CUDA PyTorch/Triton on a CPU-only machine. Re-run `./run.sh` (installs CPU torch) or: `.venv/bin/pip uninstall -y torch torchvision triton && .venv/bin/pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu` |
| Segmentation fault at startup | Same OpenCV/Qt clash as above; also try `QT_QPA_PLATFORM=xcb ./run.sh`. |
| No camera / open failed | Unplug other apps using the cam; check `v4l2-ctl --list-devices`; confirm you are in group `video`. |
| Black preview at high res | Use **MJPG**, not YUYV. YUYV is only 640× on this camera. |
| YOLO slow | Drop inference size to 320/480; use 720p preview; person-only filter. |
| YOLO load error | Need network once for weight download, or place `yolo11n.pt` in the project root. |
| Mic silent | Select the EMEET USB device (not the onboard ALC analog input). |
| Controls inactive | Turn off auto WB / continuous AF / aperture-priority exposure to unlock manual sliders. |

## Notes

- 4K and other high modes need **MJPG**. Raw **YUYV** is only 640×480 and 640×360 on the C960.
- Proprietary **EMEETLINK** filters/firmware update are Windows/macOS-only and are not reimplemented here.
- Physical features (privacy shutter, 360° head, clip, 1/4″ tripod, ~73° FoV, activity LED) are checklist-only.
