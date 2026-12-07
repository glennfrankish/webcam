# EMEET SmartCam C960 4K — feature test app

Linux desktop app to exercise an **EMEET SmartCam C960 4K** webcam:

- Live preview at every advertised resolution (including **4K MJPEG**)
- V4L2 image controls (brightness, autofocus, exposure, anti-flicker, zoom, …)
- **YOLO object-detection overlay** (Ultralytics nano models, async CPU worker)
- Dual built-in mic level meter + short WAV test recording
- Snapshots and AVI recordings (optional YOLO boxes)
- Device info panel and automated self-test

Repository: https://github.com/glennfrankish/webcam

---

## Requirements

| Dependency | Notes |
|------------|--------|
| Linux + V4L2 | Camera shows up as `/dev/video*` |
| `v4l-utils` | `sudo apt install v4l-utils` (provides `v4l2-ctl`) |
| Python 3.10+ | Local `.venv` is created by `./run.sh` |
| Membership in `video` / `audio` groups | Typical on desktop installs |

Optional: `ffmpeg` (useful for probing formats).

---

## How to run

### Quick start (recommended)

```bash
git clone https://github.com/glennfrankish/webcam.git
cd webcam
./run.sh
```

`./run.sh` will:

1. Create `.venv` if needed  
2. Install Python deps from `requirements.txt`  
3. Force **CPU-only PyTorch** (avoids CUDA/Triton segfaults on machines without NVIDIA GPUs)  
4. Keep **OpenCV headless** so it does not break PyQt5  
5. Launch the GUI (`python -m app`)

### Manual setup

```bash
cd webcam
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt

# Headless OpenCV (required for PyQt5):
.venv/bin/pip uninstall -y opencv-python 2>/dev/null || true
.venv/bin/pip install 'opencv-python-headless>=4.8,<5'

# CPU-only PyTorch (required without an NVIDIA GPU):
.venv/bin/pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu

.venv/bin/python -m app
```

### Outputs

Writable files go under `./captures/` (gitignored):

| File | Description |
|------|-------------|
| `snapshot_YYYYMMDD_HHMMSS.png` | Still frame |
| `recording_YYYYMMDD_HHMMSS.avi` | Short video |
| `mic_test_YYYYMMDD_HHMMSS.wav` | Mic test clip |
| `self_test_report.json` | Info-tab self-test results |

YOLO weights (e.g. `yolo11n.pt`, ~5–6 MB) download on first Detect enable and are gitignored.

---

## Using the app

### Video tab

1. Select the EMEET camera (`/dev/video0`).  
2. Choose a **Format** — use **MJPG** above 640p (4K requires MJPG).  
3. **Start preview**.  
4. Optional: mirror, YOLO overlay toggle.  
5. **Snapshot** / **Record**.

The HUD shows resolution, codec, FPS, drops, and (with Detect on) detection FPS / latency / object count.

**Tip:** For YOLO on CPU, prefer **1280×720** or **1920×1080** MJPG rather than 4K.

### Detect tab (YOLO)

1. Start a preview first.  
2. Enable **Enable YOLO overlay** (synced with the Video-tab checkbox).  
3. First enable loads `yolo11n.pt` (or pick `yolov8n.pt`).  
4. Adjust confidence, IoU, inference size (320/480/640), class filter, labels.  
5. Optionally include boxes in snapshot/recording.

Detection runs on a background thread (latest-frame queue) so the preview stays smooth. On CPU, expect a few–teen detect FPS with nano weights; lower inference size if needed.

### Image / UVC tab

Live V4L2 controls via `v4l2-ctl`: brightness, contrast, saturation, hue, gamma, gain, sharpness, backlight, power-line frequency (50/60 Hz), white balance, exposure, focus, zoom, and more. **Reset defaults** restores firmware defaults. Some knobs stay inactive until you turn off auto modes (AF, auto WB, aperture-priority exposure).

### Audio tab

1. Select **EMEET SmartCam C960 4K** USB Audio.  
2. **Start meter** for stereo peaks.  
3. **Record test WAV** for a few seconds into `captures/`.

### Info tab

- USB / V4L identity, format matrix, control dump  
- Physical feature checklist (privacy cover, mount, FoV, LED)  
- **Run self-test** across key resolutions, controls, and mic  

---

## Project layout

```
webcam/
  run.sh                 # launcher (venv, CPU torch, headless OpenCV)
  requirements.txt
  README.md
  .gitignore             # ignores captures/, media, weights, .venv
  app/
    __main__.py          # python -m app
    main.py              # QApplication entry
    main_window.py       # PyQt5 UI
    capture.py           # V4L2 capture thread
    device.py            # formats, controls, audio discovery
    audio.py             # mic meter + WAV
    yolo_detect.py       # YOLO worker + drawing
  captures/              # runtime outputs (not in git)
```

---

## Troubleshooting

| Symptom | Fix |
|---------|-----|
| `.venv` not created / pip fails | Often **disk full on `/`** (pip uses `/tmp` on root). Check `df -h / /home`. `./run.sh` now uses `$ROOT/.tmp` on `/home`. Free space or `rm -rf ~/.cache/pip`. |
| `cv2` has no `VideoCapture` | Partial OpenCV install after a failed pip run. Re-run `./run.sh` after freeing disk. |
| Qt plugin / startup crash | Use `opencv-python-headless`, not `opencv-python`. Prefer `./run.sh`. |
| Segfault when enabling YOLO | Install CPU torch: `./run.sh`, or `pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu` after removing CUDA torch/triton. |
| No camera / open failed | Close other apps using the cam; `v4l2-ctl --list-devices`; check `video` group. |
| Black high-res preview | Switch to **MJPG** (YUYV is only 640× on this camera). |
| YOLO slow | Inference size 320/480; 720p preview; person-only filter. |
| YOLO load error | Need network once for weights, or place `yolo11n.pt` in the project root. |
| Mic silent | Select the EMEET USB device, not the onboard analog input. |
| Controls greyed out | Disable continuous AF / auto WB / aperture-priority as needed. |

---

## Notes

- High resolutions need **MJPG**. **YUYV** is only 640×480 and 640×360 on the C960.  
- Proprietary **EMEETLINK** (Windows/macOS) filters and firmware update are out of scope.  
- Physical features (privacy shutter, clip, 1/4″ tripod, ~73° FoV, activity LED) are checklist-only.  
- Media and weights are blocked by `.gitignore` so sample captures are not committed by accident.
