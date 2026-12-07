# EMEET SmartCam C960 4K — feature test app

Simple Linux desktop app to exercise the connected **EMEET SmartCam C960 4K** webcam:

- Live preview at every advertised resolution (including 4K MJPEG)
- Dynamic V4L2 image controls (brightness, AF, exposure, anti-flicker, zoom, …)
- **YOLO object-detection overlay** (Ultralytics nano models, CPU async worker)
- Dual-mic level meter + short WAV test recording
- Snapshots and AVI recordings (optional annotated)
- Device info + automated self-test report

## Requirements

- Linux with V4L2 (`/dev/video*`)
- `v4l-utils` (`v4l2-ctl`) — `sudo apt install v4l-utils`
- Python 3.10+ with a local venv (created automatically by `./run.sh`)

## Run

```bash
cd ~/webcam
./run.sh
```

Or manually:

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python -m app
```

Snapshots, recordings, mic WAVs, and `self_test_report.json` land in `./captures/`.

## Tabs

| Tab | What it does |
|-----|----------------|
| **Video** | Pick camera/format, start preview, mirror, YOLO toggle, snapshot, record |
| **Detect** | Enable YOLO, model/conf/IoU/imgsz, class filter, overlay in saves |
| **Image / UVC** | Live sliders for every exposed V4L2 control; reset defaults |
| **Audio** | Select EMEET USB mics, stereo meters, timed WAV capture |
| **Info** | Identity, format matrix, control dump, physical checklist, self-test |

## YOLO overlay

1. Start preview (720p or 1080p recommended on CPU).
2. Open **Detect** (or check **YOLO object overlay** on Video).
3. First enable downloads `yolo11n.pt` automatically (~5–6 MB).
4. Boxes update on a background thread; HUD shows `det=…fps …ms N obj`.
5. Optional: include boxes in snapshot/recording via the Detect tab checkbox.

This machine is **CPU-only**. Nano @ 640 typically yields several detect FPS while the preview stays smooth. Lower **Inference size** to 320/480 for more speed.

## Notes

- 4K and other high modes need **MJPG**. YUYV is only available at 640× sizes on this camera.
- Proprietary EMEETLINK filters/firmware updates are Windows/macOS-only and not reimplemented here.
- Physical features (privacy cover, clip, tripod thread, 73° FoV) are checklist-only.
