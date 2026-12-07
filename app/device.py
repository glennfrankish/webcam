"""Device discovery, format enumeration, and V4L2 control helpers."""

from __future__ import annotations

import os
import re
import subprocess
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Tuple


@dataclass
class FormatMode:
    pixel_format: str  # e.g. MJPG, YUYV
    width: int
    height: int

    @property
    def label(self) -> str:
        return f"{self.width}x{self.height} ({self.pixel_format})"


@dataclass
class V4LControl:
    name: str
    ctrl_type: str  # int, bool, menu
    minimum: int
    maximum: int
    step: int
    default: int
    value: int
    flags: List[str] = field(default_factory=list)
    menu_items: Dict[int, str] = field(default_factory=dict)

    @property
    def inactive(self) -> bool:
        return "inactive" in self.flags


@dataclass
class VideoDevice:
    path: str
    name: str
    bus_info: str = ""
    driver: str = ""
    serial: str = ""
    is_capture: bool = True
    formats: List[FormatMode] = field(default_factory=list)


@dataclass
class AudioDevice:
    name: str
    index: Optional[int] = None  # sounddevice index
    alsa_card: Optional[int] = None
    alsa_device: Optional[int] = None
    channels: int = 2
    sample_rate: int = 48000
    hostapi_name: str = ""

    @property
    def alsa_hw(self) -> Optional[str]:
        if self.alsa_card is None or self.alsa_device is None:
            return None
        return f"hw:{self.alsa_card},{self.alsa_device}"


def _run(cmd: List[str], timeout: float = 8.0) -> str:
    try:
        proc = subprocess.run(
            cmd,
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
    except FileNotFoundError:
        return ""
    except subprocess.TimeoutExpired:
        return ""
    return (proc.stdout or "") + (proc.stderr or "")


def list_video_devices() -> List[VideoDevice]:
    """Return capture-capable V4L2 devices."""
    devices: List[VideoDevice] = []
    raw = _run(["v4l2-ctl", "--list-devices"])
    if raw.strip():
        current_name = ""
        current_paths: List[str] = []
        for line in raw.splitlines():
            if not line.strip():
                continue
            if not line.startswith("\t") and not line.startswith(" "):
                if current_name and current_paths:
                    devices.extend(_build_video_entries(current_name, current_paths))
                current_name = line.rstrip(":").strip()
                current_paths = []
            else:
                path = line.strip()
                if path.startswith("/dev/video"):
                    current_paths.append(path)
        if current_name and current_paths:
            devices.extend(_build_video_entries(current_name, current_paths))

    if not devices:
        for path in sorted(Path("/dev").glob("video*")):
            devices.append(_probe_video_device(str(path), name=path.name))

    # Prefer EMEET first
    devices.sort(key=lambda d: (0 if "EMEET" in d.name.upper() else 1, d.path))
    return [d for d in devices if d.is_capture]


def _build_video_entries(name: str, paths: List[str]) -> List[VideoDevice]:
    out: List[VideoDevice] = []
    for path in paths:
        out.append(_probe_video_device(path, name=name))
    return out


def _probe_video_device(path: str, name: str = "") -> VideoDevice:
    info = _run(["v4l2-ctl", f"--device={path}", "--info"])
    caps = _run(["v4l2-ctl", f"--device={path}", "--all"])
    is_capture = "Video Capture" in caps or "Video Capture" in info
    # Metadata-only nodes often lack Streaming + Video Capture device caps cleanly
    if "Device Caps" in caps:
        # crude: if Device Caps section has Video Capture
        m = re.search(r"Device Caps\s*:\s*0x[0-9a-fA-F]+\n((?:\s+.+\n)+)", caps)
        if m and "Video Capture" not in m.group(1):
            is_capture = False
    driver = _match(r"Driver name\s*:\s*(.+)", info) or ""
    card = _match(r"Card type\s*:\s*(.+)", info) or name or path
    bus = _match(r"Bus info\s*:\s*(.+)", info) or ""
    serial = _read_udev_serial(path)
    formats = list_formats(path) if is_capture else []
    return VideoDevice(
        path=path,
        name=card.strip() or name or path,
        bus_info=bus.strip(),
        driver=driver.strip(),
        serial=serial,
        is_capture=is_capture,
        formats=formats,
    )


def _read_udev_serial(path: str) -> str:
    out = _run(["udevadm", "info", "--query=property", f"--name={path}"])
    for key in ("ID_SERIAL_SHORT=", "ID_SERIAL="):
        for line in out.splitlines():
            if line.startswith(key):
                return line.split("=", 1)[1].strip()
    return ""


def _match(pattern: str, text: str) -> Optional[str]:
    m = re.search(pattern, text)
    return m.group(1) if m else None


def list_formats(device: str = "/dev/video0") -> List[FormatMode]:
    """Enumerate pixel formats and sizes via v4l2-ctl or ffmpeg."""
    modes: List[FormatMode] = []
    raw = _run(["v4l2-ctl", f"--device={device}", "--list-formats-ext"])
    if raw.strip():
        current_fmt = ""
        for line in raw.splitlines():
            fm = re.search(r"\[\d+\]:\s+'([A-Z0-9\s]+)'", line)
            if fm:
                current_fmt = fm.group(1).strip().replace(" ", "")
                # Normalize common fourccs
                if current_fmt.upper() in ("MJPG", "JPEG"):
                    current_fmt = "MJPG"
                elif "YUYV" in current_fmt.upper():
                    current_fmt = "YUYV"
                continue
            sm = re.search(r"Size:\s+Discrete\s+(\d+)x(\d+)", line)
            if sm and current_fmt:
                modes.append(
                    FormatMode(current_fmt, int(sm.group(1)), int(sm.group(2)))
                )
        if modes:
            return _unique_modes(modes)

    # Fallback: ffmpeg list_formats
    ff = _run(
        ["ffmpeg", "-hide_banner", "-f", "v4l2", "-list_formats", "all", "-i", device]
    )
    for line in ff.splitlines():
        if ":" not in line:
            continue
        # Compressed: mjpeg : Motion-JPEG : 3840x2160 2560x1440 ...
        m = re.search(
            r"(?:Compressed|Raw)\s*:\s*(\w+)\s*:.*?:\s*(.+)$", line, re.IGNORECASE
        )
        if not m:
            continue
        pix = m.group(1).lower()
        if pix in ("mjpeg", "mjpg"):
            fourcc = "MJPG"
        elif pix in ("yuyv422", "yuyv"):
            fourcc = "YUYV"
        else:
            fourcc = pix.upper()[:4]
        for wh in re.findall(r"(\d+)x(\d+)", m.group(2)):
            modes.append(FormatMode(fourcc, int(wh[0]), int(wh[1])))
    return _unique_modes(modes)


def _unique_modes(modes: List[FormatMode]) -> List[FormatMode]:
    seen = set()
    out: List[FormatMode] = []
    for m in modes:
        key = (m.pixel_format, m.width, m.height)
        if key in seen:
            continue
        seen.add(key)
        out.append(m)
    out.sort(key=lambda x: (x.pixel_format, -x.width * x.height))
    return out


_CTRL_LINE = re.compile(
    r"^\s*([a-z0-9_]+)\s+0x[0-9a-f]+\s+\((\w+)\)\s*:\s*(.*)$", re.IGNORECASE
)


def list_controls(device: str = "/dev/video0") -> List[V4LControl]:
    raw = _run(["v4l2-ctl", f"--device={device}", "--list-ctrls-menus"])
    if not raw.strip():
        raw = _run(["v4l2-ctl", f"--device={device}", "--list-ctrls"])
    controls: List[V4LControl] = []
    current: Optional[V4LControl] = None
    for line in raw.splitlines():
        m = _CTRL_LINE.match(line)
        if m:
            name, ctype, rest = m.group(1), m.group(2).lower(), m.group(3)
            props = _parse_ctrl_props(rest)
            current = V4LControl(
                name=name,
                ctrl_type=ctype,
                minimum=props.get("min", 0),
                maximum=props.get("max", 0),
                step=props.get("step", 1) or 1,
                default=props.get("default", 0),
                value=props.get("value", props.get("default", 0)),
                flags=props.get("flags", []),
            )
            # skip useless zero-range continuous zoom etc.
            if current.minimum == 0 and current.maximum == 0 and ctype == "int":
                current = None
                continue
            controls.append(current)
            continue
        # menu item under current control
        if current is not None and current.ctrl_type == "menu":
            mm = re.match(r"^\s+(\d+):\s*(.+)$", line)
            if mm:
                current.menu_items[int(mm.group(1))] = mm.group(2).strip()
    return controls


def _parse_ctrl_props(rest: str) -> dict:
    out: dict = {"flags": []}
    for part in rest.split():
        if "=" in part:
            k, v = part.split("=", 1)
            if k == "flags":
                out["flags"] = [f.strip() for f in v.split(",") if f.strip()]
            else:
                try:
                    out[k] = int(v)
                except ValueError:
                    # value may include parenthetical label: value=1
                    try:
                        out[k] = int(re.match(r"-?\d+", v).group(0))  # type: ignore
                    except Exception:
                        pass
        elif part.startswith("flags="):
            out["flags"] = part.split("=", 1)[1].split(",")
    # flags=inactive may appear without space split correctly
    if "inactive" in rest and "inactive" not in out["flags"]:
        out["flags"].append("inactive")
    return out


def get_control(device: str, name: str) -> Optional[int]:
    raw = _run(["v4l2-ctl", f"--device={device}", f"--get-ctrl={name}"])
    m = re.search(rf"{re.escape(name)}:\s*(-?\d+)", raw)
    return int(m.group(1)) if m else None


def set_control(device: str, name: str, value: int) -> Tuple[bool, str]:
    raw = _run(
        ["v4l2-ctl", f"--device={device}", f"--set-ctrl={name}={int(value)}"]
    )
    err = ""
    if "error" in raw.lower() or "failed" in raw.lower():
        err = raw.strip()
        return False, err
    # verify
    got = get_control(device, name)
    if got is not None and got != int(value):
        # some bools/menus still ok if close; report mismatch soft
        return True, f"set {name}={value}, read back {got}"
    return True, ""


def reset_controls(device: str) -> None:
    for ctrl in list_controls(device):
        if "inactive" in ctrl.flags:
            continue
        set_control(device, ctrl.name, ctrl.default)


def preferred_video_device(devices: Optional[List[VideoDevice]] = None) -> Optional[VideoDevice]:
    devices = devices if devices is not None else list_video_devices()
    for d in devices:
        if "EMEET" in d.name.upper() or "C960" in d.name.upper():
            return d
    return devices[0] if devices else None


def list_audio_input_devices() -> List[AudioDevice]:
    """Enumerate capture audio devices via sounddevice + ALSA cards."""
    devices: List[AudioDevice] = []
    alsa_cards = _parse_arecord_cards()

    try:
        import sounddevice as sd

        for idx, info in enumerate(sd.query_devices()):
            if int(info.get("max_input_channels", 0)) <= 0:
                continue
            name = str(info.get("name", f"input-{idx}"))
            hostapis = sd.query_hostapis()
            host = ""
            try:
                host = str(hostapis[info["hostapi"]]["name"])
            except Exception:
                pass
            channels = int(info.get("max_input_channels") or 2)
            rate = int(info.get("default_samplerate") or 48000)
            ad = AudioDevice(
                name=name,
                index=idx,
                channels=min(channels, 2),
                sample_rate=rate,
                hostapi_name=host,
            )
            # attach alsa card if name matches
            for card, cname, dev in alsa_cards:
                if cname.lower() in name.lower() or name.lower() in cname.lower():
                    ad.alsa_card = card
                    ad.alsa_device = dev
                    break
            devices.append(ad)
    except Exception:
        pass

    if not devices:
        for card, cname, dev in alsa_cards:
            devices.append(
                AudioDevice(
                    name=cname,
                    alsa_card=card,
                    alsa_device=dev,
                    channels=2,
                    sample_rate=48000,
                )
            )
    devices.sort(key=lambda d: (0 if "EMEET" in d.name.upper() else 1, d.name))
    return devices


def _parse_arecord_cards() -> List[Tuple[int, str, int]]:
    """Return list of (card, name, device)."""
    out: List[Tuple[int, str, int]] = []
    raw = _run(["arecord", "-l"])
    card = None
    name = ""
    for line in raw.splitlines():
        m = re.match(r"card\s+(\d+):\s+\S+\s+\[([^\]]+)\].*device\s+(\d+):", line)
        if m:
            out.append((int(m.group(1)), m.group(2).strip(), int(m.group(3))))
    return out


def preferred_audio_device(
    devices: Optional[List[AudioDevice]] = None,
) -> Optional[AudioDevice]:
    devices = devices if devices is not None else list_audio_input_devices()
    for d in devices:
        if "EMEET" in d.name.upper() or "C960" in d.name.upper():
            return d
    return devices[0] if devices else None


def device_identity(device: str = "/dev/video0") -> Dict[str, str]:
    info = _run(["v4l2-ctl", f"--device={device}", "--all"])
    udev = _run(["udevadm", "info", "--query=property", f"--name={device}"])
    props = {}
    for line in udev.splitlines():
        if "=" in line:
            k, v = line.split("=", 1)
            props[k] = v
    return {
        "path": device,
        "card": _match(r"Card type\s*:\s*(.+)", info) or props.get("ID_V4L_PRODUCT", ""),
        "driver": _match(r"Driver name\s*:\s*(.+)", info) or "",
        "bus": _match(r"Bus info\s*:\s*(.+)", info) or "",
        "serial": props.get("ID_SERIAL_SHORT", props.get("ID_SERIAL", "")),
        "vendor_id": props.get("ID_VENDOR_ID", ""),
        "model_id": props.get("ID_MODEL_ID", ""),
        "model": props.get("ID_MODEL", ""),
        "exists": str(os.path.exists(device)),
    }


PHYSICAL_FEATURES = [
    ("Privacy shutter", "Physical cover — slide/flip over lens when idle"),
    ("Monitor clip", "180° adjustable base / clip mount"),
    ("360° head", "Rotate camera head manually"),
    ("Tripod thread", '1/4" mount on base'),
    ("Field of view", "Fixed ~73° (not software-adjustable on this model)"),
    ("Activity LED", "Lights when an app opens the camera stream"),
]

SOFTWARE_FEATURES = [
    ("4K MJPEG preview", "3840x2160 MJPG"),
    ("2K / 1080p / 720p", "Lower MJPEG modes"),
    ("YUYV low-res", "Uncompressed 640x modes"),
    ("Autofocus (PDAF)", "focus_automatic_continuous"),
    ("Manual focus", "focus_absolute when AF off"),
    ("Auto exposure", "auto_exposure"),
    ("Manual exposure", "exposure_time_absolute"),
    ("Auto white balance", "white_balance_automatic"),
    ("Manual WB temp", "white_balance_temperature"),
    ("Anti-flicker", "power_line_frequency 50/60 Hz"),
    ("Image knobs", "brightness/contrast/saturation/hue/sharpness/gamma/gain"),
    ("Backlight compensation", "backlight_compensation"),
    ("Digital zoom", "zoom_absolute"),
    ("Dual mics", "USB stereo capture @ 48 kHz"),
]
