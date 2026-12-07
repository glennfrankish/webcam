"""Microphone metering and short test recordings."""

from __future__ import annotations

import threading
import wave
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Callable, List, Optional, Tuple

import numpy as np

try:
    import sounddevice as sd
except Exception:  # pragma: no cover
    sd = None  # type: ignore


@dataclass
class LevelSnapshot:
    left: float = 0.0
    right: float = 0.0
    peak_left: float = 0.0
    peak_right: float = 0.0
    rms: float = 0.0
    error: str = ""


class MicMonitor:
    """Stream microphone input and expose stereo peak/RMS levels."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._stream = None
        self._levels = LevelSnapshot()
        self._device_index: Optional[int] = None
        self._sample_rate = 48000
        self._channels = 2
        self._recording = False
        self._record_chunks: List[np.ndarray] = []
        self._record_path: Optional[Path] = None
        self._record_seconds = 0.0
        self._record_target = 0.0
        self._on_record_done: Optional[Callable[[Path], None]] = None

    @property
    def levels(self) -> LevelSnapshot:
        with self._lock:
            return LevelSnapshot(**self._levels.__dict__)

    def is_running(self) -> bool:
        return self._stream is not None

    def is_recording(self) -> bool:
        return self._recording

    def start(
        self,
        device_index: Optional[int],
        sample_rate: int = 48000,
        channels: int = 2,
    ) -> Tuple[bool, str]:
        self.stop()
        if sd is None:
            return False, "sounddevice is not available"
        if device_index is None:
            return False, "No audio input device selected"
        self._device_index = device_index
        self._sample_rate = int(sample_rate)
        self._channels = max(1, min(int(channels), 2))

        def callback(indata, frames, time_info, status):  # noqa: ANN001
            if status:
                with self._lock:
                    self._levels.error = str(status)
            data = np.asarray(indata, dtype=np.float32)
            if data.ndim == 1:
                data = data.reshape(-1, 1)
            # peak absolute
            peaks = np.max(np.abs(data), axis=0) if data.size else np.zeros(self._channels)
            rms = float(np.sqrt(np.mean(np.square(data)))) if data.size else 0.0
            left = float(peaks[0]) if len(peaks) > 0 else 0.0
            right = float(peaks[1]) if len(peaks) > 1 else left
            with self._lock:
                self._levels.left = left
                self._levels.right = right
                self._levels.peak_left = max(self._levels.peak_left * 0.995, left)
                self._levels.peak_right = max(self._levels.peak_right * 0.995, right)
                self._levels.rms = rms
                if self._recording:
                    self._record_chunks.append(data.copy())
                    self._record_seconds += frames / float(self._sample_rate)
                    if self._record_seconds >= self._record_target:
                        self._finish_recording_locked()

        try:
            stream = sd.InputStream(
                device=device_index,
                channels=self._channels,
                samplerate=self._sample_rate,
                dtype="float32",
                callback=callback,
                blocksize=1024,
            )
            stream.start()
        except Exception as exc:
            return False, str(exc)

        self._stream = stream
        with self._lock:
            self._levels = LevelSnapshot()
        return True, ""

    def reset_peaks(self) -> None:
        with self._lock:
            self._levels.peak_left = 0.0
            self._levels.peak_right = 0.0

    def start_recording(
        self,
        directory: Path,
        seconds: float = 5.0,
        on_done: Optional[Callable[[Path], None]] = None,
    ) -> Tuple[bool, str]:
        if not self.is_running():
            return False, "Mic monitor is not running"
        directory.mkdir(parents=True, exist_ok=True)
        ts = datetime.now().strftime("%Y%m%d_%H%M%S")
        path = directory / f"mic_test_{ts}.wav"
        with self._lock:
            self._record_chunks = []
            self._record_seconds = 0.0
            self._record_target = max(0.5, float(seconds))
            self._record_path = path
            self._recording = True
            self._on_record_done = on_done
        return True, str(path)

    def _finish_recording_locked(self) -> None:
        """Caller must hold lock."""
        self._recording = False
        path = self._record_path
        chunks = self._record_chunks
        self._record_chunks = []
        cb = self._on_record_done
        self._on_record_done = None
        if path is None or not chunks:
            return
        audio = np.concatenate(chunks, axis=0)
        # float32 -1..1 -> int16
        clipped = np.clip(audio, -1.0, 1.0)
        pcm = (clipped * 32767.0).astype(np.int16)
        try:
            with wave.open(str(path), "wb") as wf:
                wf.setnchannels(pcm.shape[1] if pcm.ndim > 1 else 1)
                wf.setsampwidth(2)
                wf.setframerate(self._sample_rate)
                wf.writeframes(pcm.tobytes())
        except Exception as exc:
            self._levels.error = f"record failed: {exc}"
            return
        if cb is not None:
            # release lock before callback by scheduling outside
            threading.Thread(target=cb, args=(path,), daemon=True).start()

    def stop_recording(self) -> Optional[Path]:
        with self._lock:
            if not self._recording:
                return self._record_path
            self._finish_recording_locked()
            return self._record_path

    def stop(self) -> None:
        with self._lock:
            if self._recording:
                self._finish_recording_locked()
        stream = self._stream
        self._stream = None
        if stream is not None:
            try:
                stream.stop()
                stream.close()
            except Exception:
                pass

    def measure_rms_burst(self, seconds: float = 1.0) -> float:
        """Blocking short measurement (for self-test)."""
        import time

        t0 = time.monotonic()
        samples: List[float] = []
        while time.monotonic() - t0 < seconds:
            samples.append(self.levels.rms)
            time.sleep(0.05)
        return float(np.mean(samples)) if samples else 0.0
