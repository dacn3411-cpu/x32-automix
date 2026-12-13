"""Multitrack live recorder (up to 32ch) with X-Live-compatible WAV splitting & OSC mute masking."""
from __future__ import annotations

import json
import queue
import threading
import time
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import numpy as np
import soundfile as sf

from .x32_osc import X32OscClient

# Split WAV files at ~3.5 GiB so standard 32-bit WAV headers never overflow (same layout as X-Live)
MAX_FILE_BYTES = int(3.5 * (1024**3))


@dataclass
class AudioInputDevice:
    index: int
    name: str
    hostapi: str
    max_channels: int
    default_samplerate: int

    @property
    def label(self) -> str:
        return f"[{self.hostapi}] {self.name} ({self.max_channels}ch)"


def list_input_devices(refresh: bool = False) -> list[AudioInputDevice]:
    """Return available audio input devices, prioritizing X32 / X-Live / X-USB & multichannel devices."""
    import sounddevice as sd

    if refresh:
        try:
            sd._terminate()
            sd._initialize()
        except Exception:  # noqa: BLE001
            pass

    apis = sd.query_hostapis()
    devs = sd.query_devices()
    out: list[AudioInputDevice] = []
    for idx, d in enumerate(devs):
        ch = int(d.get("max_input_channels", 0))
        if ch <= 0:
            continue
        api_name = apis[int(d["hostapi"])]["name"]
        out.append(
            AudioInputDevice(
                index=idx,
                name=str(d["name"]),
                hostapi=str(api_name),
                max_channels=ch,
                default_samplerate=int(d.get("default_samplerate", 48000)),
            )
        )

    def sort_key(dev: AudioInputDevice):
        n = dev.name.lower()
        is_x32 = any(k in n for k in ("x-live", "x-usb", "x32", "m32", "behringer"))
        api_prio = {"ASIO": 0, "Windows WDM-KS": 1, "Windows WASAPI": 2}.get(dev.hostapi, 3)
        return (0 if is_x32 else 1, -dev.max_channels, api_prio, dev.name)

    out.sort(key=sort_key)
    return out


def default_recordings_dir() -> Path:
    return Path.home() / "Music" / "X32AutoMix" / "Recordings"


def apply_mute_mask_block(
    block: np.ndarray,
    prev_gains: np.ndarray,
    target_on: np.ndarray,
    fade_samples: int = 240,
) -> tuple[np.ndarray, np.ndarray]:
    """Smoothly ramp per-channel gain between ``prev_gains`` and ``target_on`` (0.0 or 1.0) without clicks."""
    n_frames, n_ch = block.shape
    target = target_on.astype(np.float32)
    if np.all(prev_gains == target):
        if np.all(target == 1.0):
            return block, target
        return block * target[None, :], target

    out = block.copy()
    ramp_n = min(n_frames, max(1, fade_samples))
    alpha = np.linspace(0.0, 1.0, ramp_n, dtype=np.float32)
    for c in range(n_ch):
        g0 = float(prev_gains[c])
        g1 = float(target[c])
        if g0 == g1:
            if g1 != 1.0:
                out[:, c] *= g1
        else:
            out[:ramp_n, c] *= g0 + (g1 - g0) * alpha
            if ramp_n < n_frames:
                out[ramp_n:, c] *= g1
    return out, target


class MultitrackRecorder:
    """Streams multichannel audio to X-Live-style ``00000001.WAV`` chunks in a session directory."""

    def __init__(
        self,
        device_index: int | None,
        channels: int,
        samplerate: int = 48000,
        out_root: Path | None = None,
        osc_client: X32OscClient | None = None,
        apply_osc_mute: bool = True,
    ):
        self.device_index = device_index
        self.channels = max(1, min(32, int(channels)))
        self.samplerate = int(samplerate)
        self.out_root = out_root or default_recordings_dir()
        self.osc_client = osc_client
        self.apply_osc_mute = apply_osc_mute

        self.session_dir: Path | None = None
        self._stream = None
        self._q: queue.Queue[np.ndarray | None] = queue.Queue(maxsize=256)
        self._writer_thread: threading.Thread | None = None
        self._running = False
        self._start_time = 0.0
        self.frames_written = 0
        self.dropped_blocks = 0
        self.error: str | None = None

        self._peaks_lock = threading.Lock()
        self._peaks_db = np.full(self.channels, -120.0, dtype=np.float32)
        self._prev_gains = np.ones(self.channels, dtype=np.float32)

    @property
    def elapsed_s(self) -> float:
        return (time.monotonic() - self._start_time) if self._running else (self.frames_written / max(self.samplerate, 1))

    @property
    def bytes_written(self) -> int:
        return self.frames_written * self.channels * 3  # PCM_24 = 3 bytes/sample

    def get_peaks_db(self) -> np.ndarray:
        with self._peaks_lock:
            return self._peaks_db.copy()

    def start(self) -> Path:
        import sounddevice as sd

        stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        self.session_dir = self.out_root / f"LIVE_{stamp}"
        self.session_dir.mkdir(parents=True, exist_ok=True)

        if self.osc_client and self.osc_client.connected:
            self.osc_client.reset_recording_tracking()
            _, on_list, _ = self.osc_client.snapshot_state(self.channels)
            if self.apply_osc_mute:
                self._prev_gains = np.array(on_list, dtype=np.float32)
            else:
                self._prev_gains = np.ones(self.channels, dtype=np.float32)
        else:
            self._prev_gains = np.ones(self.channels, dtype=np.float32)

        self.frames_written = 0
        self.dropped_blocks = 0
        self.error = None
        self._running = True
        self._start_time = time.monotonic()

        self._writer_thread = threading.Thread(target=self._writer_loop, daemon=True)
        self._writer_thread.start()

        self._stream = sd.InputStream(
            device=self.device_index,
            channels=self.channels,
            samplerate=self.samplerate,
            dtype="float32",
            blocksize=2048,
            callback=self._audio_callback,
        )
        self._stream.start()
        return self.session_dir

    def _audio_callback(self, indata: np.ndarray, frames: int, time_info, status) -> None:
        if not self._running:
            return
        block = indata.copy()
        if self.osc_client and self.osc_client.connected and self.apply_osc_mute:
            _, on_list, _ = self.osc_client.snapshot_state(self.channels)
            target_on = np.array(on_list, dtype=bool)
            block, self._prev_gains = apply_mute_mask_block(
                block, self._prev_gains, target_on, fade_samples=int(self.samplerate * 0.008)
            )

        # Update live peak meters
        pk = np.max(np.abs(block), axis=0)
        db = np.where(pk > 1e-6, 20.0 * np.log10(np.maximum(pk, 1e-6)), -120.0).astype(np.float32)
        with self._peaks_lock:
            self._peaks_db = db

        try:
            self._q.put_nowait(block)
        except queue.Full:
            self.dropped_blocks += 1

    def _writer_loop(self) -> None:
        assert self.session_dir is not None
        part_idx = 1
        part_bytes = 0
        fh: sf.SoundFile | None = None

        def open_part(idx: int) -> sf.SoundFile:
            p = self.session_dir / f"{idx:08X}.WAV"
            return sf.SoundFile(str(p), mode="w", samplerate=self.samplerate, channels=self.channels, subtype="PCM_24")

        try:
            fh = open_part(part_idx)
            while True:
                blk = self._q.get()
                if blk is None:
                    break
                b_size = blk.shape[0] * self.channels * 3
                if part_bytes + b_size > MAX_FILE_BYTES:
                    fh.close()
                    part_idx += 1
                    part_bytes = 0
                    fh = open_part(part_idx)
                fh.write(blk)
                part_bytes += b_size
                self.frames_written += blk.shape[0]
        except Exception as e:  # noqa: BLE001
            self.error = f"{type(e).__name__}: {e}"
        finally:
            if fh is not None:
                fh.close()

    def stop(self) -> tuple[Path, dict]:
        """Stop recording, flush WAV files, save OSC session metadata, and return ``(session_dir, meta)``."""
        self._running = False
        if self._stream is not None:
            try:
                self._stream.stop()
                self._stream.close()
            except Exception:  # noqa: BLE001
                pass
            self._stream = None
        self._q.put(None)
        if self._writer_thread is not None:
            self._writer_thread.join(timeout=10)
            self._writer_thread = None

        assert self.session_dir is not None
        osc_connected = bool(self.osc_client and self.osc_client.connected)
        if osc_connected and self.osc_client is not None:
            names, _, ever_unmuted = self.osc_client.snapshot_state(self.channels)
        else:
            names = [f"Ch {i + 1:02d}" for i in range(self.channels)]
            ever_unmuted = [True] * self.channels

        meta = {
            "channels": self.channels,
            "samplerate": self.samplerate,
            "frames": self.frames_written,
            "osc_connected": osc_connected,
            "apply_osc_mute": self.apply_osc_mute,
            "channel_names": names,
            "ever_unmuted": ever_unmuted,
        }
        (self.session_dir / "session_meta.json").write_text(
            json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        return self.session_dir, meta
