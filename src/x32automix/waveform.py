"""Fast streaming waveform peak computation & live playback with playhead tracking."""
from __future__ import annotations

import threading
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import soundfile as sf


@dataclass
class WaveformData:
    path: Path
    samplerate: int
    channels: int
    frames: int
    duration_s: float
    mins: np.ndarray  # shape (n_bins,), float32 in [-1, 1]
    maxs: np.ndarray  # shape (n_bins,), float32 in [-1, 1]


def compute_waveform_peaks(path: Path, num_bins: int = 2400) -> WaveformData:
    """Stream an audio file and compute min/max mono-summed peak envelope without loading it all into RAM."""
    with sf.SoundFile(str(path)) as f:
        fs = f.samplerate
        ch = f.channels
        total = f.frames
        dur = total / max(fs, 1)
        if total <= 0:
            return WaveformData(path, fs, ch, 0, 0.0, np.zeros(1, np.float32), np.zeros(1, np.float32))

        bins = max(64, min(num_bins, total))
        mins = np.full(bins, 1.0, dtype=np.float32)
        maxs = np.full(bins, -1.0, dtype=np.float32)
        touched = np.zeros(bins, dtype=bool)

        block_frames = max(fs * 2, 65536)
        pos = 0
        while pos < total:
            x = f.read(min(block_frames, total - pos), dtype="float32", always_2d=True)
            if not len(x):
                break
            mono = x.mean(axis=1) if x.shape[1] > 1 else x[:, 0]
            n = len(mono)
            # Map sample indices in [pos, pos + n) to bin indices in [0, bins)
            b_start = int(pos * bins // total)
            b_end = int((pos + n - 1) * bins // total)
            if b_start == b_end:
                mins[b_start] = min(mins[b_start], float(mono.min()))
                maxs[b_start] = max(maxs[b_start], float(mono.max()))
                touched[b_start] = True
            else:
                # Compute exact bin boundaries inside this block
                idx = np.arange(b_start, b_end + 1, dtype=np.int64)
                s0 = np.maximum(0, (idx * total // bins) - pos)
                s1 = np.minimum(n, (((idx + 1) * total + bins - 1) // bins) - pos)
                for k, b in enumerate(idx):
                    a, z = int(s0[k]), int(s1[k])
                    if z > a:
                        seg = mono[a:z]
                        lo = float(seg.min())
                        hi = float(seg.max())
                        if not touched[b]:
                            mins[b], maxs[b], touched[b] = lo, hi, True
                        else:
                            if lo < mins[b]:
                                mins[b] = lo
                            if hi > maxs[b]:
                                maxs[b] = hi
            pos += n

        mins[~touched] = 0.0
        maxs[~touched] = 0.0
        return WaveformData(path, fs, ch, total, dur, mins, maxs)


class AudioPreviewPlayer:
    """Lightweight streaming playback for waveform range auditioning via sounddevice."""

    def __init__(self):
        self._lock = threading.Lock()
        self._stream = None
        self._fh: sf.SoundFile | None = None
        self._fs = 48000
        self._end_frame = 0
        self._cur_frame = 0
        self._playing = False

    @property
    def playing(self) -> bool:
        return self._playing

    @property
    def position_s(self) -> float:
        return self._cur_frame / max(self._fs, 1)

    def play(self, path: Path, start_s: float, end_s: float | None = None) -> None:
        import sounddevice as sd

        self.stop()
        fh = sf.SoundFile(str(path))
        fs = fh.samplerate
        a = max(0, min(int(start_s * fs), fh.frames))
        b = fh.frames if end_s is None else max(a, min(int(end_s * fs), fh.frames))
        if b <= a:
            fh.close()
            return
        fh.seek(a)

        with self._lock:
            self._fh = fh
            self._fs = fs
            self._cur_frame = a
            self._end_frame = b
            self._playing = True

        def callback(outdata, frames, time_info, status):
            with self._lock:
                if not self._playing or self._fh is None:
                    outdata.fill(0)
                    raise sd.CallbackStop()
                rem = self._end_frame - self._cur_frame
                if rem <= 0:
                    self._playing = False
                    outdata.fill(0)
                    raise sd.CallbackStop()
                want = min(frames, rem)
                data = self._fh.read(want, dtype="float32", always_2d=True)
                got = len(data)
                if got == 0:
                    self._playing = False
                    outdata.fill(0)
                    raise sd.CallbackStop()
                if data.shape[1] == 1 and outdata.shape[1] == 2:
                    outdata[:got, 0] = data[:, 0]
                    outdata[:got, 1] = data[:, 0]
                else:
                    ch = min(data.shape[1], outdata.shape[1])
                    outdata[:got, :ch] = data[:, :ch]
                if got < frames:
                    outdata[got:].fill(0)
                    self._cur_frame += got
                    self._playing = False
                    raise sd.CallbackStop()
                self._cur_frame += got

        out_ch = min(2, max(1, fh.channels))
        self._stream = sd.OutputStream(
            samplerate=fs,
            channels=out_ch,
            dtype="float32",
            blocksize=2048,
            callback=callback,
        )
        self._stream.start()

    def stop(self) -> None:
        with self._lock:
            self._playing = False
        if self._stream is not None:
            try:
                self._stream.stop()
                self._stream.close()
            except Exception:  # noqa: BLE001
                pass
            self._stream = None
        with self._lock:
            if self._fh is not None:
                try:
                    self._fh.close()
                except Exception:  # noqa: BLE001
                    pass
                self._fh = None
