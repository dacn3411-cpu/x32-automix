"""Synthetic band recordings used by the tests (no real audio needed)."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import soundfile as sf

FS = 48000


def _env(n, fs, attack, decay):
    t = np.arange(n) / fs
    return np.minimum(t / max(attack, 1e-4), 1.0) * np.exp(-t / decay)


def band(seconds=8.0, fs=FS, seed=1) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    n = int(seconds * fs)
    beat = int(fs * 0.5)  # 120 bpm
    tracks = {k: np.zeros(n) for k in ["kick", "snare", "hihat", "bass", "guitar", "vocal", "silent", "tom"]}
    for i, s in enumerate(range(0, n, beat)):
        m = min(int(0.4 * fs), n - s)
        t = np.arange(m) / fs
        if i % 2 == 0:  # kick: falling sine
            f = 50 + 100 * np.exp(-t * 30)
            tracks["kick"][s:s + m] += 0.8 * np.sin(2 * np.pi * np.cumsum(f) / fs) * _env(m, fs, 0.001, 0.12)
        else:  # snare: noise + 190 Hz body
            tracks["snare"][s:s + m] += 0.5 * (rng.standard_normal(m) * _env(m, fs, 0.001, 0.08)
                                               + np.sin(2 * np.pi * 190 * t) * _env(m, fs, 0.001, 0.05))
        for h in (0, beat // 2):
            hs = s + h
            hm = min(int(0.08 * fs), n - hs)
            if hm > 0:
                hp = np.diff(rng.standard_normal(hm + 1))
                tracks["hihat"][hs:hs + hm] += 0.15 * hp * _env(hm, fs, 0.0005, 0.02)
        if i % 8 == 7:
            tracks["tom"][s:s + m] += 0.6 * np.sin(2 * np.pi * 110 * t) * _env(m, fs, 0.001, 0.2)
    # bleed into tom mic so the gate has something to do
    tracks["tom"] += 0.02 * tracks["snare"]
    t = np.arange(n) / fs
    notes = [55, 55, 73.4, 65.4]
    bar = 4 * beat
    for i, s in enumerate(range(0, n, bar)):
        m = min(bar, n - s)
        tracks["bass"][s:s + m] = 0.4 * np.tanh(2 * np.sin(2 * np.pi * notes[i % 4] * t[:m])) * _env(m, fs, 0.005, 3)
        f0 = notes[i % 4] * 4
        g = sum(np.sign(np.sin(2 * np.pi * f0 * r * t[:m])) / (k + 1) for k, r in enumerate([1, 1.26, 1.5]))
        tracks["guitar"][s:s + m] = 0.12 * g * _env(m, fs, 0.01, 2)
    # vocal: harmonic tone with vibrato and phrases, plus a 2.5 kHz resonance
    f0 = 220 * (1 + 0.01 * np.sin(2 * np.pi * 5.5 * t))
    ph = 2 * np.pi * np.cumsum(f0) / fs
    v = sum(np.sin(k * ph) / k for k in range(1, 20))
    phrase = (np.sin(2 * np.pi * t / 4) > -0.3).astype(float)
    phrase = np.convolve(phrase, np.ones(2400) / 2400, mode="same")
    tracks["vocal"] = 0.25 * v * phrase * (0.6 + 0.4 * np.sin(2 * np.pi * 0.7 * t))
    tracks["silent"] = rng.standard_normal(n) * 1e-5
    for k, v in tracks.items():  # keep every channel below full scale like a sane gain structure
        pk = np.max(np.abs(v))
        if pk > 0.9:
            tracks[k] = v * (0.9 / pk)
    return tracks


ORDER = ["kick", "snare", "hihat", "tom", "bass", "guitar", "vocal", "silent"]
ROLE_OF = {"kick": "kick", "snare": "snare", "hihat": "hihat", "tom": "tom", "bass": "bass",
           "guitar": "electric_guitar", "vocal": "lead_vocal", "silent": "unused"}


def write_xlive(folder: Path, tracks: dict[str, np.ndarray], split_at: int, fs=FS) -> Path:
    """Write an 8-channel, 32-bit X-Live style session split into two files."""
    sess = folder / "4B5C62B0"
    sess.mkdir(parents=True, exist_ok=True)
    data = np.stack([tracks[k] for k in ORDER], axis=1)
    sf.write(sess / "00000001.WAV", data[:split_at], fs, subtype="PCM_32")
    sf.write(sess / "00000002.WAV", data[split_at:], fs, subtype="PCM_32")
    (sess / "SE_LOG.BIN").write_bytes(b"\0" * 64)
    return sess


def write_mono_files(folder: Path, tracks: dict[str, np.ndarray], fs=FS) -> list[Path]:
    folder.mkdir(parents=True, exist_ok=True)
    out = []
    for i, k in enumerate(ORDER):
        p = folder / f"{i + 1:02d}_{k}.wav"
        sf.write(p, tracks[k], fs, subtype="PCM_24")
        out.append(p)
    return out
