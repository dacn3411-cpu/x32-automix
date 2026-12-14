"""Tiny end-to-end check used by CI on the *built* app: X32AutoMix --selftest"""
from __future__ import annotations

import tempfile
from pathlib import Path

import numpy as np
import soundfile as sf


def run() -> int:
    from .engine import MixSettings, Project, analyze, render
    from .sources import discover

    fs = 48000
    t = np.arange(fs * 3) / fs
    rng = np.random.default_rng(0)
    with tempfile.TemporaryDirectory() as d:
        sess = Path(d) / "4B5C62B0"
        sess.mkdir()
        x = np.stack([0.3 * np.sin(2 * np.pi * 220 * t) * (t % 1 < 0.7),
                      0.2 * rng.standard_normal(len(t)) * (t % 0.5 < 0.05)], axis=1)
        sf.write(sess / "00000001.WAV", x, fs, subtype="PCM_32")
        p = Project(discover([sess]))
        analyze(p)
        p.tracks[0].role, p.tracks[1].role = "lead_vocal", "snare"
        rep = render(p, MixSettings(), Path(d) / "mix.wav")
        ok = rep["result_lufs"] is not None and abs(rep["result_lufs"] + 14) < 1.5 and rep["result_peak_db"] <= -0.99
        print("SELFTEST", "OK" if ok else "FAIL", rep["result_lufs"], rep["result_peak_db"])
        return (0 if ok else 1) | _check_youtube_bundle()


def _check_youtube_bundle() -> int:
    """In the frozen app, YouTube references need yt-dlp, its JS solver (yt-dlp-ejs) and a JS runtime."""
    import subprocess
    import sys

    if not getattr(sys, "frozen", False):
        return 0
    try:
        import yt_dlp  # noqa: F401
        import yt_dlp_ejs  # noqa: F401

        from .reference import find_js_runtime

        rt = find_js_runtime()
        if not rt:
            raise RuntimeError("no JS runtime bundled")
        v = subprocess.run([rt[1], "--version"], capture_output=True, stdin=subprocess.DEVNULL, text=True, timeout=60).stdout.strip()
        print("SELFTEST youtube OK", yt_dlp.version.__version__, rt[0], v.splitlines()[0] if v else "?")
        return 0
    except Exception as e:  # noqa: BLE001
        print("SELFTEST youtube FAIL", e)
        return 2
