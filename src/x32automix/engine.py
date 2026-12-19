"""Analysis -> plan -> render pipeline.

Pass 1 (analyze): read every track once; measure peak, gated loudness,
    short-term level distribution and long-term spectrum.
Plan: turn the role preset + measurements into concrete settings per track
    (HPF/LPF, fixed + corrective EQ, gate, compressor threshold, pan, reverb).
Pass 2 (balance): run every channel strip and measure its *processed*
    loudness, so faders can be set to each role's target balance.
Pass 3 (mix): run strips again, apply faders/pan, sum + reverb -> temp file.
Pass 4 (master): glue compressor, gain to target LUFS, look-ahead limiter.

Re-running the strips (pass 2 and 3) costs CPU but keeps memory flat and
needs no per-track temp files, so long multitrack shows fit on any laptop.
"""
from __future__ import annotations

import json
import math
import os
import tempfile
import threading
import time
from dataclasses import asdict, dataclass, field, replace
from pathlib import Path
from typing import Callable

import numpy as np
import soundfile as sf
from scipy import signal

from . import dsp, leveling, probe, reference
from .roles import ROLES, EqBand, RolePreset, guess_role, voice_eq_for
from .sources import MultiReader, Stream

BLOCK = 1 << 16
ANCHOR_LUFS = -20.0  # absolute level the lead vocal is balanced to before mastering
ProgressFn = Callable[[float, str], None]


class Cancelled(Exception):
    pass


# ------------------------------------------------------------------ data model

@dataclass
class TrackStats:
    peak_db: float = -math.inf
    loudness: float = -math.inf
    loud_db: float = -math.inf  # 95th percentile short-term level (active parts)
    noise_db: float = -math.inf  # 10th percentile short-term level
    active_ratio: float = 0.0
    band_freqs: list[float] = field(default_factory=list)
    band_db: list[float] = field(default_factory=list)


@dataclass
class Track:
    name: str
    stream: int
    channel: int
    role: str = "other"
    gain_db: float = 0.0  # user trim on top of the automatic fader
    pan: float | None = None  # None = automatic
    stats: TrackStats | None = None
    auto_fix: bool = True  # mic alignment, vocal expander, bleed removal for this track
    role_conf: float | None = None  # set when the role was guessed from the audio
    role_reason: str = ""
    voice: str | None = None  # "male" | "female" | "mixed" (choir / unsure, chosen by the user)
    voice_conf: float | None = None  # set when the voice was guessed from the pitch
    voice_f0: float | None = None
    loud_frame: int = 0  # start of the loudest block, for listening

    @property
    def key(self) -> str:
        return f"{self.stream}:{self.channel}"


@dataclass
class StripPlan:
    hpf_hz: float | None
    lpf_hz: float | None
    eq: list[EqBand]
    corrective_eq: list[EqBand]
    gate_thr_db: float | None
    comp_thr_db: float | None
    comp_ratio: float
    comp_attack_ms: float
    comp_release_ms: float
    pan: float
    reverb_send_db: float | None
    fader_db: float = 0.0
    processed_lufs: float = -math.inf
    delay: int = 0  # samples, mic alignment
    invert: bool = False  # polarity, mic alignment
    exp_thr_db: float | None = None  # vocal expander threshold
    debleed: list = field(default_factory=list)  # [{source, refs, fir, level_db}]
    comp2_thr_db: float | None = None  # 2nd-stage smooth leveling compressor (vocals)
    comp2_ratio: float = 2.5
    comp2_attack_ms: float = 18.0
    comp2_release_ms: float = 180.0
    deess_db: float | None = None  # max split-band de-esser attenuation (vocals)


@dataclass
class MixSettings:
    target_lufs: float = -14.0
    ceiling_db: float = -1.0
    reverb: bool = True
    reverb_db: float = 0.0  # overall reverb return trim
    glue: bool = True
    start_s: float = 0.0
    duration_s: float | None = None
    fmt: str = "wav24"  # wav24 | wav16 | flac
    export_stems: bool = False
    auto_fix: bool = True  # master switch for alignment / expander / bleed removal
    room: bool = True  # False = leave room/ambience mics out of the mix
    edrum: bool = False  # electronic drums: no drum mic alignment / drum gate; drum tracks serve as clean bleed refs
    auto_level: bool = True  # vocal ride (section-aware) + gentle whole-mix section leveler
    reference: "reference.ReferenceProfile | None" = None  # match tone / width / loudness to this song
    ref_strength: float = 0.6  # 0..1, how far to go toward the reference
    ref_loudness: bool = True  # also take the reference's loudness (limited to -16..-9 LUFS)
    include_keys: list[str] | None = None  # None = all active tracks; otherwise mix only these track keys
    focus_keys: list[str] | None = None  # user-emphasized tracks (fader + clarity lift, lighter ducking)
    focus_boost_db: float = 3.0  # gain boost applied to focused tracks


class Project:
    def __init__(self, streams: list[Stream]):
        self.streams = streams
        self.fs = streams[0].samplerate
        self.frames = max(s.frames for s in streams)
        self.tracks: list[Track] = []
        for si, s in enumerate(streams):
            for c in range(s.channels):
                if s.is_xlive:
                    name = f"Ch {c + 1:02d}"
                elif s.channels == 1:
                    name = s.files[0].stem
                elif s.channels == 2:
                    name = f"{s.files[0].stem} {'LR'[c]}"
                else:
                    name = f"{s.files[0].stem} {c + 1}"
                t = Track(name, si, c, guess_role(name) if not s.is_xlive else "other")
                if s.channels == 2 and not s.is_xlive:
                    t.pan = -0.9 if c == 0 else 0.9
                self.tracks.append(t)
        self.analyzed = False

    @property
    def duration_s(self) -> float:
        return self.frames / self.fs

    # ---------------------------------------------------------------- templates
    def to_template(self) -> dict:
        return {"version": 1, "tracks": [
            {"key": t.key, "name": t.name, "role": t.role, "gain_db": t.gain_db, "pan": t.pan,
             "auto_fix": t.auto_fix, "voice": t.voice}
            for t in self.tracks]}

    def apply_template(self, tpl: dict) -> int:
        by_key = {d["key"]: d for d in tpl.get("tracks", [])}
        n = 0
        for t in self.tracks:
            d = by_key.get(t.key)
            if d:
                t.name = d.get("name", t.name)
                if d.get("role") in ROLES:
                    t.role = d["role"]
                t.gain_db = float(d.get("gain_db", 0.0))
                t.pan = d.get("pan")
                t.auto_fix = bool(d.get("auto_fix", True))
                t.role_conf = None
                if d.get("voice") in ("male", "female", "mixed"):
                    t.voice, t.voice_conf = d["voice"], None
                n += 1
        return n


def _check(cancel: threading.Event | None):
    if cancel is not None and cancel.is_set():
        raise Cancelled()


def _range(project: Project, settings: MixSettings | None):
    if settings is None:
        return 0, project.frames
    start = int(max(settings.start_s, 0) * project.fs)
    start = min(start, project.frames)
    end = project.frames if settings.duration_s is None else min(
        project.frames, start + int(settings.duration_s * project.fs))
    return start, end


# ------------------------------------------------------------------ pass 1

THIRD_OCT = np.array([25 * 2 ** (i / 3) for i in range(30)])  # 25 Hz .. ~12.7 kHz


def band_levels(freqs: np.ndarray, psd: np.ndarray) -> list[float]:
    """Average a PSD into 1/3-octave bands (dB). Empty bands borrow the nearest bin."""
    out = []
    for fc in THIRD_OCT:
        sel = (freqs >= fc * 2 ** (-1 / 6)) & (freqs < fc * 2 ** (1 / 6))
        v = float(np.mean(psd[sel])) if sel.any() else float(psd[np.argmin(np.abs(freqs - fc))])
        out.append(10 * math.log10(max(v, 1e-20)))
    return out


def is_silent(t: Track) -> bool:
    # A channel that never rises above -60 dBFS is almost certainly unused.
    return t.stats is not None and (t.stats.peak_db < -60 or t.stats.loudness < -70)


def mute_silent(project: Project) -> int:
    """Mark channels with no real signal as unused (also after a template set a role). Returns the count."""
    n = 0
    for t in project.tracks:
        if is_silent(t) and t.role != "unused":
            t.role, t.role_conf, t.voice, t.voice_conf = "unused", None, None, None
            n += 1
    return n


def analyze(project: Project, progress: ProgressFn | None = None,
            cancel: threading.Event | None = None, auto_roles: bool = True,
            monitor: Callable[[str, object], None] | None = None) -> None:
    fs = project.fs
    nt = len(project.tracks)
    peaks = np.zeros(nt)
    meters = [dsp.LoudnessMeter(fs) for _ in range(nt)]
    st_len = int(fs * 0.05)
    st_levels: list[list[np.ndarray]] = [[] for _ in range(nt)]
    loud = [(0.0, 0)] * nt  # (energy, start frame) of the loudest block
    nper = 4096
    psd_acc = np.zeros((nper // 2 + 1, nt))
    psd_raw = np.zeros((nper // 2 + 1, nt))
    psd_act_n = np.zeros(nt)
    remainder = [np.zeros(0) for _ in range(nt)]
    done = 0
    t0 = time.time()
    if monitor:
        monitor("names", {t.key: t.name for t in project.tracks})
    with MultiReader(project.streams) as rd:
        while done < project.frames:
            _check(cancel)
            n = min(BLOCK, project.frames - done)
            blocks = rd.read(n)
            lv: dict[str, float] = {}
            summed = np.zeros(n) if monitor else None
            for ti, t in enumerate(project.tracks):
                x = blocks[t.stream][:, t.channel]
                if monitor:
                    lv[t.key] = float(10 * np.log10(np.mean(x * x) + 1e-12)) if len(x) else -120.0
                    summed[: len(x)] += x
                peaks[ti] = max(peaks[ti], float(np.max(np.abs(x))) if len(x) else 0.0)
                meters[ti].add(x)
                e = float(np.dot(x, x))
                if e > loud[ti][0]:
                    loud[ti] = (e, done)
                # shorter files are zero-padded to the project length: keep that out of the level stats
                x = x[: max(0, project.streams[t.stream].frames - done)]
                xx = np.concatenate([remainder[ti], x])
                m = len(xx) // st_len
                if m:
                    ms = np.mean(xx[: m * st_len].reshape(m, st_len).astype(np.float64) ** 2, axis=1)
                    st_levels[ti].append(10 * np.log10(np.maximum(ms, 1e-12)) + 3.01)
                remainder[ti] = xx[m * st_len:]
            if n >= nper and (done // BLOCK) % 2 == 0:  # every other block is plenty for a long-term spectrum
                mat = np.stack([blocks[t.stream][:, t.channel] for t in project.tracks], axis=1)
                _, p = signal.welch(mat, fs=fs, nperseg=nper, axis=0, detrend=False)
                psd_raw += p * n
                # Weight spectrum toward blocks where the track is actually playing (> -55 dBFS RMS)
                blk_rms_db = 10 * np.log10(np.mean(mat * mat, axis=0) + 1e-12)
                active_mask = blk_rms_db > -55.0
                if np.any(active_mask):
                    psd_acc[:, active_mask] += p[:, active_mask] * n
                    psd_act_n[active_mask] += n
            done += n
            if monitor:
                monitor("analyze_block", (lv, summed))
            if progress:
                progress(done / project.frames, f"분석 중… {done / fs:,.0f}/{project.frames / fs:,.0f}초"
                         f" ({time.time() - t0:.0f}s)")
    freqs = np.fft.rfftfreq(nper, 1 / fs)
    for ti, t in enumerate(project.tracks):
        lv = np.concatenate(st_levels[ti]) if st_levels[ti] else np.array([-120.0])
        s = TrackStats()
        s.peak_db = float(dsp.lin_to_db(peaks[ti]))
        s.loudness = float(meters[ti].integrated())
        s.noise_db = float(np.percentile(lv, 10))
        active = lv[lv > max(s.noise_db + 10, -70)]
        s.active_ratio = float(len(active) / max(len(lv), 1))
        s.loud_db = float(np.percentile(active, 95)) if len(active) else float(np.max(lv))
        s.band_freqs = THIRD_OCT.tolist()
        psd_use = psd_acc[:, ti] if psd_act_n[ti] > 0 else psd_raw[:, ti]
        s.band_db = band_levels(freqs, psd_use)
        t.stats = s
        t.loud_frame = loud[ti][1]
    if monitor:
        monitor("track_stats", {t.key: {"peak_db": t.stats.peak_db, "lufs": t.stats.loudness,
                                        "noise_db": t.stats.noise_db, "active": t.stats.active_ratio,
                                        "loud_db": t.stats.loud_db, "freqs": t.stats.band_freqs,
                                        "band_db": t.stats.band_db} for t in project.tracks})
    mute_silent(project)
    if auto_roles:
        if progress:
            progress(1.0, "악기/보컬 자동 판별 중…")
        probe.auto_roles(project)
    project.analyzed = True


# ------------------------------------------------------------------ plan

def corrective_eq(stats: TrackStats, preset: RolePreset, max_cuts: int = 3) -> list[EqBand]:
    """Find narrow resonances that stick out of the track's own smoothed spectrum.

    Only cuts, never boosts: boosting what is missing from a live mic usually
    just raises bleed and noise.
    """
    if not preset.adaptive_eq or not stats.band_db:
        return []
    f = np.asarray(stats.band_freqs)
    d = np.asarray(stats.band_db)
    # 1-octave (+-3 bands) median smoothing as the "expected" curve
    sm = np.array([np.median(d[max(0, i - 3): i + 4]) for i in range(len(d))])
    excess = d - sm
    lo = max((preset.hpf_hz or 40) * 1.5, 60)
    hi = min(preset.lpf_hz or 12000, 12000)
    cand = [i for i in range(len(f)) if lo <= f[i] <= hi and excess[i] > 3.0
            and d[i] > np.max(d) - 45]  # ignore bands that are basically empty
    cand.sort(key=lambda i: -excess[i])
    cuts: list[EqBand] = []
    used: list[int] = []
    for i in cand:
        if any(abs(i - u) <= 1 for u in used):
            continue
        gain = -min(6.0, 0.7 * (excess[i] - 1.0))
        cuts.append(EqBand("peak", float(f[i]), round(gain, 1), 4.3))
        used.append(i)
        if len(cuts) >= max_cuts:
            break
    return cuts


def hpf_level_correction_db(stats: TrackStats, hpf_hz: float | None) -> float:
    """How much the strip's HPF lowers this track's level, estimated from its spectrum.

    Gate/comp thresholds come from the raw signal but act after the HPF; low
    bleed (e.g. PA subs in a vocal mic) would otherwise leave the comp idle.
    """
    if not hpf_hz or not stats.band_db:
        return 0.0
    f = np.asarray(stats.band_freqs)
    p = 10 ** (np.asarray(stats.band_db) / 10) * f  # band power ~ PSD * bandwidth (const-Q)
    h2 = 1 / (1 + (hpf_hz / f) ** 8)  # 4th-order Butterworth |H|^2
    if p.sum() <= 0:
        return 0.0
    return float(10 * np.log10(max((p * h2).sum() / p.sum(), 1e-6)))


def _auto_pans(tracks: list[Track], pr: RolePreset) -> dict[str, float]:
    n = len(tracks)
    positions = np.linspace(-pr.spread, pr.spread, n) if n > 1 and pr.spread > 0 else np.zeros(n)
    return {t.key: (t.pan if t.pan is not None else float(np.clip(pr.pan + pos, -1, 1)))
            for t, pos in zip(tracks, positions)}


EXPANDER_ROLES = probe.VOCAL_ROLES
LEAD_ROLES = {"lead_vocal", "speech"}
DUCK_ROLES = {"electric_guitar", "acoustic_guitar", "keys", "synth", "strings", "brass", "other"}

# Target vocal tonal balance relative to each singer's own midrange body (500-1250 Hz = 0 dB)
_VOCAL_TARGETS = {
    "lead_vocal": (-4.0, -2.5, -10.0, -14.0),     # mud, presence, harshness, air
    "backing_vocal": (-6.0, -4.5, -11.0, -13.0),
    "speech": (-4.5, -3.0, -10.5, -16.0),
}


def adaptive_vocal_plan(stats: TrackStats, role: str, voice: str | None, f0: float | None,
                        slot_idx: int = 0, n_slots: int = 1) -> tuple[float | None, list[EqBand]]:
    """Compute per-singer HPF and EQ bands from this vocalist's own measured spectrum & pitch.

    Instead of applying identical fixed EQ to every male/female singer, measures
    each singer's mud (180-360 Hz), presence (2-4.2 kHz), harshness (5-7.5 kHz),
    and air (9-14 kHz) relative to their own midrange body (500-1250 Hz) and nudges
    them toward a balanced vocal target while staggering presence frequencies across
    multiple vocalists.
    """
    veq = voice_eq_for(role, voice)
    pr = ROLES[role]
    if f0 is not None and f0 > 60.0:
        base_hpf = float(np.clip(f0 * 0.58, 75.0, 145.0))
        hpf_hz = round(min(base_hpf + 20.0, 160.0) if role == "backing_vocal" else base_hpf, 1)
    else:
        hpf_hz = veq[0] if veq is not None else pr.hpf_hz

    if not stats.band_db or len(stats.band_db) != len(stats.band_freqs):
        return hpf_hz, (list(veq[1]) if veq is not None else list(pr.eq))
    f = np.asarray(stats.band_freqs, dtype=float)
    d = np.asarray(stats.band_db, dtype=float)
    if float(np.max(d)) <= -100.0:
        return hpf_hz, (list(veq[1]) if veq is not None else list(pr.eq))

    def zone_db(lo: float, hi: float) -> float | None:
        m = (f >= lo) & (f <= hi)
        return float(np.median(d[m])) if np.any(m) else None

    body = zone_db(500, 1250)
    if body is None or body <= -100.0:
        return hpf_hz, (list(veq[1]) if veq is not None else list(pr.eq))

    mud_tgt, pres_tgt, harsh_tgt, air_tgt = _VOCAL_TARGETS.get(role, _VOCAL_TARGETS["lead_vocal"])
    bands: list[EqBand] = []

    # 1. Mud / proximity control (180-360 Hz)
    mud = zone_db(180, 360)
    if mud is not None:
        g_mud = float(np.clip((mud_tgt - (mud - body)) * 0.65, -5.0, 1.5))
        if abs(g_mud) >= 0.4:
            f_mud = 230.0 if (voice == "male" or (f0 and f0 < 220)) else (320.0 if (voice == "female" or (f0 and f0 > 290)) else 270.0)
            bands.append(EqBand("peak", f_mud, round(g_mud, 1), 1.2))

    # 2. Presence / clarity tailored to each singer's pitch and staggered across multiple singers
    pres = zone_db(2000, 4200)
    if pres is not None:
        g_pres = float(np.clip((pres_tgt - (pres - body)) * 0.65, -2.0, 4.5))
        if abs(g_pres) >= 0.4:
            if f0 is not None and f0 > 60.0:
                f_pres = float(np.clip(2400.0 + (f0 - 130.0) / 290.0 * 1500.0, 2400.0, 3900.0))
            elif voice == "male":
                f_pres = 2500.0
            elif voice == "female":
                f_pres = 3800.0
            else:
                f_pres = 3100.0
            if n_slots > 1:
                f_pres = float(np.clip(f_pres + np.linspace(-250.0, 250.0, n_slots)[slot_idx], 2200.0, 4300.0))
            bands.append(EqBand("peak", round(f_pres), round(g_pres, 1), 1.1))

    # 3. Cut-only harshness / sibilance guard (5-7.5 kHz)
    harsh = zone_db(5000, 7500)
    if harsh is not None:
        g_harsh = float(np.clip((harsh_tgt - (harsh - body)) * 0.65, -3.5, 0.0))
        if g_harsh <= -0.4:
            bands.append(EqBand("peak", 6000.0, round(g_harsh, 1), 1.6))
        elif role == "backing_vocal" and (harsh - body) < harsh_tgt + 1.0:
            bands.append(EqBand("peak", 5200.0, 1.5, 1.0))

    # 4. Safe air shelf (9-14 kHz) — only if mic actually carries upper-air content
    air = zone_db(9000, 14000)
    if air is not None and (air - body) > -35.0:
        g_air = float(np.clip((air_tgt - (air - body)) * 0.5, -2.0, 3.0))
        if abs(g_air) >= 0.4:
            f_air = 11000.0 if (voice == "female" or (f0 and f0 > 290)) else 10000.0
            bands.append(EqBand("highshelf", f_air, round(g_air, 1), 0.7))

    return hpf_hz, bands


def _subset_profile(roles: set[str], n_harmonic: int) -> str:
    """Classify the selected track combination so EQ, balance, and ducking adapt harmoniously."""
    has_vocals = bool(roles & probe.VOCAL_ROLES)
    has_inst = bool(roles - probe.VOCAL_ROLES)
    has_rhythm = bool(roles & (probe.DRUM_ROLES | {"bass"}))
    if has_vocals and not has_inst:
        return "vocal_only"
    if has_inst and not has_vocals:
        return "instrumental"
    if has_vocals and not has_rhythm and n_harmonic <= 2:
        return "intimate_duet"
    return "full"


_FOCUS_CLARITY_HZ = {
    "bass": 900.0, "kick": 3500.0, "kick_out": 80.0, "snare": 4000.0, "snare_bottom": 6000.0,
    "keys": 3000.0, "electric_guitar": 3000.0, "acoustic_guitar": 3200.0,
    "synth": 2500.0, "brass": 3200.0, "strings": 3200.0,
}


def plan(project: Project, auto_fix: bool = True, room: bool = True, edrum: bool = False,
         include_keys: set[str] | list[str] | None = None,
         focus_keys: set[str] | list[str] | None = None) -> dict[str, StripPlan]:
    if not project.analyzed:
        raise RuntimeError("analyze() first")
    inc = set(include_keys) if include_keys is not None else None
    foc = set(focus_keys) if focus_keys is not None else set()
    plans: dict[str, StripPlan] = {}
    groups: dict[str, list[Track]] = {}
    for t in project.tracks:
        if t.role != "unused" and (room or t.role != "room") and (inc is None or t.key in inc):
            groups.setdefault(t.role, []).append(t)
    n_harm = sum(len(ts) for r, ts in groups.items() if r in DUCK_ROLES)
    mode = _subset_profile(set(groups.keys()), n_harm)
    for role, tracks in groups.items():
        pr = ROLES[role]
        pans = _auto_pans(tracks, pr)
        is_vocal = role in probe.VOCAL_ROLES
        for idx, t in enumerate(tracks):
            st = t.stats or TrackStats()
            if is_vocal:
                hpf_hz, eq_bands = adaptive_vocal_plan(st, role, t.voice, t.voice_f0, idx, len(tracks))
            else:
                hpf_hz, eq_bands = pr.hpf_hz, list(pr.eq)
                # Subset-aware EQ: no missing-vocal hole in MR/instrumental mixes; gentler pocket in intimate duets
                if role in DUCK_ROLES:
                    if mode == "instrumental" or t.key in foc:
                        eq_bands = [b for b in eq_bands if not (b.kind == "peak" and b.freq == 2800 and b.gain_db < 0)]
                    elif mode == "intimate_duet":
                        eq_bands = [replace(b, gain_db=-1.2) if (b.kind == "peak" and b.freq == 2800 and b.gain_db < 0) else b
                                    for b in eq_bands]
                if t.key in foc:
                    eq_bands.append(EqBand("peak", _FOCUS_CLARITY_HZ.get(role, 3000.0), 1.5, 1.1))
            corr = hpf_level_correction_db(st, hpf_hz)
            loud, noise = st.loud_db + corr, st.noise_db + corr
            gate_thr = None
            if pr.gate and loud - noise > 12 and not (edrum and role in probe.DRUM_ROLES):
                gate_thr = noise + 0.5 * (loud - noise)
            # Vocals use 2-stage serial compression (fast peak catcher + smooth LA-2A leveler)
            if is_vocal and np.isfinite(loud):
                comp_thr = loud - 5.0
                comp_ratio, comp_att, comp_rel = 3.5, 3.0, 60.0
                comp2_thr = loud - 11.0
                comp2_ratio, comp2_att, comp2_rel = 2.5, 18.0, 180.0
            else:
                comp_thr = loud - pr.comp_depth_db if np.isfinite(loud) else None
                comp_ratio, comp_att, comp_rel = pr.comp_ratio, pr.comp_attack_ms, pr.comp_release_ms
                comp2_thr, comp2_ratio, comp2_att, comp2_rel = None, 2.5, 18.0, 180.0
            # vocal mics: pull the bleed between phrases down smoothly with a soft-knee expander
            exp_thr = (noise + 0.5 * (loud - noise)
                       if auto_fix and t.auto_fix and role in EXPANDER_ROLES and loud - noise > 12 else None)
            deess_db = 5.0 if (is_vocal and auto_fix and t.auto_fix) else None
            pan = pans[t.key]
            plans[t.key] = StripPlan(
                hpf_hz=hpf_hz, lpf_hz=pr.lpf_hz, eq=eq_bands,
                corrective_eq=corrective_eq(st, pr), gate_thr_db=gate_thr,
                comp_thr_db=comp_thr, comp_ratio=comp_ratio,
                comp_attack_ms=comp_att, comp_release_ms=comp_rel,
                pan=pan, reverb_send_db=pr.reverb_send_db, exp_thr_db=exp_thr,
                comp2_thr_db=comp2_thr, comp2_ratio=comp2_ratio,
                comp2_attack_ms=comp2_att, comp2_release_ms=comp2_rel,
                deess_db=deess_db)
    return plans


def _rms_db(y: np.ndarray) -> float:
    return float(10 * np.log10(np.mean(y * y) + 1e-12)) if len(y) else -120.0


def _trace(v: np.ndarray, n: int = 24) -> list[float]:
    """Down-sample a per-sample control signal to n points (max of each slice) for display."""
    if not len(v):
        return []
    k = max(1, len(v) // n)
    m = len(v) // k
    return np.max(np.asarray(v)[: m * k].reshape(m, k), axis=1).tolist()


def strip_sos(p: StripPlan, fs: float) -> np.ndarray:
    """The strip's HPF / LPF / EQ / corrective-EQ biquads as one SOS matrix."""
    sos = []
    if p.hpf_hz:
        q = (0.5412, 1.3066)  # 4th-order Butterworth (24 dB/oct) as two biquads
        sos += [dsp.biquad("highpass", fs, p.hpf_hz, q=qq) for qq in q]
    if p.lpf_hz:
        sos += [dsp.biquad("lowpass", fs, p.lpf_hz, q=0.707)]
    for b in list(p.eq) + list(p.corrective_eq):
        sos.append(dsp.biquad(b.kind, fs, b.freq, b.gain_db, b.q))
    return np.array(sos) if sos else np.zeros((0, 6))


def _split_strip_sos(p: StripPlan, fs: float) -> tuple[np.ndarray, np.ndarray]:
    """Split filters into pre-comp subtractive cleanup and post-comp additive tone shaping."""
    pre, post = [], []
    if p.hpf_hz:
        for qq in (0.5412, 1.3066):
            pre.append(dsp.biquad("highpass", fs, p.hpf_hz, q=qq))
    if p.lpf_hz:
        pre.append(dsp.biquad("lowpass", fs, p.lpf_hz, q=0.707))
    for b in p.corrective_eq:
        pre.append(dsp.biquad(b.kind, fs, b.freq, b.gain_db, b.q))
    for b in p.eq:
        (pre if b.gain_db <= 0 else post).append(dsp.biquad(b.kind, fs, b.freq, b.gain_db, b.q))
    return (np.array(pre) if pre else np.zeros((0, 6)),
            np.array(post) if post else np.zeros((0, 6)))


def strip_response(p: StripPlan, fs: float, n: int = 96) -> tuple[np.ndarray, np.ndarray]:
    """Magnitude response (Hz, dB) of the filters the strip really applies."""
    f = np.geomspace(20, min(20000, fs * 0.48), n)
    sos = strip_sos(p, fs)
    if not len(sos):
        return f, np.zeros(n)
    _, h = signal.sosfreqz(sos, worN=f, fs=fs)
    return f, 20 * np.log10(np.maximum(np.abs(h), 1e-6))


class Strip:
    """Stacked channel strip: debleed -> align -> pre-EQ -> gate/expander -> comp1 -> comp2 -> de-esser -> post-EQ."""

    def __init__(self, p: StripPlan, fs: float, where: dict[str, tuple[int, int]] | None = None):
        # bleed removal: subtract FIR(reference DI/electronic tracks); `where` maps key -> (stream, channel)
        self.debleed = [([where[r] for r in d["refs"]], dsp.StreamFIR(d["fir"]))
                        for d in p.debleed] if where else []
        self.delay = dsp.DelayLine(p.delay) if p.delay else None
        self.sign = -1.0 if p.invert else 1.0
        pre_sos, post_sos = _split_strip_sos(p, fs)
        self.filt = dsp.SosFilter(strip_sos(p, fs))
        self.pre_filt = dsp.SosFilter(pre_sos) if len(post_sos) else self.filt
        self.post_filt = dsp.SosFilter(post_sos) if len(post_sos) else None
        self.gate = dsp.Gate(fs, p.gate_thr_db) if p.gate_thr_db is not None else None
        self.exp = (dsp.Expander(fs, p.exp_thr_db, ratio=2.5, range_db=-10.0,
                                 attack_ms=4.0, release_ms=220.0, knee_db=6.0)
                    if p.exp_thr_db is not None else None)
        self.comp = (dsp.Compressor(fs, p.comp_thr_db, p.comp_ratio, p.comp_attack_ms, p.comp_release_ms)
                     if p.comp_thr_db is not None and p.comp_ratio > 1 else None)
        self.comp2 = (dsp.Compressor(fs, p.comp2_thr_db, p.comp2_ratio, p.comp2_attack_ms, p.comp2_release_ms)
                      if p.comp2_thr_db is not None and p.comp2_ratio > 1 else None)
        self.deess = dsp.DeEsser(fs, max_cut_db=p.deess_db) if p.deess_db else None
        self.tel: dict = {}  # what this strip did to the last block (for live displays)

    def __call__(self, x: np.ndarray, blocks: list[np.ndarray] | None = None) -> np.ndarray:
        y = x.astype(np.float64)
        tel = self.tel
        tel["in_db"] = _rms_db(y)
        for refs, fir in self.debleed:
            y = y - fir(sum(blocks[s][:, c] for s, c in refs))
        if self.delay:
            y = self.delay(y)
        y = self.pre_filt(y * self.sign)
        pre = _rms_db(y)
        if self.gate:
            y = self.gate(y)
            tel["gate_db"] = _rms_db(y) - pre
        if self.exp:
            pre = _rms_db(y)
            y = self.exp(y)
            tel["exp_db"] = _rms_db(y) - pre
        total_gr = None
        if self.comp:
            y = self.comp(y)
            total_gr = self.comp.last_gr_db
        if self.comp2:
            y = self.comp2(y)
            total_gr = self.comp2.last_gr_db if total_gr is None else (total_gr + self.comp2.last_gr_db)
        if total_gr is not None:
            tel["gr_db"] = float(np.mean(total_gr)) if len(total_gr) else 0.0
            tel["gr_trace"] = _trace(total_gr)
        if self.deess:
            y = self.deess(y)
            dgr = self.deess.last_gr_db
            tel["deess_db"] = float(np.mean(dgr)) if len(dgr) else 0.0
        if self.post_filt:
            y = self.post_filt(y)
        tel["out_db"] = _rms_db(y)
        return y


# ------------------------------------------------------------------ render

def _subtype(fmt: str) -> tuple[str, str]:
    return {"wav24": ("WAV", "PCM_24"), "wav16": ("WAV", "PCM_16"), "flac": ("FLAC", "PCM_24")}[fmt]


PREROLL_S = 1.0  # warm-up before a mid-show start so filters/dynamics/reverb are not cold
MONO_BASS_HZ = 120.0
MAX_EXTRA_GAIN_DB = 6.0  # master gain may exceed the first estimate by at most this much


def render(project: Project, settings: MixSettings, out_path: str | Path,
           progress: ProgressFn | None = None, cancel: threading.Event | None = None,
           monitor: Callable[[str, object], None] | None = None) -> dict:
    """monitor(kind, data), optional, for live displays (called on the render thread):
    "plan" [(track, StripPlan)], "faders" {key: fader_db},
    "levels" {key: rms_db}, "block" (stereo mix ndarray, {key: rms_db} or None, stage)."""
    out_path = Path(out_path)
    fs = project.fs
    if getattr(project, "streams", None) and any(t.role in probe.VOCAL_ROLES and t.voice is None for t in project.tracks):
        probe.auto_voices(project)
    focus_set = set(settings.focus_keys) if settings.focus_keys else set()
    focus_boost = float(np.clip(settings.focus_boost_db, 0.0, 9.0)) if focus_set else 0.0
    plans = plan(project, settings.auto_fix, settings.room, settings.edrum, settings.include_keys, focus_set)
    if settings.auto_fix:
        probe.refine(project, plans, settings.edrum)
    where = {t.key: (t.stream, t.channel) for t in project.tracks}
    active = [t for t in project.tracks if t.key in plans]
    if not active:
        raise RuntimeError("믹스할 트랙이 없습니다. 최소 한 트랙을 선택하고 역할을 지정하세요.")
    start, end = _range(project, settings)
    total = end - start
    if total <= 0:
        raise RuntimeError("렌더 구간이 비어 있습니다.")
    prog = progress or (lambda f, m: None)
    pre = min(start, int(fs * PREROLL_S))
    if monitor:
        monitor("plan", [(t, plans[t.key]) for t in active])
        monitor("eq", {t.key: strip_response(plans[t.key], fs) for t in active})

    def rms_db(y: np.ndarray) -> float:
        return float(10 * np.log10(np.mean(y * y) + 1e-12)) if len(y) else -120.0

    # ---- pass 2: processed loudness per strip
    strips = {t.key: Strip(plans[t.key], fs, where) for t in active}
    meters = {t.key: dsp.LoudnessMeter(fs) for t in active}
    hop = max(1, int(fs * leveling.HOP_S))
    frame_pw = {t.key: reference.FrameMeter(hop) for t in active} if settings.auto_level else {}
    kw_sos = dsp.k_weighting_sos(fs) if settings.auto_level else None
    kw_filt = {t.key: dsp.SosFilter(kw_sos) for t in active} if kw_sos is not None else {}
    done = 0
    with MultiReader(project.streams, start - pre) as rd:
        if pre:
            blocks = rd.read(pre)
            for t in active:
                strips[t.key](blocks[t.stream][:, t.channel], blocks)
        while done < total:
            _check(cancel)
            n = min(BLOCK, total - done)
            blocks = rd.read(n)
            lv = {}
            tel = {}
            for t in active:
                y = strips[t.key](blocks[t.stream][:, t.channel], blocks)
                if monitor:
                    tel[t.key] = dict(strips[t.key].tel)
                meters[t.key].add(y)
                if t.key in frame_pw:
                    yk = kw_filt[t.key](y)
                    frame_pw[t.key].add(yk * yk)
                if monitor:
                    lv[t.key] = rms_db(y)
            if monitor:
                monitor("levels", lv)
                monitor("strip", tel)
            done += n
            prog(0.4 * done / total, f"채널 처리/레벨 측정 {done / fs:,.0f}/{total / fs:,.0f}초")
    # tracks silent in this range neither share their role's level nor take a pan slot
    groups: dict[str, list[Track]] = {}
    for t in active:
        plans[t.key].processed_lufs = meters[t.key].integrated()
        if np.isfinite(plans[t.key].processed_lufs):
            groups.setdefault(t.role, []).append(t)
    for role, ts in groups.items():
        for k, pan in _auto_pans(ts, ROLES[role]).items():
            plans[k].pan = pan
    n_harm = sum(len(ts) for r, ts in groups.items() if r in DUCK_ROLES)
    subset_mode = _subset_profile(set(groups.keys()), n_harm)

    def _eff_target(role: str) -> float:
        base = ROLES[role].target_lu
        if subset_mode == "instrumental" and role in DUCK_ROLES:
            return base + 2.5
        if subset_mode == "vocal_only" and role == "backing_vocal":
            return base + 1.0
        if subset_mode == "intimate_duet" and role in DUCK_ROLES:
            return base + 2.0
        return base

    live_targets = [_eff_target(t.role) for t in active if np.isfinite(plans[t.key].processed_lufs)]
    top_target = max(live_targets) if live_targets else 0.0
    for t in active:
        p = plans[t.key]
        pr = ROLES[t.role]
        n_role = len(groups.get(t.role, []))
        share = 10 * math.log10(n_role) * pr.share_factor if n_role > 1 else 0.0
        if np.isfinite(p.processed_lufs):
            rel_target = _eff_target(t.role) - top_target
            f_boost = focus_boost if t.key in focus_set else 0.0
            p.fader_db = ANCHOR_LUFS + rel_target - share - p.processed_lufs + t.gain_db + f_boost
        else:
            p.fader_db = -math.inf
        p.fader_db = float(min(p.fader_db, 24.0))  # sanity cap
    if monitor:
        monitor("pans", {t.key: plans[t.key].pan for t in active})
        monitor("faders", {t.key: plans[t.key].fader_db for t in active})

    # ---- vocal ride + vocal-driven harmonic instrument ducking
    ride: dict[str, np.ndarray] = {}
    duck_curve: np.ndarray | None = None
    level_info: dict = {}
    if settings.auto_level and frame_pw:
        live = [t for t in active if np.isfinite(plans[t.key].fader_db)]
        power = {t.key: frame_pw[t.key].result() * 10 ** (plans[t.key].fader_db / 10) for t in live}
        vocals_to_ride = [t for t in live if t.role in probe.VOCAL_ROLES]
        band = [power[t.key] for t in live if t.role not in probe.VOCAL_ROLES]
        if vocals_to_ride and band:
            nfr = min(len(v) for v in band)
            band_p = np.sum([v[:nfr] for v in band], axis=0)
            for t in vocals_to_ride:
                is_lead = t.role in LEAD_ROLES
                curve, info = leveling.vocal_ride_curve(
                    power[t.key], band_p,
                    max_boost_db=leveling.VOCAL_MAX_BOOST_DB if is_lead else 3.5,
                    max_cut_db=leveling.VOCAL_MAX_CUT_DB if is_lead else 4.5,
                )
                if info["target_diff_db"] is not None and (info["max_db"] > 0.4 or info["min_db"] < -0.4):
                    ride[t.key] = curve
                level_info.setdefault("vocal_ride", {})[t.name] = info
                if monitor:
                    monitor("ride_plan", (t.name, info, t.key in ride))
        if vocals_to_ride and any(t.role in DUCK_ROLES for t in live):
            nv = min(len(power[t.key]) for t in vocals_to_ride)
            vox_sum = np.sum([power[t.key][:nv] for t in vocals_to_ride], axis=0)
            duck_depth = 1.5 if subset_mode == "intimate_duet" else 2.5
            dc, dinfo = leveling.instrument_duck_curve(vox_sum, depth_db=duck_depth)
            if dinfo["min_db"] < -0.3:
                duck_curve = dc
            level_info["instrument_duck"] = dinfo

    # ---- pass 3: mix to temp
    strips = {t.key: Strip(plans[t.key], fs, where) for t in active}
    ir = dsp.make_reverb_ir(fs)
    verb = dsp.ConvolutionReverb(ir) if settings.reverb else None
    verb_gain = float(dsp.db_to_lin(settings.reverb_db))
    tmpdir = Path(tempfile.mkdtemp(prefix="x32automix_"))
    tmp = tmpdir / "premaster.wav"
    glued = tmpdir / "premaster_glued.wav"
    stem_files: dict[str, sf.SoundFile] = {}
    stem_paths: list[Path] = []
    stem_dir = None
    if settings.export_stems:
        stem_dir = out_path.with_suffix("").parent / (out_path.stem + "_stems")
        stem_dir.mkdir(parents=True, exist_ok=True)
    mix_meter = dsp.LoudnessMeter(fs, 2)
    spec_acc = reference.SpectrumAccumulator(fs) if settings.reference is not None else None
    width_m = reference.WidthMeter(fs) if settings.reference is not None else None
    mix_fm = reference.FrameMeter(hop) if (settings.auto_level or settings.reference is not None) else None
    st_len = int(fs * 0.05)
    mix_levels = []
    mix_rem = np.zeros(0)
    number = {t.key: i + 1 for i, t in enumerate(project.tracks)}
    # mono low end: side signal high-passed at MONO_BASS_HZ (LR4), so bass/kick stay centred on any speaker
    side_hp = dsp.SosFilter(np.array([dsp.biquad("highpass", fs, MONO_BASS_HZ, q=0.7071)] * 2))
    mid_lp, mid_hp = (dsp.SosFilter(np.array([dsp.biquad(k, fs, MONO_BASS_HZ, q=0.7071)] * 2))
                      for k in ("lowpass", "highpass"))

    tel3: dict = {}

    def mix_block(blocks, write_stems: bool, levels: dict | None = None, offset: int = 0) -> np.ndarray:
        n = len(blocks[0])
        mix = np.zeros((n, 2))
        send = np.zeros(n)
        duck_g = leveling.sample_gain(duck_curve, offset, n, hop) if duck_curve is not None else None
        duck_g_focus = leveling.sample_gain(duck_curve * 0.35, offset, n, hop) if duck_curve is not None else None
        for t in active:
            p = plans[t.key]
            if not np.isfinite(p.fader_db):
                continue
            y = strips[t.key](blocks[t.stream][:, t.channel], blocks) * dsp.db_to_lin(p.fader_db)
            if monitor:
                tel3[t.key] = dict(strips[t.key].tel)
            if t.key in ride:
                rg = leveling.sample_gain(ride[t.key], offset, n, hop)
                y = y * rg
                if monitor:
                    tel3[t.key]["ride_db"] = float(20 * np.log10(np.mean(rg) + 1e-9))
            elif duck_g is not None and t.role in DUCK_ROLES:
                dg = duck_g_focus if t.key in focus_set else duck_g
                y = y * dg
                if monitor:
                    tel3[t.key]["ride_db"] = float(20 * np.log10(np.mean(dg) + 1e-9))
            if levels is not None:
                levels[t.key] = rms_db(y)
            if write_stems and t.key in stem_files:
                stem_files[t.key].write(y.astype(np.float32))
            gl, gr = dsp.pan_gains(p.pan)
            mix[:, 0] += y * gl
            mix[:, 1] += y * gr
            if verb is not None and p.reverb_send_db is not None:
                send += y * dsp.db_to_lin(p.reverb_send_db)
        if verb is not None:
            mix += verb(send) * verb_gain
        mid, side = (mix[:, 0] + mix[:, 1]) / 2, side_hp((mix[:, 0] - mix[:, 1]) / 2)
        mid = mid_lp(mid) + mid_hp(mid)
        return np.stack([mid + side, mid - side], axis=1)

    peak = tp_peak = 0.0
    final_lufs = None
    warnings: list[str] = []
    try:
        try:
            for t in active:
                if stem_dir is not None and np.isfinite(plans[t.key].fader_db):
                    safe = "".join(ch if ch.isalnum() or ch in " -_" else "_" for ch in t.name).strip() or "track"
                    sp = stem_dir / f"{number[t.key]:02d}_{safe}.wav"
                    stem_paths.append(sp)
                    # float WAV: stems keep peaks above 0 dBFS instead of clipping
                    stem_files[t.key] = sf.SoundFile(str(sp), "w", fs, 1, "FLOAT")
            with sf.SoundFile(str(tmp), "w", fs, 2, "FLOAT") as tf, \
                    MultiReader(project.streams, start - pre) as rd:
                if pre:
                    mix_block(rd.read(pre), False, None, -pre)
                done = 0
                while done < total:
                    _check(cancel)
                    n = min(BLOCK, total - done)
                    lv = {} if monitor else None
                    mix = mix_block(rd.read(n), True, lv, done)
                    if monitor:
                        monitor("block", (mix, lv, "mix"))
                        monitor("strip", dict(tel3))
                    tf.write(mix.astype(np.float32))
                    mix_meter.add(mix)
                    if spec_acc is not None:
                        spec_acc.add((mix[:, 0] + mix[:, 1]) / 2)
                        width_m.add(mix)
                    if mix_fm is not None:
                        mix_fm.add(np.mean(mix ** 2, axis=1))
                    pw = np.concatenate([mix_rem, np.max(mix ** 2, axis=1)])
                    m = len(pw) // st_len
                    if m:
                        ms = pw[: m * st_len].reshape(m, st_len).mean(axis=1)
                        mix_levels.append(10 * np.log10(np.maximum(ms, 1e-12)) + 3.01)
                    mix_rem = pw[m * st_len:]
                    done += n
                    prog(0.4 + 0.4 * done / total, f"믹스 합산 {done / fs:,.0f}/{total / fs:,.0f}초")
        finally:
            for f in stem_files.values():
                f.close()
        pre_lufs = mix_meter.integrated()
        lv = np.concatenate(mix_levels) if mix_levels else np.array([-60.0])
        glue_thr = float(np.percentile(lv[lv > np.max(lv) - 40], 90)) - 4 if len(lv) else -20

        # ---- post stage (runs once, before the gain): section leveler -> reference EQ/width -> glue compressor
        mix_frames = mix_fm.result() if mix_fm is not None else np.zeros(0)
        mcurve = None
        if settings.auto_level and len(mix_frames):
            mcurve, minfo = leveling.master_level_curve(mix_frames)
            if minfo["max_db"] > 0.3 or minfo["min_db"] < -0.3:
                level_info["master"] = minfo
            else:
                mcurve = None
        match = None
        if settings.reference is not None and spec_acc is not None:
            bands = spec_acc.bands_db()
            if bands is not None:
                mm = reference.MixMeasure(bands, width_m.ratio_db(), reference.loudness_range(mix_frames))
                match = reference.plan_match(mm, settings.reference, settings.ref_strength,
                                             settings.ref_loudness, fs)
                if match.target_lufs is not None:
                    settings = replace(settings, target_lufs=match.target_lufs)
                if monitor:
                    eqc = np.zeros(len(reference.BAND_FREQS))
                    if match.eq:
                        _, h = signal.sosfreqz(reference.eq_sos(match.eq, fs), worN=reference.BAND_FREQS, fs=fs)
                        eqc = 20 * np.log10(np.maximum(np.abs(h), 1e-6))
                    monitor("reference", {"freqs": reference.BAND_FREQS.tolist(),
                                          "target": list(settings.reference.band_db), "mix": bands.tolist(),
                                          "eq": eqc.tolist(), "width": match.width,
                                          "target_lufs": match.target_lufs, "glue_ratio": match.glue_ratio,
                                          "name": settings.reference.name})
        src = tmp
        if settings.glue or mcurve is not None or match is not None:
            prog(0.8, "레벨링 · 레퍼런스 맞춤 · 버스 컴프" if (mcurve is not None or match) else "버스 컴프")
            glue = dsp.Compressor(fs, glue_thr, match.glue_ratio if match else 2.0, 30, 250,
                                  knee_db=6) if settings.glue else None
            eq = dsp.SosFilter(reference.eq_sos(match.eq, fs), 2) if match and match.eq else None
            width = match.width if match else 1.0
            post_meter = dsp.LoudnessMeter(fs, 2)
            with sf.SoundFile(str(tmp)) as tf, sf.SoundFile(str(glued), "w", fs, 2, "FLOAT") as gf:
                pos = 0
                while True:
                    _check(cancel)
                    x = tf.read(BLOCK, dtype="float64", always_2d=True)
                    if not len(x):
                        break
                    if mcurve is not None:
                        x = x * leveling.sample_gain(mcurve, pos, len(x), hop)[:, None]
                    if eq is not None:
                        x = eq(x)
                    if abs(width - 1.0) > 1e-3:
                        m_, s_ = (x[:, 0] + x[:, 1]) / 2, (x[:, 0] - x[:, 1]) / 2 * width
                        x = np.stack([m_ + s_, m_ - s_], axis=1)
                    gx = glue(x) if glue is not None else x
                    gf.write(gx.astype(np.float32))
                    post_meter.add(gx)
                    if monitor:
                        monitor("block", (gx, None, "glue"))
                        lvl = float(20 * np.log10(np.mean(leveling.sample_gain(mcurve, pos, len(x), hop)) + 1e-9)) \
                            if mcurve is not None else 0.0
                        gr = glue.last_gr_db if glue is not None else np.zeros(0)
                        monitor("glue", {"gr_db": float(np.mean(gr)) if len(gr) else 0.0, "trace": _trace(gr),
                                         "leveler_db": lvl, "lufs": post_meter.integrated()})
                    pos += len(x)
                    prog(0.8 + 0.05 * pos / total, "버스 컴프")
            tmp.unlink(missing_ok=True)
            src = glued
            post_lufs = post_meter.integrated()
            if np.isfinite(post_lufs):
                pre_lufs = post_lufs

        # ---- pass 4: master (two measuring iterations, then the real write)
        gain0 = settings.target_lufs - pre_lufs if np.isfinite(pre_lufs) else 0.0
        gain_db = gain0
        fmt, sub = _subtype(settings.fmt)
        for it in range(3):
            write = it == 2
            meter = dsp.LoudnessMeter(fs, 2)
            lim = dsp.LookaheadLimiter(fs, settings.ceiling_db)
            tpm = dsp.TruePeak(2) if write else None
            out_acc = reference.SpectrumAccumulator(fs) if (write and match is not None) else None
            g = float(dsp.db_to_lin(gain_db))
            skip = lim.delay
            outf = sf.SoundFile(str(out_path), "w", fs, 2, sub, format=fmt) if write else None
            peak = tp_peak = 0.0
            try:
                with sf.SoundFile(str(src)) as tf:
                    pos = 0
                    while True:
                        _check(cancel)
                        x = tf.read(BLOCK, dtype="float64", always_2d=True)
                        last = len(x) < BLOCK
                        y = lim(x * g) if len(x) else np.zeros((0, 2))
                        if last:
                            y = np.concatenate([y, lim.flush()])
                        if skip:
                            cut = min(skip, len(y))
                            y = y[cut:]
                            skip -= cut
                        if last:
                            y = y[: total - pos]
                        pos += len(y)
                        meter.add(y)
                        if len(y):
                            peak = max(peak, float(np.max(np.abs(y))))
                        if tpm is not None:
                            tp_peak = max(tp_peak, float(np.max(tpm(y)[1], initial=0.0)))
                        if outf is not None:
                            outf.write(y)
                        if out_acc is not None and len(y):
                            out_acc.add((y[:, 0] + y[:, 1]) / 2)
                        if monitor and len(y):
                            monitor("block", (y, None, "master"))
                            monitor("master_block", (x[: len(y)] * g, y))
                            grm = lim.last_gr_db
                            monitor("master", {"pass": it, "of": 3, "gain_db": gain_db,
                                               "peak_db": float(dsp.lin_to_db(np.max(np.abs(y)))),
                                               "gr_db": float(np.max(grm)) if len(grm) else 0.0,
                                               "trace": _trace(grm), "lufs": meter.integrated(),
                                               "target": settings.target_lufs, "ceiling": settings.ceiling_db})
                        if last:
                            break
                        prog(0.85 + 0.15 * (it + pos / total) / 3, "마스터링 (라우드니스/리미터)")
            finally:
                if outf is not None:
                    outf.close()
            if tpm is not None:
                tp_peak = max(tp_peak, float(np.max(tpm.flush(), initial=0.0)))
            if out_acc is not None and monitor:
                rb = out_acc.bands_db()
                if rb is not None:
                    monitor("ref_result", rb.tolist())
            final_lufs = meter.integrated()
            if not write and np.isfinite(final_lufs):
                gain_db = min(gain_db + settings.target_lufs - final_lufs, gain0 + MAX_EXTRA_GAIN_DB)
        if np.isfinite(final_lufs) and final_lufs < settings.target_lufs - 1.0:
            warnings.append(f"목표 음량({settings.target_lufs} LUFS)에 못 미쳤습니다({final_lufs:.1f} LUFS). "
                            "피크가 큰 소스라 리미터를 더 세게 걸지 않도록 마스터 게인을 제한했습니다.")
    except BaseException:
        # cancelled or failed: leave no half-written results behind
        for p in [out_path, *stem_paths]:
            try:
                p.unlink(missing_ok=True)
            except OSError:
                pass
        raise
    finally:
        for p in (tmp, glued):
            try:
                p.unlink(missing_ok=True)
            except OSError:
                pass
        try:
            os.rmdir(tmpdir)
        except OSError:
            pass

    report = build_report(project, plans, settings, out_path, final_lufs, float(dsp.lin_to_db(peak)),
                          gain_db, glue_thr, stem_dir, float(dsp.lin_to_db(tp_peak)), warnings)
    report["subset_mode"] = subset_mode
    if focus_set:
        report["focus_tracks"] = [t.name for t in active if t.key in focus_set]
        report["focus_boost_db"] = round(focus_boost, 1)
    if level_info:
        report["auto_level"] = level_info
    if match is not None and settings.reference is not None:
        report["reference"] = {"name": settings.reference.name, "source": settings.reference.source,
                               "lufs": _r(settings.reference.lufs), "strength": settings.ref_strength,
                               "eq": [asdict(b) for b in match.eq], "width": round(match.width, 2),
                               "target_lufs": match.target_lufs, "glue_ratio": round(match.glue_ratio, 2),
                               "notes": match.notes}
    out_path.with_suffix(".report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2),
                                                    encoding="utf-8")
    out_path.with_suffix(".report.txt").write_text(report_text(report), encoding="utf-8")
    prog(1.0, "완료")
    return report


# ------------------------------------------------------------------ reports

def _r(x, nd=1):
    return None if x is None or not np.isfinite(x) else round(float(x), nd)


def build_report(project, plans, settings, out_path, final_lufs, peak_db, gain_db, glue_thr, stem_dir,
                 true_peak_db=None, warnings=()):
    tracks = []
    for t in project.tracks:
        p = plans.get(t.key)
        st = t.stats or TrackStats()
        d = {"key": t.key, "name": t.name, "role": t.role, "role_label": ROLES[t.role].label,
             "input_peak_db": _r(st.peak_db), "input_lufs": _r(st.loudness),
             "role_confidence": t.role_conf, "role_reason": t.role_reason or None, "voice": t.voice}
        if p:
            d.update({
                "hpf_hz": p.hpf_hz, "lpf_hz": p.lpf_hz,
                "eq": [asdict(b) for b in p.eq],
                "corrective_eq": [asdict(b) for b in p.corrective_eq],
                "gate_threshold_db": _r(p.gate_thr_db),
                "comp_threshold_db": _r(p.comp_thr_db), "comp_ratio": p.comp_ratio,
                "comp_attack_ms": p.comp_attack_ms, "comp_release_ms": p.comp_release_ms,
                "fader_db": _r(p.fader_db), "pan": round(p.pan, 2),
                "reverb_send_db": p.reverb_send_db if settings.reverb else None,
                "delay_ms": round(p.delay / project.fs * 1000, 2), "polarity_inverted": p.invert,
                "expander_threshold_db": _r(p.exp_thr_db),
                "comp2_threshold_db": _r(p.comp2_thr_db),
                "deesser_max_cut_db": _r(p.deess_db),
                "debleed": [{"source": d["source"], "level_db": d["level_db"]} for d in p.debleed],
            })
        tracks.append(d)
    return {
        "output": str(out_path), "samplerate": project.fs,
        "start_s": settings.start_s, "duration_s": settings.duration_s,
        "target_lufs": settings.target_lufs, "result_lufs": _r(final_lufs),
        "result_peak_db": _r(peak_db, 2), "result_true_peak_dbtp": _r(true_peak_db, 2),
        "master_gain_db": _r(gain_db), "warnings": list(warnings),
        "glue_threshold_db": _r(glue_thr) if settings.glue else None,
        "stems_folder": str(stem_dir) if stem_dir else None,
        "tracks": tracks,
    }


def report_text(r: dict) -> str:
    L = ["X32 AutoMix 결과 리포트", "=" * 40,
         f"출력 파일: {r['output']}",
         f"목표 라우드니스: {r['target_lufs']} LUFS / 결과: {r['result_lufs']} LUFS, 피크 {r['result_peak_db']} dBFS"
         f", 트루피크 {r.get('result_true_peak_dbtp')} dBTP"]
    L += [f"주의: {w}" for w in r.get("warnings", [])]
    L += ["", "아래 값은 X32 채널 설정의 참고값입니다(파일 레벨 기준 dBFS).", ""]
    for t in r["tracks"]:
        auto = (f" (자동 판별 {t['role_confidence'] * 100:.0f}%: {t['role_reason']})"
                if t.get("role_confidence") is not None else "")
        L.append(f"[{t['name']}] 역할: {t['role_label']}{auto}  입력 피크 {t['input_peak_db']} dBFS, {t['input_lufs']} LUFS")
        if "fader_db" not in t:
            L.append("   - 믹스에서 제외")
            continue
        L.append(f"   HPF {t['hpf_hz'] or '끔'} Hz" + (f", LPF {t['lpf_hz']} Hz" if t['lpf_hz'] else ""))
        for b in t["eq"]:
            L.append(f"   EQ  {b['kind']:<9} {b['freq']:>7.0f} Hz  {b['gain_db']:+.1f} dB  Q {b['q']}")
        for b in t["corrective_eq"]:
            L.append(f"   EQ* {b['kind']:<9} {b['freq']:>7.0f} Hz  {b['gain_db']:+.1f} dB  Q {b['q']}  (자동 공진 보정)")
        if t["gate_threshold_db"] is not None:
            L.append(f"   게이트 스레숄드 {t['gate_threshold_db']} dB")
        if t.get("delay_ms") or t.get("polarity_inverted"):
            L.append(f"   위상 정렬: 지연 {t['delay_ms']} ms" + (", 극성 반전" if t["polarity_inverted"] else ""))
        if t.get("expander_threshold_db") is not None:
            L.append(f"   보컬 익스팬더 스레숄드 {t['expander_threshold_db']} dB (범위 -10 dB)")
        for d in t.get("debleed", []):
            L.append(f"   블리드 제거: {ROLES[d['source']].label} 성분 (마이크 신호 대비 {d['level_db']} dB)")
        if t["comp_threshold_db"] is not None:
            L.append(f"   컴프 스레숄드 {t['comp_threshold_db']} dB, 비율 {t['comp_ratio']}:1, "
                     f"어택 {t['comp_attack_ms']} ms, 릴리즈 {t['comp_release_ms']} ms")
        pan = t["pan"]
        pan_s = "C" if abs(pan) < 0.01 else (f"L{abs(pan) * 100:.0f}" if pan < 0 else f"R{pan * 100:.0f}")
        L.append(f"   페이더 {t['fader_db']} dB, 팬 {pan_s}, 리버브 센드 {t['reverb_send_db'] if t['reverb_send_db'] is not None else '없음'}")
    return "\n".join(L) + "\n"
