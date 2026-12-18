"""A second, short look at the recording: role guessing, mic alignment, bleed.

analyze() streams the whole show once for levels and spectra. What needs the
raw waveforms of several tracks side by side is measured here on N_SEG short
excerpts spread over the show, so memory stays small even for 32 tracks:

* features + rule-based role guess for tracks whose role is still "other"
* time / polarity alignment between mics of the same source (kick in/out,
  snare top/bottom, bass DI + amp mic ...)
* bleed of clean DI / electronic sources (drums, keys, bass ...) into vocal
  mics, removed with a Wiener filter estimated from those excerpts
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Iterator

import numpy as np
from scipy import signal

from .sources import MultiReader

if TYPE_CHECKING:
    from .engine import Project, StripPlan

N_SEG = 6
SEG_S = 6.0
FRAME_S = 0.02

VOCAL_ROLES = {"lead_vocal", "backing_vocal", "speech"}
# clean line-level / electronic sources that can serve as a bleed reference
REF_ROLES = ("drums", "bass", "keys", "synth", "strings")
# roles where two mics on one source are common and must line up
ALIGN_ROLES = {"kick", "kick_out", "snare", "snare_bottom", "bass"}
# different roles that are two mics on one source: they are aligned (and polarity-checked) together
ALIGN_GROUP = {"kick_out": "kick", "snare_bottom": "snare"}
DRUM_ROLES = {"kick", "kick_out", "snare", "snare_bottom", "hihat", "tom", "cymbal", "overhead", "drums", "room"}
# with electronic drums every drum channel is a clean line-level source
EDRUM_REF_ROLES = ("drums", "kick", "kick_out", "snare", "snare_bottom", "hihat", "tom", "cymbal", "overhead",
                   "percussion")
MAX_LAG_MS = 5.0
BLEED_NFFT = 4096
BLEED_MIN_DB = -35.0  # remove a source only if its bleed is at least this loud vs the mic signal


def excerpt_starts(project: "Project") -> tuple[list[int], int]:
    n = int(SEG_S * project.fs)
    if project.frames <= n * N_SEG:
        return [0], project.frames
    return [int(project.frames * (i + 1) / (N_SEG + 1)) - n // 2 for i in range(N_SEG)], n


def excerpts(project: "Project", keys: set[str] | None = None) -> Iterator[dict[str, np.ndarray]]:
    starts, n = excerpt_starts(project)
    tracks = [t for t in project.tracks if keys is None or t.key in keys]
    for s in starts:
        with MultiReader(project.streams, s) as rd:
            b = rd.read(n)
        yield {t.key: b[t.stream][:, t.channel].copy() for t in tracks}


# ------------------------------------------------------------------ features

@dataclass
class Features:
    centroid: float  # Hz
    sub: float  # share of power < 80 Hz
    low: float  # 80-250 Hz
    mid: float  # 250 Hz-2 kHz
    pres: float  # 2-6 kHz
    air: float  # > 6 kHz
    onset_rate: float  # sharp (> 9 dB per 20 ms) rises per second
    crest_db: float  # peak / RMS
    active_frac: float  # share of 20 ms frames within 30 dB of the loudest
    harmonicity: float  # median autocorrelation peak (70-800 Hz) on loud frames
    f0: float = 0.0  # median pitch (Hz) of clearly pitched loud frames, 0 = none


def _harmonicity(w: np.ndarray, fs: float) -> tuple[float, float] | None:
    """(periodicity 0..1, fundamental pitch in Hz) via YIN CMNDF (70-800 Hz).

    Selecting the first strong CMNDF dip prevents octave-halving errors where
    a female singing voice (~400 Hz) would otherwise lock onto 2*T0 (~200 Hz).
    """
    w = np.asarray(w, dtype=np.float64)
    w = w - np.mean(w)
    n = len(w)
    hi = min(int(fs / 70), n // 2)
    lo = max(2, int(fs / 800))
    if hi <= lo + 2 or float(np.dot(w, w)) <= 1e-24:
        return None
    W = n - hi
    sq = np.concatenate([[0.0], np.cumsum(w * w)])
    e0 = sq[W]
    et = sq[W:W + hi + 1] - sq[:hi + 1]
    nfft = 1 << (n + W - 1).bit_length()
    xcorr = np.fft.irfft(np.conj(np.fft.rfft(w[:W], nfft)) * np.fft.rfft(w, nfft), nfft)[:hi + 1]
    d = np.maximum(e0 + et - 2.0 * xcorr, 0.0)
    d[0] = 0.0
    cs = np.cumsum(d[1:])
    cmndf = np.ones(hi + 1)
    cmndf[1:] = d[1:] * np.arange(1, hi + 1) / np.maximum(cs, 1e-30)
    seg = cmndf[lo:hi]
    below = np.flatnonzero(seg < 0.25)
    if len(below):
        i = int(below[0])
        while i + 1 < len(seg) and seg[i + 1] <= seg[i]:
            i += 1
    else:
        i = int(np.argmin(seg))
    tau = float(lo + i)
    if 0 < i < len(seg) - 1:
        y0, y1, y2 = seg[i - 1], seg[i], seg[i + 1]
        denom = y0 - 2.0 * y1 + y2
        if abs(denom) > 1e-12:
            tau += float(np.clip(0.5 * (y0 - y2) / denom, -0.5, 0.5))
    return float(np.clip(1.0 - seg[i], 0.0, 1.0)), float(fs / max(tau, 1.0))


def measure(project: "Project", only: set[str] | None = None, vocal_pitch: bool = False
            ) -> tuple[dict[str, Features], dict[tuple[str, str], float]]:
    """Features of every used track (or only those keys), and correlation of adjacent channel pairs."""
    fs = project.fs
    used = [t for t in project.tracks if t.role != "unused" and (only is None or t.key in only)]
    keys = {t.key for t in used}
    fr = int(fs * FRAME_S)
    nper = 8192
    psd = {k: 0.0 for k in keys}
    onsets = {k: 0 for k in keys}
    peak = {k: 0.0 for k in keys}
    ss = {k: 0.0 for k in keys}
    energies: dict[str, list[np.ndarray]] = {k: [] for k in keys}
    loud_windows: dict[str, list[tuple[float, np.ndarray]]] = {k: [] for k in keys}
    by_pos = {(t.stream, t.channel): t.key for t in used}
    pairs = [(t.key, by_pos[(t.stream, t.channel + 1)]) for t in used if (t.stream, t.channel + 1) in by_pos]
    pacc = {p: np.zeros(3) for p in pairs}
    vp_sos = signal.butter(2, [75.0, min(1400.0, fs * 0.45)], "bandpass", fs=fs, output="sos") if vocal_pitch else None
    total_n = 0
    freqs = None
    for seg in excerpts(project, keys):
        for k, v in seg.items():
            n = len(v)
            freqs, p = signal.welch(v, fs, nperseg=min(nper, n)) if n >= 256 else (np.array([0.0]), np.zeros(1))
            psd[k] = psd[k] + p * n
            peak[k] = max(peak[k], float(np.max(np.abs(v))) if n else 0.0)
            ss[k] += float(np.sum(v ** 2))
            v_pitch = signal.sosfilt(vp_sos, v) if vp_sos is not None and n >= fr else v
            m = n // fr
            if m:
                e = np.sqrt(np.mean(v[: m * fr].reshape(m, fr) ** 2, axis=1)) + 1e-9
                energies[k].append(e)
                onsets[k] += int(np.sum(np.diff(20 * np.log10(e)) > 9))
                for i in np.argsort(e)[-12:]:  # a few loud 60 ms windows per excerpt
                    w = v_pitch[i * fr:(i + 3) * fr]
                    if len(w) == 3 * fr:
                        loud_windows[k].append((float(e[i]), w))
        for a, b in pairs:
            x, y = seg[a], seg[b]
            pacc[(a, b)] += [np.dot(x, y), np.dot(x, x), np.dot(y, y)]
        total_n += len(next(iter(seg.values()))) if seg else 0
    seconds = max(total_n / fs, 1e-9)
    feats: dict[str, Features] = {}
    for k in keys:
        p = np.asarray(psd[k], dtype=float)
        tot = float(p.sum()) + 1e-30
        f = freqs if freqs is not None and len(freqs) == len(p) else np.zeros(len(p))
        band = lambda lo, hi: float(p[(f >= lo) & (f < hi)].sum() / tot)  # noqa: E731
        e = np.concatenate(energies[k]) if energies[k] else np.array([1e-9])
        wins = sorted(loud_windows[k], key=lambda t: -t[0])[:50]
        hp = [x for x in (_harmonicity(w, fs) for _, w in wins) if x is not None]
        h = [a for a, _ in hp]
        pitched = [f0 for a, f0 in hp if a >= 0.6]
        rms = math.sqrt(ss[k] / max(total_n, 1))
        feats[k] = Features(
            centroid=float((f * p).sum() / tot), sub=band(20, 80), low=band(80, 250), mid=band(250, 2000),
            pres=band(2000, 6000), air=band(6000, 24000), onset_rate=onsets[k] / seconds,
            crest_db=20 * math.log10(max(peak[k], 1e-12) / max(rms, 1e-12)),
            active_frac=float(np.mean(e > np.max(e) * 10 ** (-30 / 20))),
            harmonicity=float(np.median(h)) if h else 0.0,
            f0=float(np.median(pitched)) if len(pitched) >= 5 else 0.0)
    corr = {}
    for pr, (sxy, sxx, syy) in pacc.items():
        corr[pr] = float(sxy / math.sqrt(sxx * syy)) if sxx > 0 and syy > 0 else 0.0
    return feats, corr


# ------------------------------------------------------------------ role rules

def classify(feats: dict[str, Features], corr: dict[tuple[str, str], float],
             lufs: dict[str, float]) -> dict[str, tuple[str, float, str]]:
    """Rule-based role guess: key -> (role, confidence 0..1, reason).

    Thresholds come from common spectral/temporal traits of each source and
    were checked against a 32-channel worship recording labelled by ear.
    shortcut: hand-tuned rules from one labelled show; retune (or train a small
    classifier) once more labelled recordings exist.
    """
    partner: dict[str, str] = {}
    for (a, b), r in sorted(corr.items(), key=lambda kv: -kv[1]):
        if r >= 0.5 and a not in partner and b not in partner:
            partner[a] = b
            partner[b] = a
    finite = [v for k, v in lufs.items() if k in feats and np.isfinite(v)]
    top = max(finite) if finite else 0.0
    out: dict[str, tuple[str, float, str]] = {}
    vocals: list[str] = []
    for k, f in feats.items():
        paired = k in partner
        lowsh = f.sub + f.low
        quiet = lufs.get(k, -math.inf) - top
        if lowsh >= 0.85 and f.onset_rate < 1.5:
            out[k] = ("bass", 0.85, "250 Hz 이하가 대부분, 타격이 드묾")
        elif f.onset_rate >= 1.0 and f.crest_db >= 18:
            if paired and f.sub >= 0.3:
                out[k] = ("drums", 0.8, "스테레오 짝 + 잦은 타격 + 킥 저역")
            elif paired:
                out[k] = ("overhead", 0.6, "스테레오 짝 + 잦은 타격")
            elif lowsh >= 0.6:
                out[k] = ("kick", 0.75, "잦은 타격 + 저역 위주")
            elif f.air >= 0.35:
                if f.onset_rate >= 1.5:
                    out[k] = ("hihat", 0.7, "잦은 타격 + 6 kHz 이상 위주")
                else:
                    out[k] = ("cymbal", 0.6, "간헐적 타격 + 6 kHz 이상 위주(심벌 스팟)")
            elif f.pres + f.air >= 0.25:
                out[k] = ("snare", 0.6, "잦은 타격 + 고역 성분")
            else:
                out[k] = ("tom", 0.5, "잦은 타격 + 중저역")
        elif quiet <= -15 and f.active_frac >= 0.95:
            out[k] = ("room", 0.6, "다른 채널보다 15 dB 이상 작고 계속 소리가 남(원거리/룸)")
        elif (not paired and f.harmonicity >= 0.78 and f.low <= 0.6 and 250 <= f.centroid <= 1500
              and f.active_frac < 0.99):  # pitched, mono, with gaps between phrases
            vocals.append(k)
        elif paired:
            if f.harmonicity < 0.6:
                out[k] = ("keys", 0.7, "스테레오 짝 + 화음/타건(하모닉성 낮음)")
            elif f.harmonicity >= 0.9 and f.mid >= 0.85:
                out[k] = ("synth", 0.6, "스테레오 짝 + 아주 깨끗한 지속음(패드/스트링 패치)")
            elif f.low >= 0.3:
                out[k] = ("room", 0.65, "스테레오 짝 + 저중역 많은 잔향")
            elif f.mid >= 0.7:
                out[k] = ("backing_vocal", 0.55, "스테레오 짝 + 보컬 대역 지속음(성가대/합창)")
            else:
                out[k] = ("keys", 0.4, "스테레오 짝(악기 추정)")
        elif f.harmonicity < 0.7 and f.crest_db >= 18 and f.onset_rate > 0.03:
            out[k] = ("acoustic_guitar", 0.5, "스트로크 같은 규칙적 어택 + 화음")
        elif (f.mid + f.pres >= 0.65 and f.low <= 0.35 and 350 <= f.centroid <= 3500
              and f.harmonicity < 0.78 and f.crest_db < 18):
            out[k] = ("electric_guitar", 0.5, "중역 중심 + 앰프 컴프레션 특성(일렉기타 추정)")
        elif f.harmonicity < 0.55 and f.low + f.mid >= 0.8 and f.crest_db < 18:
            out[k] = ("keys", 0.45, "화음/지속음 + 넓은 대역(모노 건반 추정)")
        else:
            out[k] = ("other", 0.3, "판별 규칙에 맞지 않음")
    # a stereo pair (keys L/R, room L/R ...) is one source: give both halves the surer guess
    for a, b in partner.items():
        if a in out and b in out and out[a][0] != out[b][0] and b not in vocals and a not in vocals:
            win = out[a] if out[a][1] >= out[b][1] else out[b]
            out[a] = out[b] = (win[0], min(out[a][1], out[b][1]), win[2] + " (스테레오 짝과 맞춤)")
    if vocals:
        loudest = max(lufs.get(k, -math.inf) for k in vocals)
        for k in vocals:
            lead = lufs.get(k, -math.inf) >= loudest - 3
            out[k] = ("lead_vocal" if lead else "backing_vocal", 0.5,
                      "음정이 뚜렷한 단일 마이크(보컬); 리드/코러스는 음량으로 추정")
    return out


def auto_roles(project: "Project") -> None:
    """Assign guessed roles to tracks still marked "other"."""
    todo = [t for t in project.tracks if t.role == "other"]
    if not todo:
        return
    feats, corr = measure(project)
    lufs = {t.key: (t.stats.loudness if t.stats else -math.inf) for t in project.tracks}
    guesses = classify(feats, corr, lufs)
    for t in todo:
        if t.key in guesses:
            t.role, t.role_conf, t.role_reason = guesses[t.key]


# Median *singing* pitch (speech sits lower): on a labelled worship show the
# men measured 192-194 Hz and the women 417-432 Hz; a quiet female mic full of
# a male singer's bleed measured 225 Hz. Between the limits the user is asked.
# shortcut: limits from one show; widen the sample before trusting them for speech-only (MC) tracks.
MALE_MAX_HZ = 210.0
FEMALE_MIN_HZ = 300.0
VOICE_LOW_CONF = 0.6  # below this the GUI asks the user to listen


def guess_voice(f0: float, *, centroid: float | None = None,
                low_ratio: float | None = None) -> tuple[str | None, float]:
    """("male" | "female" | None, confidence) from median pitch (+ optional formant cues)."""
    if f0 <= 0:
        return None, 0.0
    if f0 < MALE_MAX_HZ:
        return "male", min(0.9, 0.6 + (MALE_MAX_HZ - f0) / 100)
    if f0 > FEMALE_MIN_HZ:
        return "female", min(0.9, 0.6 + (f0 - FEMALE_MIN_HZ) / 100)
    mid = (MALE_MAX_HZ + FEMALE_MIN_HZ) / 2
    pitch_male = f0 < mid
    if centroid is not None and low_ratio is not None:
        # Formant/chest cue in the 210-300 Hz overlap zone (high tenor vs alto)
        male_cue = low_ratio >= 0.22 and centroid < 740.0
        female_cue = low_ratio <= 0.12 and centroid >= 780.0
        if male_cue and not female_cue:
            return "male", (0.62 if pitch_male else 0.5)
        if female_cue and not male_cue:
            return "female", (0.62 if not pitch_male else 0.5)
    return ("male" if pitch_male else "female"), 0.4


def auto_voices(project: "Project") -> None:
    """Guess male/female for vocal tracks whose voice is not set yet."""
    todo = {t.key: t for t in project.tracks if t.role in VOCAL_ROLES and t.voice is None}
    if not todo:
        return
    feats, _ = measure(project, set(todo), vocal_pitch=True)
    for k, f in feats.items():
        t = todo[k]
        t.voice, t.voice_conf = guess_voice(f.f0, centroid=f.centroid, low_ratio=f.low)
        t.voice_f0 = f.f0 or None
        if t.role == "speech":  # pitch limits are for singing; always confirm a speaker
            t.voice_conf = min(t.voice_conf, 0.4)
        if t.voice is None:
            t.voice_conf = 0.0  # no clear pitch found: ask the user


def loudest_excerpt(project: "Project", key: str) -> np.ndarray:
    """SEG_S seconds around the track's loudest block, normalised to -3 dBFS peak, for listening."""
    t = next(t for t in project.tracks if t.key == key)
    n = int(SEG_S * project.fs)
    with MultiReader(project.streams, max(0, min(t.loud_frame - n // 3, project.frames - n))) as rd:
        best = rd.read(min(n, project.frames))[t.stream][:, t.channel].copy()
    pk = float(np.max(np.abs(best))) if len(best) else 0.0
    return best * (10 ** (-3 / 20) / pk) if pk > 1e-6 else best


# ------------------------------------------------------------------ alignment + bleed

def refine(project: "Project", plans: dict[str, "StripPlan"], edrum: bool = False) -> None:
    """Fill plan.delay/invert (mic alignment) and plan.debleed for auto-fix tracks.

    edrum: electronic drums have no mics to align, so drum tracks are left alone, and
    all drum channels together act as one clean reference for bleed removal in vocal mics."""
    tracks = {t.key: t for t in project.tracks if t.key in plans}
    fixable = {k for k, t in tracks.items() if t.auto_fix}
    groups: dict[str, list[str]] = {}
    for k, t in tracks.items():
        if t.role in ALIGN_ROLES and k in fixable and not (edrum and t.role in DRUM_ROLES):
            groups.setdefault(ALIGN_GROUP.get(t.role, t.role), []).append(k)
    groups = {r: ks for r, ks in groups.items() if len(ks) > 1}
    targets = [k for k in fixable if tracks[k].role in VOCAL_ROLES]
    ref_units = {r: [k for k, t in tracks.items() if t.role == r] for r in REF_ROLES}
    if edrum:
        ref_units["drums"] = [k for k, t in tracks.items() if t.role in EDRUM_REF_ROLES]
    ref_units = {r: ks for r, ks in ref_units.items() if ks}
    if not groups and not (targets and ref_units):
        return
    need = set(targets) | {k for ks in groups.values() for k in ks} | \
        ({k for ks in ref_units.values() for k in ks} if targets else set())
    segs = [{k: v.astype(np.float32) for k, v in s.items()} for s in excerpts(project, need)]
    if not segs or len(next(iter(segs[0].values()))) < BLEED_NFFT * 2:
        return
    fs = project.fs
    for ks in groups.values():
        _align(ks, segs, plans, int(fs * MAX_LAG_MS / 1000), tracks)
    for k in targets:
        _debleed(k, ref_units, segs, plans[k], fs)


def _align(keys, segs, plans, max_lag, tracks) -> None:
    ref = max(keys, key=lambda k: tracks[k].stats.loudness if tracks[k].stats else -math.inf)
    offset = {ref: 0}
    for k in keys:
        if k == ref:
            continue
        n = len(segs[0][ref])
        acc = 0.0
        ea = eb = 0.0
        for s in segs:
            a, b = s[ref].astype(np.float64), s[k].astype(np.float64)
            A, B = np.fft.rfft(a, 2 * n), np.fft.rfft(b, 2 * n)
            acc = acc + A * np.conj(B)
            ea += float(np.dot(a, a))
            eb += float(np.dot(b, b))
        if ea <= 0 or eb <= 0:
            continue
        c = np.fft.irfft(acc) / math.sqrt(ea * eb)  # c[l] = sum a[n+l] b[n]
        lags = np.r_[np.arange(0, max_lag + 1), np.arange(-max_lag, 0)]
        vals = np.r_[c[: max_lag + 1], c[-max_lag:]]
        i = int(np.argmax(np.abs(vals)))
        if abs(vals[i]) < 0.3:
            continue
        offset[k] = -int(lags[i])  # >0: k arrives later than ref
        plans[k].invert = bool(vals[i] < 0)
    latest = max(offset.values())
    for k, d in offset.items():
        plans[k].delay = latest - d


def _wiener(x: np.ndarray, y: np.ndarray, fs: float) -> np.ndarray:
    """FIR h with y ~ h * x, kept only where x and y are coherent."""
    _, sxy = signal.csd(x, y, fs, nperseg=BLEED_NFFT)
    _, sxx = signal.welch(x, fs, nperseg=BLEED_NFFT)
    _, syy = signal.welch(y, fs, nperseg=BLEED_NFFT)
    h_f = sxy / np.maximum(sxx, 1e-20)
    coh = np.abs(sxy) ** 2 / np.maximum(sxx * syy, 1e-30)
    h_f = h_f * np.clip((coh - 0.1) / 0.2, 0, 1)
    h = np.fft.irfft(h_f, BLEED_NFFT)  # scipy csd = conj(X)*Y, so Y = H X gives H = Pxy / Pxx
    h[3 * BLEED_NFFT // 4:] = 0  # drop wrapped (acausal) taps
    taper = np.ones(3 * BLEED_NFFT // 4)
    taper[-256:] = np.hanning(512)[256:]
    h[: len(taper)] *= taper
    return h


def _debleed(k, ref_units, segs, plan, fs) -> None:
    y = [s[k].astype(np.float64) for s in segs]
    for role, rkeys in ref_units.items():
        x = [sum(s[r].astype(np.float64) for r in rkeys) for s in segs]
        if not any(np.any(v) for v in x):
            continue
        # Out-of-sample stability check: if the singer moved between excerpts, a static
        # FIR would add comb-filtering instead of removing bleed, so skip it.
        if len(y) >= 4:
            half = len(y) // 2
            h_cv = _wiener(np.concatenate(x[:half]), np.concatenate(y[:half]), fs)
            val_mic = sum(float(np.dot(v, v)) for v in y[half:])
            val_after = sum(float(np.dot(yi - signal.oaconvolve(xi, h_cv)[: len(xi)],
                                         yi - signal.oaconvolve(xi, h_cv)[: len(xi)]))
                            for xi, yi in zip(x[half:], y[half:]))
            if val_mic <= 0 or val_after >= val_mic:
                continue
        xc, yc = np.concatenate(x), np.concatenate(y)
        h = _wiener(xc, yc, fs)
        est = [signal.oaconvolve(xi, h)[: len(xi)] for xi in x]
        mic = sum(float(np.dot(v, v)) for v in y)
        bleed = sum(float(np.dot(v, v)) for v in est)
        after_y = [yi - ei for yi, ei in zip(y, est)]
        if mic <= 0 or bleed <= 0 or sum(float(np.dot(v, v)) for v in after_y) >= mic:
            continue
        # while the singer sings the bleed is masked, so judge it by its own level,
        # not by how much the whole mic signal drops
        level = 10 * math.log10(bleed / mic)
        if level >= BLEED_MIN_DB:
            plan.debleed.append({"source": role, "refs": list(rkeys), "fir": h, "level_db": round(level, 1)})
            y = after_y

