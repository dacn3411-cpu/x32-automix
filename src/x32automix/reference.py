"""Reference matching: steer the mix toward a finished song.

The reference audio is only *measured*. Nothing of it is kept: a downloaded
file lives in a temporary folder that is deleted right after the analysis, and
only a small profile (a spectrum curve and a few numbers) is stored.

Measured from the reference and from our own premaster in the same way:

* long-term spectrum in 1/3-octave bands (loud, non-silent blocks only)
* integrated loudness (BS.1770), loudness range and peak-to-loudness ratio
* stereo width above 300 Hz (side / mid)

`plan_match` then turns the difference into a master EQ (least-squares fit of
~9 shelf/peaking filters), a side-channel gain, an optional loudness target
and a glue-compressor hint. Strength < 1 deliberately only goes part of the
way: a live band and a studio record never match exactly, and forcing it
makes the mix worse, not better.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import shutil
import subprocess
import tempfile
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Callable, Iterator
from urllib.parse import urlparse

import numpy as np
import soundfile as sf
from scipy import signal

from . import dsp
from .roles import EqBand

BAND_FREQS = np.array([25 * 2 ** (i / 3) for i in range(29)])  # 25 Hz .. 16 kHz
NFFT = 4096
BLOCK = 1 << 16
MAX_REF_S = 600.0  # analyse at most 10 minutes
MAX_DOWNLOAD_S = 20 * 60
YOUTUBE_HOSTS = ("youtube.com", "www.youtube.com", "m.youtube.com", "music.youtube.com", "youtu.be")
ProgressFn = Callable[[float, str], None]


class ReferenceError(Exception):
    """A problem the user can understand (message is shown as is)."""


# ------------------------------------------------------------------ measuring

class SpectrumAccumulator:
    """Long-term 1/3-octave spectrum from consecutive mono blocks (gated on block level)."""

    def __init__(self, fs: float):
        self.fs = fs
        self.psd: list[np.ndarray] = []
        self.pow: list[float] = []
        self.n: list[int] = []

    def add(self, x: np.ndarray) -> None:
        if len(x) < NFFT:
            return
        _, p = signal.welch(x, self.fs, nperseg=NFFT)
        self.psd.append(p)
        self.pow.append(float(np.mean(np.square(x))))
        self.n.append(len(x))

    def bands_db(self) -> np.ndarray | None:
        """Relative band levels (dB, 0 = mean of 250 Hz..4 kHz) or None when there is no usable signal."""
        if not self.psd:
            return None
        pdb = 10 * np.log10(np.maximum(np.array(self.pow), 1e-14))
        keep = pdb > np.percentile(pdb, 90) - 25
        if not keep.any():
            return None
        w = np.array(self.n, dtype=float)[keep]
        psd = np.average(np.array(self.psd)[keep], axis=0, weights=w)
        f = np.fft.rfftfreq(NFFT, 1 / self.fs)
        out = np.empty(len(BAND_FREQS))
        for i, fc in enumerate(BAND_FREQS):
            sel = (f >= fc * 2 ** (-1 / 6)) & (f < fc * 2 ** (1 / 6))
            v = float(np.mean(psd[sel])) if sel.any() else float(psd[np.argmin(np.abs(f - fc))])
            out[i] = 10 * math.log10(max(v, 1e-20))
        mid = (BAND_FREQS >= 250) & (BAND_FREQS <= 4000)
        return out - float(np.mean(out[mid]))


class WidthMeter:
    """Side/mid energy ratio (dB) above 300 Hz."""

    def __init__(self, fs: float):
        sos = np.array([dsp.biquad("highpass", fs, 300.0, q=0.7071)] * 2)
        self.hp_m, self.hp_s = dsp.SosFilter(sos), dsp.SosFilter(sos)
        self.m = self.s = 0.0

    def add(self, stereo: np.ndarray) -> None:
        if stereo.ndim != 2 or stereo.shape[1] < 2 or not len(stereo):
            return
        m = self.hp_m((stereo[:, 0] + stereo[:, 1]) / 2)
        s = self.hp_s((stereo[:, 0] - stereo[:, 1]) / 2)
        self.m += float(np.dot(m, m))
        self.s += float(np.dot(s, s))

    def ratio_db(self) -> float | None:
        if self.m <= 1e-12:
            return None
        return 10 * math.log10(max(self.s, 1e-14) / self.m)


class FrameMeter:
    """Mean power per fixed-size frame from consecutive blocks."""

    def __init__(self, hop: int):
        self.hop = hop
        self.rem = np.zeros(0)
        self.frames: list[np.ndarray] = []

    def add(self, p: np.ndarray) -> None:
        """`p` = per-sample power."""
        p = np.concatenate([self.rem, p]) if len(self.rem) else p
        m = len(p) // self.hop
        if m:
            self.frames.append(p[: m * self.hop].reshape(m, self.hop).mean(axis=1))
        self.rem = p[m * self.hop:]

    def result(self) -> np.ndarray:
        if len(self.rem) >= self.hop // 2:  # keep a meaningful partial last frame
            self.frames.append(np.array([float(np.mean(self.rem))]))
            self.rem = np.zeros(0)
        return np.concatenate(self.frames) if self.frames else np.zeros(0)


def loudness_range(frame_power: np.ndarray, hop_s: float = 0.1) -> float | None:
    """LRA-like spread (dB) of 3 s loudness, 10th..95th percentile, relative gate -20 dB."""
    n = int(round(3.0 / hop_s))
    if len(frame_power) < n * 2:
        return None
    st = np.convolve(frame_power, np.ones(n) / n, mode="valid")
    db = 10 * np.log10(np.maximum(st, 1e-14))
    db = db[db > -80]
    if len(db) < 4:
        return None
    gate = 10 * math.log10(float(np.mean(10 ** (db / 10)))) - 20
    db = db[db > gate]
    if len(db) < 4:
        return None
    return float(np.percentile(db, 95) - np.percentile(db, 10))


@dataclass
class ReferenceProfile:
    name: str
    source: str  # url or file name (display only)
    fs: int
    duration_s: float
    lufs: float | None
    plr_db: float | None  # sample peak - loudness
    lra_db: float | None
    side_mid_db: float | None  # None for mono references
    band_freqs: list[float] = field(default_factory=list)
    band_db: list[float] = field(default_factory=list)

    def to_dict(self) -> dict:
        return asdict(self)

    @staticmethod
    def from_dict(d: dict) -> "ReferenceProfile":
        return ReferenceProfile(**{k: d[k] for k in ReferenceProfile.__dataclass_fields__ if k in d})

    def save(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), ensure_ascii=False, indent=1), encoding="utf-8")

    @staticmethod
    def load(path: str | Path) -> "ReferenceProfile":
        return ReferenceProfile.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))

    def summary(self) -> str:
        bits = [self.name[:48]]
        if self.lufs is not None:
            bits.append(f"{self.lufs:.1f} LUFS")
        if self.lra_db is not None:
            bits.append(f"LRA {self.lra_db:.1f}")
        if self.side_mid_db is not None:
            bits.append(f"폭 {self.side_mid_db:+.1f} dB")
        elif self.fs:
            bits.append("모노")
        return " · ".join(bits)


# ------------------------------------------------------------------ decoding

def _iter_soundfile(path: Path) -> Iterator[tuple[np.ndarray, int]]:
    with sf.SoundFile(str(path)) as f:
        fs = f.samplerate
        for blk in f.blocks(blocksize=BLOCK, dtype="float32", always_2d=True):
            yield blk, fs


def _iter_av(path: Path) -> Iterator[tuple[np.ndarray, int]]:
    import av  # optional

    with av.open(str(path)) as c:
        st = next((s for s in c.streams if s.type == "audio"), None)
        if st is None:
            raise ReferenceError("오디오 스트림이 없는 파일입니다.")
        fs = st.rate or 44100
        res = av.AudioResampler(format="fltp", layout="stereo", rate=fs)
        buf: list[np.ndarray] = []
        n = 0
        for frame in c.decode(st):
            for fr in res.resample(frame):
                a = fr.to_ndarray().T.astype(np.float32)  # (samples, 2)
                buf.append(a)
                n += len(a)
                if n >= BLOCK:
                    yield np.concatenate(buf), fs
                    buf, n = [], 0
        for fr in res.resample(None) or []:
            buf.append(fr.to_ndarray().T.astype(np.float32))
        if buf:
            yield np.concatenate(buf), fs


def _iter_ffmpeg(path: Path) -> Iterator[tuple[np.ndarray, int]]:
    exe = shutil.which("ffmpeg")
    if not exe:
        raise FileNotFoundError("ffmpeg")
    fs = 44100
    proc = subprocess.Popen([exe, "-v", "error", "-i", str(path), "-f", "f32le", "-ac", "2", "-ar", str(fs), "-"],
                            stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    try:
        while True:
            raw = proc.stdout.read(BLOCK * 8)
            if not raw:
                break
            raw = raw[: len(raw) // 8 * 8]
            yield np.frombuffer(raw, dtype="<f4").reshape(-1, 2).copy(), fs
    finally:
        proc.kill()
        proc.wait()


def iter_audio(path: str | Path) -> Iterator[tuple[np.ndarray, int]]:
    """Decode any common audio file to float32 blocks (samples, channels>=1), trying
    libsndfile (wav/flac/ogg/mp3), then PyAV (m4a/webm/opus...), then ffmpeg on PATH."""
    path = Path(path)
    errors = []
    for fn in (_iter_soundfile, _iter_av, _iter_ffmpeg):
        gen = fn(path)
        try:
            first = next(gen)
        except StopIteration:
            return
        except Exception as e:  # noqa: BLE001
            errors.append(f"{fn.__name__[6:]}: {type(e).__name__}")
            continue
        yield first
        yield from gen
        return
    raise ReferenceError("이 오디오 파일을 읽을 수 없습니다 (WAV/FLAC/MP3 파일이면 바로 쓸 수 있습니다). "
                         f"시도: {', '.join(errors)}")


# ------------------------------------------------------------------ profile from audio

def analyze_file(path: str | Path, name: str | None = None, source: str = "",
                 progress: ProgressFn | None = None) -> ReferenceProfile:
    path = Path(path)
    prog = progress or (lambda f, m: None)
    acc: SpectrumAccumulator | None = None
    meter: dsp.LoudnessMeter | None = None
    width: WidthMeter | None = None
    frames: FrameMeter | None = None
    peak = 0.0
    fs = 0
    total = 0
    mono = True
    for blk, rate in iter_audio(path):
        if fs == 0:
            fs = rate
            acc, meter, width = SpectrumAccumulator(fs), dsp.LoudnessMeter(fs, 2), WidthMeter(fs)
            frames = FrameMeter(max(1, int(fs * 0.1)))
        st = blk if blk.shape[1] >= 2 else np.repeat(blk, 2, axis=1)
        st = st[:, :2].astype(np.float64)
        if blk.shape[1] >= 2 and float(np.max(np.abs(st[:, 0] - st[:, 1]))) > 1e-4:
            mono = False
        peak = max(peak, float(np.max(np.abs(st))) if len(st) else 0.0)
        acc.add((st[:, 0] + st[:, 1]) / 2)
        meter.add(st)
        width.add(st)
        frames.add(np.mean(st ** 2, axis=1))
        total += len(st)
        prog(min(0.95, total / (MAX_REF_S * fs)), f"레퍼런스 분석 {total / fs:,.0f}초")
        if total >= MAX_REF_S * fs:
            break
    if fs == 0 or total < fs * 5 or acc is None:
        raise ReferenceError("레퍼런스 오디오가 너무 짧거나 비어 있습니다(최소 5초).")
    bands = acc.bands_db()
    if bands is None:
        raise ReferenceError("레퍼런스에서 소리를 찾지 못했습니다.")
    lufs = meter.integrated()
    lufs = float(lufs) if np.isfinite(lufs) else None
    plr = (20 * math.log10(max(peak, 1e-9)) - lufs) if lufs is not None else None
    return ReferenceProfile(
        name=name or path.stem, source=source or path.name, fs=int(fs), duration_s=total / fs, lufs=lufs,
        plr_db=plr, lra_db=loudness_range(frames.result()),
        side_mid_db=None if mono else width.ratio_db(),
        band_freqs=BAND_FREQS.tolist(), band_db=[float(v) for v in bands])


# ------------------------------------------------------------------ fetching

def check_url(url: str) -> str:
    u = urlparse(url.strip())
    if u.scheme not in ("http", "https") or (u.hostname or "").lower() not in YOUTUBE_HOSTS:
        raise ReferenceError("유튜브 주소(youtube.com / youtu.be)만 지원합니다. 다른 곳의 곡이면 파일로 받아 "
                             "'파일로 지정'을 쓰세요.")
    return u.geturl()


def find_js_runtime() -> tuple[str, str] | None:
    """YouTube makes yt-dlp solve JavaScript challenges, which needs a JS runtime (deno/node).

    The Windows build ships deno next to the app; otherwise use one on PATH."""
    import sys

    exe = "deno.exe" if os.name == "nt" else "deno"
    roots = [Path(getattr(sys, "_MEIPASS", "")), Path(sys.executable).parent, Path(__file__).resolve().parent]
    for r in roots:
        for cand in (r / exe, r / "bin" / exe):
            if str(r) not in ("", ".") and cand.is_file():
                return "deno", str(cand)
    for name in ("deno", "node", "bun"):
        p = shutil.which(name)
        if p:
            return name, p
    return None


def yt_dlp_options(dest: Path) -> dict:
    opts = {"format": "bestaudio/best", "outtmpl": str(dest / "ref.%(ext)s"), "noplaylist": True,
            "quiet": True, "no_warnings": True, "socket_timeout": 20, "retries": 3, "noprogress": True}
    rt = find_js_runtime()
    if rt:
        opts["js_runtimes"] = {rt[0]: {"path": rt[1]}}
    return opts


def fetch_youtube(url: str, dest: Path, progress: ProgressFn | None = None) -> tuple[Path, str]:
    """Download the audio of a YouTube link into `dest` (temporary use only). Returns (file, title)."""
    url = check_url(url)
    prog = progress or (lambda f, m: None)
    try:
        import yt_dlp
    except ImportError as e:
        raise ReferenceError("유튜브 다운로드 기능(yt-dlp)이 설치되어 있지 않습니다. 곡 파일(MP3/WAV 등)을 직접 "
                             "지정해 주세요.") from e
    opts = yt_dlp_options(dest)
    try:
        prog(0.02, "유튜브 정보 확인 중…")
        with yt_dlp.YoutubeDL(opts) as y:
            info = y.extract_info(url, download=False)
            if info.get("is_live"):
                raise ReferenceError("라이브 방송은 레퍼런스로 쓸 수 없습니다.")
            dur = info.get("duration") or 0
            if dur > MAX_DOWNLOAD_S:
                raise ReferenceError(f"영상이 너무 깁니다({dur / 60:.0f}분). 20분 이하의 곡을 지정해 주세요.")
            prog(0.1, "오디오 받는 중… (분석 후 바로 삭제됩니다)")
            info = y.extract_info(url, download=True)
    except ReferenceError:
        raise
    except Exception as e:  # noqa: BLE001 - yt-dlp raises many types; all mean "could not fetch"
        msg = str(e).replace("ERROR: ", "")[:300]
        raise ReferenceError("유튜브에서 오디오를 가져오지 못했습니다. 링크를 확인하거나, 곡 파일을 직접 지정해 "
                             f"주세요.\n({msg})") from e
    files = sorted(dest.glob("ref.*"), key=lambda p: p.stat().st_size, reverse=True)
    if not files:
        raise ReferenceError("다운로드된 오디오 파일을 찾지 못했습니다.")
    return files[0], str(info.get("title") or "YouTube")


def cache_dir() -> Path:
    base = Path(os.environ.get("APPDATA") or Path.home() / ".cache") / "X32AutoMix" / "references"
    base.mkdir(parents=True, exist_ok=True)
    return base


def load_reference(source: str, progress: ProgressFn | None = None, cache: Path | None = None) -> ReferenceProfile:
    """`source` is a YouTube link or a local audio file. Profiles of links are cached (no audio kept)."""
    prog = progress or (lambda f, m: None)
    src = source.strip().strip('"')
    if Path(src).is_file():
        return analyze_file(Path(src), progress=prog)
    cache = cache if cache is not None else cache_dir()
    key = hashlib.sha1(check_url(src).encode()).hexdigest()[:16]
    cf = cache / f"{key}.json"
    if cf.is_file():
        try:
            return ReferenceProfile.load(cf)
        except Exception:  # noqa: BLE001
            pass
    tmp = Path(tempfile.mkdtemp(prefix="x32ref_"))
    try:
        f, title = fetch_youtube(src, tmp, prog)
        prof = analyze_file(f, name=title, source=src, progress=lambda a, m: prog(0.4 + 0.6 * a, m))
    finally:
        shutil.rmtree(tmp, ignore_errors=True)  # the downloaded audio never stays on disk
    try:
        cache.mkdir(parents=True, exist_ok=True)
        prof.save(cf)
    except OSError:
        pass
    return prof


# ------------------------------------------------------------------ matching

@dataclass
class MixMeasure:
    bands_db: np.ndarray
    side_mid_db: float | None
    lra_db: float | None


@dataclass
class RefMatch:
    eq: list[EqBand] = field(default_factory=list)
    width: float = 1.0
    target_lufs: float | None = None
    glue_ratio: float = 2.0
    notes: list[str] = field(default_factory=list)


EQ_LAYOUT = [("lowshelf", 60, 0.7), ("peak", 125, 0.9), ("peak", 250, 0.9), ("peak", 500, 0.9),
             ("peak", 1000, 0.9), ("peak", 2000, 0.9), ("peak", 4000, 0.9), ("peak", 8000, 0.9),
             ("highshelf", 12000, 0.7)]
MAX_EQ_DB = 6.0


def _response_db(kind: str, f0: float, q: float, gain: float, fs: float, freqs: np.ndarray) -> np.ndarray:
    sos = dsp.biquad(kind, fs, f0, gain, q)
    _, h = signal.sosfreqz(sos[None, :], worN=freqs, fs=fs)
    return 20 * np.log10(np.maximum(np.abs(h), 1e-9))


def fit_eq(target_db: np.ndarray, fs: float = 48000.0) -> list[EqBand]:
    """Least-squares fit of the layout's gains so the cascade follows `target_db` (per BAND_FREQS)."""
    A = np.stack([_response_db(k, f, q, 1.0, fs, BAND_FREQS) for k, f, q in EQ_LAYOUT], axis=1)
    lam = 0.05 * np.eye(A.shape[1])
    g = np.linalg.solve(A.T @ A + lam, A.T @ target_db)
    g = np.clip(g, -MAX_EQ_DB, MAX_EQ_DB)
    return [EqBand(k, float(f), round(float(gi), 1), float(q))
            for (k, f, q), gi in zip(EQ_LAYOUT, g) if abs(gi) >= 0.4]


def plan_match(mix: MixMeasure, ref: ReferenceProfile, strength: float = 0.6, match_loudness: bool = True,
               fs: float = 48000.0) -> RefMatch:
    out = RefMatch()
    strength = float(np.clip(strength, 0.0, 1.0))
    # --- spectrum
    if len(ref.band_db) == len(BAND_FREQS) and mix.bands_db is not None:
        diff = np.asarray(ref.band_db) - np.asarray(mix.bands_db)
        sm = np.convolve(np.pad(diff, 2, mode="edge"), np.ones(5) / 5, mode="valid")  # ~2/3 octave
        weight = np.where(BAND_FREQS < 40, 0.4, np.where(BAND_FREQS > 14000, 0.5, 1.0))
        target = np.clip(sm * weight * strength, -MAX_EQ_DB, MAX_EQ_DB)
        out.eq = fit_eq(target, fs)
        if out.eq:
            top = max(out.eq, key=lambda b: abs(b.gain_db))
            out.notes.append(f"EQ {len(out.eq)}밴드 (가장 큰 보정 {top.freq:.0f}Hz {top.gain_db:+.1f} dB)")
        else:
            out.notes.append("음색이 이미 레퍼런스와 비슷해서 EQ 보정 없음")
    # --- stereo width
    if ref.side_mid_db is not None and mix.side_mid_db is not None:
        d = ref.side_mid_db - mix.side_mid_db
        f = 10 ** (d / 20)
        f = 1 + strength * (f - 1)
        out.width = float(np.clip(f, 0.5, 1.5))
        if abs(out.width - 1) >= 0.03:
            out.notes.append(f"스테레오 폭 ×{out.width:.2f}")
    # --- loudness / dynamics
    if match_loudness and ref.lufs is not None:
        out.target_lufs = float(np.clip(ref.lufs, -16.0, -9.0))
        out.notes.append(f"음량 목표 {out.target_lufs:.1f} LUFS (레퍼런스 {ref.lufs:.1f})")
    if ref.lra_db is not None and mix.lra_db is not None and mix.lra_db - ref.lra_db > 2.0:
        out.glue_ratio = 2.0 + 1.5 * strength * float(np.clip((mix.lra_db - ref.lra_db) / 6.0, 0.0, 1.0))
        out.notes.append(f"버스 컴프 {out.glue_ratio:.1f}:1 (레퍼런스가 더 균일한 음량)")
    return out


def eq_sos(bands: list[EqBand], fs: float) -> np.ndarray:
    return np.array([dsp.biquad(b.kind, fs, b.freq, b.gain_db, b.q) for b in bands]) if bands \
        else np.zeros((0, 6))
