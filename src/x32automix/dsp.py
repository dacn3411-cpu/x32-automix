"""Streaming DSP building blocks.

Every processor works on consecutive blocks of a long signal and carries its
state between blocks, so a 2-hour, 32-track recording never has to fit in
memory. All heavy lifting is vectorised with numpy/scipy (no per-sample Python
loops).
"""
from __future__ import annotations

import math

import numpy as np
from scipy import signal
from scipy.ndimage import maximum_filter1d

EPS = 1e-12


def db_to_lin(db):
    return np.power(10.0, np.asarray(db) / 20.0)


def lin_to_db(x):
    return 20.0 * np.log10(np.maximum(np.abs(x), EPS))


# ---------------------------------------------------------------- biquads (RBJ)

def biquad(kind: str, fs: float, freq: float, gain_db: float = 0.0, q: float = 0.707) -> np.ndarray:
    """Return one second-order section [b0 b1 b2 a0 a1 a2] (normalised)."""
    freq = min(max(freq, 10.0), fs * 0.45)
    a = 10 ** (gain_db / 40.0)
    w0 = 2 * math.pi * freq / fs
    cw, sw = math.cos(w0), math.sin(w0)
    alpha = sw / (2 * q)
    if kind == "peak":
        b = [1 + alpha * a, -2 * cw, 1 - alpha * a]
        aa = [1 + alpha / a, -2 * cw, 1 - alpha / a]
    elif kind == "lowshelf":
        sa = 2 * math.sqrt(a) * alpha
        b = [a * ((a + 1) - (a - 1) * cw + sa), 2 * a * ((a - 1) - (a + 1) * cw),
             a * ((a + 1) - (a - 1) * cw - sa)]
        aa = [(a + 1) + (a - 1) * cw + sa, -2 * ((a - 1) + (a + 1) * cw),
              (a + 1) + (a - 1) * cw - sa]
    elif kind == "highshelf":
        sa = 2 * math.sqrt(a) * alpha
        b = [a * ((a + 1) + (a - 1) * cw + sa), -2 * a * ((a - 1) + (a + 1) * cw),
             a * ((a + 1) + (a - 1) * cw - sa)]
        aa = [(a + 1) - (a - 1) * cw + sa, 2 * ((a - 1) - (a + 1) * cw),
              (a + 1) - (a - 1) * cw - sa]
    elif kind == "highpass":
        b = [(1 + cw) / 2, -(1 + cw), (1 + cw) / 2]
        aa = [1 + alpha, -2 * cw, 1 - alpha]
    elif kind == "lowpass":
        b = [(1 - cw) / 2, 1 - cw, (1 - cw) / 2]
        aa = [1 + alpha, -2 * cw, 1 - alpha]
    else:
        raise ValueError(kind)
    b = np.array(b) / aa[0]
    aa = np.array(aa) / aa[0]
    return np.concatenate([b, aa])


class SosFilter:
    """Cascade of biquads with state carried across blocks (any channel count)."""

    def __init__(self, sos: np.ndarray, channels: int = 1):
        self.sos = np.atleast_2d(np.asarray(sos, dtype=np.float64))
        self.channels = channels
        self.zi = np.zeros((self.sos.shape[0], 2) + ((channels,) if channels > 1 else ()))

    def __call__(self, x: np.ndarray) -> np.ndarray:
        if self.sos.shape[0] == 0:
            return x
        y, self.zi = signal.sosfilt(self.sos, x, axis=0, zi=self.zi)
        return y


def one_pole_coef(fs: float, ms: float) -> float:
    return math.exp(-1.0 / (max(ms, 0.01) * 1e-3 * fs))


class OnePole:
    """y[n] = (1-a) x[n] + a y[n-1] with carried state."""

    def __init__(self, fs: float, ms: float, init: float = 0.0):
        self.a = one_pole_coef(fs, ms)
        self.zi = np.array([init * self.a])

    def __call__(self, x: np.ndarray) -> np.ndarray:
        y, self.zi = signal.lfilter([1 - self.a], [1, -self.a], x, zi=self.zi)
        return y


class AttackRelease:
    """Asymmetric smoother for a control signal.

    Rising values follow the attack time, falling values the release time.
    Implemented as max(lp_attack(x), lp_release(x)): on a rise the fast filter
    wins, on a fall the slow one does. It is a close, fully vectorised stand-in
    for the classic per-sample branching smoother.
    """

    def __init__(self, fs: float, attack_ms: float, release_ms: float, init: float = 0.0):
        self.att = OnePole(fs, attack_ms, init)
        self.rel = OnePole(fs, release_ms, init)

    def __call__(self, x: np.ndarray) -> np.ndarray:
        return np.maximum(self.att(x), self.rel(x))


# ---------------------------------------------------------------- dynamics

class Compressor:
    """Feed-forward RMS compressor with soft knee (mono, or linked stereo)."""

    def __init__(self, fs, threshold_db, ratio, attack_ms=10.0, release_ms=120.0,
                 knee_db=6.0, makeup_db=0.0, rms_ms=5.0):
        self.thr = threshold_db
        self.ratio = max(ratio, 1.0)
        self.knee = knee_db
        self.makeup = makeup_db
        self.det = OnePole(fs, rms_ms)
        self.smooth = AttackRelease(fs, attack_ms, release_ms)
        self.last_gr_db = np.zeros(0)

    def gain_reduction_db(self, level_db: np.ndarray) -> np.ndarray:
        over = level_db - self.thr
        slope = 1.0 - 1.0 / self.ratio
        k = self.knee / 2.0
        if self.knee <= 0:
            return np.maximum(over, 0.0) * slope
        gr = np.where(over <= -k, 0.0,
                      np.where(over >= k, over * slope, slope * (over + k) ** 2 / (2 * self.knee)))
        return gr

    def __call__(self, x: np.ndarray) -> np.ndarray:
        power = x ** 2 if x.ndim == 1 else np.max(x ** 2, axis=1)
        p = self.det(power)
        level = 10 * np.log10(np.maximum(p, EPS)) + 3.01  # RMS of a sine reads as its peak
        gr = self.smooth(self.gain_reduction_db(level))
        self.last_gr_db = gr
        g = db_to_lin(self.makeup - gr)
        return x * (g if x.ndim == 1 else g[:, None])


class Gate:
    """Expander/gate for toms etc. Opens fast, closes slowly."""

    def __init__(self, fs, threshold_db, range_db=-25.0, attack_ms=0.5, release_ms=150.0):
        self.thr = threshold_db
        self.floor = db_to_lin(range_db)
        self.det = OnePole(fs, 2.0)
        self.smooth = AttackRelease(fs, attack_ms, release_ms, init=0.0)

    def __call__(self, x: np.ndarray) -> np.ndarray:
        level = 10 * np.log10(np.maximum(self.det(x ** 2), EPS)) + 3.01
        target = (level > self.thr).astype(np.float64)
        g = self.smooth(target)
        return x * (self.floor + (1 - self.floor) * g)


class LookaheadLimiter:
    """Brick-wall stereo limiter with look-ahead. Output is delayed by `delay` samples.

    For input sample i the required reduction r[i] (dB) is computed;
    h[k] = max(r[k .. k+L-1]) (forward max), a[i] = mean(h[i-L+1 .. i]).
    Every h in that mean covers i, so a[i] >= r[i]: the ceiling is never
    exceeded and gain changes ramp over L samples (no clicks). A release
    smoother is layered on top. A final clip catches float rounding only.
    """

    def __init__(self, fs, ceiling_db=-1.0, lookahead_ms=5.0, release_ms=80.0, channels=2):
        self.ceiling_db = ceiling_db
        self.ceiling = float(db_to_lin(ceiling_db))
        self.L = max(int(fs * lookahead_ms / 1000), 2)
        self.delay = self.L
        self.rel = OnePole(fs, release_ms)
        self.r_hist = np.zeros(2 * self.L)
        self.x_hist = np.zeros((self.L, channels))
        self.channels = channels

    def __call__(self, x: np.ndarray) -> np.ndarray:
        n = len(x)
        if n == 0:
            return x
        L = self.L
        peak = np.max(np.abs(x), axis=1)
        r = np.maximum(0.0, lin_to_db(peak) - self.ceiling_db)
        r_all = np.concatenate([self.r_hist, r])  # index 0 == stream pos t0-2L
        hc = maximum_filter1d(r_all, size=L, mode="nearest")
        h = hc[L // 2: L // 2 + L + n]  # h[k] = max r_all[k .. k+L-1], k = 0..L+n-1
        c = np.concatenate([[0.0], np.cumsum(h)])
        i = np.arange(L, L + n)  # output sample indices in r_all coordinates
        a = (c[i + 1] - c[i - L + 1]) / L
        gr = np.maximum(a, self.rel(a))
        x_all = np.concatenate([self.x_hist, x])
        y = x_all[:n] * db_to_lin(-gr)[:, None]
        self.x_hist = x_all[n:]
        self.r_hist = r_all[-2 * L:]
        return np.clip(y, -self.ceiling, self.ceiling)

    def flush(self) -> np.ndarray:
        return self(np.zeros((self.delay, self.channels)))


# ---------------------------------------------------------------- reverb

def make_reverb_ir(fs: float, seconds: float = 1.8, predelay_ms: float = 20.0, seed: int = 7) -> np.ndarray:
    """Synthetic stereo plate-like IR: decorrelated decaying noise, darker tail."""
    rng = np.random.default_rng(seed)
    n = int(fs * seconds)
    t = np.arange(n) / fs
    env = np.exp(-6.91 * t / seconds)  # -60 dB at `seconds`
    ir = rng.standard_normal((n, 2)) * env[:, None]
    # progressively darker: blend with a low-passed copy as time goes on
    lp = signal.sosfilt(signal.butter(2, 3000, fs=fs, output="sos"), ir, axis=0)
    mix = np.clip(t / seconds * 2, 0, 1)[:, None]
    ir = (1 - mix) * ir + mix * lp
    ir = signal.sosfilt(signal.butter(2, [200, 9000], btype="band", fs=fs, output="sos"), ir, axis=0)
    pre = int(fs * predelay_ms / 1000)
    ir = np.concatenate([np.zeros((pre, 2)), ir])
    ir /= np.sqrt(np.sum(ir ** 2) / 2)  # unit energy per channel
    return ir


class ConvolutionReverb:
    """Overlap-add FFT convolution of a mono send into a stereo return."""

    def __init__(self, ir: np.ndarray):
        self.ir = ir
        self.tail = np.zeros((len(ir) - 1, 2))

    def __call__(self, x: np.ndarray) -> np.ndarray:
        n = len(x)
        k1 = len(self.tail)
        acc = np.zeros((n + k1, 2))
        if np.any(x):
            acc += signal.fftconvolve(x[:, None], self.ir, axes=0)
        acc[:k1] += self.tail
        self.tail = acc[n:].copy()
        return acc[:n]


# ---------------------------------------------------------------- loudness (ITU-R BS.1770-4)

def k_weighting_sos(fs: float) -> np.ndarray:
    """K-weighting pre-filter (high shelf + RLB high-pass) for any sample rate."""
    # Stage 1: high shelf (coefficients derived as in pyloudnorm / libebur128)
    f0, g, q = 1681.974450955533, 3.999843853973347, 0.7071752369554196
    k = math.tan(math.pi * f0 / fs)
    vh = 10 ** (g / 20)
    vb = vh ** 0.4996667741545416
    a0 = 1 + k / q + k * k
    b = [(vh + vb * k / q + k * k) / a0, 2 * (k * k - vh) / a0, (vh - vb * k / q + k * k) / a0]
    a = [1, 2 * (k * k - 1) / a0, (1 - k / q + k * k) / a0]
    s1 = np.array(b + a)
    # Stage 2: high-pass
    f0, q = 38.13547087602444, 0.5003270373238773
    k = math.tan(math.pi * f0 / fs)
    a0 = 1 + k / q + k * k
    s2 = np.array([1, -2, 1, 1, 2 * (k * k - 1) / a0, (1 - k / q + k * k) / a0])
    return np.vstack([s1, s2])


class LoudnessMeter:
    """Streaming integrated loudness (gated) for mono or stereo input."""

    def __init__(self, fs: float, channels: int = 1):
        self.fs = fs
        self.kw = SosFilter(k_weighting_sos(fs), channels)
        self.seg = int(round(fs * 0.1))  # 100 ms
        self.buf = np.zeros(0)
        self.segments: list[float] = []  # mean-square per 100 ms, summed over channels

    def add(self, x: np.ndarray) -> None:
        y = self.kw(x)
        p = y ** 2 if y.ndim == 1 else np.sum(y ** 2, axis=1)
        p = np.concatenate([self.buf, p])
        m = len(p) // self.seg
        if m:
            self.segments.extend(p[: m * self.seg].reshape(m, self.seg).mean(axis=1).tolist())
        self.buf = p[m * self.seg:]

    def block_powers(self) -> np.ndarray:
        s = np.asarray(self.segments)
        if len(s) < 4:
            return np.array([np.mean(s)]) if len(s) else np.zeros(0)
        return np.convolve(s, np.ones(4) / 4, mode="valid")  # 400 ms, 75 % overlap

    def integrated(self) -> float:
        z = self.block_powers()
        if len(z) == 0:
            return -math.inf
        l = -0.691 + 10 * np.log10(np.maximum(z, EPS))
        z = z[l > -70]
        if len(z) == 0:
            return -math.inf
        rel = -0.691 + 10 * math.log10(np.mean(z)) - 10
        l = -0.691 + 10 * np.log10(z)
        z = z[l > rel]
        if len(z) == 0:
            return -math.inf
        return -0.691 + 10 * math.log10(np.mean(z))


def integrated_loudness(x: np.ndarray, fs: float) -> float:
    m = LoudnessMeter(fs, 1 if x.ndim == 1 else x.shape[1])
    m.add(x)
    return m.integrated()


def pan_gains(pan: float) -> tuple[float, float]:
    """Constant-power (-3 dB centre) pan law."""
    pan = min(max(pan, -1.0), 1.0)
    theta = (pan + 1) * math.pi / 4
    return math.cos(theta), math.sin(theta)
