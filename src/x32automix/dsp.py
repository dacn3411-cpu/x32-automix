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


class ReleaseHold:
    """y[n] = max(x[n], a * y[n-1]) for a non-negative control signal.

    Peak hold with exponential release: after any peak, however short, the
    output decays from that peak at the release time constant. Vectorised in the
    log domain: log y[n] = n*log(a) + cummax(log x[k] - k*log(a)).
    """

    CHUNK = 4096  # keeps k*log(a) far from float overflow even for tiny release times

    def __init__(self, fs: float, release_ms: float, init: float = 0.0):
        self.la = math.log(one_pole_coef(fs, release_ms))
        self.prev = float(init)

    def __call__(self, x: np.ndarray) -> np.ndarray:
        out = np.empty(len(x))
        for s in range(0, len(x), self.CHUNK):
            c = np.maximum(x[s:s + self.CHUNK], 0.0)
            k = np.arange(len(c))
            with np.errstate(divide="ignore"):
                m = np.maximum.accumulate(np.log(c) - k * self.la)
                m = np.maximum(m, math.log(self.prev) + self.la if self.prev > 0 else -np.inf)
            y = np.exp(m + k * self.la)
            out[s:s + len(c)] = y
            self.prev = float(y[-1])
        return out


class AttackRelease:
    """Asymmetric smoother for a non-negative control signal.

    Rises follow a one-pole attack; falls decay from the reached peak at the
    release time (ReleaseHold), so short transients keep their full release.
    """

    def __init__(self, fs: float, attack_ms: float, release_ms: float, init: float = 0.0):
        self.att = OnePole(fs, attack_ms, init)
        self.rel = ReleaseHold(fs, release_ms, init)

    def __call__(self, x: np.ndarray) -> np.ndarray:
        return self.rel(self.att(x))


# ---------------------------------------------------------------- dynamics

class Compressor:
    """Feed-forward RMS compressor with soft knee (mono, or linked stereo)."""

    def __init__(self, fs, threshold_db, ratio, attack_ms=10.0, release_ms=120.0,
                 knee_db=6.0, makeup_db=0.0, rms_ms=5.0):
        self.thr = threshold_db
        self.ratio = max(ratio, 1.0)
        self.knee = knee_db
        self.makeup = makeup_db
        self.fs, self.rms_ms = fs, rms_ms
        self.dets: list[OnePole] = []  # one RMS detector per channel, created on first block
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
        xs = x[:, None] if x.ndim == 1 else x
        if not self.dets:
            self.dets = [OnePole(self.fs, self.rms_ms) for _ in range(xs.shape[1])]
        # stereo link: loudest channel's RMS (not the RMS of per-sample maxima)
        p = np.max([d(xs[:, c] ** 2) for c, d in enumerate(self.dets)], axis=0)
        level = 10 * np.log10(np.maximum(p, EPS)) + 3.01  # RMS of a sine reads as its peak
        gr = self.smooth(self.gain_reduction_db(level))
        self.last_gr_db = gr
        g = db_to_lin(self.makeup - gr)
        return x * (g if x.ndim == 1 else g[:, None])


class Gate:
    """Gate for toms etc. Opens fast, holds briefly, closes slowly with hysteresis."""

    def __init__(self, fs, threshold_db, range_db=-25.0, attack_ms=0.5, release_ms=150.0,
                 hysteresis_db=3.0, hold_ms=60.0):
        self.thr = threshold_db
        self.close_thr = threshold_db - max(0.0, hysteresis_db)
        self.hold_n = max(0, int(round(fs * hold_ms / 1000.0)))
        self.floor = db_to_lin(range_db)
        self.det = OnePole(fs, 2.0)
        self.smooth = AttackRelease(fs, attack_ms, release_ms, init=0.0)
        self._is_open = False
        self._hold_left = 0

    def __call__(self, x: np.ndarray) -> np.ndarray:
        level = 10 * np.log10(np.maximum(self.det(x ** 2), EPS)) + 3.01
        n = len(level)
        target = np.empty(n, dtype=np.float64)
        # Fast vectorized paths when entire block is clearly above open or below close
        if self._is_open and np.all(level >= self.close_thr):
            target.fill(1.0)
            self._hold_left = self.hold_n
        elif not self._is_open and np.all(level <= self.thr):
            target.fill(0.0)
        else:
            is_open = self._is_open
            hold_left = self._hold_left
            thr, close_thr, hold_n = self.thr, self.close_thr, self.hold_n
            for i in range(n):
                lv = level[i]
                if lv > thr:
                    is_open = True
                    hold_left = hold_n
                elif is_open:
                    if lv >= close_thr:
                        hold_left = hold_n
                    elif hold_left > 0:
                        hold_left -= 1
                    else:
                        is_open = False
                target[i] = 1.0 if is_open else 0.0
            self._is_open = is_open
            self._hold_left = hold_left
        g = self.smooth(target)
        return x * (self.floor + (1 - self.floor) * g)


class Expander:
    """Soft-knee downward expander for vocal mics: gently lowers bleed without chopping quiet phrases."""

    def __init__(self, fs, threshold_db, ratio=2.5, range_db=-10.0,
                 attack_ms=4.0, release_ms=220.0, knee_db=6.0, rms_ms=8.0):
        self.thr = threshold_db
        self.ratio = max(ratio, 1.0)
        self.range_db = min(range_db, -0.1)
        self.knee = max(knee_db, 0.0)
        self.det = OnePole(fs, rms_ms)
        self.smooth = AttackRelease(fs, attack_ms, release_ms, init=0.0)

    def __call__(self, x: np.ndarray) -> np.ndarray:
        level = 10 * np.log10(np.maximum(self.det(x ** 2), EPS)) + 3.01
        under = self.thr - level
        slope = self.ratio - 1.0
        if self.knee <= 0:
            gr = np.maximum(under, 0.0) * slope
        else:
            k = self.knee / 2.0
            gr = np.where(under <= -k, 0.0,
                          np.where(under >= k, under * slope, slope * (under + k) ** 2 / (2.0 * self.knee)))
        max_att = -self.range_db
        gr = np.minimum(gr, max_att)
        # 1.0 = fully open (0 dB GR), 0.0 = fully attenuated (range_db); fast open, smooth close
        open_amt = 1.0 - gr / max_att
        open_smooth = self.smooth(open_amt)
        return x * db_to_lin((1.0 - open_smooth) * self.range_db)


class DeEsser:
    """Split-band dynamic de-esser (5-9.5 kHz sidechain, 4.5 kHz LR4 crossover).

    Detects sibilance relative to wideband vocal energy so loud vowels stay open
    while sharp S/Sh/Ch transients are smoothly attenuated without body pumping.
    """

    def __init__(self, fs: float, max_cut_db: float = 5.0, rel_thr_db: float = -10.0,
                 abs_thr_db: float = -45.0, ratio: float = 4.0, xover_hz: float = 4500.0):
        self.max_cut = max(max_cut_db, 0.0)
        self.rel_thr = rel_thr_db
        self.abs_thr = abs_thr_db
        self.slope = 1.0 - 1.0 / max(ratio, 1.0)
        hi_lim = min(9500.0, fs * 0.45)
        lo_lim = min(5000.0, hi_lim * 0.7)
        self.sc_bp = SosFilter(signal.butter(2, [lo_lim, hi_lim], "bandpass", fs=fs, output="sos"))
        xo = min(xover_hz, fs * 0.4)
        self.lp = SosFilter(np.array([biquad("lowpass", fs, xo, q=0.7071)] * 2))
        self.hp = SosFilter(np.array([biquad("highpass", fs, xo, q=0.7071)] * 2))
        self.det_s = OnePole(fs, 2.0)
        self.det_w = OnePole(fs, 10.0)
        self.smooth = AttackRelease(fs, 1.0, 45.0, init=0.0)
        self.last_gr_db = np.zeros(0)

    def __call__(self, x: np.ndarray) -> np.ndarray:
        if self.max_cut <= 0 or not len(x):
            self.last_gr_db = np.zeros(len(x))
            return x
        s = self.sc_bp(x)
        s_db = 10 * np.log10(np.maximum(self.det_s(s * s), EPS)) + 3.01
        w_db = 10 * np.log10(np.maximum(self.det_w(x * x), EPS)) + 3.01
        over = np.where(s_db > self.abs_thr, np.maximum((s_db - w_db) - self.rel_thr, 0.0), 0.0)
        gr = self.smooth(np.minimum(over * self.slope, self.max_cut))
        self.last_gr_db = gr
        lo = self.lp(x)
        hi = self.hp(x)
        return lo + hi * db_to_lin(-gr)


class TruePeak:
    """Streaming 4x-oversampled peak detector (BS.1770-4 style interpolation).

    Returns the input delayed by `H` samples together with, for every delayed
    sample i, the largest absolute value (over channels) of the interpolated
    signal in (i-1, i]. The delay gives the FIR the future samples it needs.
    """

    OS = 4

    def __init__(self, channels: int = 2, taps_per_phase: int = 12):
        self.h = signal.firwin(self.OS * taps_per_phase + 1, 1.0 / self.OS) * self.OS
        self.D = (len(self.h) - 1) // 2
        self.H = self.D // self.OS + 1
        self.hist = np.zeros((2 * self.H, channels))

    def __call__(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        n = len(x)
        xe = np.concatenate([self.hist, x])
        self.hist = xe[-2 * self.H:]
        if n == 0:
            return x, np.zeros(0)
        up = np.abs(signal.upfirdn(self.h, xe, up=self.OS, axis=0))
        idx = self.OS * (self.H + np.arange(n)) + self.D
        tp = np.max([up[idx - s] for s in range(self.OS)], axis=0)
        return xe[self.H:self.H + n], np.max(tp, axis=1)

    def flush(self) -> np.ndarray:
        """Peaks of the last H samples still held back."""
        return self(np.zeros((self.H, self.hist.shape[1])))[1]


class LookaheadLimiter:
    """Brick-wall stereo limiter with look-ahead on the 4x true peak.

    Output is delayed by `delay` samples. For input sample i the required
    reduction r[i] (dB) comes from its true (inter-sample) peak;
    h[k] = max(r[k .. k+L-1]) (forward max), a[i] = mean(h[i-L+1 .. i]).
    Every h in that mean covers i, so a[i] >= r[i] and gain changes ramp over
    L samples (no clicks). A peak-hold release sits on top. A final clip
    catches float rounding only.
    """

    def __init__(self, fs, ceiling_db=-1.0, lookahead_ms=5.0, release_ms=80.0, channels=2):
        self.ceiling_db = ceiling_db
        self.ceiling = float(db_to_lin(ceiling_db))
        self.L = max(int(fs * lookahead_ms / 1000), 2)
        self.tp = TruePeak(channels)
        self.delay = self.L + self.tp.H
        self.rel = ReleaseHold(fs, release_ms)
        self.last_gr_db = np.zeros(0)
        self.r_hist = np.zeros(2 * self.L)
        self.x_hist = np.zeros((self.L, channels))
        self.channels = channels

    def __call__(self, x: np.ndarray) -> np.ndarray:
        n = len(x)
        if n == 0:
            return x
        L = self.L
        x, peak = self.tp(x)
        r = np.maximum(0.0, lin_to_db(peak) - self.ceiling_db)
        r_all = np.concatenate([self.r_hist, r])  # index 0 == stream pos t0-2L
        hc = maximum_filter1d(r_all, size=L, mode="nearest")
        h = hc[L // 2: L // 2 + L + n]  # h[k] = max r_all[k .. k+L-1], k = 0..L+n-1
        c = np.concatenate([[0.0], np.cumsum(h)])
        i = np.arange(L, L + n)  # output sample indices in r_all coordinates
        a = (c[i + 1] - c[i - L + 1]) / L
        gr = self.rel(a)
        self.last_gr_db = gr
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
    lp = signal.sosfilt(signal.butter(2, min(3000, fs * 0.4), fs=fs, output="sos"), ir, axis=0)
    mix = np.clip(t / seconds * 2, 0, 1)[:, None]
    ir = (1 - mix) * ir + mix * lp
    band = [200, min(9000, fs * 0.45)]
    ir = signal.sosfilt(signal.butter(2, band, btype="band", fs=fs, output="sos"), ir, axis=0)
    pre = int(fs * predelay_ms / 1000)
    ir = np.concatenate([np.zeros((pre, 2)), ir])
    ir /= np.sqrt(np.sum(ir ** 2) / 2)  # unit energy per channel
    return ir


class StreamFIR:
    """Mono FIR filter applied block by block (overlap-add, tail carried)."""

    def __init__(self, h: np.ndarray):
        self.h = np.asarray(h, dtype=np.float64)
        self.tail = np.zeros(len(self.h) - 1)

    def __call__(self, x: np.ndarray) -> np.ndarray:
        n = len(x)
        acc = np.zeros(n + len(self.tail))
        if np.any(x):
            acc += signal.oaconvolve(x, self.h)
        acc[: len(self.tail)] += self.tail
        self.tail = acc[n:].copy()
        return acc[:n]


class DelayLine:
    """Integer-sample delay with carried state."""

    def __init__(self, d: int):
        self.buf = np.zeros(max(int(d), 0))

    def __call__(self, x: np.ndarray) -> np.ndarray:
        if not len(self.buf):
            return x
        xx = np.concatenate([self.buf, x])
        self.buf = xx[len(x):]
        return xx[: len(x)]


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
    if x.ndim == 2 and x.shape[1] == 1:
        x = x[:, 0]
    m = LoudnessMeter(fs, 1 if x.ndim == 1 else x.shape[1])
    m.add(x)
    return m.integrated()


def pan_gains(pan: float) -> tuple[float, float]:
    """Constant-power (-3 dB centre) pan law."""
    pan = min(max(pan, -1.0), 1.0)
    theta = (pan + 1) * math.pi / 4
    return math.cos(theta), math.sin(theta)
