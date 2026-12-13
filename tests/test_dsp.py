import numpy as np
import pytest
from scipy import signal

from x32automix import dsp

FS = 48000


def _gain_at(sos, f):
    w, h = signal.sosfreqz(np.atleast_2d(sos), worN=[f], fs=FS)
    return 20 * np.log10(abs(h[0]))


@pytest.mark.parametrize("kind,g", [("peak", 6.0), ("peak", -4.0)])
def test_peak_gain_at_centre(kind, g):
    assert _gain_at(dsp.biquad(kind, FS, 1000, g, 1.0), 1000) == pytest.approx(g, abs=0.05)


def test_shelves_and_highpass():
    assert _gain_at(dsp.biquad("highshelf", FS, 5000, 6, 0.7), 18000) == pytest.approx(6, abs=0.5)
    assert _gain_at(dsp.biquad("lowshelf", FS, 100, -6, 0.7), 20) == pytest.approx(-6, abs=0.5)
    hp = dsp.biquad("highpass", FS, 100)
    assert _gain_at(hp, 25) < -20
    assert _gain_at(hp, 2000) == pytest.approx(0, abs=0.1)


def test_sos_filter_block_invariance():
    x = np.random.default_rng(0).standard_normal(20000)
    sos = np.vstack([dsp.biquad("peak", FS, 500, 5, 2), dsp.biquad("highpass", FS, 80)])
    full = signal.sosfilt(sos, x)
    f = dsp.SosFilter(sos)
    y = np.concatenate([f(x[:777]), f(x[777:12345]), f(x[12345:])])
    assert np.allclose(full, y)


def test_loudness_reference_sine():
    # BS.1770: a 997 Hz full-scale sine on one channel reads -3.01 LUFS
    t = np.arange(FS * 5) / FS
    x = np.sin(2 * np.pi * 997 * t)
    assert dsp.integrated_loudness(x, FS) == pytest.approx(-3.01, abs=0.05)
    assert dsp.integrated_loudness(x * 0.1, FS) == pytest.approx(-23.01, abs=0.05)


def test_loudness_gating_ignores_silence():
    t = np.arange(FS * 4) / FS
    x = np.concatenate([0.1 * np.sin(2 * np.pi * 997 * t), np.zeros(FS * 20)])
    assert dsp.integrated_loudness(x, FS) == pytest.approx(-23.01, abs=0.2)


def test_compressor_static_curve():
    t = np.arange(FS * 2) / FS
    x = 0.5 * np.sin(2 * np.pi * 1000 * t)  # -6 dBFS peak
    c = dsp.Compressor(FS, threshold_db=-18, ratio=4, attack_ms=5, release_ms=50, knee_db=0)
    y = c(x)
    out_peak = 20 * np.log10(np.max(np.abs(y[FS:])))
    # 12 dB over threshold at 4:1 -> 3 dB over -> -15 dBFS
    assert out_peak == pytest.approx(-15, abs=0.6)


def test_limiter_ceiling_and_block_invariance():
    rng = np.random.default_rng(3)
    x = rng.standard_normal((50000, 2)) * 0.5
    x[20000] = [3.0, -2.5]  # big spike
    outs = []
    for bs in (50000, 4096, 1000):
        lim = dsp.LookaheadLimiter(FS, ceiling_db=-1.0)
        y = np.concatenate([lim(x[i:i + bs]) for i in range(0, len(x), bs)] + [lim.flush()])
        outs.append(y[lim.delay:lim.delay + len(x)])
    assert np.allclose(outs[0], outs[1]) and np.allclose(outs[0], outs[2])
    y = outs[0]
    assert np.max(np.abs(y)) <= 10 ** (-1 / 20) + 1e-9


def test_limiter_is_mostly_transparent_below_ceiling():
    x = np.random.default_rng(1).standard_normal((30000, 2)) * 0.05
    lim = dsp.LookaheadLimiter(FS, -1.0)
    y = np.concatenate([lim(x), lim.flush()])[lim.delay:lim.delay + len(x)]
    assert np.allclose(x, y)


def test_reverb_streaming_equals_full_convolution():
    ir = dsp.make_reverb_ir(FS, seconds=0.3)
    x = np.random.default_rng(2).standard_normal(30000)
    full = signal.fftconvolve(x[:, None], ir, axes=0)[: len(x)]
    r = dsp.ConvolutionReverb(ir)
    y = np.concatenate([r(x[i:i + 3000]) for i in range(0, len(x), 3000)])
    assert np.allclose(full, y, atol=1e-9)


def test_pan_law():
    l, r = dsp.pan_gains(0)
    assert l == pytest.approx(r) == pytest.approx(np.sqrt(0.5))
    assert dsp.pan_gains(-1) == pytest.approx((1, 0), abs=1e-12)


def _branching_smoother(x, fs, att_ms, rel_ms):
    """Reference: one-pole attack, then peak hold with exponential release (per sample)."""
    aa, ar = dsp.one_pole_coef(fs, att_ms), dsp.one_pole_coef(fs, rel_ms)
    s, y, out = 0.0, 0.0, []
    for v in x:
        s = aa * s + (1 - aa) * v
        y = max(s, ar * y)
        out.append(y)
    return np.array(out)


def test_attack_release_keeps_release_after_short_pulse():
    x = np.zeros(int(0.2 * FS))
    x[: int(0.01 * FS)] = 1.0  # 10 ms pulse into a tom-like gate smoother
    sm = dsp.AttackRelease(FS, 0.5, 150.0)
    y = np.concatenate([sm(x[i:i + 777]) for i in range(0, len(x), 777)])
    assert np.allclose(y, _branching_smoother(x, FS, 0.5, 150.0), atol=1e-9)
    # 2 ms after the pulse ends the gain must still be ~open (old code: 0.064)
    assert y[int(0.012 * FS)] > 0.95


def test_gate_holds_tom_tail():
    n = int(0.3 * FS)
    t = np.arange(n) / FS
    x = 0.5 * np.sin(2 * np.pi * 110 * t) * (t < 0.01)
    x += 0.5 * np.sin(2 * np.pi * 110 * t) * np.exp(-(t - 0.01) / 0.05) * (t >= 0.01) * 0.1
    g = dsp.Gate(FS, threshold_db=-20.0, range_db=-25.0)
    y = g(x)
    ratio = np.abs(y[int(0.02 * FS):int(0.03 * FS)]).max() / np.abs(x[int(0.02 * FS):int(0.03 * FS)]).max()
    assert ratio > 0.8  # tail 10-20 ms after the hit is not chopped


def test_true_peak_limiter_keeps_intersample_peaks_under_ceiling():
    n = 48000
    t = np.arange(n) / FS
    # fs/4 sine at 45 deg phase: samples sit at 0.707 of the real peak
    x = np.stack([np.sin(2 * np.pi * FS / 4 * t + np.pi / 4)] * 2, axis=1) * 1.5
    lim = dsp.LookaheadLimiter(FS, -1.0)
    y = np.concatenate([lim(x[i:i + 5000]) for i in range(0, n, 5000)] + [lim.flush()])[lim.delay:lim.delay + n]
    tp = 20 * np.log10(np.max(np.abs(signal.resample_poly(y[2000:-2000], 8, 1, axis=0))))
    assert tp <= -0.9


def test_true_peak_detector_block_invariance():
    x = np.random.default_rng(5).standard_normal((20000, 2))
    full = dsp.TruePeak(2)
    a = np.concatenate([full(x)[1], full.flush()])
    blk = dsp.TruePeak(2)
    b = np.concatenate([blk(x[i:i + 1234])[1] for i in range(0, len(x), 1234)] + [blk.flush()])
    assert np.allclose(a, b)
    assert np.all(a[blk.H:blk.H + len(x)] >= np.max(np.abs(x), axis=1)[: len(x)] - 1e-9)


def test_reverb_ir_low_samplerate_and_mono_2d_loudness():
    assert dsp.make_reverb_ir(16000, seconds=0.2).shape[1] == 2
    x = np.random.default_rng(1).standard_normal((48000, 1)) * 0.1
    assert dsp.integrated_loudness(x, FS) == pytest.approx(dsp.integrated_loudness(x[:, 0], FS))


def test_stereo_link_uses_loudest_channel_rms():
    rng = np.random.default_rng(2)
    x = rng.standard_normal((FS, 2)) * 0.1  # uncorrelated L/R, same RMS
    c2 = dsp.Compressor(FS, -40, 4, knee_db=0)
    c1 = dsp.Compressor(FS, -40, 4, knee_db=0)
    c2(x)
    c1(x[:, 0])
    assert abs(np.mean(c2.last_gr_db[FS // 2:]) - np.mean(c1.last_gr_db[FS // 2:])) < 0.5
