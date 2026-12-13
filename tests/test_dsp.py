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
