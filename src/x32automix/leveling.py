"""Automatic leveling: gain curves computed offline from short-frame power measurements.

Two things, both gentle and slow so they follow sections (verse / chorus /
speech after music) and never pump:

* vocal ride: keeps each lead voice at its usual distance above the band.
  The long-term vocal-to-band ratio is taken as the intended balance; where a
  section pulls it away (loud chorus buries the singer, quiet verse makes the
  singer stick out) the voice is nudged back, within a few dB.
* master leveler: evens out long-term loudness differences between sections of
  the whole mix (e.g. a quiet song after a loud one), partially.

All curves are per 100 ms frame in dB and are applied with interpolation.
"""
from __future__ import annotations

import numpy as np
from scipy.ndimage import uniform_filter1d

HOP_S = 0.1
VOCAL_MAX_BOOST_DB = 5.0
VOCAL_MAX_CUT_DB = 6.0
DEADBAND_DB = 1.0


def _db(p: np.ndarray) -> np.ndarray:
    return 10 * np.log10(np.maximum(p, 1e-14))


def _fill(curve: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """Interpolate across invalid frames, holding the nearest value at both ends (0 if none valid)."""
    if not valid.any():
        return np.zeros_like(curve)
    idx = np.arange(len(curve))
    return np.interp(idx, idx[valid], curve[valid])


def vocal_ride_curve(vocal_p: np.ndarray, band_p: np.ndarray,
                     smooth_s: float = 3.0, max_boost_db: float = VOCAL_MAX_BOOST_DB,
                     max_cut_db: float = VOCAL_MAX_CUT_DB) -> tuple[np.ndarray, dict]:
    """Gain (dB per frame) for one vocal track. `vocal_p`/`band_p`: power per frame after faders."""
    n = min(len(vocal_p), len(band_p))
    info = {"target_diff_db": None, "min_db": 0.0, "max_db": 0.0}
    if n < 20:
        return np.zeros(n), info
    vp, bp = vocal_p[:n].astype(float), band_p[:n].astype(float)
    w = max(3, int(round(smooth_s / HOP_S)))
    vdb = _db(vp)
    active = vdb > np.percentile(vdb, 95) - 22
    # voice level while singing; band level over the same window
    num = uniform_filter1d(vp * active, w, mode="nearest")
    den = uniform_filter1d(active.astype(float), w, mode="nearest")
    band_s = uniform_filter1d(bp, w, mode="nearest")
    bdb = _db(band_s)
    valid = (den >= 0.25) & (bdb > np.percentile(_db(bp), 95) - 30)
    if valid.sum() < 10:
        return np.zeros(n), info
    diff = _db(num / np.maximum(den, 1e-6)) - bdb
    target = float(np.median(diff[valid]))
    need = target - diff
    need = np.sign(need) * np.maximum(np.abs(need) - DEADBAND_DB, 0.0)
    need = np.clip(need, -max_cut_db, max_boost_db)
    curve = uniform_filter1d(_fill(need, valid), w, mode="nearest")
    info.update(target_diff_db=round(target, 1), min_db=round(float(curve.min()), 1),
                max_db=round(float(curve.max()), 1))
    return curve, info


def master_level_curve(mix_p: np.ndarray, strength: float = 0.5, max_db: float = 4.0,
                       smooth_s: float = 4.0) -> tuple[np.ndarray, dict]:
    """Gain (dB per frame) that pulls 3 s loudness part of the way toward the typical level."""
    n = len(mix_p)
    info = {"min_db": 0.0, "max_db": 0.0}
    if n < 50:
        return np.zeros(n), info
    w3 = max(3, int(round(3.0 / HOP_S)))
    st = _db(uniform_filter1d(mix_p.astype(float), w3, mode="nearest"))
    act = st > np.percentile(st, 95) - 25
    if act.sum() < 20:
        return np.zeros(n), info
    ref = float(np.median(st[act]))
    g = np.clip((ref - st) * strength, -max_db, max_db)
    g = np.where(act, g, 0.0)
    curve = uniform_filter1d(g, max(3, int(round(smooth_s / HOP_S))), mode="nearest")
    info.update(min_db=round(float(curve.min()), 1), max_db=round(float(curve.max()), 1))
    return curve, info


def instrument_duck_curve(vocal_p: np.ndarray, depth_db: float = 2.5,
                          smooth_s: float = 0.6) -> tuple[np.ndarray, dict]:
    """Gentle negative gain curve (dB) for harmonic backing instruments while vocals sing.

    Opens a clear pocket underneath the singers (-depth_db) and lets keys/guitars
    bloom back to 0 dB during intros and instrumental breaks.
    """
    n = len(vocal_p)
    info = {"min_db": 0.0, "active_pct": 0.0}
    if n < 10 or depth_db <= 0:
        return np.zeros(n), info
    vdb = _db(vocal_p.astype(float))
    top = float(np.percentile(vdb, 95))
    if top < -65.0:
        return np.zeros(n), info
    # Soft ramp from -24 dB to -12 dB below vocal 95th percentile -> 0..1 activity
    act = np.clip((vdb - (top - 24.0)) / 12.0, 0.0, 1.0)
    w = max(3, int(round(smooth_s / HOP_S)))
    curve = -depth_db * uniform_filter1d(act, w, mode="nearest")
    info.update(min_db=round(float(curve.min()), 1), active_pct=round(float(np.mean(act > 0.3) * 100), 1))
    return curve, info


def sample_gain(curve_db: np.ndarray, offset: int, n: int, hop: int) -> np.ndarray:
    """Linear gain for samples offset..offset+n-1 (frame i is centred at (i+0.5)*hop)."""
    if len(curve_db) == 0:
        return np.ones(n)
    pos = (np.arange(offset, offset + n) / hop) - 0.5
    return 10 ** (np.interp(pos, np.arange(len(curve_db)), curve_db) / 20.0)
