"""Automatic role guessing, mic alignment, vocal expander and bleed removal."""
import numpy as np
import pytest
import soundfile as sf
from scipy import signal

from synth import FS
from x32automix import probe
from x32automix.engine import MixSettings, Project, Strip, analyze, plan, render
from x32automix.sources import discover

# Features of a real 32-ch worship recording (X-Live, 2026-12-13), measured with the
# same definitions as probe.measure, with the roles agreed by ear (Gemini listened
# to every channel) and by spectrogram reading.
#  ch: (centroid, sub, low, mid, pres, air, onset_rate, crest_db, active_frac, harmonicity, lufs)
REAL = {
    1: (690, .0, .169, .797, .031, .002, .0, 17.5, 1.0, .82, -42.5),
    2: (675, .001, .141, .827, .03, .002, .0, 17.3, 1.0, .84, -40.2),
    3: (403, .016, .313, .669, .002, .0, .01, 17.9, 1.0, .88, -56.7),
    4: (721, .006, .202, .731, .048, .01, .09, 20.3, .99, .49, -40.6),
    5: (108, .235, .757, .008, .0, .0, .46, 15.6, .93, .62, -39.5),
    7: (826, .612, .177, .099, .063, .048, 2.36, 21.9, .57, .86, -40.9),
    8: (662, .608, .206, .115, .032, .038, 2.12, 20.9, .67, .83, -40.4),
    9: (411, .007, .412, .568, .013, .0, .04, 17.6, 1.0, .44, -37.7),
    10: (394, .008, .405, .579, .008, .0, .05, 16.7, 1.0, .47, -37.1),
    11: (597, .0, .019, .95, .03, .0, .01, 15.7, .93, .95, -52.0),
    12: (547, .0, .019, .955, .025, .0, .01, 15.0, .93, .95, -53.3),
    13: (487, .011, .385, .583, .02, .001, .01, 20.1, 1.0, .83, -49.5),
    14: (529, .01, .371, .594, .023, .002, .02, 18.1, 1.0, .82, -49.6),
    15: (299, .106, .571, .317, .006, .0, .02, 16.4, 1.0, .84, -57.8),
    17: (914, .0, .004, .966, .029, .0, .71, 17.1, .81, .96, -36.0),
    18: (913, .0, .003, .945, .051, .001, .76, 19.3, .8, .95, -40.9),
    19: (786, .001, .171, .737, .09, .001, .21, 18.9, .97, .91, -44.4),
    20: (564, .002, .245, .734, .018, .001, .77, 19.5, .81, .92, -36.1),
    21: (756, .011, .145, .805, .037, .002, .04, 18.2, 1.0, .83, -56.1),
    24: (644, .006, .291, .674, .026, .003, .23, 20.0, .96, .91, -50.6),
    31: (575, .005, .316, .645, .032, .002, .56, 19.3, .86, .91, -38.7),
}
PAIRS = {(1, 2): .71, (7, 8): .92, (9, 10): .58, (11, 12): .86, (13, 14): .76, (2, 3): .05, (17, 18): .01}
AGREED = {1: "backing_vocal", 2: "backing_vocal", 3: "room", 4: "acoustic_guitar", 5: "bass",
          7: "drums", 8: "drums", 9: "keys", 10: "keys", 11: "synth", 12: "synth", 13: "room", 14: "room",
          15: "room", 21: "room"}  # ch 21: low-level vocal mic full of bleed; room level is the safe choice
VOCALS = {17, 18, 19, 20, 24, 31}


def test_rules_on_labelled_real_recording():
    feats = {str(c): probe.Features(*v[:10]) for c, v in REAL.items()}
    corr = {(str(a), str(b)): r for (a, b), r in PAIRS.items()}
    lufs = {str(c): v[10] for c, v in REAL.items()}
    got = probe.classify(feats, corr, lufs)
    for c, role in AGREED.items():
        assert got[str(c)][0] == role, (c, got[str(c)])
    for c in VOCALS:
        assert got[str(c)][0] in ("lead_vocal", "backing_vocal"), (c, got[str(c)])
    assert got["17"][0] == "lead_vocal"  # loudest vocal
    assert all(0 < got[k][1] <= 1 for k in got)


def _write(d, **tracks):
    d.mkdir(parents=True, exist_ok=True)
    for name, x in tracks.items():
        sf.write(d / f"{name}.wav", x, FS)
    return d


def _drums(n, rng):
    x = np.zeros(n)
    for s in range(0, n - FS // 4, FS // 4):  # 4 hits / s: kick-like thump + noise burst
        m = FS // 5
        t = np.arange(m) / FS
        x[s:s + m] += 0.6 * np.sin(2 * np.pi * 55 * t) * np.exp(-t * 25) + 0.2 * rng.standard_normal(m) * np.exp(-t * 60)
    return x


def _voice(n):
    t = np.arange(n) / FS
    f0 = 210 * (1 + 0.01 * np.sin(2 * np.pi * 5 * t))
    ph = 2 * np.pi * np.cumsum(f0) / FS
    phrase = (np.sin(2 * np.pi * t / 3) > -0.2).astype(float)
    phrase = np.convolve(phrase, np.ones(1200) / 1200, mode="same")
    return 0.2 * sum(np.sin(k * ph) / k for k in range(1, 15)) * phrase


def _vocal_channel(n):
    """Voice as it arrives on a console vocal channel (150 Hz HPF)."""
    return signal.sosfilt(signal.butter(2, 150, "highpass", fs=FS, output="sos"), _voice(n))


def test_measure_and_auto_roles_on_synthetic_band(tmp_path):
    rng = np.random.default_rng(0)
    n = FS * 40
    t = np.arange(n) / FS
    dr = _drums(n, rng)
    bass = 0.4 * np.tanh(2 * np.sin(2 * np.pi * 55 * t))
    d = _write(tmp_path / "band", **{"01": dr, "02": dr * 0.95 + 0.01 * rng.standard_normal(n),
                                      "03": bass, "04": _vocal_channel(n)})
    # one stereo file per pair is not what X-Live gives: build a 4-ch X-Live-like stream instead
    x = np.stack([sf.read(d / f"{k}.wav")[0] for k in ("01", "02", "03", "04")], axis=1)
    sess = tmp_path / "ABCD0001"
    sess.mkdir()
    sf.write(sess / "00000001.WAV", x, FS, subtype="PCM_32")
    proj = Project(discover([sess]))
    analyze(proj)
    roles = [t.role for t in proj.tracks]
    assert roles[0] == roles[1] == "drums"
    assert roles[2] == "bass"
    assert roles[3] == "lead_vocal"
    assert all(t.role_conf is not None for t in proj.tracks)


def test_kick_in_out_alignment_and_polarity(tmp_path):
    rng = np.random.default_rng(1)
    n = FS * 40
    k_in = _drums(n, rng)
    k_out = -np.concatenate([np.zeros(40), k_in[:-40]]) * 0.7  # 0.8 ms later, flipped
    d = _write(tmp_path / "k", kick_in=k_in, kick_out=k_out)
    proj = Project(discover([d]))
    analyze(proj, auto_roles=False)
    for tr in proj.tracks:
        tr.role = "kick"
    plans = plan(proj)
    probe.refine(proj, plans)
    p_in, p_out = plans["0:0"], plans["1:0"]
    assert p_in.delay == 40 and not p_in.invert
    assert p_out.delay == 0 and p_out.invert
    # aligned sum is coherent again
    a = Strip(p_in, FS)(k_in[: FS * 2])
    b = Strip(p_out, FS)(k_out[: FS * 2])
    assert np.sum((a + b) ** 2) > 2.5 * np.sum(a ** 2)


def test_drum_bleed_is_removed_from_vocal_mic(tmp_path):
    rng = np.random.default_rng(2)
    n = FS * 40
    dr = _drums(n, rng)
    v = _voice(n)
    path = signal.butter(2, 2000, fs=FS, output="sos")
    leak = 0.3 * np.concatenate([np.zeros(300), signal.sosfilt(path, dr)[:-300]])  # 6 ms away, darker
    mic = v + leak
    d = _write(tmp_path / "b", drumsL=dr, vox=mic)
    proj = Project(discover([d]))
    analyze(proj, auto_roles=False)
    proj.tracks[0].role, proj.tracks[1].role = "drums", "lead_vocal"
    plans = plan(proj)
    probe.refine(proj, plans)
    db = plans["1:0"].debleed
    assert db and db[0]["source"] == "drums" and -15 < db[0]["level_db"] < -8  # leak is ~11.5 dB under the voice
    # streaming application removes most of the leak
    from x32automix import dsp
    fir = dsp.StreamFIR(db[0]["fir"])
    seg = slice(FS * 10, FS * 14)
    fir(dr[: FS * 10])  # stream state up to the segment
    cleaned = mic[seg] - fir(dr[seg])
    resid = cleaned - v[seg]
    assert 10 * np.log10(np.sum(leak[seg] ** 2) / np.sum(resid ** 2)) > 10


def test_expander_only_on_vocals_and_switchable(tmp_path):
    rng = np.random.default_rng(3)
    n = FS * 20
    bleed = 0.003 * rng.standard_normal(n)
    d = _write(tmp_path / "e", vox=_voice(n) + bleed, gtr=_voice(n) * 0.5 + bleed)
    proj = Project(discover([d]))
    analyze(proj, auto_roles=False)
    proj.tracks[0].role, proj.tracks[1].role = "lead_vocal", "electric_guitar"
    p = plan(proj)
    assert p["0:0"].exp_thr_db is not None and p["1:0"].exp_thr_db is None
    proj.tracks[0].auto_fix = False
    assert plan(proj)["0:0"].exp_thr_db is None
    proj.tracks[0].auto_fix = True
    assert plan(proj, auto_fix=False)["0:0"].exp_thr_db is None


def test_render_reports_autofix_and_template_keeps_switch(tmp_path):
    rng = np.random.default_rng(4)
    n = FS * 30
    dr = _drums(n, rng)
    mic = _voice(n) + 0.3 * np.concatenate([np.zeros(200), dr[:-200]])
    d = _write(tmp_path / "r", drums=dr, vox=mic)
    proj = Project(discover([d]))
    analyze(proj, auto_roles=False)
    proj.tracks[0].role, proj.tracks[1].role = "drums", "lead_vocal"
    rep = render(proj, MixSettings(duration_s=10.0), tmp_path / "m.wav")
    vox = next(t for t in rep["tracks"] if t["name"] == "vox")
    assert vox["debleed"] and vox["expander_threshold_db"] is not None
    assert "블리드 제거" in (tmp_path / "m.report.txt").read_text(encoding="utf-8")
    proj.tracks[1].auto_fix = False
    tpl = proj.to_template()
    proj2 = Project(discover([d]))
    proj2.apply_template(tpl)
    assert proj2.tracks[1].auto_fix is False
    rep2 = render(proj, MixSettings(duration_s=10.0, auto_fix=True), tmp_path / "m2.wav")
    assert next(t for t in rep2["tracks"] if t["name"] == "vox")["debleed"] == []


def test_low_end_is_mono_and_vocal_pocket_on_instruments(tmp_path):
    from x32automix.roles import ROLES
    t = np.arange(FS * 8) / FS
    d = _write(tmp_path / "m", bass=0.3 * np.sin(2 * np.pi * 50 * t), vox=_voice(len(t)))
    proj = Project(discover([d]))
    analyze(proj, auto_roles=False)
    proj.tracks[0].role, proj.tracks[0].pan = "bass", -1.0  # hard left on purpose
    proj.tracks[1].role = "lead_vocal"
    render(proj, MixSettings(reverb=False), tmp_path / "o.wav")
    y, _ = sf.read(tmp_path / "o.wav")
    lo = signal.sosfilt(signal.butter(4, 80, fs=FS, output="sos"), y, axis=0)[FS * 2:]
    assert np.sum(lo[:, 1] ** 2) > 0.8 * np.sum(lo[:, 0] ** 2)  # 50 Hz ends up in both speakers
    for r in ("keys", "synth", "strings", "acoustic_guitar", "electric_guitar"):
        assert any(b.freq == 2800 and b.gain_db < 0 for b in ROLES[r].eq), r
