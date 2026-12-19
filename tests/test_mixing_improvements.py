"""Tests for improved instrument/voice classification, vocal separation EQ, bass foundation, and DSP fixes."""
import numpy as np
import pytest
import soundfile as sf

from synth import FS
from x32automix import dsp, probe
from x32automix.engine import MixSettings, Project, Track, TrackStats, analyze, plan, render
from x32automix.roles import ROLES, guess_role, voice_eq_for
from x32automix.sources import discover


def test_yin_pitch_avoids_female_octave_halving():
    t = np.arange(int(FS * 0.06)) / FS
    # Female voice at 410 Hz with strong harmonics and slight sub-harmonic modulation
    w = (sum(np.sin(2 * np.pi * 410.0 * k * t) / k for k in range(1, 7))
         * (1.0 + 0.08 * np.sin(2 * np.pi * 205.0 * t)))
    h, f0 = probe._harmonicity(w, FS)
    assert h > 0.75
    assert abs(f0 - 410.0) / 410.0 < 0.03


def test_auto_voices_with_sub_bleed(tmp_path):
    t = np.arange(FS * 12) / FS
    sub_bleed = 0.08 * np.sin(2 * np.pi * 55.0 * t)
    phrase = (np.sin(2 * np.pi * t / 2.5) > -0.2).astype(float)
    male = 0.25 * sum(np.sin(2 * np.pi * 155.0 * k * t) / k for k in range(1, 8)) * phrase + sub_bleed
    female = 0.25 * sum(np.sin(2 * np.pi * 390.0 * k * t) / k for k in range(1, 8)) * phrase + sub_bleed
    sf.write(tmp_path / "m_vox.wav", male, FS)
    sf.write(tmp_path / "f_vox.wav", female, FS)
    proj = Project(discover([tmp_path]))
    analyze(proj, auto_roles=False)
    for tr in proj.tracks:
        tr.role = "lead_vocal"
    probe.auto_voices(proj)
    by_name = {tr.name: tr for tr in proj.tracks}
    assert by_name["m_vox"].voice == "male" and by_name["m_vox"].voice_conf >= probe.VOICE_LOW_CONF
    assert by_name["f_vox"].voice == "female" and by_name["f_vox"].voice_conf >= probe.VOICE_LOW_CONF


def test_guess_voice_overlap_uses_formant_cues():
    # 245 Hz is in the 210-300 Hz overlap zone
    v_male, c_male = probe.guess_voice(245.0, centroid=620.0, low_ratio=0.28)
    v_fem, c_fem = probe.guess_voice(270.0, centroid=880.0, low_ratio=0.08)
    assert v_male == "male" and c_male >= probe.VOICE_LOW_CONF
    assert v_fem == "female" and c_fem >= probe.VOICE_LOW_CONF


def test_symmetric_stereo_pairing_and_mono_electric_guitar():
    # Ch 1-2 strongly correlated (0.9), Ch 2-3 weakly correlated (0.6): only 1-2 should pair, leaving 3 mono
    f_keys = probe.Features(500, 0.01, 0.3, 0.65, 0.04, 0.0, 0.05, 16.0, 0.95, 0.45)
    f_egtr = probe.Features(1200, 0.0, 0.15, 0.70, 0.14, 0.01, 0.12, 14.5, 0.9, 0.55)
    f_cym = probe.Features(8500, 0.0, 0.02, 0.18, 0.35, 0.45, 1.2, 21.0, 0.7, 0.2)
    feats = {"1": f_keys, "2": f_keys, "3": f_egtr, "4": f_cym}
    corr = {("1", "2"): 0.9, ("2", "3"): 0.6}
    lufs = {"1": -20.0, "2": -20.0, "3": -20.0, "4": -22.0}
    got = probe.classify(feats, corr, lufs)
    assert got["1"][0] == "keys" and got["2"][0] == "keys"
    assert got["3"][0] == "electric_guitar"
    assert got["4"][0] == "cymbal"


def test_voice_tailored_eq_separates_male_and_female():
    proj = Project.__new__(Project)
    m = Track("male_lead", 0, 0, "lead_vocal", voice="male")
    f = Track("female_lead", 0, 1, "lead_vocal", voice="female")
    for tr in (m, f):
        tr.stats = TrackStats(loud_db=-12.0, noise_db=-50.0)
    proj.tracks = [m, f]
    proj.analyzed = True
    pl = plan(proj, auto_fix=False)
    pm, pf = pl[m.key], pl[f.key]
    assert pm.hpf_hz < pf.hpf_hz  # male 85 Hz vs female 115 Hz
    m_pres = [b.freq for b in pm.eq if b.kind == "peak" and b.gain_db > 0][0]
    f_pres = [b.freq for b in pf.eq if b.kind == "peak" and b.gain_db > 0][0]
    assert m_pres < f_pres  # complementary presence pockets (2.8 kHz vs 3.6 kHz)
    assert voice_eq_for("backing_vocal", "female") is not None


def test_bass_foundation_and_backing_vocal_targets():
    assert ROLES["bass"].target_lu == -1.0
    assert any(b.kind == "lowshelf" and b.gain_db >= 3.0 for b in ROLES["bass"].eq)
    assert ROLES["backing_vocal"].target_lu == -3.5
    assert ROLES["lead_vocal"].spread > 0  # multiple lead singers separate slightly
    # Keyword false-positive fixes
    assert guess_role("SB") == "other"
    assert guess_role("FL") == "other"
    assert guess_role("Snare B") == "snare_bottom"


def test_instrument_duck_curve_ducks_on_vocals_and_recovers():
    from x32automix import leveling

    # 3s silence (intro), 4s singing, 3s silence (outro) at 10 Hz frame rate
    vp = np.concatenate([np.full(30, 1e-8), np.full(40, 0.1), np.full(30, 1e-8)])
    curve, info = leveling.instrument_duck_curve(vp, depth_db=2.5)
    assert info["min_db"] <= -2.0
    assert float(np.mean(curve[:20])) > -0.2  # intro stays full
    assert float(np.mean(curve[40:60])) < -2.0  # singing ducks ~-2.5 dB
    assert float(np.mean(curve[80:])) > -0.2  # outro recovers


def test_render_auto_detects_voice_and_ducks_harmonic_instruments(tmp_path):
    t = np.arange(FS * 12) / FS
    phrase = ((t >= 3.0) & (t <= 8.0)).astype(float)
    vox = 0.25 * sum(np.sin(2 * np.pi * 390.0 * k * t) / k for k in range(1, 7)) * phrase
    keys = 0.2 * (np.sin(2 * np.pi * 330 * t) + np.sin(2 * np.pi * 495 * t))
    bass = 0.3 * np.sin(2 * np.pi * 65 * t)
    sf.write(tmp_path / "vox.wav", vox, FS)
    sf.write(tmp_path / "keys.wav", keys, FS)
    sf.write(tmp_path / "bass.wav", bass, FS)
    proj = Project(discover([tmp_path]))
    analyze(proj, auto_roles=False)
    for tr in proj.tracks:
        tr.role = {"vox": "lead_vocal", "keys": "keys", "bass": "bass"}[tr.name]
    assert next(tr for tr in proj.tracks if tr.name == "vox").voice is None
    rep = render(proj, MixSettings(reverb=False), tmp_path / "out.wav")
    assert next(tr for tr in proj.tracks if tr.name == "vox").voice == "female"
    assert rep["auto_level"]["instrument_duck"]["min_db"] <= -2.0


def test_expander_smooth_and_block_invariant():
    rng = np.random.default_rng(7)
    n = FS * 2
    x = np.concatenate([
        0.5 * np.sin(2 * np.pi * 440 * np.arange(n // 2) / FS),
        0.02 * rng.standard_normal(n // 2),
    ])
    e1 = dsp.Expander(FS, threshold_db=-18.0, ratio=2.5, range_db=-10.0)
    y_full = e1(x)
    e2 = dsp.Expander(FS, threshold_db=-18.0, ratio=2.5, range_db=-10.0)
    y_blk = np.concatenate([e2(x[i:i + 1024]) for i in range(0, n, 1024)])
    assert np.allclose(y_full, y_blk, atol=1e-9)
    # Loud half stays near unity, quiet half is attenuated toward -10 dB
    assert np.std(y_full[FS // 4:FS // 2]) > 0.9 * np.std(x[FS // 4:FS // 2])
    assert np.std(y_full[FS + FS // 2:]) < 0.5 * np.std(x[FS + FS // 2:])


def test_gate_hysteresis_block_invariant():
    t = np.arange(FS) / FS
    env = 0.05 + 0.35 * (np.sin(2 * np.pi * 3 * t) > 0).astype(float)
    x = env * np.sin(2 * np.pi * 150 * t)
    g1 = dsp.Gate(FS, threshold_db=-16.0, hysteresis_db=3.0, hold_ms=50.0)
    y1 = g1(x)
    g2 = dsp.Gate(FS, threshold_db=-16.0, hysteresis_db=3.0, hold_ms=50.0)
    y2 = np.concatenate([g2(x[i:i + 777]) for i in range(0, len(x), 777)])
    assert np.allclose(y1, y2, atol=1e-9)


def test_moving_singer_bleed_skipped_by_cv(tmp_path):
    rng = np.random.default_rng(11)
    n = FS * 40
    dr = np.zeros(n)
    for s in range(0, n - FS // 4, FS // 4):
        m = FS // 5
        t = np.arange(m) / FS
        dr[s:s + m] += 0.6 * np.sin(2 * np.pi * 60 * t) * np.exp(-t * 20)
    # Singer moves halfway through: bleed flips polarity in the second half
    half = n // 2
    leak = np.concatenate([0.3 * dr[:half], -0.3 * dr[half:]])
    vox = 0.1 * rng.standard_normal(n) + leak
    sf.write(tmp_path / "drums.wav", dr, FS)
    sf.write(tmp_path / "vox.wav", vox, FS)
    proj = Project(discover([tmp_path]))
    analyze(proj, auto_roles=False)
    proj.tracks[0].role, proj.tracks[1].role = "drums", "lead_vocal"
    pl = plan(proj)
    probe.refine(proj, pl)
    assert pl["1:0"].debleed == []  # CV catches the time-varying transfer function


def test_nan_samples_sanitized_on_read(tmp_path):
    t = np.arange(FS * 2) / FS
    x = (0.3 * np.sin(2 * np.pi * 440 * t)).astype(np.float32)
    x[100] = np.nan
    x[200] = np.inf
    sf.write(tmp_path / "nan_vox.wav", x, FS, subtype="FLOAT")
    proj = Project(discover([tmp_path]))
    analyze(proj, auto_roles=False)
    proj.tracks[0].role = "lead_vocal"
    assert np.isfinite(proj.tracks[0].stats.loudness)
    rep = render(proj, MixSettings(reverb=False), tmp_path / "out.wav")
    assert np.isfinite(rep["result_lufs"])


def test_deesser_reduces_sibilance_keeps_vowel_and_is_block_invariant():
    t = np.arange(FS * 2) / FS
    # 1s vowel (300 Hz) + 1s sharp sibilance (7 kHz)
    vowel = 0.25 * np.sin(2 * np.pi * 300 * t[:FS])
    sib = 0.25 * np.sin(2 * np.pi * 7000 * t[FS:])
    x = np.concatenate([vowel, sib])
    d1 = dsp.DeEsser(FS, max_cut_db=5.0)
    y_full = d1(x)
    d2 = dsp.DeEsser(FS, max_cut_db=5.0)
    y_blk = np.concatenate([d2(x[i:i + 997]) for i in range(0, len(x), 997)])
    assert np.allclose(y_full, y_blk, atol=1e-9)
    # Vowel stays untouched (~0 dB change); sibilance is attenuated noticeably (> 2.5 dB)
    v_ratio = np.std(y_full[FS // 4:FS]) / np.std(vowel[FS // 4:])
    s_ratio = np.std(y_full[FS + FS // 4:]) / np.std(sib[FS // 4:])
    assert v_ratio > 0.95
    assert 20 * np.log10(s_ratio) < -2.5


def test_adaptive_vocal_eq_differs_per_singer_and_staggers_presence():
    from x32automix.engine import THIRD_OCT, adaptive_vocal_plan

    f = THIRD_OCT
    # Singer A: dark, muddy baritone (f0=145 Hz, excess 250 Hz, lacking 2-4 kHz)
    d_dark = np.full(len(f), -30.0)
    d_dark[(f >= 180) & (f <= 360)] = -24.0   # +6 dB above body -> muddy
    d_dark[(f >= 2000) & (f <= 4200)] = -40.0  # -10 dB below body -> muffled
    d_dark[(f >= 5000) & (f <= 7500)] = -44.0
    st_dark = TrackStats(band_freqs=f.tolist(), band_db=d_dark.tolist())

    # Singer B: bright, harsh soprano (f0=380 Hz, thin 250 Hz, excess 3 kHz & 6 kHz)
    d_bright = np.full(len(f), -30.0)
    d_bright[(f >= 180) & (f <= 360)] = -38.0   # thin
    d_bright[(f >= 2000) & (f <= 4200)] = -28.0  # already bright (+2 dB above body)
    d_bright[(f >= 5000) & (f <= 7500)] = -33.0  # harsh (-3 vs -10 target)
    st_bright = TrackStats(band_freqs=f.tolist(), band_db=d_bright.tolist())

    hpf_a, eq_a = adaptive_vocal_plan(st_dark, "lead_vocal", "male", 145.0, slot_idx=0, n_slots=2)
    hpf_b, eq_b = adaptive_vocal_plan(st_bright, "lead_vocal", "female", 380.0, slot_idx=1, n_slots=2)

    assert hpf_a < 95.0 and hpf_b > 130.0  # individual f0-based HPF
    # Dark singer gets mud cut & strong presence boost
    assert any(180 <= b.freq <= 360 and b.gain_db < -2.0 for b in eq_a)
    assert any(2000 <= b.freq <= 4200 and b.gain_db > 2.5 for b in eq_a)
    # Bright singer gets harshness cut & no presence boost (trimmed instead)
    assert any(5000 <= b.freq <= 7500 and b.gain_db < -1.5 for b in eq_b)
    assert not any(2000 <= b.freq <= 4200 and b.gain_db > 0 for b in eq_b)


def test_vocal_plan_stacks_two_stage_comp_and_deesser():
    proj = Project.__new__(Project)
    v = Track("lead", 0, 0, "lead_vocal", voice="male")
    v.stats = TrackStats(loud_db=-12.0, noise_db=-50.0)
    b = Track("bass", 0, 1, "bass")
    b.stats = TrackStats(loud_db=-14.0, noise_db=-55.0)
    proj.tracks = [v, b]
    proj.analyzed = True
    pl = plan(proj, auto_fix=True)
    pv, pb = pl[v.key], pl[b.key]
    assert pv.comp_thr_db is not None and pv.comp2_thr_db is not None
    assert pv.comp_attack_ms < pv.comp2_attack_ms  # fast peak catcher + slower leveler
    assert pv.deess_db is not None and pv.deess_db > 0
    assert pb.comp2_thr_db is None and pb.deess_db is None  # instruments keep single comp


def test_subset_mixing_adapts_eq_balance_and_ducking_to_selection(tmp_path):
    t = np.arange(FS * 10) / FS
    phrase = ((t >= 2.0) & (t <= 7.0)).astype(float)
    vox = 0.25 * sum(np.sin(2 * np.pi * 380.0 * k * t) / k for k in range(1, 6)) * phrase
    bgv = 0.20 * sum(np.sin(2 * np.pi * 260.0 * k * t) / k for k in range(1, 6)) * phrase
    keys = 0.2 * (np.sin(2 * np.pi * 330 * t) + np.sin(2 * np.pi * 495 * t))
    bass = 0.3 * np.sin(2 * np.pi * 65 * t)
    for name, sig in (("vox", vox), ("bgv", bgv), ("keys", keys), ("bass", bass)):
        sf.write(tmp_path / f"{name}.wav", sig, FS)
    proj = Project(discover([tmp_path]))
    analyze(proj, auto_roles=False)
    by_name = {tr.name: tr for tr in proj.tracks}
    by_name["vox"].role = "lead_vocal"
    by_name["bgv"].role = "backing_vocal"
    by_name["keys"].role = "keys"
    by_name["bass"].role = "bass"

    # 1) Instrumental-only (MR): keys + bass -> vocal pocket cut at 2800 Hz is removed
    inst_keys = [by_name["keys"].key, by_name["bass"].key]
    pl_inst = plan(proj, auto_fix=False, include_keys=inst_keys)
    assert set(pl_inst) == set(inst_keys)
    assert not any(b.freq == 2800 and b.gain_db < 0 for b in pl_inst[by_name["keys"].key].eq)
    rep_inst = render(proj, MixSettings(reverb=False, include_keys=inst_keys), tmp_path / "mr.wav")
    assert rep_inst["subset_mode"] == "instrumental"

    # 2) Intimate duet (vocal + keys only): gentler -1.2 dB vocal pocket & gentler ducking
    duet_keys = [by_name["vox"].key, by_name["keys"].key]
    pl_duet = plan(proj, auto_fix=False, include_keys=duet_keys)
    assert any(b.freq == 2800 and b.gain_db == -1.2 for b in pl_duet[by_name["keys"].key].eq)
    rep_duet = render(proj, MixSettings(reverb=False, include_keys=duet_keys), tmp_path / "duet.wav")
    assert rep_duet["subset_mode"] == "intimate_duet"

    # 3) Vocal-only (a cappella): lead + backing vocals
    vox_keys = [by_name["vox"].key, by_name["bgv"].key]
    rep_vox = render(proj, MixSettings(reverb=False, include_keys=vox_keys), tmp_path / "vox.wav")
    assert rep_vox["subset_mode"] == "vocal_only"


def test_focus_tracks_boost_fader_and_clarity_on_any_export(tmp_path):
    t = np.arange(FS * 8) / FS
    vox = 0.25 * sum(np.sin(2 * np.pi * 360.0 * k * t) / k for k in range(1, 6))
    keys = 0.2 * (np.sin(2 * np.pi * 330 * t) + np.sin(2 * np.pi * 495 * t))
    bass = 0.3 * np.sin(2 * np.pi * 65 * t)
    for name, sig in (("vox", vox), ("keys", keys), ("bass", bass)):
        sf.write(tmp_path / f"{name}.wav", sig, FS)
    proj = Project(discover([tmp_path]))
    analyze(proj, auto_roles=False)
    by_name = {tr.name: tr for tr in proj.tracks}
    by_name["vox"].role = "lead_vocal"
    by_name["keys"].role = "keys"
    by_name["bass"].role = "bass"

    # Full mix (no include_keys) with keys marked as focused (+3.5 dB)
    fk = [by_name["keys"].key]
    pl = plan(proj, auto_fix=False, focus_keys=fk)
    keys_eq = pl[by_name["keys"].key].eq
    assert not any(b.freq == 2800 and b.gain_db < 0 for b in keys_eq)
    assert any(b.freq == 3000 and b.gain_db > 0 for b in keys_eq)

    rep_base = render(proj, MixSettings(reverb=False), tmp_path / "base.wav")
    rep_foc = render(proj, MixSettings(reverb=False, focus_keys=fk, focus_boost_db=3.5), tmp_path / "foc.wav")
    f_base = {tr["name"]: tr["fader_db"] for tr in rep_base["tracks"]}
    f_foc = {tr["name"]: tr["fader_db"] for tr in rep_foc["tracks"]}
    assert f_foc["keys"] - f_base["keys"] > 2.5
    assert rep_foc["focus_tracks"] == ["keys"]
    assert rep_foc["focus_boost_db"] == 3.5



