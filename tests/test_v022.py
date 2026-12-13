"""v0.2.2: electronic drums, automatic leveling, reference matching."""
import shutil
import subprocess
import sys
import types

import numpy as np
import pytest
import soundfile as sf
from scipy import signal

from synth import FS
from test_autofix import _drums, _voice, _write
from x32automix import dsp, leveling, probe, reference
from x32automix.engine import MixSettings, Project, Strip, analyze, plan, render
from x32automix.reference import ReferenceError
from x32automix.sources import discover


def _proj(d, roles, **tracks):
    p = Project(discover([_write(d, **tracks)]))
    analyze(p, auto_roles=False)
    names = list(tracks)
    for t in p.tracks:  # files are discovered alphabetically: match roles to track names, not order
        t.role = roles[names.index(t.name)] if t.name in names else roles[0]
    return p


# ------------------------------------------------------------------ electronic drums

def test_edrum_skips_drum_alignment_and_tom_gate(tmp_path):
    rng = np.random.default_rng(1)
    n = FS * 30
    k_in = _drums(n, rng)
    k_out = -np.concatenate([np.zeros(40), k_in[:-40]]) * 0.7
    tom = _drums(n, rng)
    proj = _proj(tmp_path / "e", ["kick", "kick", "tom"], kick_in=k_in, kick_out=k_out, tom=tom)
    acoustic = plan(proj)
    probe.refine(proj, acoustic)
    assert acoustic["0:0"].delay == 40 and acoustic["1:0"].invert
    assert acoustic["2:0"].gate_thr_db is not None
    electronic = plan(proj, edrum=True)
    probe.refine(proj, electronic, edrum=True)
    assert all(p.delay == 0 and not p.invert for p in electronic.values())
    assert electronic["2:0"].gate_thr_db is None
    # EQ / compressor / level are still planned for drum tracks
    assert electronic["0:0"].comp_thr_db is not None and electronic["0:0"].hpf_hz


def test_edrum_channels_serve_as_bleed_reference_for_vocal(tmp_path):
    rng = np.random.default_rng(2)
    n = FS * 40
    kick, snare = _drums(n, rng), np.roll(_drums(n, rng), FS // 8)
    v = _voice(n)
    path = signal.butter(2, 2000, fs=FS, output="sos")
    leak = 0.3 * np.concatenate([np.zeros(300), signal.sosfilt(path, kick + snare)[:-300]])
    proj = _proj(tmp_path / "v", ["kick", "snare", "lead_vocal"], kick=kick, snare=snare, vox=v + leak)
    a = plan(proj)
    probe.refine(proj, a)
    assert a["2:0"].debleed == []  # single drum roles are not references for acoustic kits
    b = plan(proj, edrum=True)
    probe.refine(proj, b, edrum=True)
    db = b["2:0"].debleed
    assert db and sorted(db[0]["refs"]) == ["0:0", "1:0"] and db[0]["source"] == "drums"


# ------------------------------------------------------------------ leveling

def test_vocal_ride_lifts_a_buried_voice_and_ignores_steady_balance():
    n = 1200  # 2 minutes
    vocal = np.full(n, 1e-3)
    band = np.full(n, 1e-3)
    band[600:] *= 10 ** 1.2  # loud second half (+12 dB)
    curve, info = leveling.vocal_ride_curve(vocal, band)
    assert curve[700:1100].mean() > curve[100:500].mean() + 3
    assert info["max_db"] <= leveling.VOCAL_MAX_BOOST_DB + 1e-6 and info["min_db"] >= -leveling.VOCAL_MAX_CUT_DB - 1e-6
    steady, info2 = leveling.vocal_ride_curve(vocal * 1.0, np.full(n, 1e-3))
    assert np.max(np.abs(steady)) < 0.2
    # a cappella (band silent): do not ride the voice down because the band is "missing"
    c, _ = leveling.vocal_ride_curve(vocal, np.full(n, 1e-9))
    assert np.max(np.abs(c)) < 0.2


def test_master_leveler_pulls_sections_together_partially():
    p = np.full(1200, 1e-3)
    p[600:] *= 10 ** 1.0  # +10 dB section
    curve, info = leveling.master_level_curve(p, strength=0.5, max_db=4.0)
    assert curve[:300].mean() > 1.0 and curve[900:].mean() < -1.0  # quiet part up, loud part down
    assert abs(curve).max() <= 4.0 + 1e-6
    assert np.allclose(leveling.master_level_curve(np.full(1200, 1e-3))[0], 0, atol=0.05)


def test_sample_gain_interpolates_between_frame_centres():
    curve = np.array([0.0, 6.0])
    g = leveling.sample_gain(curve, 0, 3 * 4800, 4800)
    assert g[0] == pytest.approx(1.0) and g[2 * 4800] == pytest.approx(10 ** (6 / 20), rel=1e-3)


def _riding_project(tmp_path, n=FS * 30):
    t = np.arange(n) / FS
    voc = 0.3 * np.sin(2 * np.pi * 300 * t) * (0.8 + 0.2 * np.sin(2 * np.pi * 1.7 * t))
    rng = np.random.default_rng(5)
    gtr = 0.02 * signal.sosfilt(signal.butter(2, [200, 3000], "bandpass", fs=FS, output="sos"),
                                rng.standard_normal(n))
    gtr[n // 2:] *= 10 ** (14 / 20)  # the band gets 14 dB louder in the second half
    return _proj(tmp_path / "r", ["lead_vocal", "electric_guitar"], vox=voc, gtr=gtr)


def _stem_halves_db(stems_dir, name_part):
    f = next(p for p in sorted(stems_dir.glob("*.wav")) if name_part in p.name)
    x = sf.read(f)[0]
    h = len(x) // 2
    r = lambda y: 10 * np.log10(np.mean(y ** 2) + 1e-12)  # noqa: E731
    return r(x[h + FS:]) - r(x[: h - FS])


def test_render_rides_the_vocal_in_the_loud_section(tmp_path):
    on = tmp_path / "on" / "m.wav"
    off = tmp_path / "off" / "m.wav"
    for out in (on, off):
        out.parent.mkdir()
    rep = render(_riding_project(tmp_path / "a"), MixSettings(export_stems=True, reverb=False, auto_level=True), on)
    render(_riding_project(tmp_path / "b"), MixSettings(export_stems=True, reverb=False, auto_level=False), off)
    d_on = _stem_halves_db(on.parent / "m_stems", "vox")
    d_off = _stem_halves_db(off.parent / "m_stems", "vox")
    assert d_on > d_off + 3.0
    assert rep["auto_level"]["vocal_ride"]["vox"]["max_db"] >= 1.5
    assert "master" in rep["auto_level"]


# ------------------------------------------------------------------ reference

def _pink(n, seed=0):
    x = np.random.default_rng(seed).standard_normal(n)
    X = np.fft.rfft(x)
    f = np.fft.rfftfreq(n, 1 / FS)
    X[1:] /= np.sqrt(f[1:])
    X[0] = 0
    y = np.fft.irfft(X, n)
    return y / np.max(np.abs(y)) * 0.5


def _bands(x):
    acc = reference.SpectrumAccumulator(FS)
    for i in range(0, len(x) - 65536, 65536):
        acc.add(x[i:i + 65536])
    return acc.bands_db()


def test_spectrum_of_pink_noise_is_flat_in_third_octaves():
    b = _bands(_pink(FS * 20))
    sel = (reference.BAND_FREQS > 80) & (reference.BAND_FREQS < 12000)
    # pink noise has constant energy per octave -> -3 dB/oct per Hz -> falls ~ -1 dB per 1/3 octave step in PSD
    slope = np.polyfit(np.log2(reference.BAND_FREQS[sel]), b[sel], 1)[0]
    assert slope == pytest.approx(-3.0, abs=0.6)


def test_eq_fit_follows_the_target_curve():
    f = reference.BAND_FREQS
    target = np.where(f > 3000, 4.0, 0.0) + np.where(f < 100, -3.0, 0.0)
    eq = reference.fit_eq(target, FS)
    sos = reference.eq_sos(eq, FS)
    _, h = signal.sosfreqz(sos, worN=f, fs=FS)
    got = 20 * np.log10(np.abs(h))
    assert np.max(np.abs(got - target)) < 2.2
    assert got[f > 6000].mean() > 3.0 and got[(f > 300) & (f < 1500)].mean() == pytest.approx(0, abs=0.8)


def _write_ref(path, x, fs=FS):
    sf.write(path, x, fs)
    return path


def test_analyze_file_measures_loudness_width_and_mono(tmp_path):
    t = np.arange(FS * 12) / FS
    tone = 0.1 * np.sin(2 * np.pi * 997 * t)
    mono = _write_ref(tmp_path / "mono.wav", np.stack([tone, tone], axis=1))
    p = reference.analyze_file(mono)
    assert p.lufs == pytest.approx(-20.0, abs=0.3) and p.side_mid_db is None
    wide = _write_ref(tmp_path / "wide.wav", np.stack([tone, -tone * 0.5 + _pink(len(t)) * 0.05], axis=1))
    pw = reference.analyze_file(wide)
    assert pw.side_mid_db is not None and pw.side_mid_db > -6
    assert len(pw.band_db) == len(reference.BAND_FREQS) and abs(np.mean(pw.band_db[10:20])) < 6
    pw.save(tmp_path / "p.json")
    assert reference.ReferenceProfile.load(tmp_path / "p.json").lufs == pw.lufs
    with pytest.raises(ReferenceError):
        reference.analyze_file(_write_ref(tmp_path / "short.wav", tone[: FS]))


@pytest.mark.skipif(shutil.which("ffmpeg") is None, reason="needs ffmpeg to create a test m4a")
def test_compressed_formats_decode_through_av_or_ffmpeg(tmp_path):
    wav = _write_ref(tmp_path / "x.wav", np.stack([_pink(FS * 15), _pink(FS * 15, 1)], axis=1))
    m4a = tmp_path / "x.m4a"
    subprocess.run(["ffmpeg", "-v", "error", "-y", "-i", str(wav), "-c:a", "aac", "-b:a", "192k", str(m4a)], check=True)
    a, b = reference.analyze_file(wav), reference.analyze_file(m4a)
    assert b.lufs == pytest.approx(a.lufs, abs=1.0)
    assert np.max(np.abs(np.array(a.band_db[3:25]) - np.array(b.band_db[3:25]))) < 2.0


def test_plan_match_directions():
    f = reference.BAND_FREQS
    flat = np.zeros(len(f))
    bright = np.where(f > 4000, 6.0, 0.0)
    ref = reference.ReferenceProfile("r", "r", FS, 200.0, -9.0, 9.0, 4.0, -3.0, f.tolist(), bright.tolist())
    m = reference.plan_match(reference.MixMeasure(flat, -12.0, 9.0), ref, strength=1.0, fs=FS)
    top = max(m.eq, key=lambda b: b.freq)
    assert top.gain_db > 3 and top.freq >= 8000
    assert 1.5 < m.width <= 1.5 + 1e-9 or m.width > 1.4  # reference is 9 dB wider -> clipped at +50 %
    assert m.target_lufs == -9.0 and m.glue_ratio > 2.5
    zero = reference.plan_match(reference.MixMeasure(flat, -12.0, 9.0), ref, strength=0.0, fs=FS)
    assert zero.eq == [] and zero.width == pytest.approx(1.0)
    loud = reference.ReferenceProfile("r", "r", FS, 200.0, -5.0, 9.0, 4.0, None, f.tolist(), flat.tolist())
    assert reference.plan_match(reference.MixMeasure(flat, None, None), loud, 0.5, fs=FS).target_lufs == -9.0
    assert reference.plan_match(reference.MixMeasure(flat, None, None), loud, 0.5, False, fs=FS).target_lufs is None


def test_render_with_reference_moves_toward_it(tmp_path):
    out0 = tmp_path / "base.wav"
    render(_riding_project(tmp_path / "a"), MixSettings(reverb=False, auto_level=False), out0)
    prof = reference.analyze_file(out0)
    f = np.array(prof.band_freqs)
    prof.band_db = (np.array(prof.band_db) + np.where(f > 3000, 6.0, 0.0)).tolist()  # same song, brighter
    prof.lufs = -11.5
    out1 = tmp_path / "ref.wav"
    rep = render(_riding_project(tmp_path / "b"),
                 MixSettings(reverb=False, auto_level=False, reference=prof, ref_strength=1.0), out1)
    a, b = reference.analyze_file(out0), reference.analyze_file(out1)
    hf = lambda p: float(np.mean(np.array(p.band_db)[f > 4000]) - np.mean(np.array(p.band_db)[(f > 300) & (f < 2000)]))  # noqa: E731
    assert hf(b) - hf(a) > 2.0
    assert b.lufs == pytest.approx(-11.5, abs=1.0)
    assert rep["reference"]["target_lufs"] == -11.5 and rep["reference"]["eq"]
    assert rep["result_peak_db"] <= -1.0 + 1e-3


# ------------------------------------------------------------------ fetching (yt-dlp mocked: no network in tests)

def _fake_ytdlp(monkeypatch, audio, calls, fail=None, duration=200, live=False):
    class FakeYDL:
        def __init__(self, opts):
            self.opts = opts

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

        def extract_info(self, url, download=True):
            calls.append((url, download))
            if fail:
                raise RuntimeError(fail)
            if download:
                from pathlib import Path
                out = Path(self.opts["outtmpl"].replace("%(ext)s", "wav"))
                sf.write(out, audio, FS)
                calls.append(("written", str(out)))
            return {"title": "Some Song", "duration": duration, "is_live": live}

    mod = types.ModuleType("yt_dlp")
    mod.YoutubeDL = FakeYDL
    monkeypatch.setitem(sys.modules, "yt_dlp", mod)


def test_youtube_link_is_fetched_analysed_and_deleted(tmp_path, monkeypatch):
    audio = np.stack([_pink(FS * 15), _pink(FS * 15, 3)], axis=1)
    calls: list = []
    _fake_ytdlp(monkeypatch, audio, calls)
    url = "https://www.youtube.com/watch?v=abc123"
    prof = reference.load_reference(url, cache=tmp_path / "cache")
    assert prof.name == "Some Song" and prof.lufs is not None
    written = next(c[1] for c in calls if c[0] == "written")
    from pathlib import Path
    assert not Path(written).exists() and not Path(written).parent.exists()  # downloaded audio is gone
    assert [f.suffix for f in (tmp_path / "cache").iterdir()] == [".json"]  # only the profile is kept
    n = len(calls)
    assert reference.load_reference(url, cache=tmp_path / "cache").name == "Some Song"
    assert len(calls) == n  # second time comes from the cache, no download


def test_fetch_failures_are_explained(tmp_path, monkeypatch):
    for bad in ("https://example.com/x.mp3", "ftp://youtube.com/x", "not a url"):
        with pytest.raises(ReferenceError):
            reference.load_reference(bad, cache=tmp_path)
    _fake_ytdlp(monkeypatch, np.zeros((10, 2)), [], fail="HTTP Error 403: Forbidden")
    with pytest.raises(ReferenceError, match="가져오지 못했습니다"):
        reference.load_reference("https://youtu.be/xyz", cache=tmp_path)
    _fake_ytdlp(monkeypatch, np.zeros((10, 2)), [], duration=3 * 3600)
    with pytest.raises(ReferenceError, match="너무 깁니다"):
        reference.load_reference("https://youtu.be/long", cache=tmp_path)
    _fake_ytdlp(monkeypatch, np.zeros((10, 2)), [], live=True)
    with pytest.raises(ReferenceError, match="라이브"):
        reference.load_reference("https://youtu.be/live", cache=tmp_path)
    monkeypatch.setitem(sys.modules, "yt_dlp", None)  # not installed
    with pytest.raises(ReferenceError, match="yt-dlp"):
        reference.load_reference("https://youtu.be/xyz", cache=tmp_path)


def test_local_file_is_a_valid_reference_source(tmp_path):
    f = _write_ref(tmp_path / "song.wav", np.stack([_pink(FS * 12), _pink(FS * 12, 2)], axis=1))
    assert reference.load_reference(str(f)).source == "song.wav"
