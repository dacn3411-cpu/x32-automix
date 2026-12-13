import json

import numpy as np
import pytest
import soundfile as sf

from synth import FS, ORDER, ROLE_OF, band, write_mono_files, write_xlive
from x32automix import dsp
from x32automix.engine import MixSettings, Project, TrackStats, analyze, corrective_eq, render
from x32automix.roles import ROLES, guess_role
from x32automix.sources import SourceError, StreamReader, discover


@pytest.fixture(scope="module")
def tracks():
    return band(seconds=10.0)


def test_xlive_session_is_joined_in_order(tmp_path, tracks):
    sess = write_xlive(tmp_path, tracks, split_at=123457)
    streams = discover([sess])
    assert len(streams) == 1 and streams[0].is_xlive and streams[0].channels == 8
    rd = StreamReader(streams[0])
    got = np.concatenate([rd.read(50000) for _ in range(10)])[: streams[0].frames]
    want = np.stack([tracks[k] for k in ORDER], axis=1)
    assert got.shape == want.shape
    assert np.max(np.abs(got - want)) < 1e-6  # 32-bit PCM round trip
    # seeking into the second file
    rd2 = StreamReader(streams[0], start=200000)
    assert np.allclose(rd2.read(1000), want[200000:201000], atol=1e-6)


def test_card_root_with_several_sessions_asks_to_pick(tmp_path, tracks):
    write_xlive(tmp_path / "a", tracks, 1000)
    write_xlive(tmp_path / "b", tracks, 1000)
    (tmp_path / "card").mkdir()
    for d in ("a", "b"):
        (tmp_path / d / "4B5C62B0").rename(tmp_path / "card" / ("4B5C62B" + d[-1].upper()))
    with pytest.raises(SourceError):
        discover([tmp_path / "card"])


def test_guess_role():
    assert guess_role("Kick In") == "kick"
    assert guess_role("SN top") == "snare"
    assert guess_role("Lead Vox") == "lead_vocal"
    assert guess_role("코러스 1") == "backing_vocal"
    assert guess_role("Bass DI") == "bass"
    assert guess_role("설교 마이크") == "speech"
    assert guess_role("xyz") == "other"


def test_corrective_eq_finds_resonance():
    rng = np.random.default_rng(0)
    t = np.arange(FS * 4) / FS
    x = rng.standard_normal(len(t)) * 0.05 + 0.2 * np.sin(2 * np.pi * 1000 * t)
    from scipy import signal

    from x32automix.engine import THIRD_OCT, band_levels
    f, p = signal.welch(x, FS, nperseg=4096)
    st = TrackStats(band_freqs=THIRD_OCT.tolist(), band_db=band_levels(f, p))
    cuts = corrective_eq(st, ROLES["lead_vocal"])
    assert cuts and abs(np.log2(cuts[0].freq / 1000)) < 0.2 and cuts[0].gain_db < -2
    # flat noise: nothing to fix
    f, p = signal.welch(rng.standard_normal(len(t)), FS, nperseg=4096)
    assert corrective_eq(TrackStats(band_freqs=THIRD_OCT.tolist(), band_db=band_levels(f, p)), ROLES["lead_vocal"]) == []


def _project(tmp_path, tracks):
    sess = write_xlive(tmp_path, tracks, split_at=200000)
    proj = Project(discover([sess]))
    analyze(proj)
    for t, k in zip(proj.tracks, ORDER):
        t.name = k
        t.role = ROLE_OF[k]
    return proj


def test_analysis_flags_silent_channel(tmp_path, tracks):
    sess = write_xlive(tmp_path, tracks, split_at=200000)
    proj = Project(discover([sess]))
    analyze(proj)
    roles = {k: t.role for k, t in zip(ORDER, proj.tracks)}
    assert roles["silent"] == "unused"
    assert roles["vocal"] != "unused"
    vocal = proj.tracks[ORDER.index("vocal")].stats
    assert vocal.peak_db > -12 and np.isfinite(vocal.loudness)


def test_full_render_hits_target_and_ceiling(tmp_path, tracks):
    proj = _project(tmp_path, tracks)
    out = tmp_path / "mix.wav"
    rep = render(proj, MixSettings(target_lufs=-14, ceiling_db=-1, export_stems=True), out)
    y, fs = sf.read(out)
    assert fs == FS and y.shape == (proj.frames, 2)
    assert dsp.integrated_loudness(y, fs) == pytest.approx(-14, abs=1.0)
    assert np.max(np.abs(y)) <= 10 ** (-1 / 20) + 1e-4
    assert rep["result_lufs"] == pytest.approx(-14, abs=1.0)
    # report files
    assert json.loads(out.with_suffix(".report.json").read_text(encoding="utf-8"))["tracks"]
    assert "컴프" in out.with_suffix(".report.txt").read_text(encoding="utf-8")
    # stems exist for active tracks only (silent one excluded)
    stems = sorted((tmp_path / "mix_stems").glob("*.wav"))
    assert len(stems) == len(ORDER) - 1
    # balance: per-stem processed loudness follows the role targets
    lufs = {}
    for p in stems:
        name = p.stem.split("_", 1)[1]
        lufs[name] = dsp.integrated_loudness(sf.read(p)[0], fs)
    assert lufs["vocal"] > lufs["guitar"] > lufs["hihat"]
    assert lufs["vocal"] - lufs["hihat"] == pytest.approx(16, abs=2.5)
    assert lufs["vocal"] - lufs["kick"] == pytest.approx(4, abs=2.0)


def test_preview_range_and_user_trim(tmp_path, tracks):
    proj = _project(tmp_path, tracks)
    vocal = proj.tracks[ORDER.index("vocal")]
    out = tmp_path / "preview.flac"
    render(proj, MixSettings(start_s=2.0, duration_s=3.0, fmt="flac", reverb=False), out)
    info = sf.info(out)
    assert info.frames == 3 * FS and info.format == "FLAC"
    vocal.gain_db = 6.0
    rep = render(proj, MixSettings(start_s=2.0, duration_s=3.0, reverb=False), tmp_path / "p2.wav")
    rep0 = json.loads((tmp_path / "preview.report.json").read_text(encoding="utf-8"))
    f0 = {t["name"]: t.get("fader_db") for t in rep0["tracks"]}
    f1 = {t["name"]: t.get("fader_db") for t in rep["tracks"]}
    assert f1["vocal"] - f0["vocal"] == pytest.approx(6.0, abs=0.05)


def test_template_roundtrip(tmp_path, tracks):
    proj = _project(tmp_path, tracks)
    tpl = proj.to_template()
    proj2 = Project(discover([tmp_path / "4B5C62B0"]))
    assert proj2.apply_template(json.loads(json.dumps(tpl))) == len(ORDER)
    assert [t.role for t in proj2.tracks] == [ROLE_OF[k] for k in ORDER]


def test_individual_files_and_stereo(tmp_path, tracks):
    files = write_mono_files(tmp_path / "files", tracks)
    st = np.stack([tracks["guitar"], tracks["guitar"] * 0.8], axis=1)
    sf.write(tmp_path / "files" / "keys.wav", st, FS)
    proj = Project(discover([tmp_path / "files"]))
    assert len(proj.tracks) == len(files) + 2
    names = [t.name for t in proj.tracks]
    assert "keys L" in names and "keys R" in names
    assert {t.role for t in proj.tracks if t.name.endswith("kick")} == {"kick"}
    analyze(proj)
    rep = render(proj, MixSettings(duration_s=4.0), tmp_path / "m.wav")
    assert rep["result_peak_db"] <= -1.0 + 1e-3


def test_mixed_samplerates_rejected(tmp_path):
    sf.write(tmp_path / "a.wav", np.zeros(100), 48000)
    sf.write(tmp_path / "b.wav", np.zeros(100), 44100)
    with pytest.raises(SourceError):
        discover([tmp_path / "a.wav", tmp_path / "b.wav"])


def test_cli(tmp_path, tracks):
    from x32automix.cli import main
    sess = write_xlive(tmp_path, tracks, split_at=100000)
    args = [str(sess), "-o", str(tmp_path / "cli.wav"), "--duration", "4"]
    for i, k in enumerate(ORDER, 1):
        args += ["--set", f"{i}={ROLE_OF[k]}"]
    assert main(args) == 0
    assert sf.info(tmp_path / "cli.wav").frames == 4 * FS
