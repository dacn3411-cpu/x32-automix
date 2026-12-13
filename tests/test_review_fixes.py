"""Regressions for the issues found in the external (Antigravity / Gemini Neon) review."""
import json
import threading
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from synth import FS, ORDER, ROLE_OF, band, write_mono_files, write_xlive
from x32automix import dsp
from x32automix.engine import Cancelled, MixSettings, Project, analyze, render
from x32automix.roles import guess_role
from x32automix.sources import SourceError, discover, find_xlive_sessions


@pytest.fixture(scope="module")
def tracks():
    return band(seconds=6.0)


def _roles(proj):
    for t, k in zip(proj.tracks, ORDER):
        t.name, t.role = k, ROLE_OF[k]
    return proj


# ------------------------------------------------------------------ sources

def test_card_root_with_x_live_folder(tmp_path, tracks):
    write_xlive(tmp_path / "card" / "X_LIVE", tracks, 50000)
    assert [s.name for s in find_xlive_sessions(tmp_path / "card")] == ["4B5C62B0"]
    streams = discover([tmp_path / "card"])  # one session: opened directly
    assert len(streams) == 1 and streams[0].is_xlive and len(streams[0].files) == 2


def test_unreadable_folder_on_card_is_skipped(tmp_path, tracks, monkeypatch):
    write_xlive(tmp_path / "card" / "X_LIVE", tracks, 50000)
    (tmp_path / "card" / "System Volume Information").mkdir()
    real = Path.iterdir

    def iterdir(self):
        if self.name == "System Volume Information":
            raise PermissionError(self)
        return real(self)

    monkeypatch.setattr(Path, "iterdir", iterdir)
    assert len(find_xlive_sessions(tmp_path / "card")) == 1


def test_session_folder_with_old_mix_is_still_joined(tmp_path, tracks):
    sess = write_xlive(tmp_path, tracks, 50000)
    sf.write(sess / "mix.wav", np.zeros((100, 2)), FS)
    streams = discover([sess])
    assert len(streams) == 1 and streams[0].is_xlive and streams[0].channels == 8


def test_picked_xlive_parts_are_joined(tmp_path, tracks):
    sess = write_xlive(tmp_path, tracks, 50000)
    streams = discover([sess / "00000002.WAV", sess / "00000001.WAV"])
    assert len(streams) == 1 and streams[0].is_xlive
    assert [f.name for f in streams[0].files] == ["00000001.WAV", "00000002.WAV"]


def test_missing_xlive_part_is_reported(tmp_path, tracks):
    sess = write_xlive(tmp_path, tracks, 50000)
    (sess / "00000002.WAV").rename(sess / "00000003.WAV")
    with pytest.raises(SourceError, match="00000002"):
        discover([sess])


def test_hex_ordering_past_nine(tmp_path):
    sess = tmp_path / "ABCDEF01"
    sess.mkdir()
    for i in range(1, 12):  # 00000001 .. 0000000B
        sf.write(sess / f"{i:08X}.WAV", np.full((10, 2), i / 100), FS, subtype="PCM_32")
    s = discover([sess])[0]
    assert [int(f.stem, 16) for f in s.files] == list(range(1, 12))


# ------------------------------------------------------------------ engine

def test_shorter_file_padding_does_not_fake_a_noise_floor(tmp_path, tracks):
    d = tmp_path / "f"
    d.mkdir()
    sf.write(d / "vocal.wav", tracks["vocal"], FS)
    hiss = np.random.default_rng(0).standard_normal(FS * 2) * 1e-3  # mic noise floor ~ -60 dBFS
    sf.write(d / "kick.wav", tracks["kick"][: FS * 2] + hiss, FS)  # 2 s vs 6 s
    proj = Project(discover([d]))
    analyze(proj)
    kick = next(t for t in proj.tracks if t.name == "kick")
    assert kick.stats.noise_db > -100


def test_stems_have_unique_names_and_are_not_clipped(tmp_path, tracks):
    d = tmp_path / "f"
    d.mkdir()
    (d / "a").mkdir()
    (d / "b").mkdir()
    sf.write(d / "a" / "vox.wav", tracks["vocal"], FS)
    sf.write(d / "b" / "vox.wav", tracks["vocal"] * 0.5, FS)
    proj = Project(discover([d / "a" / "vox.wav", d / "b" / "vox.wav"]))
    analyze(proj)
    for t in proj.tracks:
        t.gain_db = 20.0  # push the stem well over 0 dBFS
    render(proj, MixSettings(duration_s=3.0, export_stems=True), tmp_path / "m.wav")
    stems = sorted((tmp_path / "m_stems").glob("*.wav"))
    assert len(stems) == 2
    assert sf.info(stems[0]).subtype == "FLOAT"
    assert np.max(np.abs(sf.read(stems[0])[0])) > 1.0


def test_cancel_cleans_up_outputs(tmp_path, tracks):
    proj = _roles(Project(discover([write_xlive(tmp_path, tracks, 50000)])))
    analyze(proj)
    _roles(proj)
    cancel = threading.Event()
    out = tmp_path / "c.wav"

    def prog(frac, msg):
        if frac > 0.5:
            cancel.set()

    with pytest.raises(Cancelled):
        render(proj, MixSettings(export_stems=True), out, prog, cancel)
    assert not out.exists()
    assert not list((tmp_path / "c_stems").glob("*.wav"))


def test_mid_show_start_has_no_cold_start_burst(tmp_path):
    n = FS * 6
    t = np.arange(n) / FS
    x = 0.5 * np.sin(2 * np.pi * 200 * t)  # steady, heavily compressed tone
    sf.write(tmp_path / "vox.wav", x, FS)
    proj = Project(discover([tmp_path / "vox.wav"]))
    analyze(proj)
    proj.tracks[0].role = "lead_vocal"
    out = tmp_path / "p.wav"
    render(proj, MixSettings(target_lufs=-30, start_s=3.0, duration_s=1.0, reverb=False, glue=False), out)
    y = sf.read(out)[0][:, 0]
    head = np.max(np.abs(y[: int(0.03 * FS)]))
    body = np.max(np.abs(y[int(0.3 * FS):]))
    assert head <= body * 1.05


def test_silent_track_does_not_take_share_or_pan_slot(tmp_path, tracks):
    d = tmp_path / "f"
    d.mkdir()
    sf.write(d / "g1.wav", tracks["guitar"], FS)
    sf.write(d / "g2.wav", np.zeros(len(tracks["guitar"])), FS)
    proj = Project(discover([d]))
    analyze(proj)
    for t in proj.tracks:
        t.role = "electric_guitar"  # e.g. from a template; g2 is silent tonight
    rep = render(proj, MixSettings(duration_s=3.0), tmp_path / "m.wav")
    from x32automix.roles import ROLES
    g1 = next(t for t in rep["tracks"] if t["name"] == "g1")
    assert g1["pan"] == pytest.approx(ROLES["electric_guitar"].pan, abs=0.01)  # alone: no L/R spread
    # same fader as when it is the only guitar in the project
    proj.tracks[1].role = "unused"
    rep1 = render(proj, MixSettings(duration_s=3.0), tmp_path / "m1.wav")
    g1_alone = next(t for t in rep1["tracks"] if t["name"] == "g1")
    assert g1["fader_db"] == pytest.approx(g1_alone["fader_db"], abs=0.05)


def test_report_has_true_peak_under_ceiling(tmp_path, tracks):
    proj = Project(discover([write_xlive(tmp_path, tracks, 50000)]))
    analyze(proj)
    _roles(proj)
    rep = render(proj, MixSettings(target_lufs=-9), tmp_path / "loud.wav")
    assert rep["result_true_peak_dbtp"] <= -0.5
    assert "트루피크" in (tmp_path / "loud.report.txt").read_text(encoding="utf-8")


def test_spiky_source_master_gain_is_capped(tmp_path):
    x = np.zeros(FS * 4)
    x[:: FS // 2] = 0.9  # isolated clicks: limiter can never reach -14 LUFS
    sf.write(tmp_path / "clicks.wav", x, FS)
    proj = Project(discover([tmp_path / "clicks.wav"]))
    analyze(proj)
    proj.tracks[0].role = "percussion"
    rep = render(proj, MixSettings(reverb=False, glue=False), tmp_path / "m.wav")
    assert rep["warnings"]


# ------------------------------------------------------------------ roles / cli / gui helpers

@pytest.mark.parametrize("name,role", [
    ("Lead Guitar", "electric_guitar"), ("Lead Synth", "synth"), ("Talkback", "speech"),
    ("Chords Piano", "keys"), ("Bass Drum", "kick"), ("Lead Vox", "lead_vocal"),
    ("Gtr Vox", "lead_vocal"), ("기타 보컬", "lead_vocal"), ("Back Vox", "backing_vocal"),
])
def test_guess_role_common_names(name, role):
    assert guess_role(name) == role


def test_cli_list_roles_without_inputs(capsys):
    from x32automix.cli import main
    assert main(["--list-roles"]) == 0
    assert "lead_vocal" in capsys.readouterr().out


@pytest.mark.parametrize("bad", ["0=kick", "99=kick", "kick", "x=kick"])
def test_cli_rejects_bad_set(tmp_path, tracks, bad):
    from x32automix.cli import main
    sess = write_xlive(tmp_path, tracks, 50000)
    with pytest.raises(SystemExit) as e:
        main([str(sess), "-o", str(tmp_path / "o.wav"), "--set", bad])
    assert e.value.code == 2


def test_parse_pan():
    from x32automix.gui import _fmt_pan, _parse_pan
    assert _parse_pan("L200") == -1.0
    assert _parse_pan("R50") == 0.5
    assert _parse_pan("자동") is None
    with pytest.raises(ValueError):
        _parse_pan("L-50")
    assert _fmt_pan(_parse_pan("L30")) == "L30"


def test_thresholds_account_for_hpf_removed_low_bleed():
    from x32automix.engine import THIRD_OCT, TrackStats, hpf_level_correction_db
    db = np.full(len(THIRD_OCT), -80.0)
    db[np.argmin(np.abs(THIRD_OCT - 50))] = -20.0  # PA sub bleed dominates a vocal mic
    db[np.argmin(np.abs(THIRD_OCT - 1000))] = -40.0
    st = TrackStats(band_freqs=THIRD_OCT.tolist(), band_db=db.tolist())
    # 50 Hz band carries ~5/6 of the power and the 100 Hz HPF removes it: about -7.7 dB
    assert hpf_level_correction_db(st, 100.0) == pytest.approx(-7.7, abs=0.5)
    assert hpf_level_correction_db(st, None) == 0.0
