"""v0.2.5: user-chosen output file name and save folder."""
from pathlib import Path

import pytest

gui = pytest.importorskip("x32automix.gui")


def test_sanitize_filename():
    s = gui.sanitize_filename
    assert s("") == ""
    assert s("  우리밴드 12월 공연  ") == "우리밴드 12월 공연"
    assert s("live.mp3") == "live"
    assert s('a/b:c*?"<>|d') == "a_b_c______d"
    assert s("song. ") == "song"
    assert s("CON") == "_CON"
    assert len(s("x" * 300)) == 150


def test_plan_outputs_mp3_and_wav(tmp_path: Path):
    save, work = tmp_path / "save", tmp_path / "work"
    save.mkdir()
    work.mkdir()
    out, final = gui.plan_outputs(save, work, "show", ".wav", mp3=True)
    assert out == work / "show.wav" and final == save / "show.mp3"
    final.write_bytes(b"x")  # existing MP3 in the chosen folder is never overwritten
    out, final = gui.plan_outputs(save, work, "show", ".wav", mp3=True)
    assert out == work / "show_2.wav" and final == save / "show_2.mp3"
    out, final = gui.plan_outputs(save, work, "show", ".flac", mp3=False)
    assert out == final == save / "show.flac"
    (save / "show.flac").write_bytes(b"x")
    assert gui.plan_outputs(save, work, "show", ".flac", mp3=False)[1] == save / "show_2.flac"


def test_prefs_roundtrip(tmp_path: Path):
    p = tmp_path / "sub" / "prefs.json"
    assert gui.load_prefs(p) == {}
    gui.save_prefs({"out_dir": "D:/Mixes"}, p)
    gui.save_prefs({"other": 1}, p)
    assert gui.load_prefs(p) == {"out_dir": "D:/Mixes", "other": 1}
    p.write_text("not json", encoding="utf-8")
    assert gui.load_prefs(p) == {}


def test_youtube_uses_bundled_deno(tmp_path: Path, monkeypatch):
    import sys

    from x32automix import reference

    exe = tmp_path / ("deno.exe" if reference.os.name == "nt" else "deno")
    exe.write_bytes(b"")
    monkeypatch.setattr(sys, "_MEIPASS", str(tmp_path), raising=False)
    opts = reference.yt_dlp_options(tmp_path)
    assert opts["js_runtimes"] == {"deno": {"path": str(exe)}}
    assert opts["format"] == "bestaudio/best" and opts["noplaylist"]


def test_youtube_without_runtime_leaves_yt_dlp_default(tmp_path: Path, monkeypatch):
    from x32automix import reference

    monkeypatch.setattr(reference, "find_js_runtime", lambda: None)
    assert "js_runtimes" not in reference.yt_dlp_options(tmp_path)
