import numpy as np

from x32automix.probe import VOICE_LOW_CONF, _harmonicity, guess_voice


def test_guess_voice_limits():
    assert guess_voice(193)[0] == "male" and guess_voice(193)[1] >= VOICE_LOW_CONF
    assert guess_voice(420)[0] == "female" and guess_voice(420)[1] >= VOICE_LOW_CONF
    assert guess_voice(225)[1] < VOICE_LOW_CONF  # in between: ask the user
    assert guess_voice(0) == (None, 0.0)


def test_harmonicity_pitch_of_sawtooth():
    fs = 48000
    t = np.arange(int(fs * 0.06)) / fs
    for f0 in (120.0, 400.0):
        w = sum(np.sin(2 * np.pi * f0 * k * t) / k for k in range(1, 8))
        h, f = _harmonicity(w, fs)
        assert h > 0.8 and abs(f - f0) / f0 < 0.03


def test_room_switch_drops_room_tracks():
    from x32automix.engine import Project, Track, TrackStats, plan

    proj = Project.__new__(Project)
    proj.tracks = [Track("vox", 0, 0, "lead_vocal"), Track("room", 0, 1, "room")]
    for t in proj.tracks:
        t.stats = TrackStats()
    proj.analyzed = True
    assert set(plan(proj, auto_fix=False)) == {"0:0", "0:1"}
    assert set(plan(proj, auto_fix=False, room=False)) == {"0:0"}


def test_export_section_cuts_and_fades(tmp_path):
    import soundfile as sf

    from x32automix.gui import export_section, parse_time

    assert parse_time("1:15") == 75 and parse_time("1:02:03") == 3723 and parse_time("90") == 90
    fs = 8000
    x = np.full((fs * 10, 2), 0.5, dtype=np.float32)
    src = tmp_path / "mix.wav"
    sf.write(src, x, fs)
    out = export_section(src, 2, 5, "wav")
    y, _ = sf.read(out)
    assert abs(len(y) - 3 * fs) <= 1
    assert abs(y[0, 0]) < 1e-3 and abs(y[-1, 0]) < 0.05 and abs(y[len(y) // 2, 0] - 0.5) < 1e-3
    assert export_section(src, 8, 1e9, "mp3").exists()  # end past the file = to the end


def test_mono_bass_keeps_pan_side():
    from x32automix import dsp

    fs = 48000
    x = np.sin(2 * np.pi * 120 * np.arange(fs) / fs)  # panned hard left
    f = lambda k: dsp.SosFilter(np.array([dsp.biquad(k, fs, 120, q=0.7071)] * 2))
    mid = x / 2
    mid = f("lowpass")(mid) + f("highpass")(mid)
    side = f("highpass")(x / 2)
    left, right = mid + side, mid - side
    assert np.std(left[fs // 2:]) > 2 * np.std(right[fs // 2:])
