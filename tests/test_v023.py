"""v0.2.3: the HUD shows only real engine telemetry."""
import os

import numpy as np
import pytest

from synth import FS
from test_v022 import _proj, _riding_project
from x32automix import dsp, reference
from x32automix.engine import MixSettings, Strip, analyze, plan, render, strip_response
from x32automix.sources import discover


def _events(project, settings, out, analyse=False):
    ev: list = []
    render(project, settings, out, monitor=lambda k, d: ev.append((k, d)))
    return ev


def test_strip_response_is_the_filter_the_strip_applies(tmp_path):
    proj = _riding_project(tmp_path / "p")
    plans = plan(proj)
    for t in proj.tracks:
        p = plans[t.key]
        f, db = strip_response(p, FS)
        # same biquads as the Strip: compare with a measured sine through the real Strip filter
        st = Strip(p, FS)
        for hz in (60, 1000, 6000):
            x = np.sin(2 * np.pi * hz * np.arange(FS) / FS) * 0.01
            y = st.filt(x)[FS // 2:]
            measured = 20 * np.log10(np.sqrt(np.mean(y ** 2)) / np.sqrt(np.mean(x[FS // 2:] ** 2)))
            assert np.interp(np.log10(hz), np.log10(f), db) == pytest.approx(measured, abs=0.6)


def test_strip_reports_what_gate_and_compressor_did():
    p = plan.__globals__["StripPlan"](hpf_hz=None, lpf_hz=None, eq=[], corrective_eq=[], gate_thr_db=-30.0,
                                      comp_thr_db=-30.0, comp_ratio=4.0, comp_attack_ms=5.0, comp_release_ms=80.0,
                                      pan=0.0, reverb_send_db=None)
    st = Strip(p, FS)
    quiet = 0.003 * np.random.default_rng(1).standard_normal(FS)  # far below the gate threshold
    st(quiet)
    assert st.tel["gate_db"] < -6
    st2 = Strip(p, FS)
    loud = 0.5 * np.sin(2 * np.pi * 200 * np.arange(FS) / FS)
    for _ in range(3):
        st2(loud)
    assert st2.tel["gr_db"] > 6 and st2.tel["out_db"] < st2.tel["in_db"] - 3
    assert len(st2.tel["gr_trace"]) > 4


def test_render_emits_real_telemetry_for_every_stage(tmp_path):
    out = tmp_path / "m.wav"
    ev = _events(_riding_project(tmp_path / "a"), MixSettings(reverb=False), out)
    kinds = {k for k, _ in ev}
    assert {"plan", "eq", "pans", "faders", "strip", "glue", "master", "master_block"} <= kinds
    eq = next(d for k, d in ev if k == "eq")
    assert all(len(v[0]) == len(v[1]) for v in eq.values())
    strips = [d for k, d in ev if k == "strip" and d]
    assert any("gr_db" in s for d in strips for s in d.values())
    masters = [d for k, d in ev if k == "master"]
    assert {m["pass"] for m in masters} == {0, 1, 2}
    final = masters[-1]
    assert final["lufs"] == pytest.approx(-14.0, abs=0.7) and final["peak_db"] <= -0.99
    assert max(m["gr_db"] for m in masters) >= 0.0 and all("trace" in m for m in masters)
    ride = [s.get("ride_db") for k, d in ev if k == "strip" for s in d.values() if "ride_db" in s]
    assert ride and max(abs(r) for r in ride) > 0.5  # vocal ride gain reported while it is applied


def test_reference_telemetry_has_target_mix_eq_and_result(tmp_path):
    out0 = tmp_path / "a.wav"
    render(_riding_project(tmp_path / "a"), MixSettings(reverb=False, auto_level=False), out0)
    prof = reference.analyze_file(out0)
    f = np.array(prof.band_freqs)
    prof.band_db = (np.array(prof.band_db) + np.where(f > 3000, 6.0, 0.0)).tolist()
    ev = _events(_riding_project(tmp_path / "b"),
                 MixSettings(reverb=False, auto_level=False, reference=prof, ref_strength=1.0), tmp_path / "b.wav")
    ref = next(d for k, d in ev if k == "reference")
    n = len(reference.BAND_FREQS)
    assert all(len(ref[k]) == n for k in ("freqs", "target", "mix", "eq"))
    assert max(ref["eq"]) > 1.0  # the applied EQ really lifts the highs
    res = next(d for k, d in ev if k == "ref_result")
    assert len(res) == n


def test_analysis_emits_levels_spectrum_input_and_track_stats(tmp_path):
    from test_v022 import _write
    proj = _riding_project(tmp_path / "x")
    proj.analyzed = False
    ev: list = []
    analyze(proj, monitor=lambda k, d: ev.append((k, d)))
    kinds = [k for k, _ in ev]
    assert kinds[0] == "names" and "analyze_block" in kinds and kinds[-1] == "track_stats"
    lv, summed = next(d for k, d in ev if k == "analyze_block")
    assert set(lv) == {t.key for t in proj.tracks} and len(summed) > 0
    stats = ev[-1][1]
    t0 = proj.tracks[0]
    assert stats[t0.key]["peak_db"] == pytest.approx(t0.stats.peak_db)
    assert len(stats[t0.key]["band_db"]) == len(stats[t0.key]["freqs"])


@pytest.mark.skipif(not os.environ.get("QT_QPA_PLATFORM") and os.name != "nt", reason="needs offscreen Qt")
def test_hud_paints_only_with_engine_data(tmp_path):
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    try:  # CI runners without Qt's system libraries (libEGL) skip the painting check
        from PySide6.QtWidgets import QApplication, QWidget

        from x32automix import hud
    except ImportError as e:
        pytest.skip(f"Qt not usable here: {e}")
    app = QApplication.instance() or QApplication([])
    host = QWidget()
    host.resize(1280, 800)
    h = hud.MixHud(host)
    host.show()
    h.start("mix")
    ev = _events(_riding_project(tmp_path / "a"), MixSettings(reverb=False), tmp_path / "m.wav")
    for k, d in ev:
        if k == "block":
            mix, lv, stage = d
            h.on_data("bands", (stage, hud.spectrum_bands(mix, FS)))
            if lv:
                h.on_data("levels", lv)
        elif k == "master_block":
            h.on_data("bands_pair", (hud.spectrum_bands(d[0], FS), hud.spectrum_bands(d[1], FS)))
        elif k not in ("monitor",):
            h.on_data(k, d)
    h.focus = next(iter(h.names))
    h._tick()
    img = h.grab().toImage()
    assert not img.isNull() and img.width() == 1280
    assert h.mst["pass"] == 2 and h.eq and h.strip and h.glue
    # nothing fake is drawn: no decorative state exists on the widget any more
    assert not hasattr(h, "_rain") and not hasattr(h, "_ops")
    h.on_data("roles", ["CH01 x"])
    h.finish(True)
