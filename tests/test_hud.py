import numpy as np

from synth import band, write_xlive
from x32automix.engine import Project, analyze
from x32automix.hud import ANALYZE_STAGES, analyze_stage
from x32automix.sources import discover


def test_analyze_stage_mapping():
    assert ANALYZE_STAGES[analyze_stage(0.1, "분석 중… 1/10초")] == "LEVEL / LUFS SCAN"
    assert analyze_stage(0.7, "분석 중… 7/10초") == 1
    assert analyze_stage(1.0, "악기/보컬 자동 판별 중…") == 2
    assert analyze_stage(1.0, "보컬 남/여 판별 중…") == 3


def test_analyze_monitor_feeds_hud(tmp_path):
    sess = write_xlive(tmp_path, band(seconds=4.0), split_at=50000)
    proj = Project(discover([sess]))
    got = []
    analyze(proj, monitor=lambda k, d: got.append((k, d)))
    assert got[0][0] == "tracks" and len(got[0][1]) == len(proj.tracks)
    blocks = [d for k, d in got if k == "block"]
    assert blocks
    mono, lv, stage = blocks[0]
    assert stage == "analyze" and mono.ndim == 1
    assert set(lv) == {t.key for t in proj.tracks}
    assert all(np.isfinite(v) for v in lv.values())
