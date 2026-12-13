"""v0.2.4: complete drum kit roles (kick in/out, snare top/bottom, hi-hat, toms, cymbals, overheads, room)."""
import numpy as np
import pytest

from test_autofix import _drums
from test_v022 import _proj
from x32automix import probe
from x32automix.engine import plan
from x32automix.roles import ROLES, guess_role


@pytest.mark.parametrize("name,role", [
    ("Kick In", "kick"), ("Kick Out", "kick_out"), ("킥 서브", "kick_out"), ("BD Sub", "kick_out"), ("kik", "kick"),
    ("Snare Top", "snare"), ("Snare Bottom", "snare_bottom"), ("SN BTM", "snare_bottom"), ("스네어 바텀", "snare_bottom"),
    ("Snr", "snare"), ("HiHat", "hihat"), ("Hi Hat", "hihat"), ("HH", "hihat"), ("하이햇", "hihat"),
    ("Tom 1", "tom"), ("Floor Tom", "tom"), ("Ride", "cymbal"), ("Crash L", "cymbal"), ("Cymbal", "cymbal"),
    ("라이드", "cymbal"), ("OH L", "overhead"), ("Overhead R", "overhead"), ("Room", "room"), ("Drums", "drums"),
    ("e-drum", "drums"), ("Bridge", "other"),
])
def test_drum_names_map_to_their_own_role(name, role):
    assert guess_role(name) == role


def test_every_drum_piece_has_its_own_preset():
    for key in ("kick", "kick_out", "snare", "snare_bottom", "hihat", "tom", "cymbal", "overhead", "drums", "room"):
        assert key in ROLES and key in probe.DRUM_ROLES
    assert ROLES["hihat"].hpf_hz >= 250 and ROLES["cymbal"].hpf_hz >= 300  # highs only
    assert ROLES["kick_out"].hpf_hz < 60 and ROLES["kick_out"].lpf_hz  # low end only
    assert ROLES["snare_bottom"].target_lu < ROLES["snare"].target_lu  # blended under the top mic


def test_snare_bottom_is_aligned_and_inverted_to_the_top_mic(tmp_path):
    rng = np.random.default_rng(3)
    n = 48000 * 30
    top = _drums(n, rng)
    bottom = -np.concatenate([np.zeros(30), top[:-30]]) * 0.6  # opposite polarity, 30 samples late
    proj = _proj(tmp_path / "s", ["snare", "snare_bottom"], snare_top=top, snare_bot=bottom)
    pl = plan(proj)
    probe.refine(proj, pl)
    by_role = {t.role: pl[t.key] for t in proj.tracks}
    top_p, bot_p = by_role["snare"], by_role["snare_bottom"]
    assert top_p.delay - bot_p.delay == 30  # the early top mic is delayed to meet the late bottom mic
    assert top_p.invert != bot_p.invert  # exactly one of them flips polarity -> they add instead of cancel


def test_kick_out_aligns_with_kick_in_but_not_with_electronic_drums(tmp_path):
    rng = np.random.default_rng(4)
    n = 48000 * 30
    k_in = _drums(n, rng)
    k_out = np.concatenate([np.zeros(40), k_in[:-40]]) * 0.7
    proj = _proj(tmp_path / "k", ["kick", "kick_out"], kick_in=k_in, kick_out=k_out)
    pl = plan(proj)
    probe.refine(proj, pl)
    delays = {t.role: pl[t.key].delay for t in proj.tracks}
    assert delays["kick_out"] - delays["kick"] == -40  # kick in is delayed to meet the later outside mic
    pl2 = plan(proj, edrum=True)
    probe.refine(proj, pl2, edrum=True)
    assert all(p.delay == 0 and not p.invert for p in pl2.values())
