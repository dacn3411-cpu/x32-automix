import re

from x32automix.theme import GRADIENT, glass_qss


def test_glass_qss_replaces_neutral_greys():
    from x32automix.gui import DARK_QSS

    out = glass_qss(DARK_QSS)
    leftovers = []
    for h in re.findall(r"#([0-9A-Fa-f]{6})\b", out):
        r, g, b = (int(h[i:i + 2], 16) for i in (0, 2, 4))
        if max(r, g, b) - min(r, g, b) <= 8 and r < 0xF8:
            leftovers.append(h)
    assert leftovers == []
    assert GRADIENT in out and "rgba(255, 255, 255" in out
    assert "border-radius: 0px" not in out
    assert out.count("{") == out.count("}")
