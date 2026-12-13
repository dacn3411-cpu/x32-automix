"""Glassmorphism theme: purple/blue gradient backdrop, frosted translucent panels,
soft glow, rounded corners, neon green / orange meter accents.

Qt style sheets cannot blur what is behind a widget, so the "frosted glass" is
emulated with translucent white fills, a lighter top edge and soft borders over
the gradient backdrop. Pure string work, no Qt import (testable headless).
"""
from __future__ import annotations

import re

# palette (also used by custom-painted widgets)
BG_TOP = "#1A1240"
BG_MID = "#3B1C6E"
BG_BLUE = "#1E3A8A"
BG_END = "#561D5E"
VIOLET = "#8B5CF6"
VIOLET_LIGHT = "#C4B5FD"
BLUE = "#60A5FA"
PINK = "#F472B6"
NEON_GREEN = "#3DFF8F"
NEON_ORANGE = "#FF9F1C"
NEON_RED = "#FF4D6D"
TEXT = "#EDE9FE"
TEXT_DIM = "#B7AEDB"
POPUP = "#2A2258"  # menus/popups must be opaque: nothing behind them to show through

GRADIENT = (f"qlineargradient(x1:0, y1:0, x2:1, y2:1, stop:0 {BG_TOP}, stop:0.4 {BG_MID}, "
            f"stop:0.75 {BG_BLUE}, stop:1 {BG_END})")

_ACCENTS = {"2680EB": VIOLET_LIGHT, "1473E6": VIOLET, "0D66D0": "#6D28D9", "264366": "rgba(139, 92, 246, 0.45)",
            "1E252D": "rgba(139, 92, 246, 0.18)",
            "2E9E5B": NEON_GREEN, "D4A72C": NEON_ORANGE, "D64545": NEON_RED}


def _gray_to_glass(v: int) -> str:
    """Map a neutral grey of the base (dark) sheet to a glass equivalent."""
    if v <= 0x1C:  # window / deepest surfaces -> dark tinted glass
        return "rgba(14, 10, 38, 0.45)"
    if v <= 0x26:  # cards / bars -> frosted white glass
        return "rgba(255, 255, 255, 0.07)"
    if v <= 0x2E:  # raised controls
        return "rgba(255, 255, 255, 0.11)"
    if v <= 0x60:  # borders / separators
        return "rgba(255, 255, 255, 0.20)"
    if v < 0xA0:  # muted text
        return TEXT_DIM
    return TEXT  # body text


def glass_qss(base: str) -> str:
    """Turn the neutral dark stylesheet into the glass theme and append glass-specific rules."""

    def sub(m: re.Match) -> str:
        h = m.group(1).upper()
        if h in _ACCENTS:
            return _ACCENTS[h]
        r, g, b = (int(h[i:i + 2], 16) for i in (0, 2, 4))
        if max(r, g, b) - min(r, g, b) > 8 or r >= 0xF8:
            return m.group(0)  # status colours and pure white stay
        return _gray_to_glass(r)

    qss = re.sub(r"#([0-9A-Fa-f]{6})\b", sub, base)
    qss = qss.replace("border-radius: 0px;", "border-radius: 8px;")
    return qss + GLASS_EXTRA


GLASS_EXTRA = f"""
/* ================= glassmorphism ================= */
* {{
    font-family: "Segoe UI Variable", "Segoe UI", "Malgun Gothic", sans-serif;
}}
QMainWindow, QDialog, QWidget#Central {{
    background: {GRADIENT};
}}
QMessageBox, QFileDialog, QInputDialog {{
    background: {POPUP};
}}
QFrame#HeaderBar {{
    background-color: rgba(255, 255, 255, 0.06);
    border: none;
    border-bottom: 1px solid rgba(255, 255, 255, 0.16);
}}
QFrame#FooterBar {{
    background-color: rgba(10, 6, 30, 0.35);
    border: none;
    border-top: 1px solid rgba(255, 255, 255, 0.14);
}}
QLabel#AppTitle {{
    font-size: 15px;
    font-weight: 700;
    color: #FFFFFF;
}}
QLabel#SessionPill {{
    border-radius: 11px;
    background-color: rgba(255, 255, 255, 0.10);
    border: 1px solid rgba(255, 255, 255, 0.22);
    color: {TEXT};
}}
QFrame#Card, QFrame#SubBar {{
    background-color: qlineargradient(x1:0, y1:0, x2:0, y2:1,
        stop:0 rgba(255, 255, 255, 0.13), stop:1 rgba(255, 255, 255, 0.05));
    border: 1px solid rgba(255, 255, 255, 0.18);
    border-top: 1px solid rgba(255, 255, 255, 0.34);
    border-radius: 16px;
}}
QFrame#DropZone {{
    background-color: rgba(255, 255, 255, 0.05);
    border: 1px dashed rgba(196, 181, 253, 0.55);
    border-radius: 16px;
}}
QFrame#DropZone[dragging="true"] {{
    background-color: rgba(139, 92, 246, 0.20);
    border: 1px dashed {VIOLET_LIGHT};
}}
QLabel#CardTitle {{
    color: {VIOLET_LIGHT};
    font-size: 11px;
    font-weight: 700;
    border-bottom: 1px solid rgba(255, 255, 255, 0.14);
}}
QPushButton {{
    background-color: rgba(255, 255, 255, 0.10);
    border: 1px solid rgba(255, 255, 255, 0.22);
    border-radius: 10px;
    color: {TEXT};
    padding: 5px 12px;
}}
QPushButton:hover {{
    background-color: rgba(255, 255, 255, 0.18);
    border-color: rgba(255, 255, 255, 0.40);
}}
QPushButton:pressed {{
    background-color: rgba(255, 255, 255, 0.06);
}}
QPushButton:disabled {{
    background-color: rgba(255, 255, 255, 0.04);
    color: rgba(237, 233, 254, 0.35);
    border-color: rgba(255, 255, 255, 0.08);
}}
QPushButton#PrimaryBtn {{
    background-color: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 {VIOLET}, stop:1 {BLUE});
    border: 1px solid rgba(255, 255, 255, 0.45);
    color: #FFFFFF;
    font-weight: 700;
    border-radius: 12px;
    padding: 7px 16px;
}}
QPushButton#PrimaryBtn:hover {{
    background-color: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 #A78BFA, stop:1 #93C5FD);
}}
QPushButton#PrimaryBtn:disabled {{
    background-color: rgba(255, 255, 255, 0.06);
    color: rgba(237, 233, 254, 0.35);
    border-color: rgba(255, 255, 255, 0.10);
}}
QPushButton#RecordBtn {{
    background-color: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 #FF4D6D, stop:1 {NEON_ORANGE});
    border: 1px solid rgba(255, 255, 255, 0.45);
    border-radius: 12px;
    color: #FFFFFF;
}}
QPushButton#WarnBtn {{
    background-color: rgba(255, 159, 28, 0.18);
    border: 1px solid rgba(255, 159, 28, 0.60);
    color: #FFD39A;
}}
QPushButton#DangerBtn {{
    background-color: rgba(255, 77, 109, 0.16);
    border: 1px solid rgba(255, 77, 109, 0.55);
    color: #FFB3C1;
}}
QPushButton#ModeBtn {{
    background: transparent;
    border: none;
    border-radius: 10px;
    color: {TEXT_DIM};
    padding: 6px 14px;
}}
QPushButton#ModeBtn:hover {{
    background-color: rgba(255, 255, 255, 0.08);
    color: #FFFFFF;
}}
QPushButton#ModeBtn:checked {{
    background-color: rgba(255, 255, 255, 0.16);
    border: 1px solid rgba(255, 255, 255, 0.30);
    color: #FFFFFF;
}}
QLineEdit, QComboBox, QSpinBox, QDoubleSpinBox {{
    background-color: rgba(10, 6, 30, 0.35);
    border: 1px solid rgba(255, 255, 255, 0.20);
    border-radius: 8px;
    color: {TEXT};
    selection-background-color: {VIOLET};
}}
QLineEdit:focus, QComboBox:focus, QSpinBox:focus, QDoubleSpinBox:focus {{
    border-color: {VIOLET_LIGHT};
}}
QComboBox QAbstractItemView, QMenu {{
    background-color: {POPUP};
    border: 1px solid rgba(255, 255, 255, 0.25);
    selection-background-color: {VIOLET};
    color: {TEXT};
}}
QMenu::item:selected {{
    background-color: {VIOLET};
}}
QCheckBox::indicator, QRadioButton::indicator {{
    background-color: rgba(10, 6, 30, 0.35);
    border: 1px solid rgba(255, 255, 255, 0.35);
}}
QCheckBox::indicator {{
    border-radius: 4px;
}}
QCheckBox::indicator:checked {{
    background-color: qlineargradient(x1:0, y1:0, x2:1, y2:1, stop:0 {VIOLET}, stop:1 {BLUE});
    border-color: {VIOLET_LIGHT};
}}
QTableWidget {{
    background-color: rgba(10, 6, 30, 0.30);
    alternate-background-color: rgba(255, 255, 255, 0.04);
    border: 1px solid rgba(255, 255, 255, 0.16);
    border-radius: 12px;
    gridline-color: rgba(255, 255, 255, 0.06);
    selection-background-color: rgba(139, 92, 246, 0.45);
}}
QTableWidget::item:selected {{
    background-color: rgba(139, 92, 246, 0.45);
    color: #FFFFFF;
}}
QHeaderView {{
    background-color: transparent;
}}
QHeaderView::section {{
    background-color: rgba(42, 30, 96, 0.92);
    color: {VIOLET_LIGHT};
    border: none;
    border-bottom: 1px solid rgba(255, 255, 255, 0.16);
}}
QTableCornerButton::section {{
    background-color: rgba(255, 255, 255, 0.08);
    border: none;
}}
QProgressBar {{
    background-color: rgba(255, 255, 255, 0.08);
    border: 1px solid rgba(255, 255, 255, 0.14);
    border-radius: 4px;
    max-height: 8px;
}}
QProgressBar::chunk {{
    border-radius: 4px;
    background-color: qlineargradient(x1:0, y1:0, x2:1, y2:0, stop:0 {NEON_GREEN}, stop:0.7 #C6FF3D, stop:1 {NEON_ORANGE});
}}
QScrollBar:vertical, QScrollBar:horizontal {{
    background: transparent;
}}
QScrollBar::handle:vertical, QScrollBar::handle:horizontal {{
    background: rgba(255, 255, 255, 0.22);
    border-radius: 4px;
}}
QScrollBar::handle:vertical:hover, QScrollBar::handle:horizontal:hover {{
    background: rgba(255, 255, 255, 0.36);
}}
QToolTip {{
    background-color: {POPUP};
    color: {TEXT};
    border: 1px solid rgba(255, 255, 255, 0.25);
    border-radius: 6px;
}}
QFrame#SdBanner {{
    background-color: rgba(61, 255, 143, 0.12);
    border-bottom: 1px solid rgba(61, 255, 143, 0.45);
}}
QLabel#SdBannerText {{
    color: #B9FFD7;
}}
"""
