"""X32 Hardware Console Dark Theme: flat obsidian surfaces, zero gradients,
crisp 1px hardware borders, OLED scribble-strip accents, and console LED meters.

Pure string work, no Qt import (testable headless).
"""
from __future__ import annotations

import re

# Option 3 X32 Hardware Console Dark palette (flat solid colors, zero gradients)
BG_DEEP = "#0D0F12"
BG_PANEL = "#151921"
BG_RAISED = "#1E2430"
BG_HOVER = "#262E3D"
BORDER = "#252C38"
BORDER_HI = "#384254"

# Legacy exported names kept for compatibility with custom-painted widgets
BG_TOP = BG_DEEP
BG_MID = BG_PANEL
BG_BLUE = BG_RAISED
BG_END = BG_DEEP
VIOLET = "#0EA5E9"       # primary console cyan-blue accent
VIOLET_LIGHT = "#38BDF8"
BLUE = "#38BDF8"
PINK = "#F472B6"
NEON_GREEN = "#22C55E"
NEON_ORANGE = "#F59E0B"
NEON_RED = "#EF4444"
TEXT = "#E6EDF7"
TEXT_DIM = "#8B98AD"
POPUP = "#151921"

GRADIENT = BG_DEEP  # flat solid obsidian backdrop (zero gradient)

_ACCENTS = {
    "2680EB": VIOLET_LIGHT,
    "1473E6": VIOLET,
    "0D66D0": "#0284C7",
    "264366": "#1E3A5F",
    "1E252D": BG_RAISED,
    "2E9E5B": NEON_GREEN,
    "D4A72C": NEON_ORANGE,
    "D64545": NEON_RED,
}


def _gray_to_console(v: int) -> str:
    """Map neutral greys of the base dark sheet to flat X32 console surfaces."""
    if v <= 0x1C:
        return BG_DEEP
    if v <= 0x26:
        return BG_PANEL
    if v <= 0x2E:
        return BG_RAISED
    if v <= 0x60:
        return BORDER
    if v < 0xA0:
        return TEXT_DIM
    return TEXT


def glass_qss(base: str) -> str:
    """Apply the flat X32 hardware console dark stylesheet (no gradients)."""

    def sub(m: re.Match) -> str:
        h = m.group(1).upper()
        if h in _ACCENTS:
            return _ACCENTS[h]
        r, g, b = (int(h[i:i + 2], 16) for i in (0, 2, 4))
        if max(r, g, b) - min(r, g, b) > 8 or r >= 0xF8:
            return m.group(0)
        return _gray_to_console(r)

    qss = re.sub(r"#([0-9A-Fa-f]{6})\b", sub, base)
    qss = qss.replace("border-radius: 0px;", "border-radius: 4px;")
    return qss + CONSOLE_EXTRA


CONSOLE_EXTRA = f"""
/* ================= X32 Hardware Console Dark (Flat) ================= */
* {{
    font-family: "Segoe UI Variable", "Segoe UI", "Malgun Gothic", sans-serif;
}}
QMainWindow, QDialog, QWidget#Central {{
    background-color: {BG_DEEP};
}}
QMessageBox, QFileDialog, QInputDialog {{
    background-color: {POPUP};
}}
QFrame#HeaderBar {{
    background-color: {BG_PANEL};
    border: none;
    border-bottom: 1px solid {BORDER};
}}
QFrame#FooterBar {{
    background-color: {BG_PANEL};
    border: none;
    border-top: 1px solid {BORDER};
}}
QLabel#AppTitle {{
    font-size: 15px;
    font-weight: 700;
    color: #FFFFFF;
}}
QLabel#SessionPill {{
    border-radius: 4px;
    background-color: {BG_RAISED};
    border: 1px solid {BORDER_HI};
    color: {TEXT};
}}
QFrame#Card, QFrame#SubBar {{
    background-color: {BG_PANEL};
    border: 1px solid {BORDER};
    border-radius: 6px;
}}
QFrame#DropZone {{
    background-color: {BG_PANEL};
    border: 1px dashed {BORDER_HI};
    border-radius: 6px;
}}
QFrame#DropZone[dragging="true"] {{
    background-color: #162433;
    border: 1px dashed {VIOLET_LIGHT};
}}
QLabel#CardTitle {{
    color: {VIOLET_LIGHT};
    font-size: 11px;
    font-weight: 700;
    border-bottom: 1px solid {BORDER};
}}
QPushButton {{
    background-color: {BG_RAISED};
    border: 1px solid {BORDER_HI};
    border-radius: 4px;
    color: {TEXT};
    padding: 5px 12px;
}}
QPushButton:hover {{
    background-color: {BG_HOVER};
    border-color: #4B5870;
}}
QPushButton:pressed {{
    background-color: {BG_PANEL};
}}
QPushButton:disabled {{
    background-color: #12161D;
    color: #4D586B;
    border-color: #1E242E;
}}
QPushButton#PrimaryBtn {{
    background-color: {VIOLET};
    border: 1px solid {VIOLET_LIGHT};
    color: #FFFFFF;
    font-weight: 700;
    border-radius: 4px;
    padding: 7px 16px;
}}
QPushButton#PrimaryBtn:hover {{
    background-color: {VIOLET_LIGHT};
    color: #081018;
}}
QPushButton#PrimaryBtn:disabled {{
    background-color: #1A2330;
    color: #4D586B;
    border-color: {BORDER};
}}
QPushButton#RecordBtn {{
    background-color: {NEON_RED};
    border: 1px solid #F87171;
    border-radius: 4px;
    color: #FFFFFF;
    font-weight: 700;
}}
QPushButton#RecordBtn:hover {{
    background-color: #F87171;
}}
QPushButton#WarnBtn {{
    background-color: #2A2010;
    border: 1px solid {NEON_ORANGE};
    color: #FCD34D;
}}
QPushButton#DangerBtn {{
    background-color: #2A1419;
    border: 1px solid {NEON_RED};
    color: #FCA5A5;
}}
QPushButton#ModeBtn {{
    background-color: transparent;
    border: 1px solid transparent;
    border-radius: 4px;
    color: {TEXT_DIM};
    padding: 6px 14px;
}}
QPushButton#ModeBtn:hover {{
    background-color: {BG_RAISED};
    color: #FFFFFF;
}}
QPushButton#ModeBtn:checked {{
    background-color: {BG_RAISED};
    border: 1px solid {VIOLET};
    color: {VIOLET_LIGHT};
    font-weight: 700;
}}
QLineEdit, QComboBox, QSpinBox, QDoubleSpinBox {{
    background-color: {BG_DEEP};
    border: 1px solid {BORDER_HI};
    border-radius: 4px;
    color: {TEXT};
    selection-background-color: {VIOLET};
}}
QLineEdit:focus, QComboBox:focus, QSpinBox:focus, QDoubleSpinBox:focus {{
    border-color: {VIOLET_LIGHT};
}}
QComboBox QAbstractItemView, QMenu {{
    background-color: {POPUP};
    border: 1px solid {BORDER_HI};
    selection-background-color: {VIOLET};
    color: {TEXT};
}}
QMenu::item:selected {{
    background-color: {VIOLET};
}}
QCheckBox::indicator, QRadioButton::indicator {{
    background-color: {BG_DEEP};
    border: 1px solid {BORDER_HI};
}}
QCheckBox::indicator {{
    border-radius: 3px;
}}
QCheckBox::indicator:checked {{
    background-color: {VIOLET};
    border-color: {VIOLET_LIGHT};
}}
QTableWidget {{
    background-color: {BG_PANEL};
    alternate-background-color: #191E28;
    border: 1px solid {BORDER};
    border-radius: 6px;
    gridline-color: #1F2632;
    selection-background-color: #1D3550;
}}
QTableWidget::item:selected {{
    background-color: #1D3550;
    color: #FFFFFF;
}}
QHeaderView {{
    background-color: {BG_PANEL};
}}
QHeaderView::section {{
    background-color: {BG_RAISED};
    color: {TEXT_DIM};
    font-weight: 700;
    border: none;
    border-bottom: 1px solid {BORDER_HI};
    border-right: 1px solid {BORDER};
}}
QTableCornerButton::section {{
    background-color: {BG_RAISED};
    border: none;
}}
QProgressBar {{
    background-color: {BG_DEEP};
    border: 1px solid {BORDER};
    border-radius: 3px;
    max-height: 8px;
}}
QProgressBar::chunk {{
    border-radius: 3px;
    background-color: {VIOLET};
}}
QScrollBar:vertical, QScrollBar:horizontal {{
    background: {BG_DEEP};
}}
QScrollBar::handle:vertical, QScrollBar::handle:horizontal {{
    background: {BORDER_HI};
    border-radius: 3px;
}}
QScrollBar::handle:vertical:hover, QScrollBar::handle:horizontal:hover {{
    background: #4E5B73;
}}
QToolTip {{
    background-color: {POPUP};
    color: {TEXT};
    border: 1px solid {BORDER_HI};
    border-radius: 4px;
}}
QFrame#SdBanner {{
    background-color: #10241A;
    border-bottom: 1px solid {NEON_GREEN};
}}
QLabel#SdBannerText {{
    color: #86EFAC;
}}
"""

GLASS_EXTRA = CONSOLE_EXTRA
