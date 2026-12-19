"""PySide6 dark-mode desktop app: load recording -> assign roles -> render mix."""
from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

import numpy as np
import soundfile as sf

from . import __version__, probe
from .engine import Cancelled, MixSettings, Project, analyze, mute_silent, render
from .probe import VOCAL_ROLES, VOICE_LOW_CONF
from .recorder import AudioInputDevice, MultitrackRecorder, list_input_devices
from .roles import LABEL_TO_KEY, ROLES, guess_role
from .sources import SourceError, discover, find_removable_xlive_sessions, list_removable_drives
from .waveform import AudioPreviewPlayer, WaveformData, compute_waveform_peaks
from .x32_osc import X32OscClient, discover_x32

ROLE_LABELS = [p.label for p in ROLES.values()]
TARGETS = {
    "-14 LUFS (유튜브/스트리밍)": -14.0,
    "-16 LUFS (애플뮤직/팟캐스트)": -16.0,
    "-18 LUFS (여유 있게)": -18.0,
    "-23 LUFS (방송 EBU R128)": -23.0,
}
FORMATS = {
    "MP3 320k (+WAV)": "mp3",
    "WAV 24비트": "wav24",
    "WAV 16비트": "wav16",
    "FLAC": "flac",
}
FOCUS_BOOSTS = {
    "강조 +2 dB": 2.0,
    "강조 +3 dB": 3.0,
    "강조 +4.5 dB": 4.5,
}
COLS = ("mix", "focus", "no", "name", "role", "voice", "conf", "fix", "trim", "pan", "peak", "lufs")
LOW_CONF = 0.6  # guessed roles below this are highlighted for the user to check
DEFAULT_TPL = Path(os.environ.get("APPDATA") or Path.home()) / "X32AutoMix" / "default_roles.json"
VOICE_TXT = {"male": "남", "female": "여", "mixed": "혼성"}
LISTEN_WAV = Path(tempfile.gettempdir()) / "x32automix_listen.wav"

# Option 3 X32 Hardware Console OLED Scribble Strip role colors
ROLE_COLORS = {
    "lead_vocal": "#06B6D4",      # bright cyan
    "backing_vocal": "#22D3EE",   # light cyan
    "speech": "#38BDF8",          # sky cyan
    "kick": "#F97316",            # vivid orange
    "snare": "#FB923C",           # orange
    "kick_out": "#EA580C",        # deep orange
    "snare_bottom": "#F59E0B",    # amber-orange
    "cymbal": "#EAB308",          # gold
    "hihat": "#FACC15",           # yellow-gold
    "tom": "#FB923C",             # orange
    "overhead": "#EAB308",        # gold
    "drums": "#F97316",           # vivid orange
    "bass": "#2563EB",            # deep console blue
    "electric_guitar": "#FACC15", # vivid yellow
    "acoustic_guitar": "#FDE047", # warm yellow
    "keys": "#22C55E",            # emerald green
    "synth": "#A855F7",           # violet
    "brass": "#EC4899",           # magenta
    "strings": "#818CF8",         # indigo
    "percussion": "#F59E0B",      # amber
    "room": "#14B8A6",            # teal
    "other": "#64748B",           # slate
    "unused": "#334155",          # dark slate
}


# ------------------------------------------------------------------ pure helpers

def _unsure(t) -> bool:
    """A guess the user should check by ear."""
    if t.role == "unused":
        return False
    role = t.role_conf is not None and t.role_conf < LOW_CONF
    voice = t.role in VOCAL_ROLES and t.voice_conf is not None and t.voice_conf < VOICE_LOW_CONF
    return role or voice


def _fmt_voice(t) -> str:
    if t.role not in VOCAL_ROLES:
        return ""
    s = VOICE_TXT.get(t.voice, "?")
    return s + "?" if t.voice_conf is not None and t.voice_conf < VOICE_LOW_CONF else s


def stop_sound():
    if sys.platform.startswith("win"):
        import winsound

        winsound.PlaySound(None, 0)


def _fmt_pan(p):
    if p is None:
        return "자동"
    if abs(p) < 0.005:
        return "C"
    return f"{'L' if p < 0 else 'R'}{abs(p) * 100:.0f}"


def _parse_pan(s: str):
    s = s.strip().upper()
    if s in ("", "자동", "AUTO", "A"):
        return None
    if s == "C":
        return 0.0
    if s[0] in "LR":
        v = float(s[1:] or 100) / 100
        if v < 0:
            raise ValueError(s)
        v = min(v, 1.0)
        return -v if s[0] == "L" else v
    v = float(s)
    return max(-1.0, min(1.0, v / 100 if abs(v) > 1 else v))


def parse_time(s: str) -> float:
    """'75', '1:15', '1:02:03' (h:m:s) -> seconds."""
    sec = 0.0
    for part in s.strip().split(":"):
        sec = sec * 60 + float(part)
    if not 0 <= sec < 1e7:  # also rejects nan / inf
        raise ValueError(s)
    return sec


def _mmss(s: float) -> str:
    return f"{int(s // 60):02d}-{int(s % 60):02d}"


def _fmt_timecode(s: float) -> str:
    s = max(0.0, float(s))
    h = int(s // 3600)
    m = int((s % 3600) // 60)
    sec = s % 60
    if h > 0:
        return f"{h}:{m:02d}:{sec:04.1f}"
    return f"{m}:{sec:04.1f}"


def export_section(
    src: Path,
    start_s: float,
    end_s: float,
    fmt: str,
    fade_s: float = 0.02,
    out: Path | None = None,
) -> Path:
    """Cut [start, end) out of a finished mix, with short fades so the cut does not click."""
    ext = {"mp3": ".mp3", "wav": ".wav"}[fmt]
    with sf.SoundFile(str(src)) as f:
        fs = f.samplerate
        a, b = int(start_s * fs), min(int(end_s * fs), f.frames)
        if b - a < fs // 10:
            raise ValueError("구간이 너무 짧거나 파일 길이를 벗어났습니다.")
        if out is None:
            stem = f"{src.stem}_{_mmss(start_s)}~{_mmss(b / fs)}"
            out, i = src.with_name(stem + ext), 2
            while out.exists():
                out, i = src.with_name(f"{stem}_{i}{ext}"), i + 1
        kw = (
            {
                "format": "MP3",
                "subtype": "MPEG_LAYER_III",
                "compression_level": 0.0,
                "bitrate_mode": "CONSTANT",
            }
            if fmt == "mp3"
            else {"subtype": "PCM_24"}
        )
        nf = int(fade_s * fs)
        Path(out).parent.mkdir(parents=True, exist_ok=True)  # e.g. a Desktop folder that does not exist yet
        f.seek(a)
        with sf.SoundFile(str(out), "w", fs, f.channels, **kw) as o:
            pos = a
            while pos < b:
                x = f.read(min(fs * 10, b - pos), dtype="float32", always_2d=True)
                if not len(x):
                    break
                i = np.arange(pos, pos + len(x))
                g = np.clip(np.minimum(i - a, b - 1 - i) / max(nf, 1), 0.0, 1.0).astype(np.float32)
                o.write(x * g[:, None])
                pos += len(x)
    return out


def desktop_dir() -> Path:
    d = Path.home() / "OneDrive" / "Desktop"
    return d if d.is_dir() else Path.home() / "Desktop"


PREFS_FILE = Path(os.environ.get("APPDATA") or Path.home()) / "X32AutoMix" / "prefs.json"
_BAD_NAME_CHARS = '<>:"/\\|?*'
_RESERVED_NAMES = {"CON", "PRN", "AUX", "NUL", *(f"COM{i}" for i in range(1, 10)), *(f"LPT{i}" for i in range(1, 10))}
_AUDIO_EXTS = (".mp3", ".wav", ".flac")


def load_prefs(path: Path | None = None) -> dict:
    try:
        d = json.loads((path or PREFS_FILE).read_text(encoding="utf-8"))
        return d if isinstance(d, dict) else {}
    except (OSError, ValueError):
        return {}


def save_prefs(updates: dict, path: Path | None = None) -> None:
    p = path or PREFS_FILE
    try:
        d = load_prefs(p)
        d.update(updates)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(d, ensure_ascii=False, indent=2), encoding="utf-8")
    except OSError:
        pass  # remembering the folder is a convenience; never block a mix over it


def sanitize_filename(name: str) -> str:
    """Turn what the user typed into a safe Windows file stem ('' means: use the automatic name)."""
    s = name.strip()
    if s.lower().endswith(_AUDIO_EXTS):
        s = s[: s.rfind(".")]
    s = "".join("_" if (c in _BAD_NAME_CHARS or ord(c) < 32) else c for c in s)
    s = s.strip().rstrip(". ")
    if s.split(".")[0].upper() in _RESERVED_NAMES:
        s = "_" + s
    return s[:150]


def plan_outputs(
    save_dir: Path, work_dir: Path, stem: str, render_ext: str, mp3: bool
) -> tuple[Path, Path]:
    """Return (render target, final file the user asked for) without overwriting anything.

    MP3: the mix is rendered as WAV in the work folder (kept for section cuts) and the MP3 goes to
    save_dir. WAV/FLAC: rendered straight into save_dir.
    """
    base = save_dir if not mp3 else work_dir
    i, cur = 1, stem
    while True:
        out = base / (cur + render_ext)
        final = save_dir / f"{cur}.mp3" if mp3 else out
        if not (out.exists() or out.with_suffix(".report.json").exists() or final.exists()):
            return out, final
        i += 1
        cur = f"{stem}_{i}"


def open_folder(path: Path):
    try:
        if sys.platform.startswith("win"):
            os.startfile(str(path))  # type: ignore[attr-defined]
        elif sys.platform == "darwin":
            subprocess.Popen(["open", str(path)])
        else:
            subprocess.Popen(["xdg-open", str(path)])
    except Exception:  # noqa: BLE001
        pass


# ------------------------------------------------------------------ Adobe Audition / Premiere Pro Neutral Dark QSS

DARK_QSS = """
* {
    font-family: "Malgun Gothic", "Segoe UI", sans-serif;
    font-size: 12px;
    color: #CCCCCC;
}
QMainWindow, QDialog {
    background-color: #161616;
}
QWidget#Central {
    background-color: #161616;
}
QFrame#HeaderBar {
    background-color: #232323;
    border-bottom: 1px solid #121212;
}
QLabel#AppTitle {
    font-size: 13px;
    font-weight: 700;
    color: #E5E5E5;
}
QLabel#VersionBadge {
    color: #7D7D7D;
    font-size: 11px;
    padding: 0 2px;
}
QLabel#SessionPill {
    background-color: #1A1A1A;
    color: #9A9A9A;
    border: 1px solid #303030;
    border-radius: 0px;
    padding: 3px 9px;
    font-size: 11px;
}
QFrame#Card {
    background-color: #232323;
    border: 1px solid #303030;
    border-radius: 0px;
}
QFrame#SubBar {
    background-color: #232323;
    border: 1px solid #303030;
    border-radius: 0px;
}
QFrame#DropZone {
    background-color: #1C1C1C;
    border: 1px dashed #3E3E3E;
    border-radius: 0px;
}
QFrame#DropZone[dragging="true"] {
    background-color: #1E252D;
    border: 1px dashed #2680EB;
}
QLabel#CardTitle {
    font-size: 11px;
    font-weight: 700;
    color: #B8B8B8;
    padding-bottom: 2px;
    border-bottom: 1px solid #2F2F2F;
}
QLabel#Muted {
    color: #8E8E8E;
    font-size: 11px;
}
QLabel#PathHint {
    color: #7A7A7A;
    font-size: 11px;
}
QLabel#WarnText {
    color: #D4A72C;
    font-size: 11px;
    font-weight: 600;
}
QPushButton {
    background-color: #2E2E2E;
    color: #D6D6D6;
    border: 1px solid #424242;
    border-radius: 0px;
    padding: 4px 10px;
    font-weight: 500;
}
QPushButton:hover {
    background-color: #383838;
    border-color: #555555;
    color: #F0F0F0;
}
QPushButton:pressed {
    background-color: #242424;
}
QPushButton:disabled {
    background-color: #232323;
    color: #5A5A5A;
    border-color: #2F2F2F;
}
QPushButton#PrimaryBtn {
    background-color: #1473E6;
    color: #FFFFFF;
    border: 1px solid #2680EB;
    font-weight: 600;
    padding: 6px 14px;
    font-size: 12px;
}
QPushButton#PrimaryBtn:hover {
    background-color: #2680EB;
}
QPushButton#PrimaryBtn:pressed {
    background-color: #0D66D0;
}
QPushButton#PrimaryBtn:disabled {
    background-color: #262626;
    color: #5C5C5C;
    border-color: #333333;
}
QPushButton#AccentBtn {
    background-color: #323232;
    color: #E2E2E2;
    border: 1px solid #4A4A4A;
    font-weight: 500;
}
QPushButton#AccentBtn:hover {
    background-color: #3D3D3D;
    border-color: #606060;
}
QPushButton#WarnBtn {
    background-color: #352B18;
    color: #E0B24C;
    border: 1px solid #6E531E;
    font-weight: 600;
}
QPushButton#WarnBtn:hover {
    background-color: #42351E;
}
QPushButton#DangerBtn {
    background-color: #322121;
    color: #D98888;
    border: 1px solid #593333;
}
QPushButton#DangerBtn:hover {
    background-color: #422929;
}
QPushButton#DangerBtn:disabled {
    background-color: #232323;
    color: #5A5A5A;
    border-color: #2F2F2F;
}
QPushButton#RecordBtn {
    background-color: #A82828;
    color: #FFFFFF;
    border: 1px solid #C73636;
    font-weight: 600;
    padding: 6px 14px;
    font-size: 12px;
}
QPushButton#RecordBtn:hover {
    background-color: #BF3030;
}
QPushButton#RecordBtn:disabled {
    background-color: #262626;
    color: #5C5C5C;
    border-color: #333333;
}
QPushButton#ModeBtn {
    background-color: transparent;
    color: #9A9A9A;
    border: none;
    border-bottom: 2px solid transparent;
    border-radius: 0px;
    padding: 6px 12px;
    font-weight: 600;
}
QPushButton#ModeBtn:hover {
    color: #E0E0E0;
}
QPushButton#ModeBtn:checked {
    color: #FFFFFF;
    border-bottom: 2px solid #2680EB;
}
QPushButton#IconBtn {
    padding: 4px 9px;
}
QLineEdit, QComboBox, QSpinBox, QDoubleSpinBox {
    background-color: #191919;
    color: #DCDCDC;
    border: 1px solid #3A3A3A;
    border-radius: 0px;
    padding: 4px 7px;
    selection-background-color: #1473E6;
}
QLineEdit:focus, QComboBox:focus, QSpinBox:focus, QDoubleSpinBox:focus {
    border-color: #2680EB;
}
QComboBox::drop-down {
    border: none;
    width: 20px;
}
QComboBox QAbstractItemView {
    background-color: #232323;
    color: #DCDCDC;
    border: 1px solid #424242;
    selection-background-color: #1473E6;
    outline: none;
}
QCheckBox, QRadioButton {
    spacing: 6px;
    color: #C8C8C8;
}
QCheckBox::indicator {
    width: 13px;
    height: 13px;
    border-radius: 0px;
    border: 1px solid #555555;
    background-color: #191919;
}
QCheckBox::indicator:checked {
    background-color: #1473E6;
    border-color: #2680EB;
}
QRadioButton::indicator {
    width: 12px;
    height: 12px;
    border-radius: 7px;
    border: 1px solid #555555;
    background-color: #191919;
}
QRadioButton::indicator:checked {
    background-color: #1473E6;
    border: 3px solid #232323;
    outline: 1px solid #2680EB;
}
QCheckBox:disabled, QRadioButton:disabled {
    color: #5A5A5A;
}
QTableWidget {
    background-color: #1C1C1C;
    alternate-background-color: #202020;
    border: 1px solid #303030;
    border-radius: 0px;
    gridline-color: #282828;
    selection-background-color: #264366;
    selection-color: #F2F2F2;
    outline: none;
}
QTableWidget::item {
    padding: 2px 6px;
    border: none;
}
QTableWidget::item:selected {
    background-color: #264366;
    color: #F2F2F2;
}
QHeaderView::section {
    background-color: #262626;
    color: #9E9E9E;
    border: none;
    border-bottom: 1px solid #343434;
    border-right: 1px solid #2E2E2E;
    padding: 5px 6px;
    font-size: 11px;
    font-weight: 600;
}
QProgressBar {
    background-color: #191919;
    border: 1px solid #2E2E2E;
    border-radius: 0px;
    height: 5px;
    text-align: center;
}
QProgressBar::chunk {
    background-color: #1473E6;
    border-radius: 0px;
}
QScrollArea {
    background-color: transparent;
    border: none;
}
QScrollArea > QWidget > QWidget {
    background-color: transparent;
}
QScrollBar:vertical {
    background: #1A1A1A;
    width: 9px;
    margin: 0;
}
QScrollBar::handle:vertical {
    background: #3A3A3A;
    min-height: 24px;
    border-radius: 0px;
}
QScrollBar::handle:vertical:hover {
    background: #4E4E4E;
}
QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical {
    height: 0;
}
QScrollBar:horizontal {
    background: #1A1A1A;
    height: 9px;
}
QScrollBar::handle:horizontal {
    background: #3A3A3A;
    min-width: 24px;
    border-radius: 0px;
}
QMenu {
    background-color: #262626;
    border: 1px solid #404040;
    padding: 2px;
}
QMenu::item {
    padding: 5px 16px;
    border-radius: 0px;
}
QMenu::item:selected {
    background-color: #1473E6;
    color: #FFFFFF;
}
QFrame#FooterBar {
    background-color: #1E1E1E;
    border-top: 1px solid #2D2D2D;
}
QFrame#SdBanner {
    background-color: #1D2924;
    border-bottom: 1px solid #2E6B52;
}
QLabel#SdBannerText {
    color: #A7D8C2;
    font-weight: 600;
    font-size: 12px;
}
"""


# ------------------------------------------------------------------ Qt app (lazy import)

def _build_qt_app():
    from PySide6.QtCore import QEvent, QObject, QRectF, Qt, QTimer, Signal
    from PySide6.QtGui import QAction, QBrush, QColor, QFont, QLinearGradient, QPainter, QPen
    from PySide6.QtWidgets import (
        QAbstractItemView,
        QApplication,
        QCheckBox,
        QComboBox,
        QDialog,
        QDoubleSpinBox,
        QFileDialog,
        QFrame,
        QGridLayout,
        QHBoxLayout,
        QHeaderView,
        QLabel,
        QLineEdit,
        QMainWindow,
        QMenu,
        QMessageBox,
        QProgressBar,
        QPushButton,
        QRadioButton,
        QScrollArea,
        QScrollBar,
        QSlider,
        QSizePolicy,
        QSpinBox,
        QStackedWidget,
        QStyledItemDelegate,
        QTableWidget,
        QTableWidgetItem,
        QVBoxLayout,
        QWidget,
    )

    MONO_FONT = QFont("Consolas", 10)
    MONO_FONT.setStyleHint(QFont.StyleHint.Monospace)

    class WorkerSignals(QObject):
        progress = Signal(float, str)
        finished = Signal(str, object)
        error = Signal(str)
        cancelled = Signal()
        hud = Signal(str, object)

    class PeakMeterDelegate(QStyledItemDelegate):
        """Paints a sleek horizontal dBFS level bar behind the peak readout."""

        def paint(self, painter: QPainter, option, index):
            super().paint(painter, option, index)
            val = index.data(Qt.ItemDataRole.UserRole)
            if val is None or val <= -120:
                return
            painter.save()
            painter.setRenderHint(QPainter.RenderHint.Antialiasing)
            rect = option.rect.adjusted(6, option.rect.height() - 7, -6, -3)
            # Background track
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(QColor(255, 255, 255, 22))
            painter.drawRect(rect)
            # Fill ratio (-60 dBFS .. 0 dBFS)
            frac = max(0.0, min(1.0, (val + 60.0) / 60.0))
            fill_w = max(2.0, rect.width() * frac)
            fill_rect = QRectF(rect.left(), rect.top(), fill_w, rect.height())
            grad = QLinearGradient(rect.left(), 0, rect.right(), 0)
            grad.setColorAt(0.0, QColor("#3DFF8F"))
            grad.setColorAt(0.76, QColor("#FF9F1C"))
            grad.setColorAt(0.95, QColor("#FF4D6D"))
            painter.setBrush(grad)
            painter.drawRect(fill_rect)
            painter.restore()

    class RoleDotDelegate(QStyledItemDelegate):
        """Paints a small colored category dot to the left of the role name."""

        def paint(self, painter: QPainter, option, index):
            role_key = index.data(Qt.ItemDataRole.UserRole)
            color = QColor(ROLE_COLORS.get(role_key, "#94A3B8"))
            painter.save()
            # Draw background selection if needed
            opt = option
            super().paint(painter, opt, index)
            cy = opt.rect.center().y()
            cx = opt.rect.left() + 10
            painter.setRenderHint(QPainter.RenderHint.Antialiasing)
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(color)
            painter.drawEllipse(QRectF(cx - 3.5, cy - 3.5, 7, 7))
            painter.restore()

    class MeterBridgeWidget(QWidget):
        """Real-time vertical 32-channel meter bridge with X32 OSC MUTE & scribble-strip names."""

        def __init__(self, parent=None):
            super().__init__(parent)
            self.n_channels = 32
            self.peaks_db = np.full(32, -120.0, dtype=np.float32)
            self.names = [f"Ch{i + 1:02d}" for i in range(32)]
            self.on_mask = [True] * 32
            self.osc_connected = False
            self.setMinimumHeight(210)
            self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)

        def set_state(self, n_channels: int, peaks_db: np.ndarray, names: list[str], on_mask: list[bool], osc_on: bool):
            self.n_channels = max(1, min(32, n_channels))
            self.peaks_db = peaks_db
            self.names = names
            self.on_mask = on_mask
            self.osc_connected = osc_on
            self.update()

        def paintEvent(self, event):
            p = QPainter(self)
            p.setRenderHint(QPainter.RenderHint.Antialiasing)
            w, h = self.width(), self.height()
            p.fillRect(0, 0, w, h, QColor(14, 10, 38, 110))

            n = self.n_channels
            pad_x = 10
            usable_w = max(1, w - pad_x * 2)
            slot_w = usable_w / n
            bar_w = max(4.0, min(18.0, slot_w - 4.0))

            top_y = 24
            bottom_y = h - 42
            bar_h = max(20, bottom_y - top_y)

            font_num = QFont("Consolas", 8)
            font_name = QFont("Malgun Gothic", 8)
            font_mute = QFont("Segoe UI", 7, QFont.Weight.Bold)

            for i in range(n):
                cx = pad_x + (i + 0.5) * slot_w
                bx = cx - bar_w / 2.0
                is_on = self.on_mask[i] if i < len(self.on_mask) else True
                db = float(self.peaks_db[i]) if i < len(self.peaks_db) else -120.0

                # Top MUTE badge (only when OSC connected & muted)
                if self.osc_connected and not is_on:
                    p.setPen(Qt.PenStyle.NoPen)
                    p.setBrush(QColor("#8C2626"))
                    mr = QRectF(cx - max(bar_w / 2, 10), 4, max(bar_w, 20), 14)
                    p.drawRect(mr)
                    p.setPen(QColor("#F2C4C4"))
                    p.setFont(font_mute)
                    p.drawText(mr, Qt.AlignmentFlag.AlignCenter, "M")

                # Meter background
                p.setPen(Qt.PenStyle.NoPen)
                p.setBrush(QColor(255, 255, 255, 20))
                p.drawRect(QRectF(bx, top_y, bar_w, bar_h))

                # Meter fill (-60 .. 0 dBFS)
                if db > -60.0:
                    frac = max(0.0, min(1.0, (db + 60.0) / 60.0))
                    fh = bar_h * frac
                    fy = bottom_y - fh
                    grad = QLinearGradient(0, bottom_y, 0, top_y)
                    if self.osc_connected and not is_on:
                        grad.setColorAt(0.0, QColor("#4B4470"))
                        grad.setColorAt(1.0, QColor("#5E5690"))
                    else:
                        grad.setColorAt(0.0, QColor("#3DFF8F"))
                        grad.setColorAt(0.76, QColor("#FF9F1C"))
                        grad.setColorAt(0.95, QColor("#FF4D6D"))
                    p.setBrush(grad)
                    p.drawRect(QRectF(bx, fy, bar_w, fh))

                # Channel number
                p.setPen(QColor("#B7AEDB") if is_on else QColor("#FF4D6D"))
                p.setFont(font_num)
                p.drawText(QRectF(cx - slot_w / 2, bottom_y + 4, slot_w, 14), Qt.AlignmentFlag.AlignCenter, f"{i + 1:02d}")

                # Short channel name
                nm = self.names[i] if i < len(self.names) else ""
                if nm and slot_w >= 22:
                    p.setPen(QColor("#EDE9FE") if is_on else QColor("#6B6396"))
                    p.setFont(font_name)
                    short = nm[:4] if slot_w < 36 else nm[:6]
                    p.drawText(QRectF(cx - slot_w / 2, bottom_y + 19, slot_w, 16), Qt.AlignmentFlag.AlignCenter, short)

            p.end()

    class WaveformCanvas(QWidget):
        """Adobe Audition-style interactive waveform display with drag selection, handle fine-tuning & zoom."""

        rangeChanged = Signal(float, float)
        cursorChanged = Signal(float)

        RULER_H = 22

        def __init__(self, parent=None):
            super().__init__(parent)
            self.data: WaveformData | None = None
            self.view_start = 0.0
            self.view_end = 1.0
            self.sel_start = 0.0
            self.sel_end = 0.0
            self.playhead_s = 0.0
            self._drag_mode: str | None = None  # "new" | "left" | "right"
            self._drag_anchor_s = 0.0
            self.setMouseTracking(True)
            self.setMinimumHeight(260)
            self.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding)

        def set_waveform(self, wf: WaveformData | None):
            self.data = wf
            if wf is not None and wf.duration_s > 0:
                self.view_start = 0.0
                self.view_end = wf.duration_s
                self.sel_start = 0.0
                self.sel_end = wf.duration_s
                self.playhead_s = 0.0
            else:
                self.view_start = 0.0
                self.view_end = 1.0
                self.sel_start = 0.0
                self.sel_end = 0.0
                self.playhead_s = 0.0
            self.update()
            if wf is not None:
                self.rangeChanged.emit(self.sel_start, self.sel_end)

        def set_selection(self, a: float, b: float):
            if self.data is None:
                return
            dur = self.data.duration_s
            a = max(0.0, min(dur, a))
            b = max(a, min(dur, b))
            self.sel_start, self.sel_end = a, b
            self.update()

        def set_playhead(self, s: float):
            self.playhead_s = max(0.0, s)
            self.update()

        def zoom(self, factor: float, center_s: float | None = None):
            if self.data is None or self.data.duration_s <= 0:
                return
            dur = self.data.duration_s
            span = self.view_end - self.view_start
            new_span = max(min(dur, 1.0), min(dur, span * factor))
            if center_s is None:
                center_s = (self.view_start + self.view_end) * 0.5
            frac = (center_s - self.view_start) / max(span, 1e-6)
            ns = center_s - new_span * frac
            ne = ns + new_span
            if ns < 0.0:
                ns, ne = 0.0, new_span
            if ne > dur:
                ne, ns = dur, max(0.0, dur - new_span)
            self.view_start, self.view_end = ns, ne
            self.update()

        def reset_zoom(self):
            if self.data is not None and self.data.duration_s > 0:
                self.view_start = 0.0
                self.view_end = self.data.duration_s
                self.update()

        def _s_to_x(self, s: float) -> float:
            span = max(self.view_end - self.view_start, 1e-6)
            return ((s - self.view_start) / span) * max(1, self.width())

        def _x_to_s(self, x: float) -> float:
            span = max(self.view_end - self.view_start, 1e-6)
            s = self.view_start + (x / max(1, self.width())) * span
            if self.data is not None:
                return max(0.0, min(self.data.duration_s, s))
            return max(0.0, s)

        def mousePressEvent(self, ev):
            if self.data is None or ev.button() != Qt.MouseButton.LeftButton:
                return
            x = float(ev.position().x())
            sx0 = self._s_to_x(self.sel_start)
            sx1 = self._s_to_x(self.sel_end)
            if abs(x - sx0) <= 7:
                self._drag_mode = "left"
            elif abs(x - sx1) <= 7:
                self._drag_mode = "right"
            else:
                self._drag_mode = "new"
                self._drag_anchor_s = self._x_to_s(x)
                self.playhead_s = self._drag_anchor_s
                self.cursorChanged.emit(self.playhead_s)
                self.update()

        def mouseMoveEvent(self, ev):
            if self.data is None:
                return
            x = float(ev.position().x())
            if self._drag_mode is None:
                sx0 = self._s_to_x(self.sel_start)
                sx1 = self._s_to_x(self.sel_end)
                if abs(x - sx0) <= 7 or abs(x - sx1) <= 7:
                    self.setCursor(Qt.CursorShape.SizeHorCursor)
                else:
                    self.setCursor(Qt.CursorShape.IBeamCursor)
                return

            cur_s = self._x_to_s(x)
            if self._drag_mode == "left":
                self.sel_start = min(cur_s, self.sel_end)
            elif self._drag_mode == "right":
                self.sel_end = max(cur_s, self.sel_start)
            elif self._drag_mode == "new":
                self.sel_start = min(self._drag_anchor_s, cur_s)
                self.sel_end = max(self._drag_anchor_s, cur_s)
            self.rangeChanged.emit(self.sel_start, self.sel_end)
            self.update()

        def mouseReleaseEvent(self, ev):
            if ev.button() == Qt.MouseButton.LeftButton:
                self._drag_mode = None

        def wheelEvent(self, ev):
            if self.data is None:
                return
            delta = ev.angleDelta().y()
            if delta == 0:
                return
            center = self._x_to_s(float(ev.position().x()))
            self.zoom(0.75 if delta > 0 else 1.33, center_s=center)

        def paintEvent(self, ev):
            p = QPainter(self)
            w, h = self.width(), self.height()
            p.fillRect(0, 0, w, h, QColor(14, 10, 38, 120))

            # Top time ruler
            p.fillRect(0, 0, w, self.RULER_H, QColor(255, 255, 255, 18))
            p.setPen(QColor(255, 255, 255, 50))
            p.drawLine(0, self.RULER_H, w, self.RULER_H)

            wave_top = self.RULER_H + 1
            wave_h = max(10, h - wave_top)
            mid_y = wave_top + wave_h * 0.5

            if self.data is None or self.data.duration_s <= 0:
                p.setPen(QColor("#B7AEDB"))
                p.drawText(
                    QRectF(0, wave_top, w, wave_h),
                    Qt.AlignmentFlag.AlignCenter,
                    "믹싱이 끝나면 파형이 자동으로 표시됩니다. 또는 상단 '오디오 파일 열기'로 파일을 불러오세요.",
                )
                p.end()
                return

            # Ruler ticks
            span = max(self.view_end - self.view_start, 1e-6)
            step = 1.0
            for cand in (1, 2, 5, 10, 15, 30, 60, 120, 300, 600, 900, 1800):
                if span / cand <= max(4, w / 95):
                    step = float(cand)
                    break
            t0 = (int(self.view_start // step) + 1) * step
            ruler_font = QFont("Consolas", 8)
            p.setFont(ruler_font)
            t = t0
            while t < self.view_end:
                tx = int(self._s_to_x(t))
                p.setPen(QColor(255, 255, 255, 18))
                p.drawLine(tx, wave_top, tx, h)
                p.setPen(QColor(255, 255, 255, 50))
                p.drawLine(tx, self.RULER_H - 6, tx, self.RULER_H)
                p.setPen(QColor("#B7AEDB"))
                mm, ss = int(t // 60), int(t % 60)
                p.drawText(tx + 3, self.RULER_H - 6, f"{mm:02d}:{ss:02d}")
                t += step

            # Center & -6 dB reference lines
            p.setPen(QColor(255, 255, 255, 22))
            p.drawLine(0, int(mid_y), w, int(mid_y))
            p.setPen(QColor(255, 255, 255, 12))
            p.drawLine(0, int(mid_y - wave_h * 0.25), w, int(mid_y - wave_h * 0.25))
            p.drawLine(0, int(mid_y + wave_h * 0.25), w, int(mid_y + wave_h * 0.25))

            # Draw waveform columns (Adobe Audition emerald)
            mins = self.data.mins
            maxs = self.data.maxs
            n_bins = len(mins)
            dur = self.data.duration_s
            scale_y = (wave_h * 0.46)

            pen_wave = QPen(QColor("#3DFF8F"))
            pen_wave.setWidth(1)
            p.setPen(pen_wave)
            for px in range(w):
                s0 = self.view_start + (px / max(1, w)) * span
                s1 = self.view_start + ((px + 1) / max(1, w)) * span
                b0 = max(0, min(n_bins - 1, int(s0 / dur * n_bins)))
                b1 = max(b0 + 1, min(n_bins, int(s1 / dur * n_bins) + 1))
                lo = float(mins[b0:b1].min())
                hi = float(maxs[b0:b1].max())
                y_top = int(mid_y - hi * scale_y)
                y_bot = int(mid_y - lo * scale_y)
                if y_bot <= y_top:
                    y_bot = y_top + 1
                p.drawLine(px, y_top, px, y_bot)

            # Selection region overlay & sharp Adobe blue handles
            sx0 = int(self._s_to_x(self.sel_start))
            sx1 = int(self._s_to_x(self.sel_end))
            if sx1 > sx0:
                # Dim outside selection
                if sx0 > 0:
                    p.fillRect(0, wave_top, min(w, sx0), wave_h, QColor(0, 0, 0, 120))
                if sx1 < w:
                    p.fillRect(max(0, sx1), wave_top, w - max(0, sx1), wave_h, QColor(0, 0, 0, 120))
                # Highlight inside selection
                p.fillRect(max(0, sx0), wave_top, min(w, sx1) - max(0, sx0), wave_h, QColor(20, 115, 230, 52))
                # Crisp handles
                p.setPen(QPen(QColor("#F472B6"), 2))
                if 0 <= sx0 <= w:
                    p.drawLine(sx0, self.RULER_H, sx0, h)
                if 0 <= sx1 <= w:
                    p.drawLine(sx1, self.RULER_H, sx1, h)

            # Playhead cursor (amber)
            px_h = int(self._s_to_x(self.playhead_s))
            if 0 <= px_h <= w:
                p.setPen(QPen(QColor("#FF9F1C"), 1))
                p.drawLine(px_h, 0, px_h, h)

            p.end()

    class ReviewDialog(QDialog):
        """Guided human-in-the-loop modal for low-confidence track guesses."""

        def __init__(self, parent: MainWindow, todo: list):
            super().__init__(parent)
            self.parent_win = parent
            self.todo = todo
            self.idx = 0
            self.setWindowTitle("애매한 트랙 확인")
            self.setModal(True)
            self.setMinimumWidth(500)

            layout = QVBoxLayout(self)
            layout.setContentsMargins(20, 18, 20, 18)
            layout.setSpacing(12)

            self.head = QLabel()
            self.head.setStyleSheet("font-size: 16px; font-weight: 700; color: #F8FAFC;")
            layout.addWidget(self.head)

            self.why_card = QFrame()
            self.why_card.setObjectName("Card")
            wc_l = QVBoxLayout(self.why_card)
            wc_l.setContentsMargins(12, 10, 12, 10)
            self.why = QLabel()
            self.why.setWordWrap(True)
            self.why.setStyleSheet("color: #CBD5E1; font-size: 12px;")
            wc_l.addWidget(self.why)
            layout.addWidget(self.why_card)

            play_row = QHBoxLayout()
            self.btn_play = QPushButton("▶  트랙 들어보기")
            self.btn_play.setObjectName("AccentBtn")
            self.btn_play.clicked.connect(lambda: self.parent_win.play_track(self.todo[self.idx]))
            self.btn_stop = QPushButton("■  정지")
            self.btn_stop.clicked.connect(stop_sound)
            play_row.addWidget(self.btn_play)
            play_row.addWidget(self.btn_stop)
            play_row.addStretch()
            layout.addLayout(play_row)

            form = QGridLayout()
            form.setHorizontalSpacing(12)
            form.setVerticalSpacing(10)
            form.addWidget(QLabel("역할"), 0, 0)
            self.role_cb = QComboBox()
            self.role_cb.addItems(ROLE_LABELS)
            self.role_cb.currentTextChanged.connect(self._sync_voice_enabled)
            form.addWidget(self.role_cb, 0, 1)

            self.voice_lbl = QLabel("목소리")
            form.addWidget(self.voice_lbl, 1, 0)
            v_row = QHBoxLayout()
            self.rb_male = QRadioButton("남자")
            self.rb_female = QRadioButton("여자")
            self.rb_mixed = QRadioButton("혼성 / 모름")
            for rb in (self.rb_male, self.rb_female, self.rb_mixed):
                v_row.addWidget(rb)
            v_row.addStretch()
            form.addLayout(v_row, 1, 1)
            layout.addLayout(form)

            btn_row = QHBoxLayout()
            btn_skip_all = QPushButton("나머지 모두 건너뛰기")
            btn_skip_all.clicked.connect(self._skip_all)
            btn_skip = QPushButton("건너뛰기")
            btn_skip.clicked.connect(lambda: self._step(False))
            btn_ok = QPushButton("확인 (다음)")
            btn_ok.setObjectName("PrimaryBtn")
            btn_ok.clicked.connect(lambda: self._step(True))
            btn_row.addWidget(btn_skip_all)
            btn_row.addStretch()
            btn_row.addWidget(btn_skip)
            btn_row.addWidget(btn_ok)
            layout.addLayout(btn_row)

            self.proceed_auto = False
            self._show_current()

        def _sync_voice_enabled(self, label: str):
            key = LABEL_TO_KEY.get(label, "other")
            is_vocal = key in VOCAL_ROLES
            self.voice_lbl.setEnabled(is_vocal)
            for rb in (self.rb_male, self.rb_female, self.rb_mixed):
                rb.setEnabled(is_vocal)

        def _show_current(self):
            t = self.todo[self.idx]
            proj = self.parent_win.project
            track_no = proj.tracks.index(t) + 1 if proj else self.idx + 1
            self.head.setText(f"({self.idx + 1} / {len(self.todo)})  {track_no}번 트랙: {t.name}")
            lines = []
            if t.role_conf is not None and t.role_conf < LOW_CONF:
                lines.append(f"• 역할 추정: {ROLES[t.role].label} ({t.role_conf * 100:.0f}%) — {t.role_reason}")
            if t.role in VOCAL_ROLES and t.voice_conf is not None and t.voice_conf < VOICE_LOW_CONF:
                f0 = f"평균 음높이 {t.voice_f0:.0f} Hz" if t.voice_f0 else "음높이를 못 찾음"
                lines.append(f"• 목소리 추정: {VOICE_TXT.get(t.voice, '?')} ({f0})")
            lines.append("\n소리를 들어보고 알맞은 역할/목소리를 고른 뒤 '확인'을 누르세요.")
            self.why.setText("\n".join(lines))
            self.role_cb.setCurrentText(ROLES[t.role].label)
            self._sync_voice_enabled(ROLES[t.role].label)
            v = t.voice or "mixed"
            self.rb_male.setChecked(v == "male")
            self.rb_female.setChecked(v == "female")
            self.rb_mixed.setChecked(v not in ("male", "female"))

        def _step(self, save: bool):
            t = self.todo[self.idx]
            if save:
                t.role = LABEL_TO_KEY[self.role_cb.currentText()]
                t.role_conf = None
                if t.role in VOCAL_ROLES:
                    if self.rb_male.isChecked():
                        t.voice = "male"
                    elif self.rb_female.isChecked():
                        t.voice = "female"
                    else:
                        t.voice = "mixed"
                else:
                    t.voice = None
                t.voice_conf = None
            self.idx += 1
            if self.idx >= len(self.todo):
                self.proceed_auto = True
                stop_sound()
                self.accept()
            else:
                self._show_current()

        def _skip_all(self):
            self.proceed_auto = True
            stop_sound()
            self.accept()

        def reject(self):
            self.proceed_auto = False
            stop_sound()
            super().reject()

    class MainWindow(QMainWindow):
        def __init__(self):
            super().__init__()
            self.project: Project | None = None
            self.cancel = threading.Event()
            self.worker: threading.Thread | None = None
            self.last_output: Path | None = None
            self.last_saved: Path | None = None  # the file the user asked for (MP3 or WAV/FLAC in their folder)
            self._last_progress = 0.0
            self._refreshing = False
            self._action_widgets: list[QWidget] = []
            self._auto_render_once = False
            self.osc_client: X32OscClient | None = None
            self.recorder: MultitrackRecorder | None = None
            self._input_devices: list[AudioInputDevice] = []
            self._meter_timer = QTimer(self)
            self._meter_timer.setInterval(50)
            self._meter_timer.timeout.connect(self._tick_live_meters)
            self._known_drives: set[Path] = set()
            self._sd_sessions: list[Path] = []
            self._sd_timer = QTimer(self)
            self._sd_timer.setInterval(2000)
            self._sd_timer.timeout.connect(self._poll_sd_cards)
            self.wave_player = AudioPreviewPlayer()
            self._wave_path: Path | None = None
            self._wave_timer = QTimer(self)
            self._wave_timer.setInterval(40)
            self._wave_timer.timeout.connect(self._tick_wave_playhead)

            self.signals = WorkerSignals()
            self.signals.progress.connect(self._on_progress)
            self.signals.finished.connect(self._on_finished)
            self.signals.error.connect(self._on_error)
            self.signals.cancelled.connect(self._on_cancelled)

            self.setWindowTitle(f"X32 AutoMix {__version__}")
            self.resize(1240, 800)
            self.setMinimumSize(940, 620)
            self.setAcceptDrops(True)

            self._build_ui()
            from .hud import MixHud

            self.hud = MixHud(self.centralWidget())
            self.hud.abort.connect(self.cancel.set)
            self.signals.hud.connect(self.hud.on_data)
            self._hud_last = 0.0
            QTimer.singleShot(400, self._init_sd_watch)

        def resizeEvent(self, event):
            super().resizeEvent(event)
            if hasattr(self, "hud"):
                self.hud.setGeometry(self.centralWidget().rect())

        # ------------------------------------------------------------------ UI build
        def _register_action(self, w: QWidget) -> QWidget:
            self._action_widgets.append(w)
            return w

        def _build_ui(self):
            central = QWidget()
            central.setObjectName("Central")
            self.setCentralWidget(central)
            root_l = QVBoxLayout(central)
            root_l.setContentsMargins(0, 0, 0, 0)
            root_l.setSpacing(0)

            # 1. Header bar (Adobe Audition / Premiere Pro top bar)
            header = QFrame()
            header.setObjectName("HeaderBar")
            h_l = QHBoxLayout(header)
            h_l.setContentsMargins(12, 4, 12, 4)
            h_l.setSpacing(8)

            title = QLabel("X32 AutoMix")
            title.setObjectName("AppTitle")
            ver = QLabel(f"v{__version__}")
            ver.setObjectName("VersionBadge")

            self.btn_mix_mode = QPushButton("트랙 믹서")
            self.btn_mix_mode.setObjectName("ModeBtn")
            self.btn_mix_mode.setCheckable(True)
            self.btn_mix_mode.setChecked(True)
            self.btn_mix_mode.clicked.connect(lambda: self._set_workspace_mode(0))

            self.btn_live_mode = QPushButton("X32 32ch 녹음")
            self.btn_live_mode.setObjectName("ModeBtn")
            self.btn_live_mode.setCheckable(True)
            self.btn_live_mode.clicked.connect(lambda: self._set_workspace_mode(1))

            self.btn_wave_mode = QPushButton("파형 편집")
            self.btn_wave_mode.setObjectName("ModeBtn")
            self.btn_wave_mode.setCheckable(True)
            self.btn_wave_mode.clicked.connect(lambda: self._set_workspace_mode(2))

            self.session_pill = QLabel("세션 없음 — 폴더 또는 오디오 파일을 여세요")
            self.session_pill.setObjectName("SessionPill")
            self.session_pill.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)

            btn_folder = QPushButton("X-Live 폴더 열기")
            btn_folder.setObjectName("AccentBtn")
            btn_folder.clicked.connect(self.open_folder_dialog)
            self._register_action(btn_folder)

            btn_files = QPushButton("파일 열기")
            btn_files.clicked.connect(self.open_files_dialog)
            self._register_action(btn_files)

            btn_tpl = QPushButton("템플릿")
            tpl_menu = QMenu(btn_tpl)
            act_load = QAction("역할 템플릿 불러오기…", self)
            act_load.triggered.connect(self.load_template)
            act_save = QAction("역할 템플릿 저장…", self)
            act_save.triggered.connect(self.save_template)
            act_def = QAction("지금 설정을 기본 템플릿으로 저장", self)
            act_def.triggered.connect(self.save_default)
            tpl_menu.addAction(act_load)
            tpl_menu.addAction(act_save)
            tpl_menu.addSeparator()
            tpl_menu.addAction(act_def)
            btn_tpl.setMenu(tpl_menu)
            self._register_action(btn_tpl)

            h_l.addWidget(title)
            h_l.addWidget(ver)
            h_l.addSpacing(8)
            h_l.addWidget(self.btn_mix_mode)
            h_l.addWidget(self.btn_live_mode)
            h_l.addWidget(self.btn_wave_mode)
            h_l.addSpacing(6)
            h_l.addWidget(self.session_pill, 1)
            h_l.addWidget(btn_folder)
            h_l.addWidget(btn_files)
            h_l.addWidget(btn_tpl)
            root_l.addWidget(header)

            # 1b. X-Live SD Card Auto-Detect Banner (hidden until SD card with X_LIVE is found)
            self.sd_banner = QFrame()
            self.sd_banner.setObjectName("SdBanner")
            self.sd_banner.setVisible(False)
            sd_l = QHBoxLayout(self.sd_banner)
            sd_l.setContentsMargins(12, 5, 12, 5)
            sd_l.setSpacing(8)
            self.lbl_sd_text = QLabel("X-Live SD카드 감지됨")
            self.lbl_sd_text.setObjectName("SdBannerText")
            self.cb_sd_sess = QComboBox()
            self.cb_sd_sess.setMinimumWidth(200)
            btn_sd_load = QPushButton("바로 불러오기")
            btn_sd_load.setObjectName("PrimaryBtn")
            btn_sd_load.setStyleSheet("padding: 4px 10px; font-size: 11px;")
            btn_sd_load.clicked.connect(self._load_detected_sd)
            self._register_action(btn_sd_load)
            btn_sd_close = QPushButton("닫기")
            btn_sd_close.setStyleSheet("padding: 4px 9px; font-size: 11px;")
            btn_sd_close.clicked.connect(lambda: self.sd_banner.setVisible(False))
            sd_l.addWidget(self.lbl_sd_text)
            sd_l.addWidget(self.cb_sd_sess)
            sd_l.addStretch()
            sd_l.addWidget(btn_sd_load)
            sd_l.addWidget(btn_sd_close)
            root_l.addWidget(self.sd_banner)

            # 2. Main content split (Left: Workspace stack [Mix / Live Record], Right: Inspector Sidebar)
            body = QWidget()
            body_l = QHBoxLayout(body)
            body_l.setContentsMargins(6, 6, 6, 6)
            body_l.setSpacing(6)

            self.workspace_stack = QStackedWidget()

            # --- Left Workspace Page 0: Mix Table ---
            mix_page = QWidget()
            left_l = QVBoxLayout(mix_page)
            left_l.setContentsMargins(0, 0, 0, 0)
            left_l.setSpacing(8)

            # Top control strip for tracks
            sub_bar = QFrame()
            sub_bar.setObjectName("SubBar")
            sb_l = QVBoxLayout(sub_bar)
            sb_l.setContentsMargins(12, 8, 12, 8)
            sb_l.setSpacing(6)

            row1 = QHBoxLayout()
            row1.setSpacing(10)
            lbl_mode = QLabel("트랙 배치:")
            lbl_mode.setObjectName("Muted")
            self.rb_tpl = QRadioButton("기본 템플릿")
            self.rb_tpl.setChecked(True)
            self.rb_auto = QRadioButton("자동 판별(소리로)")
            self.chk_auto_go = QCheckBox("분석 끝나면 자동 믹싱")
            row1.addWidget(lbl_mode)
            row1.addWidget(self.rb_tpl)
            row1.addWidget(self.rb_auto)
            row1.addSpacing(8)
            row1.addWidget(self.chk_auto_go)
            row1.addStretch()

            self.btn_review = QPushButton("확인 필요 트랙 (0)")
            self.btn_review.setObjectName("WarnBtn")
            self.btn_review.setVisible(False)
            self.btn_review.clicked.connect(self._open_review_manual)
            self._register_action(self.btn_review)
            row1.addWidget(self.btn_review)
            sb_l.addLayout(row1)

            row2 = QHBoxLayout()
            row2.setSpacing(6)
            lbl_bulk = QLabel("선택 트랙:")
            lbl_bulk.setObjectName("Muted")
            self.bulk_role = QComboBox()
            self.bulk_role.addItems(ROLE_LABELS)
            self.bulk_role.setMinimumWidth(165)
            btn_bulk = QPushButton("역할 일괄 적용")
            btn_bulk.clicked.connect(self._apply_bulk)
            self._register_action(btn_bulk)

            btn_play = QPushButton("▶  선택 트랙 듣기")
            btn_play.setObjectName("IconBtn")
            btn_play.clicked.connect(self._play_selected)
            btn_stop = QPushButton("■")
            btn_stop.setObjectName("IconBtn")
            btn_stop.setFixedWidth(36)
            btn_stop.clicked.connect(stop_sound)

            hint = QLabel("더블클릭: 수정/토글  |  우클릭: 빠른 메뉴")
            hint.setObjectName("PathHint")

            row2.addWidget(lbl_bulk)
            row2.addWidget(self.bulk_role)
            row2.addWidget(btn_bulk)
            row2.addSpacing(8)
            row2.addWidget(btn_play)
            row2.addWidget(btn_stop)
            row2.addStretch()
            row2.addWidget(hint)
            sb_l.addLayout(row2)

            # Row 3: Per-track mix inclusion & focus emphasis controls
            self._excluded_keys: set[str] = set()
            self._focus_keys: set[str] = set()
            row3 = QHBoxLayout()
            row3.setSpacing(6)
            lbl_inc = QLabel("믹싱 포함:")
            lbl_inc.setObjectName("Muted")
            self.btn_inc_all = QPushButton("전체 선택")
            self.btn_inc_all.setCheckable(True)
            self.btn_inc_all.clicked.connect(lambda: self._select_mix_tracks("all"))
            self.btn_inc_none = QPushButton("전체 해제")
            self.btn_inc_none.setCheckable(True)
            self.btn_inc_none.clicked.connect(lambda: self._select_mix_tracks("none"))
            self.btn_inc_vox = QPushButton("보컬만")
            self.btn_inc_vox.setCheckable(True)
            self.btn_inc_vox.clicked.connect(lambda: self._select_mix_tracks("vocals"))
            self.btn_inc_inst = QPushButton("악기만 (MR)")
            self.btn_inc_inst.setCheckable(True)
            self.btn_inc_inst.clicked.connect(lambda: self._select_mix_tracks("instruments"))
            self.cb_focus_boost = QComboBox()
            self.cb_focus_boost.addItems(list(FOCUS_BOOSTS.keys()))
            self.cb_focus_boost.setCurrentIndex(1)  # default +3 dB
            self.cb_focus_boost.setEnabled(False)
            self.cb_focus_boost.setToolTip("★ 강조로 지정한 트랙에 적용할 부스트 세기")
            self.btn_clear_focus = QPushButton("강조 없음")
            self.btn_clear_focus.setEnabled(False)
            self.btn_clear_focus.clicked.connect(self._clear_focus_tracks)
            for b in (self.btn_inc_all, self.btn_inc_none, self.btn_inc_vox, self.btn_inc_inst):
                b.setObjectName("ModeBtn")
                self._register_action(b)
            self._register_action(self.btn_clear_focus)
            self.lbl_mix_sel = QLabel("")
            self.lbl_mix_sel.setObjectName("SessionPill")
            self.lbl_mix_sel.setStyleSheet("padding: 2px 8px; font-size: 11px;")
            row3.addWidget(lbl_inc)
            row3.addWidget(self.btn_inc_all)
            row3.addWidget(self.btn_inc_none)
            row3.addWidget(self.btn_inc_vox)
            row3.addWidget(self.btn_inc_inst)
            row3.addSpacing(8)
            row3.addWidget(self.cb_focus_boost)
            row3.addWidget(self.btn_clear_focus)
            row3.addStretch()
            row3.addWidget(self.lbl_mix_sel)
            sb_l.addLayout(row3)
            left_l.addWidget(sub_bar)

            # Stacked widget: Empty drop zone vs Track table
            self.stack = QStackedWidget()

            # Page 0: Empty Drop Zone
            self.drop_zone = QFrame()
            self.drop_zone.setObjectName("DropZone")
            dz_l = QVBoxLayout(self.drop_zone)
            dz_l.setAlignment(Qt.AlignmentFlag.AlignCenter)
            dz_l.setSpacing(10)
            dz_title = QLabel("X-Live 세션 폴더 또는 멀티트랙 WAV 파일을 여기에 드래그하세요")
            dz_title.setStyleSheet("font-size: 13px; font-weight: 600; color: #E6EDF7;")
            dz_title.setAlignment(Qt.AlignmentFlag.AlignCenter)
            dz_sub = QLabel("00000001.WAV 세션 폴더 및 WAV / FLAC / AIFF 멀티트랙 지원")
            dz_sub.setObjectName("Muted")
            dz_sub.setAlignment(Qt.AlignmentFlag.AlignCenter)
            dz_btns = QHBoxLayout()
            dz_btns.setAlignment(Qt.AlignmentFlag.AlignCenter)
            b1 = QPushButton("X-Live 세션 폴더 열기")
            b1.setObjectName("PrimaryBtn")
            b1.clicked.connect(self.open_folder_dialog)
            self._register_action(b1)
            b2 = QPushButton("오디오 파일 선택")
            b2.clicked.connect(self.open_files_dialog)
            self._register_action(b2)
            dz_btns.addWidget(b1)
            dz_btns.addWidget(b2)
            dz_l.addWidget(dz_title)
            dz_l.addWidget(dz_sub)
            dz_l.addSpacing(4)
            dz_l.addLayout(dz_btns)
            self.stack.addWidget(self.drop_zone)

            # Page 1: Track Table
            self.table = QTableWidget(0, len(COLS))
            headers = ["믹싱", "강조", "#", "트랙 이름", "역할", "목소리", "신뢰도", "자동보정", "트림 dB", "팬", "입력 피크", "입력 LUFS"]
            self.table.setHorizontalHeaderLabels(headers)
            self.table.verticalHeader().setVisible(False)
            self.table.verticalHeader().setDefaultSectionSize(34)
            self.table.setAlternatingRowColors(True)
            self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
            self.table.setSelectionMode(QAbstractItemView.SelectionMode.ExtendedSelection)
            self.table.setEditTriggers(QAbstractItemView.EditTrigger.NoEditTriggers)
            self.table.setContextMenuPolicy(Qt.ContextMenuPolicy.CustomContextMenu)
            self.table.customContextMenuRequested.connect(self._on_table_context_menu)
            self.table.cellClicked.connect(self._on_cell_clicked)
            self.table.cellDoubleClicked.connect(self._on_cell_double_clicked)

            hh = self.table.horizontalHeader()
            widths = [54, 54, 34, 150, 140, 52, 58, 62, 64, 54, 86, 76]
            for i, w in enumerate(widths):
                self.table.setColumnWidth(i, w)
                mode = QHeaderView.ResizeMode.Stretch if COLS[i] == "name" else QHeaderView.ResizeMode.Interactive
                hh.setSectionResizeMode(i, mode)

            self.table.setItemDelegateForColumn(COLS.index("role"), RoleDotDelegate(self.table))
            self.table.setItemDelegateForColumn(COLS.index("peak"), PeakMeterDelegate(self.table))
            self.stack.addWidget(self.table)

            left_l.addWidget(self.stack, 1)
            self.workspace_stack.addWidget(mix_page)

            # --- Left Workspace Page 1: X32 Live Recording & OSC Console ---
            live_page = self._build_live_record_page()
            self.workspace_stack.addWidget(live_page)

            # --- Left Workspace Page 2: Waveform Cut & Export ---
            wave_page = self._build_waveform_page()
            self.workspace_stack.addWidget(wave_page)

            body_l.addWidget(self.workspace_stack, 1)

            # --- Right Sidebar (scrollable so it never clips vertically) ---
            side_scroll = QScrollArea()
            side_scroll.setWidgetResizable(True)
            side_scroll.setFixedWidth(340)
            side_scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)

            side_content = QWidget()
            side_l = QVBoxLayout(side_content)
            side_l.setContentsMargins(0, 0, 4, 0)
            side_l.setSpacing(8)

            # Card 1: Mix Settings
            c_mix = QFrame()
            c_mix.setObjectName("Card")
            m_l = QVBoxLayout(c_mix)
            m_l.setContentsMargins(12, 10, 12, 10)
            m_l.setSpacing(7)

            t1 = QLabel("믹스 설정")
            t1.setObjectName("CardTitle")
            m_l.addWidget(t1)

            g1 = QGridLayout()
            g1.setHorizontalSpacing(8)
            g1.setVerticalSpacing(8)
            g1.addWidget(QLabel("목표 음량"), 0, 0)
            self.cb_target = QComboBox()
            self.cb_target.addItems(list(TARGETS))
            g1.addWidget(self.cb_target, 0, 1)

            g1.addWidget(QLabel("출력 형식"), 1, 0)
            self.cb_fmt = QComboBox()
            self.cb_fmt.addItems(list(FORMATS))
            g1.addWidget(self.cb_fmt, 1, 1)
            g1.setColumnStretch(1, 1)
            m_l.addLayout(g1)

            # Reverb row
            rev_row = QHBoxLayout()
            self.chk_reverb = QCheckBox("리버브")
            self.chk_reverb.setChecked(True)
            self.spin_reverb = QDoubleSpinBox()
            self.spin_reverb.setRange(-12.0, 6.0)
            self.spin_reverb.setSingleStep(1.0)
            self.spin_reverb.setDecimals(1)
            self.spin_reverb.setSuffix(" dB")
            self.spin_reverb.setValue(0.0)
            self.spin_reverb.setFixedWidth(92)
            self.chk_reverb.toggled.connect(self.spin_reverb.setEnabled)
            rev_row.addWidget(self.chk_reverb)
            rev_row.addStretch()
            rev_row.addWidget(QLabel("양:"))
            rev_row.addWidget(self.spin_reverb)
            m_l.addLayout(rev_row)

            self.chk_glue = QCheckBox("버스 컴프레서 (Glue)")
            self.chk_glue.setChecked(True)
            self.chk_room = QCheckBox("룸 마이크 포함 (공간감)")
            self.chk_room.setChecked(True)
            self.chk_autofix = QCheckBox("자동 보정 (위상 정렬 / 익스팬더 / 블리드)")
            self.chk_autofix.setChecked(True)
            self.chk_stems = QCheckBox("트랙별 스템(Stems)도 함께 저장")
            self.chk_stems.setChecked(False)
            self.chk_edrum = QCheckBox("전자드럼 모드 (드럼 위상/블리드/게이트 건너뛰기)")
            self.chk_edrum.setChecked(False)
            self.chk_edrum.setToolTip("전자드럼은 마이크 누음이 없으므로 위상 정렬·블리드 제거·톰 게이트를 쓰지 않습니다.")
            self.chk_autolevel = QCheckBox("자동 레벨링 (보컬이 묻히는 구간 보정)")
            self.chk_autolevel.setChecked(True)
            for chk in (self.chk_glue, self.chk_room, self.chk_autofix, self.chk_edrum,
                        self.chk_autolevel, self.chk_stems):
                m_l.addWidget(chk)

            # Reference matching (YouTube link or local file)
            ref_lbl = QLabel("레퍼런스 곡 (유튜브 링크 또는 파일 — 톤/음량을 닮게)")
            ref_lbl.setObjectName("Muted")
            m_l.addWidget(ref_lbl)
            ref_row = QHBoxLayout()
            ref_row.setSpacing(6)
            self.ed_ref = QLineEdit("")
            self.ed_ref.setPlaceholderText("https://youtu.be/…  또는 파일 선택")
            self.btn_ref_file = QPushButton("파일…")
            self.btn_ref_go = QPushButton("분석")
            ref_row.addWidget(self.ed_ref, 1)
            ref_row.addWidget(self.btn_ref_file)
            ref_row.addWidget(self.btn_ref_go)
            m_l.addLayout(ref_row)
            self.lbl_ref = QLabel("레퍼런스 없음")
            self.lbl_ref.setObjectName("Muted")
            self.lbl_ref.setWordWrap(True)
            m_l.addWidget(self.lbl_ref)
            str_row = QHBoxLayout()
            self.sld_ref = QSlider(Qt.Orientation.Horizontal)
            self.sld_ref.setRange(0, 100)
            self.sld_ref.setValue(60)
            self.lbl_ref_pct = QLabel("반영 60%")
            self.sld_ref.valueChanged.connect(lambda v: self.lbl_ref_pct.setText(f"반영 {v}%"))
            str_row.addWidget(self.sld_ref, 1)
            str_row.addWidget(self.lbl_ref_pct)
            m_l.addLayout(str_row)
            self.sld_ref.setEnabled(False)
            self.chk_ref_loud = QCheckBox("레퍼런스의 음량도 맞추기")
            self.chk_ref_loud.setChecked(True)
            self.chk_ref_loud.setEnabled(False)
            m_l.addWidget(self.chk_ref_loud)
            self.ref_profile = None
            self.btn_ref_file.clicked.connect(self._pick_reference)
            self.btn_ref_go.clicked.connect(self._analyze_reference)
            self.ed_ref.returnPressed.connect(self._analyze_reference)

            # Render range (unified mm:ss or seconds)
            rng_lbl = QLabel("렌더 구간 (선택, 분:초 또는 초)")
            rng_lbl.setObjectName("Muted")
            m_l.addWidget(rng_lbl)
            rng_row = QHBoxLayout()
            rng_row.setSpacing(6)
            self.ed_start = QLineEdit("0:00")
            self.ed_start.setPlaceholderText("시작 (예 0:00)")
            self.ed_dur = QLineEdit("")
            self.ed_dur.setPlaceholderText("길이 (비우면 전체)")
            rng_row.addWidget(QLabel("시작"))
            rng_row.addWidget(self.ed_start)
            rng_row.addWidget(QLabel("길이"))
            rng_row.addWidget(self.ed_dur)
            m_l.addLayout(rng_row)

            side_l.addWidget(c_mix)

            # Card 2: Render Actions
            c_run = QFrame()
            c_run.setObjectName("Card")
            r_l = QVBoxLayout(c_run)
            r_l.setContentsMargins(12, 10, 12, 10)
            r_l.setSpacing(7)

            t2 = QLabel("렌더 및 출력")
            t2.setObjectName("CardTitle")
            r_l.addWidget(t2)

            g_out = QGridLayout()
            g_out.setHorizontalSpacing(6)
            g_out.setVerticalSpacing(6)
            g_out.addWidget(QLabel("파일 이름"), 0, 0)
            self.ed_out_name = QLineEdit("")
            self.ed_out_name.setPlaceholderText("비우면 자동 (세션이름_automix)")
            self.ed_out_name.setToolTip("확장자는 출력 형식에 맞춰 자동으로 붙습니다. 같은 이름이 있으면 _2, _3…을 붙여 덮어쓰지 않습니다.")
            g_out.addWidget(self.ed_out_name, 0, 1, 1, 2)
            g_out.addWidget(QLabel("저장 폴더"), 1, 0)
            saved_dir = load_prefs().get("out_dir") or ""
            self.ed_out_dir = QLineEdit(saved_dir if saved_dir and Path(saved_dir).is_dir() else str(desktop_dir()))
            self.ed_out_dir.setToolTip("MP3/WAV/FLAC 결과가 저장될 폴더 (마지막 선택을 기억합니다)")
            self.btn_out_dir = QPushButton("찾아보기…")
            self.btn_out_dir.clicked.connect(self._pick_out_dir)
            self._register_action(self.btn_out_dir)
            g_out.addWidget(self.ed_out_dir, 1, 1)
            g_out.addWidget(self.btn_out_dir, 1, 2)
            g_out.setColumnStretch(1, 1)
            r_l.addLayout(g_out)
            out_hint = QLabel("MP3 선택 시 원본 WAV는 Music/X32AutoMix에도 보관")
            out_hint.setObjectName("PathHint")
            r_l.addWidget(out_hint)

            self.btn_render = QPushButton("믹싱 / 마스터링 시작")
            self.btn_render.setObjectName("PrimaryBtn")
            self.btn_render.clicked.connect(lambda: self.start_render(False))
            self._register_action(self.btn_render)
            r_l.addWidget(self.btn_render)

            sub_run = QHBoxLayout()
            sub_run.setSpacing(6)
            self.btn_preview = QPushButton("미리듣기 30초")
            self.btn_preview.clicked.connect(lambda: self.start_render(True))
            self._register_action(self.btn_preview)

            self.btn_cancel = QPushButton("취소")
            self.btn_cancel.setObjectName("DangerBtn")
            self.btn_cancel.setEnabled(False)
            self.btn_cancel.clicked.connect(self.cancel.set)

            sub_run.addWidget(self.btn_preview, 1)
            sub_run.addWidget(self.btn_cancel)
            r_l.addLayout(sub_run)

            self.btn_open_out = QPushButton("결과 폴더 열기")
            self.btn_open_out.setEnabled(False)
            self.btn_open_out.clicked.connect(
                lambda: (self.last_saved or self.last_output) and open_folder((self.last_saved or self.last_output).parent))
            r_l.addWidget(self.btn_open_out)

            side_l.addWidget(c_run)

            # Card 3: Section Cut Export
            c_cut = QFrame()
            c_cut.setObjectName("Card")
            k_l = QVBoxLayout(c_cut)
            k_l.setContentsMargins(12, 10, 12, 10)
            k_l.setSpacing(7)

            t3 = QLabel("구간 내보내기 (완료본 자르기)")
            t3.setObjectName("CardTitle")
            k_l.addWidget(t3)

            self.lbl_cut_src = QLabel("대상: 아직 렌더된 파일 없음 (클릭 시 직접 선택)")
            self.lbl_cut_src.setObjectName("PathHint")
            self.lbl_cut_src.setWordWrap(True)
            k_l.addWidget(self.lbl_cut_src)

            cut_row1 = QHBoxLayout()
            cut_row1.setSpacing(6)
            self.ed_cut_a = QLineEdit("0:00")
            self.ed_cut_a.setPlaceholderText("예 3:25")
            self.ed_cut_b = QLineEdit("")
            self.ed_cut_b.setPlaceholderText("끝 (예 8:10)")
            cut_row1.addWidget(QLabel("시작"))
            cut_row1.addWidget(self.ed_cut_a)
            cut_row1.addWidget(QLabel("끝"))
            cut_row1.addWidget(self.ed_cut_b)
            k_l.addLayout(cut_row1)

            cut_row2 = QHBoxLayout()
            cut_row2.setSpacing(6)
            self.cb_cut_fmt = QComboBox()
            self.cb_cut_fmt.addItems(["MP3", "WAV 24비트"])
            btn_cut = QPushButton("구간 내보내기")
            btn_cut.clicked.connect(self.export_cut)
            self._register_action(btn_cut)
            cut_row2.addWidget(self.cb_cut_fmt)
            cut_row2.addWidget(btn_cut, 1)
            k_l.addLayout(cut_row2)

            btn_open_wave = QPushButton("파형 보면서 자르기 →")
            btn_open_wave.clicked.connect(lambda: self._set_workspace_mode(2))
            k_l.addWidget(btn_open_wave)

            side_l.addWidget(c_cut)
            side_l.addStretch()

            side_scroll.setWidget(side_content)
            body_l.addWidget(side_scroll)

            root_l.addWidget(body, 1)

            # 3. Footer progress & status bar
            footer = QFrame()
            footer.setObjectName("FooterBar")
            f_l = QVBoxLayout(footer)
            f_l.setContentsMargins(16, 8, 16, 10)
            f_l.setSpacing(5)

            self.prog = QProgressBar()
            self.prog.setRange(0, 1000)
            self.prog.setValue(0)
            self.prog.setTextVisible(False)
            f_l.addWidget(self.prog)

            st_row = QHBoxLayout()
            self.status_lbl = QLabel("준비됨 — X-Live 세션 폴더나 멀티트랙 WAV 파일을 열거나 드래그하세요.")
            self.status_lbl.setObjectName("Muted")
            self.pct_lbl = QLabel("")
            self.pct_lbl.setObjectName("Muted")
            self.pct_lbl.setFont(MONO_FONT)
            st_row.addWidget(self.status_lbl, 1)
            st_row.addWidget(self.pct_lbl)
            f_l.addLayout(st_row)

            root_l.addWidget(footer)

        # ------------------------------------------------------------------ Live Record & OSC UI
        def _build_live_record_page(self) -> QWidget:
            page = QWidget()
            lay = QVBoxLayout(page)
            lay.setContentsMargins(0, 0, 0, 0)
            lay.setSpacing(10)

            # Card A: X32 OSC Network Connection
            c_osc = QFrame()
            c_osc.setObjectName("Card")
            o_l = QVBoxLayout(c_osc)
            o_l.setContentsMargins(14, 12, 14, 12)
            o_l.setSpacing(8)

            hdr_o = QHBoxLayout()
            t_osc = QLabel("1. X32 OSC 네트워크 연동 (채널명 & 실시간 MUTE 추적)")
            t_osc.setObjectName("CardTitle")
            self.lbl_osc_status = QLabel("● 연결 안 됨")
            self.lbl_osc_status.setObjectName("Muted")
            hdr_o.addWidget(t_osc)
            hdr_o.addStretch()
            hdr_o.addWidget(self.lbl_osc_status)
            o_l.addLayout(hdr_o)

            osc_row = QHBoxLayout()
            osc_row.setSpacing(8)
            osc_row.addWidget(QLabel("X32 IP:"))
            self.ed_x32_ip = QLineEdit()
            self.ed_x32_ip.setPlaceholderText("예: 192.168.1.50 (비우고 '자동 검색' 클릭 가능)")
            self.btn_osc_scan = QPushButton("자동 검색")
            self.btn_osc_scan.clicked.connect(self._osc_discover)
            self.btn_osc_conn = QPushButton("OSC 연결")
            self.btn_osc_conn.setObjectName("AccentBtn")
            self.btn_osc_conn.clicked.connect(self._osc_toggle_connect)
            osc_row.addWidget(self.ed_x32_ip, 1)
            osc_row.addWidget(self.btn_osc_scan)
            osc_row.addWidget(self.btn_osc_conn)
            o_l.addLayout(osc_row)

            osc_opts = QHBoxLayout()
            osc_opts.setSpacing(14)
            self.chk_osc_mute = QCheckBox("X32에서 MUTE된 채널은 녹음 시 무음 마스킹 (자동 제외)")
            self.chk_osc_mute.setChecked(True)
            self.chk_osc_names = QCheckBox("X32 콘솔 채널 이름으로 자동 역할 매핑")
            self.chk_osc_names.setChecked(True)
            osc_opts.addWidget(self.chk_osc_mute)
            osc_opts.addWidget(self.chk_osc_names)
            osc_opts.addStretch()
            o_l.addLayout(osc_opts)
            lay.addWidget(c_osc)

            # Card B: 32ch Audio Input & Recording Controls
            c_rec = QFrame()
            c_rec.setObjectName("Card")
            r_l = QVBoxLayout(c_rec)
            r_l.setContentsMargins(14, 12, 14, 12)
            r_l.setSpacing(10)

            t_rec = QLabel("2. X32 멀티트랙 오디오 입력 (USB: X-Live / X-USB)")
            t_rec.setObjectName("CardTitle")
            r_l.addWidget(t_rec)

            dev_row = QHBoxLayout()
            dev_row.setSpacing(8)
            dev_row.addWidget(QLabel("입력 장치:"))
            self.cb_dev = QComboBox()
            self.cb_dev.currentIndexChanged.connect(self._on_dev_changed)
            btn_ref_dev = QPushButton("새로고침")
            btn_ref_dev.clicked.connect(lambda: self._refresh_audio_devices(reinit=True))
            dev_row.addWidget(self.cb_dev, 1)
            dev_row.addWidget(btn_ref_dev)
            r_l.addLayout(dev_row)

            cfg_row = QHBoxLayout()
            cfg_row.setSpacing(10)
            cfg_row.addWidget(QLabel("녹음 채널 수:"))
            self.spin_rec_ch = QSpinBox()
            self.spin_rec_ch.setRange(1, 32)
            self.spin_rec_ch.setValue(32)
            self.spin_rec_ch.setFixedWidth(74)
            cfg_row.addWidget(self.spin_rec_ch)

            cfg_row.addWidget(QLabel("샘플레이트:"))
            self.cb_rec_sr = QComboBox()
            self.cb_rec_sr.addItems(["48000 Hz", "44100 Hz"])
            self.cb_rec_sr.setFixedWidth(105)
            cfg_row.addWidget(self.cb_rec_sr)

            cfg_row.addStretch()
            self.lbl_rec_timer = QLabel("00:00:00   ·   0.0 MB")
            self.lbl_rec_timer.setFont(QFont("Consolas", 13, QFont.Weight.Bold))
            self.lbl_rec_timer.setStyleSheet("color: #94A3B8;")
            cfg_row.addWidget(self.lbl_rec_timer)
            r_l.addLayout(cfg_row)

            btn_row = QHBoxLayout()
            btn_row.setSpacing(8)
            self.btn_rec_start = QPushButton("●  32채널 녹음 시작")
            self.btn_rec_start.setObjectName("RecordBtn")
            self.btn_rec_start.clicked.connect(self._rec_start)

            self.btn_rec_stop_mix = QPushButton("■  녹음 종료 && 바로 자동 믹싱")
            self.btn_rec_stop_mix.setObjectName("PrimaryBtn")
            self.btn_rec_stop_mix.setEnabled(False)
            self.btn_rec_stop_mix.clicked.connect(lambda: self._rec_stop(auto_mix=True))

            self.btn_rec_stop_only = QPushButton("■  녹음만 종료")
            self.btn_rec_stop_only.setEnabled(False)
            self.btn_rec_stop_only.clicked.connect(lambda: self._rec_stop(auto_mix=False))

            btn_row.addWidget(self.btn_rec_start, 1)
            btn_row.addWidget(self.btn_rec_stop_mix, 1)
            btn_row.addWidget(self.btn_rec_stop_only)
            r_l.addLayout(btn_row)
            lay.addWidget(c_rec)

            # Card C: Real-time 32ch Meter Bridge
            c_mtr = QFrame()
            c_mtr.setObjectName("Card")
            mt_l = QVBoxLayout(c_mtr)
            mt_l.setContentsMargins(12, 10, 12, 10)
            mt_l.setSpacing(6)
            mt_hdr = QHBoxLayout()
            t_mtr = QLabel("실시간 32채널 레벨 미터 & OSC MUTE 모니터")
            t_mtr.setObjectName("CardTitle")
            mt_hint = QLabel("빨간 [M] 표시 = X32 콘솔에서 뮤트됨")
            mt_hint.setObjectName("PathHint")
            mt_hdr.addWidget(t_mtr)
            mt_hdr.addStretch()
            mt_hdr.addWidget(mt_hint)
            mt_l.addLayout(mt_hdr)

            self.meter_bridge = MeterBridgeWidget()
            mt_l.addWidget(self.meter_bridge, 1)
            lay.addWidget(c_mtr, 1)

            self._refresh_audio_devices()
            return page

        def _set_workspace_mode(self, idx: int):
            self.btn_mix_mode.setChecked(idx == 0)
            self.btn_live_mode.setChecked(idx == 1)
            self.btn_wave_mode.setChecked(idx == 2)
            self.workspace_stack.setCurrentIndex(idx)
            if idx == 1:
                self._refresh_audio_devices(reinit=True)
                self._meter_timer.start()
            elif self.recorder is None:
                self._meter_timer.stop()
            if idx == 2 and self._wave_path is None and self.last_output and self.last_output.exists():
                self._load_waveform_async(self.last_output)

        def _toggle_live_mode(self, checked: bool):
            self._set_workspace_mode(1 if checked else 0)

        # ------------------------------------------------------------------ Waveform Cut Page
        def _build_waveform_page(self) -> QWidget:
            page = QWidget()
            lay = QVBoxLayout(page)
            lay.setContentsMargins(0, 0, 0, 0)
            lay.setSpacing(6)

            # Top strip: file info + open + zoom
            top = QFrame()
            top.setObjectName("SubBar")
            t_l = QHBoxLayout(top)
            t_l.setContentsMargins(10, 6, 10, 6)
            t_l.setSpacing(6)
            self.lbl_wave_file = QLabel("불러온 파일 없음")
            self.lbl_wave_file.setObjectName("Muted")
            btn_wopen = QPushButton("오디오 파일 열기")
            btn_wopen.setObjectName("AccentBtn")
            btn_wopen.clicked.connect(self._open_wave_dialog)
            btn_zout = QPushButton("-")
            btn_zout.setFixedWidth(28)
            btn_zout.clicked.connect(lambda: self.wave_canvas.zoom(1.4))
            btn_zfit = QPushButton("전체")
            btn_zfit.clicked.connect(lambda: self.wave_canvas.reset_zoom())
            btn_zin = QPushButton("+")
            btn_zin.setFixedWidth(28)
            btn_zin.clicked.connect(lambda: self.wave_canvas.zoom(0.7))
            t_l.addWidget(self.lbl_wave_file, 1)
            t_l.addWidget(btn_wopen)
            t_l.addSpacing(8)
            t_l.addWidget(QLabel("확대:"))
            t_l.addWidget(btn_zout)
            t_l.addWidget(btn_zfit)
            t_l.addWidget(btn_zin)
            lay.addWidget(top)

            # Center: interactive waveform canvas
            c_wf = QFrame()
            c_wf.setObjectName("Card")
            w_l = QVBoxLayout(c_wf)
            w_l.setContentsMargins(1, 1, 1, 1)
            self.wave_canvas = WaveformCanvas()
            self.wave_canvas.rangeChanged.connect(self._on_wave_range_changed)
            w_l.addWidget(self.wave_canvas, 1)
            lay.addWidget(c_wf, 1)

            # Bottom strip: transport + range inputs + export
            bot = QFrame()
            bot.setObjectName("Card")
            b_l = QVBoxLayout(bot)
            b_l.setContentsMargins(10, 8, 10, 8)
            b_l.setSpacing(8)

            row_play = QHBoxLayout()
            row_play.setSpacing(6)
            btn_p_sel = QPushButton("▶  선택 구간 듣기")
            btn_p_sel.clicked.connect(self._play_wave_selection)
            btn_p_cur = QPushButton("▶  커서부터 듣기")
            btn_p_cur.clicked.connect(self._play_wave_from_cursor)
            btn_p_stop = QPushButton("■  정지")
            btn_p_stop.clicked.connect(self._stop_wave_playback)
            self.lbl_wave_hint = QLabel("드래그: 구간 선택  |  경계선 드래그: 미세 조정  |  마우스 휠: 확대/축소")
            self.lbl_wave_hint.setObjectName("PathHint")
            row_play.addWidget(btn_p_sel)
            row_play.addWidget(btn_p_cur)
            row_play.addWidget(btn_p_stop)
            row_play.addStretch()
            row_play.addWidget(self.lbl_wave_hint)
            b_l.addLayout(row_play)

            row_exp = QHBoxLayout()
            row_exp.setSpacing(8)
            self.ed_wave_a = QLineEdit("0:00.0")
            self.ed_wave_a.setFixedWidth(86)
            self.ed_wave_a.setFont(MONO_FONT)
            self.ed_wave_a.editingFinished.connect(self._apply_wave_text_range)
            self.ed_wave_b = QLineEdit("0:00.0")
            self.ed_wave_b.setFixedWidth(86)
            self.ed_wave_b.setFont(MONO_FONT)
            self.ed_wave_b.editingFinished.connect(self._apply_wave_text_range)
            self.lbl_wave_len = QLabel("길이: 0:00.0")
            self.lbl_wave_len.setFont(MONO_FONT)
            self.lbl_wave_len.setObjectName("Muted")

            self.cb_wave_fmt = QComboBox()
            self.cb_wave_fmt.addItems(["MP3 320k", "WAV 24비트"])
            self.cb_wave_fmt.setFixedWidth(110)

            self.btn_wave_export = QPushButton("선택 구간 내보내기")
            self.btn_wave_export.setObjectName("PrimaryBtn")
            self.btn_wave_export.clicked.connect(self._export_wave_cut)
            self._register_action(self.btn_wave_export)

            row_exp.addWidget(QLabel("시작"))
            row_exp.addWidget(self.ed_wave_a)
            row_exp.addWidget(QLabel("끝"))
            row_exp.addWidget(self.ed_wave_b)
            row_exp.addWidget(self.lbl_wave_len)
            row_exp.addStretch()
            row_exp.addWidget(self.cb_wave_fmt)
            row_exp.addWidget(self.btn_wave_export)
            b_l.addLayout(row_exp)

            lay.addWidget(bot)
            return page

        def _open_wave_dialog(self):
            f, _ = QFileDialog.getOpenFileName(
                self, "파형 편집할 오디오 파일 선택", "", "Audio (*.wav *.flac *.mp3);;All (*.*)"
            )
            if f:
                self._load_waveform_async(Path(f))

        def _load_waveform_async(self, path: Path):
            self._stop_wave_playback()
            self._wave_path = path
            self.lbl_wave_file.setText(f"파형 불러오는 중: {path.name}…")

            def work():
                try:
                    wf = compute_waveform_peaks(path, num_bins=2400)
                    self.signals.finished.emit("waveform_loaded", wf)
                except Exception as e:  # noqa: BLE001
                    self.signals.finished.emit("waveform_failed", f"{type(e).__name__}: {e}")

            threading.Thread(target=work, daemon=True).start()

        def _on_wave_range_changed(self, a: float, b: float):
            self.ed_wave_a.blockSignals(True)
            self.ed_wave_b.blockSignals(True)
            self.ed_wave_a.setText(_fmt_timecode(a))
            self.ed_wave_b.setText(_fmt_timecode(b))
            self.ed_wave_a.blockSignals(False)
            self.ed_wave_b.blockSignals(False)
            self.lbl_wave_len.setText(f"길이: {_fmt_timecode(max(0.0, b - a))}")
            # Keep right-sidebar cut inputs in sync
            self.ed_cut_a.setText(_fmt_timecode(a))
            self.ed_cut_b.setText(_fmt_timecode(b))

        def _apply_wave_text_range(self):
            try:
                a = parse_time(self.ed_wave_a.text() or "0")
                b = parse_time(self.ed_wave_b.text() or "0")
            except ValueError:
                return
            if b > a:
                self.wave_canvas.set_selection(a, b)
                self.lbl_wave_len.setText(f"길이: {_fmt_timecode(b - a)}")

        def _play_wave_selection(self):
            if self._wave_path is None or not self._wave_path.exists():
                return
            a, b = self.wave_canvas.sel_start, self.wave_canvas.sel_end
            if b - a < 0.05:
                a = self.wave_canvas.playhead_s
                b = None
            try:
                self.wave_player.play(self._wave_path, a, b)
                self._wave_timer.start()
            except Exception as e:  # noqa: BLE001
                QMessageBox.critical(self, "재생 오류", f"{type(e).__name__}: {e}")

        def _play_wave_from_cursor(self):
            if self._wave_path is None or not self._wave_path.exists():
                return
            try:
                self.wave_player.play(self._wave_path, self.wave_canvas.playhead_s, None)
                self._wave_timer.start()
            except Exception as e:  # noqa: BLE001
                QMessageBox.critical(self, "재생 오류", f"{type(e).__name__}: {e}")

        def _stop_wave_playback(self):
            self.wave_player.stop()
            self._wave_timer.stop()

        def _tick_wave_playhead(self):
            if self.wave_player.playing:
                self.wave_canvas.set_playhead(self.wave_player.position_s)
            else:
                self._wave_timer.stop()

        def _export_wave_cut(self):
            if self._busy():
                return
            if self._wave_path is None or not self._wave_path.exists():
                self._open_wave_dialog()
                return
            self._stop_wave_playback()
            a, b = self.wave_canvas.sel_start, self.wave_canvas.sel_end
            if b - a < 0.1:
                QMessageBox.warning(self, "구간 선택 필요", "파형 위를 마우스로 드래그해 내보낼 구간을 선택하세요.")
                return
            fmt = "mp3" if self.cb_wave_fmt.currentText().startswith("MP3") else "wav"
            src = self._wave_path
            self.status_lbl.setText(f"선택 구간 내보내는 중 ({_fmt_timecode(a)} ~ {_fmt_timecode(b)})…")
            self._run(lambda: self.signals.finished.emit("exported", export_section(src, a, b, fmt)))

        def _refresh_audio_devices(self, reinit: bool = False):
            try:
                can_reinit = reinit and self.recorder is None and not self.wave_player.playing
                self._input_devices = list_input_devices(refresh=can_reinit)
            except Exception as e:  # noqa: BLE001
                self._input_devices = []
                if hasattr(self, "status_lbl"):  # also runs while the UI is still being built
                    self.status_lbl.setText(f"오디오 장치 조회 오류: {e}")
            self.cb_dev.blockSignals(True)
            self.cb_dev.clear()
            for d in self._input_devices:
                self.cb_dev.addItem(d.label)
            self.cb_dev.blockSignals(False)
            self._on_dev_changed(self.cb_dev.currentIndex())

        def _on_dev_changed(self, idx: int):
            if 0 <= idx < len(self._input_devices):
                dev = self._input_devices[idx]
                mx = max(1, min(32, dev.max_channels))
                self.spin_rec_ch.setRange(1, mx)
                self.spin_rec_ch.setValue(mx)
                self.btn_rec_start.setText(f"●  {mx}채널 녹음 시작")
                # Auto-match device default samplerate (e.g. 44100 Hz for Matribox, 48000 Hz for X32)
                sr_txt = f"{dev.default_samplerate} Hz"
                if self.cb_rec_sr.findText(sr_txt) >= 0:
                    self.cb_rec_sr.setCurrentText(sr_txt)
            else:
                self.spin_rec_ch.setRange(1, 32)

        def _osc_discover(self):
            self.btn_osc_scan.setEnabled(False)
            self.lbl_osc_status.setText("X32 검색 중…")

            def scan():
                devs = discover_x32(timeout=1.4)
                self.signals.finished.emit("osc_scan", devs)

            threading.Thread(target=scan, daemon=True).start()

        def _osc_toggle_connect(self):
            if self.osc_client and self.osc_client.connected:
                self.osc_client.close()
                self.osc_client = None
                self.lbl_osc_status.setText("● 연결 안 됨")
                self.lbl_osc_status.setStyleSheet("color: #94A3B8; font-size: 12px;")
                self.btn_osc_conn.setText("OSC 연결")
                return

            ip = self.ed_x32_ip.text().strip()
            if not ip:
                QMessageBox.information(self, "안내", "X32 IP 주소를 입력하거나 '자동 검색'을 눌러주세요.")
                return
            self.btn_osc_conn.setEnabled(False)
            self.lbl_osc_status.setText(f"연결 중 ({ip})…")

            def do_conn():
                cli = X32OscClient(ip)
                try:
                    info = cli.connect(timeout=2.0)
                    self.signals.finished.emit("osc_connected", (cli, info))
                except Exception as e:  # noqa: BLE001
                    self.signals.finished.emit("osc_failed", str(e))

            threading.Thread(target=do_conn, daemon=True).start()

        def _rec_start(self):
            if self.recorder is not None or self._busy():
                return
            idx = self.cb_dev.currentIndex()
            if not (0 <= idx < len(self._input_devices)):
                QMessageBox.warning(self, "오디오 장치 없음", "사용 가능한 오디오 입력 장치가 없습니다.")
                return
            dev = self._input_devices[idx]
            n_ch = int(self.spin_rec_ch.value())
            sr = 48000 if self.cb_rec_sr.currentText().startswith("48000") else 44100
            try:
                rec = MultitrackRecorder(
                    device_index=dev.index,
                    channels=n_ch,
                    samplerate=sr,
                    osc_client=self.osc_client,
                    apply_osc_mute=self.chk_osc_mute.isChecked(),
                )
                sess_dir = rec.start()
            except Exception as e:  # noqa: BLE001
                QMessageBox.critical(self, "녹음 시작 오류", f"{type(e).__name__}: {e}")
                return

            self.recorder = rec
            self.btn_rec_start.setEnabled(False)
            self.btn_rec_stop_mix.setEnabled(True)
            self.btn_rec_stop_only.setEnabled(True)
            self.cb_dev.setEnabled(False)
            self.spin_rec_ch.setEnabled(False)
            self.cb_rec_sr.setEnabled(False)
            self.lbl_rec_timer.setStyleSheet("color: #EF4444;")
            self.status_lbl.setText(f"녹음 중 ({n_ch}ch, {sr} Hz) → {sess_dir.name}")
            self._meter_timer.start()

        def _rec_stop(self, auto_mix: bool):
            if self.recorder is None:
                return
            rec = self.recorder
            self.recorder = None
            self.btn_rec_start.setEnabled(True)
            self.btn_rec_stop_mix.setEnabled(False)
            self.btn_rec_stop_only.setEnabled(False)
            self.cb_dev.setEnabled(True)
            self.spin_rec_ch.setEnabled(True)
            self.cb_rec_sr.setEnabled(True)
            self.lbl_rec_timer.setStyleSheet("color: #94A3B8;")

            sess_dir, meta = rec.stop()
            if rec.error:
                QMessageBox.warning(self, "녹음 경고", f"녹음 중 오류가 있었습니다: {rec.error}")
            if meta.get("frames", 0) < rec.samplerate // 2:
                QMessageBox.information(self, "안내", "녹음 길이가 너무 짧아 분석을 건너뜁니다.")
                return

            self._auto_render_once = auto_mix
            self._set_workspace_mode(0)
            self._load([str(sess_dir)])

        def _tick_live_meters(self):
            n_ch = int(self.spin_rec_ch.value())
            osc_on = bool(self.osc_client and self.osc_client.connected)
            if osc_on and self.osc_client is not None:
                names, on_mask, _ = self.osc_client.snapshot_state(n_ch)
            else:
                names = [f"Ch{i + 1:02d}" for i in range(n_ch)]
                on_mask = [True] * n_ch

            if self.recorder is not None:
                peaks = self.recorder.get_peaks_db()
                el = int(self.recorder.elapsed_s)
                hh, mm, ss = el // 3600, (el % 3600) // 60, el % 60
                mb = self.recorder.bytes_written / (1024 * 1024)
                drop = f"  ⚠ 드롭 {self.recorder.dropped_blocks}" if self.recorder.dropped_blocks else ""
                self.lbl_rec_timer.setText(f"● {hh:02d}:{mm:02d}:{ss:02d}   ·   {mb:.1f} MB{drop}")
            else:
                peaks = np.full(n_ch, -120.0, dtype=np.float32)

            self.meter_bridge.set_state(n_ch, peaks, names, on_mask, osc_on)

        # ------------------------------------------------------------------ X-Live SD Auto-Detect
        def _init_sd_watch(self):
            self._known_drives = set(list_removable_drives())
            if self._known_drives:
                sessions = find_removable_xlive_sessions(list(self._known_drives))
                if sessions:
                    self._show_sd_banner(sessions, prompt=False)
            self._sd_timer.start()

        def _poll_sd_cards(self):
            cur = set(list_removable_drives())
            if cur == self._known_drives:
                return
            added = cur - self._known_drives
            self._known_drives = cur
            if added:
                sessions = find_removable_xlive_sessions(list(added))
                if sessions:
                    self._show_sd_banner(sessions, prompt=True)
            elif self.sd_banner.isVisible():
                # Check if previously shown SD card was ejected
                if not any(s.exists() for s in self._sd_sessions):
                    self._sd_sessions = []
                    self.sd_banner.setVisible(False)

        def _show_sd_banner(self, sessions: list[Path], prompt: bool):
            self._sd_sessions = sessions
            self.cb_sd_sess.clear()
            for s in sessions:
                self.cb_sd_sess.addItem(f"{s.name}  ({s.parent})")
            newest = sessions[0]
            self.lbl_sd_text.setText(f"X-Live SD카드 감지됨 ({len(sessions)}개 세션)")
            self.sd_banner.setVisible(True)
            if prompt and not self._busy() and self.recorder is None and self.project is None:
                ans = QMessageBox.question(
                    self,
                    "X-Live SD카드 감지",
                    f"X-Live SD카드에서 녹음 세션을 찾았습니다.\n\n"
                    f"최신 세션: {newest.name} ({newest.parent})\n\n"
                    f"바로 불러와서 분석할까요?",
                    QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                )
                if ans == QMessageBox.StandardButton.Yes:
                    self._load_detected_sd()

        def _load_detected_sd(self):
            idx = self.cb_sd_sess.currentIndex()
            if 0 <= idx < len(self._sd_sessions) and not self._busy():
                target = self._sd_sessions[idx]
                self.sd_banner.setVisible(False)
                self._set_workspace_mode(0)
                self._load([str(target)])

        # ------------------------------------------------------------------ Drag & Drop
        def dragEnterEvent(self, event):
            if event.mimeData().hasUrls() and not self._busy():
                event.acceptProposedAction()
                self.drop_zone.setProperty("dragging", True)
                self.drop_zone.style().unpolish(self.drop_zone)
                self.drop_zone.style().polish(self.drop_zone)

        def dragLeaveEvent(self, event):
            self.drop_zone.setProperty("dragging", False)
            self.drop_zone.style().unpolish(self.drop_zone)
            self.drop_zone.style().polish(self.drop_zone)

        def dropEvent(self, event):
            self.dragLeaveEvent(event)
            if self._busy():
                return
            paths = [u.toLocalFile() for u in event.mimeData().urls() if u.isLocalFile()]
            if paths:
                self._load(paths)

        # ------------------------------------------------------------------ Loading
        def open_folder_dialog(self):
            d = QFileDialog.getExistingDirectory(self, "X-Live 세션 폴더 또는 WAV 폴더 선택")
            if d:
                self._load([d])

        def open_files_dialog(self):
            fs, _ = QFileDialog.getOpenFileNames(
                self,
                "오디오 파일 선택",
                "",
                "Audio (*.wav *.WAV *.flac *.FLAC *.aif *.AIF *.aiff *.AIFF *.w64 *.W64 *.rf64 *.RF64);;All (*.*)",
            )
            if fs:
                self._load(fs)

        def _load(self, paths: list[str]):
            if self._busy():
                return
            self.status_lbl.setText("파일 스캔 중…")
            self.pct_lbl.setText("")
            self._run(lambda: self.signals.finished.emit("loaded", discover(paths)))

        def _apply_session_meta(self, p: Project) -> bool:
            """If the recording folder contains OSC ``session_meta.json``, apply channel names & mute state."""
            if not p.streams:
                return False
            meta_path = p.streams[0].files[0].parent / "session_meta.json"
            if not meta_path.is_file():
                return False
            try:
                meta = json.loads(meta_path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                return False
            names = meta.get("channel_names") or []
            ever = meta.get("ever_unmuted") or []
            osc_used = bool(meta.get("osc_connected"))
            use_names = self.chk_osc_names.isChecked()
            named_any = False
            for i, t in enumerate(p.tracks):
                if i < len(names) and names[i]:
                    t.name = names[i]
                    if osc_used and use_names:
                        g = guess_role(t.name)
                        if g != "other":
                            t.role = g
                            t.role_conf = None
                            named_any = True
                if osc_used and i < len(ever) and not ever[i]:
                    t.role = "unused"
                    t.role_conf = None
            return named_any

        def _handle_loaded(self, streams):
            self.project = Project(streams)
            self._excluded_keys.clear()
            self._focus_keys.clear()
            p = self.project
            has_osc_roles = self._apply_session_meta(p)
            self.session_pill.setText(
                f"{', '.join(s.label for s in streams)}  ·  {len(p.tracks)}트랙  ·  "
                f"{p.duration_s / 60:.1f}분  ·  {p.fs} Hz"
            )
            self.session_pill.setStyleSheet(
                "background-color: rgba(255, 255, 255, 0.12); color: #EDE9FE; "
                "border: 1px solid rgba(255, 255, 255, 0.28); border-radius: 11px; padding: 3px 11px; font-size: 11px;"
            )
            self.stack.setCurrentIndex(1)
            self._refresh_table()
            use_tpl = self.rb_tpl.isChecked() and not has_osc_roles
            self.hud.start("analyze")
            self._run(lambda: self._job_analyze(use_tpl))

        def _job_analyze(self, use_tpl: bool):
            tpl = None
            if use_tpl and DEFAULT_TPL.exists():
                try:
                    tpl = json.loads(DEFAULT_TPL.read_text(encoding="utf-8"))
                except (OSError, ValueError):
                    tpl = None
            # Tracks already named/assigned via OSC keep their roles; remaining "other" tracks get auto-classified
            analyze(self.project, self._emit_progress, self.cancel, auto_roles=tpl is None,
                    monitor=self._hud_monitor)
            n = self.project.apply_template(tpl) if tpl else None
            mute_silent(self.project)
            if tpl:
                probe.auto_roles(self.project)
            self._emit_progress(1.0, "보컬 남/여 판별 중…")
            probe.auto_voices(self.project)
            lines = []
            for i, t in enumerate(self.project.tracks, 1):
                conf = f" {t.role_conf * 100:.0f}%" if t.role_conf is not None else ""
                vox = "  VOX ♂" if t.voice == "male" else "  VOX ♀" if t.voice == "female" else ""
                why = f"  ({t.role_reason})" if t.role_reason else ""
                lines.append(f"CH{i:02d} {t.name[:12]:<12} → [{ROLES[t.role].label}]{conf}{vox}{why}")
            self.signals.hud.emit("roles", lines)
            self.signals.finished.emit("analyzed", n)

        # ------------------------------------------------------------------ Table
        def _select_mix_tracks(self, mode: str):
            if not self.project or self._busy():
                return
            self._excluded_keys.clear()
            for t in self.project.tracks:
                if t.role == "unused":
                    continue
                if mode == "none":
                    self._excluded_keys.add(t.key)
                elif mode == "vocals" and t.role not in VOCAL_ROLES:
                    self._excluded_keys.add(t.key)
                elif mode == "instruments" and t.role in VOCAL_ROLES:
                    self._excluded_keys.add(t.key)
            self._refresh_table()
            labels = {"all": "전체 트랙 선택", "none": "전체 트랙 해제",
                      "vocals": "보컬 트랙만 선택", "instruments": "악기 트랙만(MR) 선택"}
            self.status_lbl.setText(f"믹싱 대상 변경: {labels.get(mode, mode)}")

        def _clear_focus_tracks(self):
            if not self.project or self._busy():
                return
            self._focus_keys.clear()
            self._refresh_table()
            self.status_lbl.setText("트랙 강조(★)를 모두 해제했습니다.")

        def _update_mix_selection_badge(self):
            if not self.project:
                self.lbl_mix_sel.setText("")
                for b in (self.btn_inc_all, self.btn_inc_none, self.btn_inc_vox, self.btn_inc_inst):
                    b.setChecked(False)
                self.cb_focus_boost.setEnabled(False)
                self.btn_clear_focus.setEnabled(False)
                self.btn_clear_focus.setText("강조 없음")
                self.btn_clear_focus.setObjectName("")
                self.btn_clear_focus.style().unpolish(self.btn_clear_focus)
                self.btn_clear_focus.style().polish(self.btn_clear_focus)
                return
            usable = [t for t in self.project.tracks if t.role != "unused"]
            chosen = [t for t in usable if t.key not in self._excluded_keys]
            if not usable:
                self.lbl_mix_sel.setText("트랙 없음")
                return
            roles = {t.role for t in chosen}
            has_v = bool(roles & VOCAL_ROLES)
            has_i = bool(roles - VOCAL_ROLES)
            all_vox = [t for t in usable if t.role in VOCAL_ROLES]
            all_inst = [t for t in usable if t.role not in VOCAL_ROLES]
            is_all = len(chosen) == len(usable)
            is_none = len(chosen) == 0
            is_vox = bool(chosen) and bool(all_vox) and len(chosen) == len(all_vox) and has_v and not has_i
            is_inst = bool(chosen) and bool(all_inst) and len(chosen) == len(all_inst) and has_i and not has_v
            self.btn_inc_all.setChecked(is_all)
            self.btn_inc_none.setChecked(is_none)
            self.btn_inc_vox.setChecked(is_vox)
            self.btn_inc_inst.setChecked(is_inst)

            if is_none:
                tag = "선택 없음"
            elif has_v and not has_i:
                tag = "보컬만 맞춤"
            elif has_i and not has_v:
                tag = "악기만(MR) 맞춤"
            elif len(chosen) < len(usable):
                tag = "선택 조합 맞춤"
            else:
                tag = "전체 믹스"
            focused = [t for t in chosen if t.key in self._focus_keys]
            has_focus = bool(focused)
            self.cb_focus_boost.setEnabled(has_focus and not self._busy())
            self.btn_clear_focus.setEnabled(has_focus and not self._busy())
            self.btn_clear_focus.setText(f"★ 해제 ({len(focused)})" if has_focus else "강조 없음")
            self.btn_clear_focus.setObjectName("WarnBtn" if has_focus else "")
            self.btn_clear_focus.style().unpolish(self.btn_clear_focus)
            self.btn_clear_focus.style().polish(self.btn_clear_focus)
            ftag = f" · ★ {len(focused)}개 강조" if has_focus else ""
            self.lbl_mix_sel.setText(f"선택 {len(chosen)}/{len(usable)} · {tag}{ftag}")

        def _on_cell_clicked(self, row: int, col: int):
            if not self.project or self._busy():
                return
            cname = COLS[col]
            if cname not in ("mix", "focus"):
                return
            t = self.project.tracks[row]
            if t.role == "unused":
                return
            if cname == "mix":
                if t.key in self._excluded_keys:
                    self._excluded_keys.remove(t.key)
                    self.status_lbl.setText(f"믹싱 포함: {t.name}")
                else:
                    self._excluded_keys.add(t.key)
                    self.status_lbl.setText(f"믹싱 제외: {t.name}")
            elif cname == "focus":
                if t.key in self._focus_keys:
                    self._focus_keys.remove(t.key)
                    self.status_lbl.setText(f"강조 해제: {t.name}")
                else:
                    self._focus_keys.add(t.key)
                    self._excluded_keys.discard(t.key)  # starring a track also includes it
                    self.status_lbl.setText(f"★ 강조 적용: {t.name}")
            self._refresh_table()

        def _refresh_table(self):
            self._refreshing = True
            selected_rows = {idx.row() for idx in self.table.selectionModel().selectedRows()}
            self.table.setRowCount(0)
            if not self.project:
                self._refreshing = False
                self._update_review_badge()
                self._update_mix_selection_badge()
                return

            self.table.setRowCount(len(self.project.tracks))
            for i, t in enumerate(self.project.tracks):
                st = t.stats
                peak_val = st.peak_db if st and st.peak_db > -200 else None
                peak_txt = f"{peak_val:.1f} dB" if peak_val is not None else "-"
                lufs_txt = f"{st.loudness:.1f}" if st and st.loudness > -200 else "-"
                conf_txt = f"{t.role_conf * 100:.0f}%" if t.role_conf is not None else "수동"
                fix_txt = "● ON" if t.auto_fix else "○ OFF"
                trim_txt = f"{t.gain_db:+.1f}"
                pan_txt = _fmt_pan(t.pan)
                voice_txt = _fmt_voice(t)

                is_unused = t.role == "unused"
                is_excluded = (not is_unused) and (t.key in self._excluded_keys)
                is_focused = (not is_unused) and (not is_excluded) and (t.key in self._focus_keys)
                is_unsure = _unsure(t)
                mix_txt = "—" if is_unused else ("제외" if is_excluded else "● 포함")
                focus_txt = "—" if is_unused else ("★ ON" if is_focused else "—")

                vals = [
                    mix_txt,
                    focus_txt,
                    str(i + 1),
                    t.name,
                    f"   {ROLES[t.role].label}",
                    voice_txt,
                    conf_txt,
                    fix_txt,
                    trim_txt,
                    pan_txt,
                    peak_txt,
                    lufs_txt,
                ]
                for c, text in enumerate(vals):
                    cname = COLS[c]
                    item = QTableWidgetItem(text)
                    if cname in ("mix", "focus", "no", "voice", "conf", "fix", "trim", "pan", "peak", "lufs"):
                        item.setTextAlignment(Qt.AlignmentFlag.AlignCenter)
                    else:
                        item.setTextAlignment(Qt.AlignmentFlag.AlignVCenter | Qt.AlignmentFlag.AlignLeft)

                    if cname in ("no", "conf", "trim", "pan", "peak", "lufs"):
                        item.setFont(MONO_FONT)

                    if cname == "role":
                        item.setData(Qt.ItemDataRole.UserRole, t.role)
                    elif cname == "peak":
                        item.setData(Qt.ItemDataRole.UserRole, peak_val)
                        item.setTextAlignment(Qt.AlignmentFlag.AlignHCenter | Qt.AlignmentFlag.AlignTop)

                    # Color coding
                    if is_unused or is_excluded:
                        item.setForeground(QBrush(QColor("#526075")))
                    elif cname == "mix":
                        item.setForeground(QBrush(QColor("#38BDF8")))
                        item.setBackground(QBrush(QColor("#112233")))
                    elif cname == "focus":
                        if is_focused:
                            item.setForeground(QBrush(QColor("#FCD34D")))
                            item.setBackground(QBrush(QColor("#2F230D")))
                        else:
                            item.setForeground(QBrush(QColor("#526075")))
                    elif is_focused and cname == "name":
                        item.setForeground(QBrush(QColor("#FCD34D")))
                    elif is_unsure and cname in ("name", "role", "voice", "conf"):
                        item.setForeground(QBrush(QColor("#FBBF24")))
                    elif cname == "fix":
                        item.setForeground(QBrush(QColor("#22C55E" if t.auto_fix else "#64748B")))
                    elif cname == "peak" and peak_val is not None and peak_val > -1.0:
                        item.setForeground(QBrush(QColor("#EF4444")))

                    self.table.setItem(i, c, item)

            for r in selected_rows:
                if 0 <= r < self.table.rowCount():
                    self.table.selectRow(r)
            self._refreshing = False
            self._update_review_badge()
            self._update_mix_selection_badge()

        def _update_review_badge(self):
            if not self.project:
                self.btn_review.setVisible(False)
                return
            todo = [t for t in self.project.tracks if _unsure(t)]
            self.btn_review.setVisible(bool(todo))
            if todo:
                self.btn_review.setText(f"확인 필요 트랙 ({len(todo)})")

        def _on_cell_double_clicked(self, row: int, col: int):
            if not self.project or self._busy():
                return
            cname = COLS[col]
            t = self.project.tracks[row]

            if cname == "fix":
                t.auto_fix = not t.auto_fix
                self._refresh_table()
                self.table.selectRow(row)
                return
            if cname == "voice":
                if t.role in VOCAL_ROLES:
                    t.voice = {"male": "female", "female": "mixed"}.get(t.voice, "male")
                    t.voice_conf = None
                    self._refresh_table()
                    self.table.selectRow(row)
                return
            if cname == "role":
                cb = QComboBox(self.table)
                cb.addItems(ROLE_LABELS)
                cb.setCurrentText(ROLES[t.role].label)

                def apply_role(label: str):
                    t.role = LABEL_TO_KEY[label]
                    t.role_conf = None
                    self.table.removeCellWidget(row, col)
                    self._refresh_table()
                    self.table.selectRow(row)

                cb.activated.connect(lambda _: apply_role(cb.currentText()))
                self.table.setCellWidget(row, col, cb)
                cb.showPopup()
                return
            if cname in ("name", "trim", "pan"):
                ed = QLineEdit(self.table)
                cur_val = {"name": t.name, "trim": f"{t.gain_db:g}", "pan": _fmt_pan(t.pan)}[cname]
                ed.setText(cur_val)
                ed.selectAll()
                done = [False]

                def commit():
                    if done[0]:
                        return
                    done[0] = True
                    v = ed.text()
                    try:
                        if cname == "name":
                            t.name = v.strip() or t.name
                        elif cname == "trim":
                            t.gain_db = max(-24.0, min(24.0, float(v)))
                        elif cname == "pan":
                            t.pan = _parse_pan(v)
                    except (ValueError, KeyError, IndexError):
                        pass
                    self.table.removeCellWidget(row, col)
                    self._refresh_table()
                    self.table.selectRow(row)

                ed.returnPressed.connect(commit)
                ed.editingFinished.connect(commit)
                self.table.setCellWidget(row, col, ed)
                ed.setFocus()

        def _on_table_context_menu(self, pos):
            if not self.project or self._busy():
                return
            rows = sorted({idx.row() for idx in self.table.selectionModel().selectedRows()})
            if not rows:
                idx = self.table.indexAt(pos)
                if idx.isValid():
                    rows = [idx.row()]
                    self.table.selectRow(idx.row())
                else:
                    return

            menu = QMenu(self)
            act_play = QAction("▶  선택 트랙 들어보기", self)
            act_play.triggered.connect(lambda: self.play_track(self.project.tracks[rows[0]]))
            menu.addAction(act_play)

            role_sub = menu.addMenu("역할 변경")
            for label in ROLE_LABELS:
                a = QAction(label, self)
                a.triggered.connect(lambda _=False, lbl=label: self._set_rows_role(rows, lbl))
                role_sub.addAction(a)

            menu.addSeparator()
            act_fix_on = QAction("자동보정 켜기", self)
            act_fix_on.triggered.connect(lambda: self._set_rows_fix(rows, True))
            act_fix_off = QAction("자동보정 끄기", self)
            act_fix_off.triggered.connect(lambda: self._set_rows_fix(rows, False))
            act_unused = QAction("사용 안 함(Mute)으로 설정", self)
            act_unused.triggered.connect(lambda: self._set_rows_role(rows, ROLES["unused"].label))
            act_reset = QAction("트림 / 팬 초기화", self)
            act_reset.triggered.connect(lambda: self._reset_rows_trim_pan(rows))

            menu.addAction(act_fix_on)
            menu.addAction(act_fix_off)
            menu.addAction(act_unused)
            menu.addSeparator()
            menu.addAction(act_reset)
            menu.exec(self.table.viewport().mapToGlobal(pos))

        def _set_rows_role(self, rows: list[int], label: str):
            for r in rows:
                t = self.project.tracks[r]
                t.role = LABEL_TO_KEY[label]
                t.role_conf = None
            self._refresh_table()

        def _set_rows_fix(self, rows: list[int], on: bool):
            for r in rows:
                self.project.tracks[r].auto_fix = on
            self._refresh_table()

        def _reset_rows_trim_pan(self, rows: list[int]):
            for r in rows:
                self.project.tracks[r].gain_db = 0.0
                self.project.tracks[r].pan = None
            self._refresh_table()

        def _apply_bulk(self):
            if not self.project or self._busy():
                return
            rows = sorted({idx.row() for idx in self.table.selectionModel().selectedRows()})
            if not rows:
                return
            self._set_rows_role(rows, self.bulk_role.currentText())

        # ------------------------------------------------------------------ Listening & Review
        def play_track(self, t):
            if not sys.platform.startswith("win"):
                QMessageBox.information(self, "안내", "듣기 기능은 Windows에서만 지원됩니다.")
                return
            import winsound

            try:
                stop_sound()
                sf.write(str(LISTEN_WAV), probe.loudest_excerpt(self.project, t.key), self.project.fs, subtype="PCM_16")
                winsound.PlaySound(str(LISTEN_WAV), winsound.SND_FILENAME | winsound.SND_ASYNC)
            except Exception as e:  # noqa: BLE001
                QMessageBox.critical(self, "듣기 오류", f"{type(e).__name__}: {e}")

        def _play_selected(self):
            if not self.project or self._busy():
                return
            rows = sorted({idx.row() for idx in self.table.selectionModel().selectedRows()})
            if rows:
                self.play_track(self.project.tracks[rows[0]])

        def _open_review_manual(self):
            if not self.project or self._busy():
                return
            todo = [t for t in self.project.tracks if _unsure(t)]
            if todo:
                self._launch_review(todo, allow_auto_start=False)

        def _launch_review(self, todo: list, allow_auto_start: bool = True):
            dlg = ReviewDialog(self, todo)
            dlg.exec()
            self._refresh_table()
            left = sum(_unsure(t) for t in self.project.tracks)
            if not left:
                self.status_lbl.setText("확인 완료. '믹싱 / 마스터링 시작'을 누르세요.")
            else:
                self.status_lbl.setText(f"확인 안 한 트랙 {left}개(노란색)가 남았습니다. 그대로 시작해도 됩니다.")
            if allow_auto_start and dlg.proceed_auto and (self.chk_auto_go.isChecked() or self._auto_render_once):
                self._auto_render_once = False
                self.start_render(False)

        # ------------------------------------------------------------------ Templates
        def save_template(self):
            if not self.project or self._busy():
                return
            f, _ = QFileDialog.getSaveFileName(self, "역할 템플릿 저장", "x32_roles.json", "역할 템플릿 (*.json)")
            if f:
                Path(f).write_text(json.dumps(self.project.to_template(), ensure_ascii=False, indent=2), encoding="utf-8")
                self.status_lbl.setText(f"템플릿 저장 완료: {Path(f).name}")

        def save_default(self):
            if not self.project or self._busy():
                return
            DEFAULT_TPL.parent.mkdir(parents=True, exist_ok=True)
            DEFAULT_TPL.write_text(json.dumps(self.project.to_template(), ensure_ascii=False, indent=2), encoding="utf-8")
            self.status_lbl.setText(f"기본 템플릿 저장 완료 — 다음부터 폴더를 열면 자동 적용됩니다.")

        def load_template(self):
            if self._busy():
                return
            if not self.project:
                QMessageBox.information(self, "안내", "먼저 녹음 폴더나 파일을 여세요.")
                return
            f, _ = QFileDialog.getOpenFileName(self, "역할 템플릿 불러오기", "", "역할 템플릿 (*.json)")
            if f:
                try:
                    n = self.project.apply_template(json.loads(Path(f).read_text(encoding="utf-8")))
                    if self.project.analyzed:
                        mute_silent(self.project)
                except Exception as e:  # noqa: BLE001
                    QMessageBox.critical(self, "템플릿 오류", str(e))
                    return
                self._refresh_table()
                self.status_lbl.setText(f"템플릿 적용 완료: {n}개 트랙")

        # ------------------------------------------------------------------ Render & Cut
        def _pick_reference(self):
            f, _ = QFileDialog.getOpenFileName(
                self, "레퍼런스 오디오 파일", str(Path.home() / "Music"),
                "오디오 (*.wav *.flac *.mp3 *.m4a *.aac *.ogg *.opus);;모든 파일 (*)")
            if f:
                self.ed_ref.setText(f)
                self._analyze_reference()

        def _analyze_reference(self):
            src = self.ed_ref.text().strip()
            if not src:
                self.ref_profile = None
                self.sld_ref.setEnabled(False)
                self.chk_ref_loud.setEnabled(False)
                self.lbl_ref.setText("레퍼런스 없음")
                return
            if self._busy():
                return
            self.ref_profile = None
            self.sld_ref.setEnabled(False)
            self.chk_ref_loud.setEnabled(False)
            self.lbl_ref.setText("레퍼런스 분석 중… (유튜브는 내려받아 분석 후 즉시 삭제합니다)")
            from . import reference

            def job():
                try:
                    prof = reference.load_reference(src, self._emit_progress)
                except reference.ReferenceError as e:
                    self.signals.finished.emit("ref_failed", str(e))
                    return
                self.signals.finished.emit("ref_ready", prof)

            self._run(job)

        def _collect_settings(self, preview: bool) -> MixSettings | None:
            try:
                start_txt = self.ed_start.text().strip()
                start = parse_time(start_txt) if start_txt else 0.0
                dur_txt = self.ed_dur.text().strip()
                dur = 30.0 if preview else (parse_time(dur_txt) if dur_txt else None)
                reverb_db = float(self.spin_reverb.value())
            except ValueError:
                QMessageBox.critical(self, "입력 오류", "구간 시작/길이는 '0:00' 또는 초 단위 숫자로 입력하세요.")
                return None
            if start < 0 or (dur is not None and dur <= 0):
                QMessageBox.critical(self, "입력 오류", "구간 시작은 0 이상, 길이는 0보다 커야 합니다.")
                return None
            fmt_key = FORMATS[self.cb_fmt.currentText()]
            inc_keys = None
            if self.project and self._excluded_keys:
                inc_keys = [t.key for t in self.project.tracks
                            if t.role != "unused" and t.key not in self._excluded_keys]
                if not inc_keys:
                    QMessageBox.information(self, "안내", "믹싱할 트랙을 최소 1개 이상 선택해 주세요.")
                    return None
            focus_keys = None
            if self.project and self._focus_keys:
                focus_keys = [t.key for t in self.project.tracks
                              if t.role != "unused" and t.key in self._focus_keys and t.key not in self._excluded_keys] or None
            return MixSettings(
                target_lufs=TARGETS[self.cb_target.currentText()],
                reverb=self.chk_reverb.isChecked(),
                reverb_db=reverb_db,
                glue=self.chk_glue.isChecked(),
                start_s=start,
                duration_s=dur,
                fmt="wav24" if fmt_key == "mp3" else fmt_key,
                export_stems=self.chk_stems.isChecked() and not preview,
                auto_fix=self.chk_autofix.isChecked(),
                room=self.chk_room.isChecked(),
                edrum=self.chk_edrum.isChecked(),
                auto_level=self.chk_autolevel.isChecked(),
                reference=self.ref_profile,
                ref_strength=self.sld_ref.value() / 100.0,
                ref_loudness=self.chk_ref_loud.isChecked(),
                include_keys=inc_keys,
                focus_keys=focus_keys,
                focus_boost_db=FOCUS_BOOSTS[self.cb_focus_boost.currentText()],
            )

        def start_render(self, preview: bool):
            if not self.project or self._busy():
                return
            if not self.project.analyzed:
                QMessageBox.information(self, "안내", "분석이 끝난 뒤 렌더할 수 있습니다.")
                return
            st = self._collect_settings(preview)
            if st is None:
                return
            ext = ".flac" if st.fmt == "flac" else ".wav"
            first = self.project.streams[0].files[0]
            xlive = self.project.streams[0].is_xlive
            work_dir = Path.home() / "Music" / "X32AutoMix"
            save_txt = self.ed_out_dir.text().strip()
            save_dir = Path(os.path.expandvars(os.path.expanduser(save_txt))) if save_txt else desktop_dir()
            try:
                work_dir.mkdir(parents=True, exist_ok=True)
                save_dir.mkdir(parents=True, exist_ok=True)
                probe_f = save_dir / ".x32automix_write_test"
                probe_f.write_bytes(b"")
                probe_f.unlink()
            except OSError as e:
                QMessageBox.critical(self, "저장 폴더 오류", f"이 폴더에 저장할 수 없습니다:\n{save_dir}\n\n{e}")
                return
            user_stem = sanitize_filename(self.ed_out_name.text())
            stem = user_stem or ((first.parent.name if xlive else first.stem) + "_automix")
            if preview:
                stem = (user_stem or (first.parent.name if xlive else first.stem)) + "_preview"
            mp3 = FORMATS[self.cb_fmt.currentText()] == "mp3"
            out, final = plan_outputs(save_dir, work_dir, stem, ext, mp3)
            save_prefs({"out_dir": str(save_dir)})
            self.hud.start()
            self._run(lambda: self._job_render(st, out, final if mp3 else None))

        def _pick_out_dir(self):
            cur = self.ed_out_dir.text().strip() or str(desktop_dir())
            d = QFileDialog.getExistingDirectory(self, "결과를 저장할 폴더 선택", cur)
            if d:
                self.ed_out_dir.setText(str(Path(d)))
                save_prefs({"out_dir": str(Path(d))})

        def _job_render(self, st: MixSettings, out: Path, mp3_out: Path | None = None):
            rep = render(self.project, st, out, self._emit_progress, self.cancel, monitor=self._hud_monitor)
            if mp3_out is not None:
                self._emit_progress(1.0, "MP3로 저장 중…")
                rep["mp3"] = str(export_section(out, 0, 1e9, "mp3", fade_s=0.0, out=mp3_out))
            self.signals.finished.emit("rendered", (out, rep))

        def export_cut(self):
            if self._busy():
                return
            src = self.last_output
            if src is None or not src.exists():
                f, _ = QFileDialog.getOpenFileName(
                    self, "자를 믹스 파일 선택", "", "Audio (*.wav *.flac *.mp3);;All (*.*)"
                )
                if not f:
                    return
                src = Path(f)
                self.last_output = src
                self.lbl_cut_src.setText(f"대상: {src.name}")
            try:
                a = parse_time(self.ed_cut_a.text() or "0")
                b = parse_time(self.ed_cut_b.text()) if self.ed_cut_b.text().strip() else float("inf")
            except ValueError:
                QMessageBox.critical(self, "입력 오류", "시작/끝은 3:25 또는 205처럼 입력하세요.")
                return
            if b <= a:
                QMessageBox.critical(self, "입력 오류", "끝 시간이 시작 시간보다 뒤여야 합니다.")
                return
            fmt = "mp3" if self.cb_cut_fmt.currentText() == "MP3" else "wav"
            self.status_lbl.setText("구간 내보내는 중…")
            self._run(lambda: self.signals.finished.emit("exported", export_section(src, a, min(b, 1e9), fmt)))

        # ------------------------------------------------------------------ Worker plumbing
        def _busy(self) -> bool:
            return self.worker is not None and self.worker.is_alive()

        def _set_busy_ui(self, busy: bool):
            for w in self._action_widgets:
                w.setEnabled(not busy)
            self.btn_cancel.setEnabled(busy)

        def _run(self, fn):
            self.cancel.clear()
            self._set_busy_ui(True)

            def wrap():
                try:
                    fn()
                except Cancelled:
                    self.signals.cancelled.emit()
                except SourceError as e:
                    self.signals.error.emit(str(e))
                except Exception as e:  # noqa: BLE001
                    self.signals.error.emit(f"{type(e).__name__}: {e}")

            self.worker = threading.Thread(target=wrap, daemon=True)
            self.worker.start()

        def _hud_monitor(self, kind: str, data):
            # render thread: turn raw blocks into small display data, ~30 updates/s at most
            if kind == "analyze_block":
                now = time.monotonic()
                if now - self._hud_last < 0.033:
                    return
                self._hud_last = now
                from .hud import spectrum_bands

                lv, summed = data
                self.signals.hud.emit("bands", ("scan", spectrum_bands(summed, self.project.fs)))
                self.signals.hud.emit("levels", lv)
                return
            if kind == "master_block":
                now = time.monotonic()
                if now - self._hud_last < 0.033:
                    return
                self._hud_last = now
                from .hud import spectrum_bands

                before, after = data
                self.signals.hud.emit("bands_pair", (spectrum_bands(before, self.project.fs),
                                                     spectrum_bands(after, self.project.fs)))
                return
            if kind != "block":
                self.signals.hud.emit(kind, data)
                return
            now = time.monotonic()
            if now - self._hud_last < 0.033:
                return
            self._hud_last = now
            mix, levels, stage = data
            from .hud import spectrum_bands

            self.signals.hud.emit("bands", (stage, spectrum_bands(mix, self.project.fs)))
            if levels:
                self.signals.hud.emit("levels", levels)

        def _emit_progress(self, frac: float, msg: str):
            now = time.monotonic()
            if now - self._last_progress >= 0.08 or frac >= 1.0:
                self._last_progress = now
                self.signals.progress.emit(frac, msg)

        def _on_progress(self, frac: float, msg: str):
            self.prog.setValue(int(max(0.0, min(1.0, frac)) * 1000))
            self.status_lbl.setText(msg)
            self.pct_lbl.setText(f"{int(max(0.0, min(1.0, frac)) * 100)}%")
            if self.hud.isVisible():
                self.hud.on_progress(frac, msg)

        def _on_finished(self, kind: str, data):
            if kind == "waveform_loaded":
                wf: WaveformData = data
                self._wave_path = wf.path
                self.last_output = wf.path
                self.lbl_cut_src.setText(f"대상: {wf.path.name}")
                self.lbl_wave_file.setText(
                    f"{wf.path.name}  ·  {_fmt_timecode(wf.duration_s)}  ·  {wf.samplerate} Hz  ·  {wf.channels}ch"
                )
                self.wave_canvas.set_waveform(wf)
                return
            if kind == "waveform_failed":
                self.lbl_wave_file.setText(f"파형 로드 실패: {data}")
                return
            if kind == "osc_scan":
                self.btn_osc_scan.setEnabled(True)
                if data:
                    dev = data[0]
                    self.ed_x32_ip.setText(dev.ip)
                    self.lbl_osc_status.setText(f"발견: {dev.label}")
                    self._osc_toggle_connect()
                else:
                    self.lbl_osc_status.setText("● X32를 찾지 못했습니다 (IP 직접 입력 가능)")
                return
            if kind == "osc_connected":
                cli, info = data
                self.osc_client = cli
                self.btn_osc_conn.setEnabled(True)
                self.btn_osc_conn.setText("연결 해제")
                self.lbl_osc_status.setText(f"연결됨: {info.label}")
                self.lbl_osc_status.setStyleSheet("color: #2E9E5B; font-size: 11px; font-weight: 600;")
                self._meter_timer.start()
                return
            if kind == "osc_failed":
                self.btn_osc_conn.setEnabled(True)
                self.lbl_osc_status.setText("● 연결 실패")
                self.lbl_osc_status.setStyleSheet("color: #F87171; font-size: 12px;")
                QMessageBox.warning(self, "OSC 연결 실패", data)
                return

            if self.worker is not None:
                self.worker.join(timeout=2)
            self._set_busy_ui(False)

            if kind == "ref_ready":
                self.ref_profile = data
                self.sld_ref.setEnabled(True)
                self.chk_ref_loud.setEnabled(True)
                self.lbl_ref.setText("레퍼런스: " + data.summary())
                self.status_lbl.setText("레퍼런스 분석 완료 — 믹스에 반영됩니다.")
                return
            if kind == "ref_failed":
                self.ref_profile = None
                self.sld_ref.setEnabled(False)
                self.chk_ref_loud.setEnabled(False)
                self.lbl_ref.setText("레퍼런스 실패")
                QMessageBox.warning(self, "레퍼런스", data)
                return

            if kind == "loaded":
                self._handle_loaded(data)
            elif kind == "analyzed":
                if self.hud.isVisible():
                    self.hud.finish(True)
                self.prog.setValue(1000)
                self.pct_lbl.setText("100%")
                self._refresh_table()
                todo = [t for t in self.project.tracks if _unsure(t)]
                if data is not None:
                    self.status_lbl.setText(
                        f"분석 완료 — 기본 템플릿을 {data}개 트랙에 적용했습니다. 확인 후 믹싱을 시작하세요."
                    )
                else:
                    tr = self.project.tracks
                    unused = sum(t.role == "unused" for t in tr)
                    guessed = sum(t.role_conf is not None for t in tr)
                    self.status_lbl.setText(
                        f"분석 완료 — 무음 {unused}개 제외, {guessed}개 자동 판별 (확인 필요 {len(todo)}개)."
                    )
                if todo:
                    QTimer.singleShot(60, lambda: self._launch_review(todo, allow_auto_start=True))
                elif self.chk_auto_go.isChecked() or self._auto_render_once:
                    self._auto_render_once = False
                    QTimer.singleShot(60, lambda: self.start_render(False))
            elif kind == "rendered":
                out, rep = data
                if self.hud.isVisible():
                    self.hud.finish(True)
                self.last_output = out
                self.btn_open_out.setEnabled(True)
                self.lbl_cut_src.setText(f"대상: {out.name}")
                self._load_waveform_async(out)
                self.prog.setValue(1000)
                self.pct_lbl.setText("100%")
                self.status_lbl.setText(
                    f"완료: {out.name}  ({rep['result_lufs']} LUFS, 피크 {rep['result_peak_db']} dBFS)"
                )
                shown = Path(rep.get("mp3") or out)
                self.last_saved = shown
                self.status_lbl.setText(
                    f"완료: {shown}  ({rep['result_lufs']} LUFS, 피크 {rep['result_peak_db']} dBFS)"
                )
                QMessageBox.information(
                    self,
                    "믹싱 완료",
                    f"저장 위치:\n{shown}\n\n결과 음량: {rep['result_lufs']} LUFS\n피크: {rep['result_peak_db']} dBFS\n"
                    f"설정 리포트: {out.with_suffix('.report.txt')}",
                )
            elif kind == "exported":
                self.status_lbl.setText(f"구간 저장 완료: {data}")
                open_folder(data.parent)

        def _on_cancelled(self):
            if self.worker is not None:
                self.worker.join(timeout=2)
            if self.hud.isVisible():
                self.hud.finish(False)
            self._set_busy_ui(False)
            self.prog.setValue(0)
            self.pct_lbl.setText("")
            self.status_lbl.setText("작업을 취소했습니다.")

        def _on_error(self, msg: str):
            if self.worker is not None:
                self.worker.join(timeout=2)
            if self.hud.isVisible():
                self.hud.finish(False)
            self._set_busy_ui(False)
            self.status_lbl.setText(f"오류: {msg}")
            QMessageBox.critical(self, "오류", msg)

        def closeEvent(self, event):
            stop_sound()
            self._stop_wave_playback()
            if self.recorder is not None:
                ans = QMessageBox.question(
                    self,
                    "녹음 중 종료",
                    "현재 32채널 녹음 중입니다. 녹음을 저장하고 종료할까요?",
                    QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
                )
                if ans != QMessageBox.StandardButton.Yes:
                    event.ignore()
                    return
                self.recorder.stop()
                self.recorder = None
            if self.osc_client is not None:
                self.osc_client.close()
                self.osc_client = None
            if not self._busy():
                event.accept()
                return
            ans = QMessageBox.question(
                self,
                "종료",
                "작업 중입니다. 취소하고 종료할까요?",
                QMessageBox.StandardButton.Yes | QMessageBox.StandardButton.No,
            )
            if ans != QMessageBox.StandardButton.Yes:
                event.ignore()
                return
            self.cancel.set()
            self.status_lbl.setText("취소하고 정리하는 중…")
            event.ignore()
            QTimer.singleShot(100, self._close_when_idle)

        def _close_when_idle(self):
            if self._busy():
                QTimer.singleShot(100, self._close_when_idle)
            else:
                self.close()

    return QApplication, MainWindow


def main():
    if sys.platform.startswith("win"):
        try:
            import ctypes

            ctypes.windll.shell32.SetCurrentProcessExplicitAppUserModelID("x32automix.desktop.app")
        except Exception:  # noqa: BLE001
            pass
    QApplication, MainWindow = _build_qt_app()
    from PySide6.QtGui import QIcon

    app = QApplication(sys.argv)
    app.setStyle("Fusion")
    from PySide6.QtGui import QColor, QPalette

    from .theme import POPUP, TEXT, glass_qss

    pal = app.palette()
    for role, col in ((QPalette.ColorRole.Window, POPUP), (QPalette.ColorRole.Base, "#1F1846"),
                      (QPalette.ColorRole.WindowText, TEXT), (QPalette.ColorRole.Text, TEXT),
                      (QPalette.ColorRole.ButtonText, TEXT), (QPalette.ColorRole.Button, "#3A2F73"),
                      (QPalette.ColorRole.Highlight, "#8B5CF6"), (QPalette.ColorRole.ToolTipBase, POPUP),
                      (QPalette.ColorRole.ToolTipText, TEXT)):
        pal.setColor(role, QColor(col))
    app.setPalette(pal)
    app.setStyleSheet(glass_qss(DARK_QSS))
    icon_path = Path(__file__).with_name("icon.png")
    if icon_path.is_file():
        icon = QIcon(str(icon_path))
        app.setWindowIcon(icon)
    else:
        icon = QIcon()
    win = MainWindow()
    if not icon.isNull():
        win.setWindowIcon(icon)
    win.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
