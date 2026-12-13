"""Futuristic "mix core" HUD shown over the main window while a mix renders.

Everything on it is driven by real render data: the progress callback, the strip plans,
per-channel levels and the spectrum of the blocks the engine is writing.
"""
from __future__ import annotations

import math
import re
import time

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QFont, QPainter, QPen, QRadialGradient
from PySide6.QtWidgets import QPushButton, QWidget

from .roles import ROLES

CYAN = QColor(0, 229, 255)
CYAN_DIM = QColor(0, 150, 180)
AMBER = QColor(255, 176, 32)
RED = QColor(255, 70, 85)
TEXT = QColor(190, 235, 245)
BG = QColor(3, 9, 16, 240)

STAGES = ["CHANNEL STRIPS", "AUTO BALANCE", "MIX BUS + VERB", "BUS GLUE", "MASTER / LIMIT", "EXPORT"]
N_BANDS = 48
_EDGES = np.geomspace(40, 16000, N_BANDS + 1)
_FFT_N = 4096
_WIN = np.hanning(_FFT_N)


# ------------------------------------------------------------------ theme

_ACCENTS = {"2680EB": "00C8E8", "1473E6": "00A9C9", "0D66D0": "0090AD", "264366": "0B3F4F"}


def futurize_qss(qss: str) -> str:
    """Recolor the neutral grey/blue stylesheet into a dark navy + cyan HUD palette."""

    def sub(m: re.Match) -> str:
        h = m.group(1).upper()
        if h in _ACCENTS:
            return "#" + _ACCENTS[h]
        r, g, b = (int(h[i:i + 2], 16) for i in (0, 2, 4))
        if max(r, g, b) - min(r, g, b) > 8:
            return m.group(0)  # status colors (red/amber/green) stay
        v = r
        if v < 0x70:
            r, g, b = int(v * 0.42), int(v * 0.72 + 2), int(v * 0.95 + 6)
        elif v < 0xFF:
            r, g, b = int(v * 0.84), int(v * 0.97), v
        return f"#{r:02X}{g:02X}{b:02X}"

    return re.sub(r"#([0-9A-Fa-f]{6})\b", sub, qss)


# ------------------------------------------------------------------ data helpers (worker thread)

def spectrum_bands(stereo: np.ndarray, fs: int) -> np.ndarray:
    """dB level of N_BANDS log-spaced bands of the last _FFT_N samples."""
    x = stereo.mean(axis=1) if stereo.ndim == 2 else stereo
    x = x[-_FFT_N:]
    if len(x) < _FFT_N:
        x = np.pad(x, (_FFT_N - len(x), 0))
    mag = np.abs(np.fft.rfft(x * _WIN)) ** 2
    freqs = np.fft.rfftfreq(_FFT_N, 1 / fs)
    idx = np.clip(np.searchsorted(freqs, _EDGES), 1, len(mag) - 1)
    out = np.empty(N_BANDS)
    for i in range(N_BANDS):
        a, b = idx[i], max(idx[i + 1], idx[i] + 1)
        out[i] = mag[a:b].mean()
    return 10 * np.log10(out / (_FFT_N / 4) ** 2 + 1e-12)


def plan_line(num: int, track, p) -> str:
    """One telemetry line describing what the engine applies to a channel."""
    role = ROLES[track.role].label if track.role in ROLES else track.role
    parts = [f"CH{num:02d} {track.name[:12]:<12} [{role}]"]
    if track.voice in ("male", "female"):
        parts.append("VOX ♂" if track.voice == "male" else "VOX ♀")
    if p.hpf_hz:
        parts.append(f"HPF {p.hpf_hz:.0f}Hz")
    if p.lpf_hz:
        parts.append(f"LPF {p.lpf_hz / 1000:.1f}k")
    if p.eq:
        parts.append(f"EQ×{len(p.eq)}")
    if p.corrective_eq:
        parts.append("RES-CUT " + "/".join(f"{b.freq:.0f}" for b in p.corrective_eq))
    if p.delay or p.invert:
        parts.append(f"ALIGN {p.delay}smp" + (" Ø" if p.invert else ""))
    if p.debleed:
        parts.append("DE-BLEED")
    if p.exp_thr_db is not None:
        parts.append(f"EXP {p.exp_thr_db:.0f}")
    if p.gate_thr_db is not None:
        parts.append(f"GATE {p.gate_thr_db:.0f}")
    if p.comp_thr_db is not None:
        parts.append(f"COMP {p.comp_ratio:.1f}:1@{p.comp_thr_db:.0f}")
    if p.reverb_send_db is not None:
        parts.append(f"VERB {p.reverb_send_db:.0f}")
    return "  ".join(parts)


# ------------------------------------------------------------------ widget

class MixHud(QWidget):
    abort = Signal()

    def __init__(self, parent: QWidget):
        super().__init__(parent)
        self.setAttribute(Qt.WidgetAttribute.WA_StyledBackground, False)
        self.hide()
        self.mono = QFont("Consolas", 10)
        self.mono.setStyleHint(QFont.StyleHint.Monospace)
        self.big = QFont("Bahnschrift", 40, QFont.Weight.DemiBold)
        self.btn = QPushButton("■  ABORT", self)
        self.btn.setCursor(Qt.CursorShape.PointingHandCursor)
        self.btn.setStyleSheet(
            "QPushButton{background:rgba(255,70,85,30);color:#FF4655;border:1px solid #FF4655;"
            "font:bold 11px Consolas;padding:6px 16px;letter-spacing:2px}"
            "QPushButton:hover{background:rgba(255,70,85,80)}"
        )
        self.btn.clicked.connect(self.abort.emit)
        self.timer = QTimer(self)
        self.timer.setInterval(33)
        self.timer.timeout.connect(self._tick)
        self.reset()

    # ---- state
    def reset(self):
        self.frac = 0.0
        self.shown = 0.0
        self.msg = ""
        self.stage = 0
        self.done = False
        self.t0 = time.monotonic()
        self.bands = np.full(N_BANDS, -90.0)
        self.target = np.full(N_BANDS, -90.0)
        self.caps = np.full(N_BANDS, -90.0)
        self.names: dict[str, str] = {}
        self.levels: dict[str, float] = {}
        self.shown_lv: dict[str, float] = {}
        self.lines: list[str] = []
        self.queue: list[str] = []
        self.typing = ""
        self.typed = 0
        self.faders_seen = False

    def start(self):
        self.reset()
        self.log("MIX CORE ONLINE · 렌더 엔진 연결")
        self.setGeometry(self.parentWidget().rect())
        self.raise_()
        self.show()
        self.timer.start()

    def finish(self, ok: bool):
        self.done = True
        self.frac = 1.0 if ok else self.frac
        self.log("MIX COMPLETE ✓ 저장 완료" if ok else "PROCESS HALTED")
        QTimer.singleShot(1400 if ok else 300, self._close)

    def _close(self):
        self.timer.stop()
        self.hide()

    def log(self, line: str):
        self.queue.append(line)

    # ---- inputs (GUI thread)
    def on_progress(self, frac: float, msg: str):
        self.frac = max(0.0, min(1.0, frac))
        self.msg = msg
        if "MP3" in msg:
            st = 5
        elif frac >= 0.85:
            st = 4
        elif frac >= 0.8:
            st = 3
        elif frac >= 0.4:
            st = 2
        else:
            st = 1 if self.faders_seen else 0
        if st != self.stage and not self.done:
            self.stage = st
            self.log(f"▶ STAGE {st + 1}/6  {STAGES[st]}")

    def on_data(self, kind: str, data):
        if kind == "plan":
            self.log(f"{len(data)} CHANNELS ARMED · 채널 스트립 구성")
            for i, (t, p) in enumerate(data, 1):
                self.names[t.key] = t.name
                self.log(plan_line(i, t, p))
        elif kind == "faders":
            self.faders_seen = True
            self.stage = 1
            self.log("▶ STAGE 2/6  AUTO BALANCE · 리드보컬 기준 페이더")
            for k, db in data.items():
                if math.isfinite(db):
                    self.log(f"   FADER {self.names.get(k, k)[:12]:<12} {db:+6.1f} dB")
        elif kind == "levels":
            self.levels.update(data)
        elif kind == "bands":
            self.target = data

    # ---- animation
    def _tick(self):
        self.shown += (self.frac - self.shown) * 0.12
        self.bands = np.maximum(self.target, self.bands - 1.8)
        self.caps = np.maximum(self.bands, self.caps - 0.5)
        for k, v in self.levels.items():
            cur = self.shown_lv.get(k, -90.0)
            self.shown_lv[k] = v if v > cur else cur - 1.2
        speed = 3 + len(self.queue) // 2
        if self.typed >= len(self.typing):
            if self.typing:
                self.lines.append(self.typing)
                self.lines = self.lines[-200:]
            self.typing = self.queue.pop(0) if self.queue else ""
            self.typed = 0
        else:
            self.typed += speed
        self.update()

    def resizeEvent(self, e):
        self.btn.move(self.width() - self.btn.sizeHint().width() - 24, 18)
        super().resizeEvent(e)

    # ---- painting
    def paintEvent(self, e):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        w, h = self.width(), self.height()
        t = time.monotonic() - self.t0
        p.fillRect(self.rect(), BG)

        # grid + scan line
        p.setPen(QPen(QColor(0, 229, 255, 14), 1))
        for x in range(0, w, 32):
            p.drawLine(x, 0, x, h)
        for y in range(0, h, 32):
            p.drawLine(0, y, w, y)
        sy = int((t * 140) % (h + 80)) - 40
        g = QColor(0, 229, 255, 22)
        p.fillRect(0, sy, w, 2, g)

        # header
        p.setFont(self.mono)
        p.setPen(CYAN)
        p.drawText(24, 32, "X32 AUTOMIX  //  MIX CORE")
        p.setPen(CYAN_DIM)
        el = int(time.monotonic() - self.t0)
        p.drawText(24, 50, f"T+{el // 60:02d}:{el % 60:02d}   {self.msg}")

        spec_h = max(90, int(h * 0.2))
        body_top, body_bot = 70, h - spec_h - 30
        left_w = int(w * 0.42)
        self._reactor(p, QRectF(0, body_top, left_w, body_bot - body_top - 60), t)
        self._stages(p, QRectF(24, body_bot - 50, left_w - 24, 40))
        self._telemetry(p, QRectF(left_w + 10, body_top, w - left_w - 34, body_bot - body_top - 96))
        self._meters(p, QRectF(left_w + 10, body_bot - 86, w - left_w - 34, 80))
        self._spectrum(p, QRectF(24, h - spec_h - 16, w - 48, spec_h))
        p.end()

    def _glow_arc(self, p, r: QRectF, start: float, span: float, color: QColor, width: float):
        c = QColor(color)
        c.setAlpha(45)
        p.setPen(QPen(c, width * 3.2, Qt.PenStyle.SolidLine, Qt.PenCapStyle.FlatCap))
        p.drawArc(r, int(start * 16), int(span * 16))
        p.setPen(QPen(color, width, Qt.PenStyle.SolidLine, Qt.PenCapStyle.FlatCap))
        p.drawArc(r, int(start * 16), int(span * 16))

    def _reactor(self, p: QPainter, area: QRectF, t: float):
        c = area.center()
        rad = min(area.width(), area.height()) / 2 - 16
        if rad < 40:
            return
        sq = lambda r: QRectF(c.x() - r, c.y() - r, 2 * r, 2 * r)  # noqa: E731
        col = AMBER if self.stage == 4 else CYAN

        # core glow
        grad = QRadialGradient(c, rad * 0.55)
        pulse = 0.5 + 0.5 * math.sin(t * 3.0)
        grad.setColorAt(0, QColor(col.red(), col.green(), col.blue(), int(70 + 50 * pulse)))
        grad.setColorAt(1, QColor(0, 0, 0, 0))
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(grad)
        p.drawEllipse(sq(rad * 0.55))
        p.setBrush(Qt.BrushStyle.NoBrush)

        # tick ring (slow spin)
        p.save()
        p.translate(c)
        p.rotate(t * 12)
        for i in range(72):
            a = math.radians(i * 5)
            r1 = rad if i % 6 else rad - 10
            p.setPen(QPen(QColor(0, 229, 255, 150 if i % 6 == 0 else 60), 1.4))
            p.drawLine(QPointF(math.cos(a) * r1, math.sin(a) * r1),
                       QPointF(math.cos(a) * (rad - 4), math.sin(a) * (rad - 4)))
        p.restore()

        # counter-rotating segments
        for k, (rr, spd, n, span) in enumerate(((0.86, -40, 3, 70), (0.72, 65, 4, 40), (0.46, -110, 6, 22))):
            for j in range(n):
                self._glow_arc(p, sq(rad * rr), t * spd + j * 360 / n, span, CYAN_DIM, 2 if k else 3)

        # progress arc
        p.setPen(QPen(QColor(0, 229, 255, 30), 8))
        p.drawEllipse(sq(rad * 0.79))
        self._glow_arc(p, sq(rad * 0.79), 90, -360 * self.shown, col, 6)

        # text
        p.setPen(col)
        p.setFont(self.big)
        p.drawText(sq(rad * 0.6), Qt.AlignmentFlag.AlignCenter, f"{int(self.shown * 100)}%")
        p.setFont(self.mono)
        p.setPen(TEXT)
        p.drawText(QRectF(c.x() - rad, c.y() + rad * 0.26, 2 * rad, 20),
                   Qt.AlignmentFlag.AlignCenter, STAGES[self.stage])

    def _stages(self, p: QPainter, r: QRectF):
        n = len(STAGES)
        cw = r.width() / n
        p.setFont(QFont("Consolas", 7))
        for i, name in enumerate(STAGES):
            box = QRectF(r.x() + i * cw + 2, r.y(), cw - 4, r.height())
            if i < self.stage or self.done:
                fill, pen, txt = QColor(0, 229, 255, 40), CYAN_DIM, TEXT
            elif i == self.stage:
                a = int(90 + 80 * (0.5 + 0.5 * math.sin(time.monotonic() * 6)))
                fill, pen, txt = QColor(0, 229, 255, a), CYAN, QColor(255, 255, 255)
            else:
                fill, pen, txt = QColor(0, 0, 0, 0), QColor(0, 229, 255, 50), QColor(90, 130, 140)
            p.setPen(QPen(pen, 1))
            p.setBrush(fill)
            p.drawRect(box)
            p.setPen(txt)
            p.drawText(box, Qt.AlignmentFlag.AlignCenter | Qt.TextFlag.TextWordWrap, name)
        p.setBrush(Qt.BrushStyle.NoBrush)

    def _frame(self, p: QPainter, r: QRectF, title: str):
        p.setPen(QPen(QColor(0, 229, 255, 70), 1))
        p.drawRect(r)
        L = 12
        p.setPen(QPen(CYAN, 2))
        for (x, y, dx, dy) in ((r.left(), r.top(), 1, 1), (r.right(), r.top(), -1, 1),
                               (r.left(), r.bottom(), 1, -1), (r.right(), r.bottom(), -1, -1)):
            p.drawLine(QPointF(x, y), QPointF(x + dx * L, y))
            p.drawLine(QPointF(x, y), QPointF(x, y + dy * L))
        p.setFont(QFont("Consolas", 8))
        p.setPen(CYAN)
        p.drawText(QPointF(r.left() + 8, r.top() - 5), title)

    def _telemetry(self, p: QPainter, r: QRectF):
        self._frame(p, r, "TELEMETRY · 적용 중인 처리")
        p.setFont(self.mono)
        lh = 17
        rows = max(1, int((r.height() - 12) // lh))
        shown = self.lines + ([self.typing[: self.typed] + ("█" if int(time.monotonic() * 4) % 2 else "")]
                              if self.typing else [])
        shown = shown[-rows:]
        p.save()
        p.setClipRect(r.adjusted(6, 4, -6, -4))
        for i, line in enumerate(shown):
            last = i == len(shown) - 1
            if line.startswith("▶"):
                p.setPen(AMBER)
            elif "COMPLETE" in line:
                p.setPen(QColor(80, 255, 160))
            else:
                p.setPen(TEXT if last else QColor(120, 190, 205))
            p.drawText(QPointF(r.left() + 10, r.top() + 18 + i * lh), line)
        p.restore()

    def _meters(self, p: QPainter, r: QRectF):
        self._frame(p, r, "CHANNEL LEVELS")
        keys = list(self.names)[:32]
        if not keys:
            return
        bw = (r.width() - 16) / len(keys)
        for i, k in enumerate(keys):
            v = self.shown_lv.get(k, -90.0)
            f = max(0.0, min(1.0, (v + 60) / 60))
            x = r.left() + 8 + i * bw
            bh = (r.height() - 26) * f
            col = RED if v > -3 else AMBER if v > -12 else CYAN
            p.fillRect(QRectF(x + 1, r.bottom() - 18 - bh, bw - 3, bh), col)
            p.fillRect(QRectF(x + 1, r.top() + 6, bw - 3, r.height() - 24), QColor(0, 229, 255, 12))
            p.setPen(QColor(110, 170, 185))
            p.setFont(QFont("Consolas", 7))
            p.drawText(QRectF(x, r.bottom() - 15, bw, 12), Qt.AlignmentFlag.AlignCenter, f"{i + 1}")

    def _spectrum(self, p: QPainter, r: QRectF):
        self._frame(p, r, "MASTER SPECTRUM  40Hz — 16kHz")
        bw = (r.width() - 16) / N_BANDS
        for i in range(N_BANDS):
            f = max(0.0, min(1.0, (self.bands[i] + 80) / 74))
            cap = max(0.0, min(1.0, (self.caps[i] + 80) / 74))
            x = r.left() + 8 + i * bw
            hh = (r.height() - 14) * f
            # segmented bar
            seg = 5
            y = r.bottom() - 6
            while y > r.bottom() - 6 - hh:
                frac = (r.bottom() - y) / r.height()
                c = QColor(0, 229, 255) if frac < 0.6 else AMBER if frac < 0.85 else RED
                p.fillRect(QRectF(x + 1, y - seg + 1, bw - 3, seg - 2), c)
                y -= seg
            p.fillRect(QRectF(x + 1, r.bottom() - 6 - (r.height() - 14) * cap - 2, bw - 3, 2), QColor(255, 255, 255, 200))
