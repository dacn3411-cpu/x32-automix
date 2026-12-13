"""Futuristic "mix core" HUD shown over the main window while a mix renders.

Everything on it is driven by real render data: the progress callback, the strip plans,
per-channel levels and the spectrum of the blocks the engine is writing.
"""
from __future__ import annotations

import math
import time

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QFont, QLinearGradient, QPainter, QPen, QRadialGradient
from PySide6.QtWidgets import QPushButton, QWidget

from .roles import ROLES

# glass palette (see theme.py): violet/blue glow, neon green -> orange -> pink meters
CYAN = QColor(196, 181, 253)  # main accent (light violet); name kept for the drawing code
CYAN_DIM = QColor(129, 140, 248)
AMBER = QColor(255, 159, 28)
RED = QColor(255, 77, 109)
GREEN = QColor(61, 255, 143)
PINK = QColor(244, 114, 182)
TEXT = QColor(237, 233, 254)

STAGES = ["CHANNEL STRIPS", "AUTO BALANCE", "MIX BUS + VERB", "BUS GLUE", "MASTER / LIMIT", "EXPORT"]
N_BANDS = 48
_EDGES = np.geomspace(40, 16000, N_BANDS + 1)
_FFT_N = 4096
_WIN = np.hanning(_FFT_N)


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
            "QPushButton{background:rgba(255,77,109,40);color:#FFD0DA;border:1px solid rgba(255,77,109,160);"
            "border-radius:12px;font:bold 11px 'Segoe UI';padding:7px 18px}"
            "QPushButton:hover{background:rgba(255,77,109,90)}"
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
        bg = QLinearGradient(0, 0, w, h)
        for stop, col in ((0.0, QColor(26, 18, 64, 248)), (0.4, QColor(59, 28, 110, 248)),
                          (0.75, QColor(30, 58, 138, 248)), (1.0, QColor(86, 29, 94, 248))):
            bg.setColorAt(stop, col)
        p.fillRect(self.rect(), bg)
        # slow drifting light blobs give the frosted panels something to "blur"
        for cx, cy, rad, col in ((0.22 + 0.05 * math.sin(t * 0.4), 0.30, 0.45, QColor(244, 114, 182, 70)),
                                 (0.78, 0.25 + 0.06 * math.cos(t * 0.33), 0.40, QColor(96, 165, 250, 80)),
                                 (0.55 + 0.06 * math.cos(t * 0.27), 0.85, 0.50, QColor(139, 92, 246, 70))):
            rg = QRadialGradient(QPointF(w * cx, h * cy), max(w, h) * rad)
            rg.setColorAt(0, col)
            rg.setColorAt(1, QColor(0, 0, 0, 0))
            p.fillRect(self.rect(), rg)

        # header
        p.setFont(QFont("Segoe UI", 12, QFont.Weight.Bold))
        p.setPen(QColor(255, 255, 255))
        p.drawText(24, 34, "X32 AutoMix  ·  Mix Core")
        p.setFont(self.mono)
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
        col = AMBER if self.stage == 4 else (GREEN if self.done else PINK)
        disc = QRadialGradient(c, rad)
        disc.setColorAt(0, QColor(255, 255, 255, 30))
        disc.setColorAt(1, QColor(255, 255, 255, 8))
        p.setPen(QPen(QColor(255, 255, 255, 50), 1))
        p.setBrush(disc)
        p.drawEllipse(sq(rad + 6))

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
            p.setPen(QPen(QColor(255, 255, 255, 140 if i % 6 == 0 else 45), 1.4))
            p.drawLine(QPointF(math.cos(a) * r1, math.sin(a) * r1),
                       QPointF(math.cos(a) * (rad - 4), math.sin(a) * (rad - 4)))
        p.restore()

        # counter-rotating segments
        for k, (rr, spd, n, span) in enumerate(((0.86, -40, 3, 70), (0.72, 65, 4, 40), (0.46, -110, 6, 22))):
            for j in range(n):
                self._glow_arc(p, sq(rad * rr), t * spd + j * 360 / n, span, CYAN_DIM, 2 if k else 3)

        # progress arc
        p.setPen(QPen(QColor(196, 181, 253, 30), 8))
        p.drawEllipse(sq(rad * 0.79))
        self._glow_arc(p, sq(rad * 0.79), 90, -360 * self.shown, col, 6)

        # text
        p.setPen(QColor(255, 255, 255))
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
                fill, pen, txt = QColor(196, 181, 253, 40), CYAN_DIM, TEXT
            elif i == self.stage:
                a = int(90 + 80 * (0.5 + 0.5 * math.sin(time.monotonic() * 6)))
                fill, pen, txt = QColor(196, 181, 253, a), CYAN, QColor(255, 255, 255)
            else:
                fill, pen, txt = QColor(255, 255, 255, 10), QColor(255, 255, 255, 50), QColor(150, 140, 190)
            p.setPen(QPen(pen, 1))
            p.setBrush(fill)
            p.drawRoundedRect(box, 10, 10)
            p.setPen(txt)
            p.drawText(box, Qt.AlignmentFlag.AlignCenter | Qt.TextFlag.TextWordWrap, name)
        p.setBrush(Qt.BrushStyle.NoBrush)

    def _frame(self, p: QPainter, r: QRectF, title: str):
        """Frosted-glass panel: translucent white fill, light top edge, soft border."""
        g = QLinearGradient(0, r.top(), 0, r.bottom())
        g.setColorAt(0, QColor(255, 255, 255, 38))
        g.setColorAt(1, QColor(255, 255, 255, 12))
        p.setBrush(g)
        p.setPen(QPen(QColor(255, 255, 255, 55), 1))
        p.drawRoundedRect(r, 14, 14)
        p.setPen(QPen(QColor(255, 255, 255, 110), 1))
        p.drawLine(QPointF(r.left() + 14, r.top() + 0.5), QPointF(r.right() - 14, r.top() + 0.5))
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.setFont(QFont("Segoe UI", 8, QFont.Weight.Bold))
        p.setPen(CYAN)
        p.drawText(QPointF(r.left() + 10, r.top() - 6), title)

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
                p.setPen(GREEN)
            else:
                p.setPen(TEXT if last else QColor(183, 174, 219))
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
            col = RED if v > -3 else AMBER if v > -12 else GREEN
            p.fillRect(QRectF(x + 1, r.top() + 6, bw - 3, r.height() - 24), QColor(255, 255, 255, 16))
            p.fillRect(QRectF(x + 1, r.bottom() - 18 - bh, bw - 3, bh), col)
            p.setPen(QColor(183, 174, 219))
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
                c = GREEN if frac < 0.55 else AMBER if frac < 0.8 else PINK
                p.fillRect(QRectF(x + 1, y - seg + 1, bw - 3, seg - 2), c)
                y -= seg
            p.fillRect(QRectF(x + 1, r.bottom() - 6 - (r.height() - 14) * cap - 2, bw - 3, 2), QColor(255, 255, 255, 200))
