"""Sci-fi / holographic "mix core" HUD shown over the main window while a mix renders or files are analysed.

Style: holographic cyan on deep navy, perspective-tilted floating panels, 3D gyroscope rings, a grid floor,
particles, a scan beam, coloured telemetry tokens and mirrored level/spectrum bars.
Everything shown is driven by real engine data: progress callbacks, strip plans, per-channel levels and the
spectrum of the audio the engine is processing.
"""
from __future__ import annotations

import math
import time

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QFont, QLinearGradient, QPainter, QPen, QRadialGradient, QTransform
from PySide6.QtWidgets import QPushButton, QWidget

from .roles import ROLES

CYAN = QColor(0, 229, 255)  # main holographic accent
CYAN_DIM = QColor(56, 160, 220)
BLUE = QColor(59, 130, 246)
VIOLET = QColor(167, 139, 250)
MAGENTA = QColor(255, 64, 200)
AMBER = QColor(255, 176, 32)
RED = QColor(255, 77, 109)
GREEN = QColor(61, 255, 143)
TEXT = QColor(214, 244, 255)
MUTED = QColor(120, 168, 200)

STAGES = ["CHANNEL STRIPS", "AUTO BALANCE", "MIX BUS + VERB", "BUS GLUE", "MASTER / LIMIT", "EXPORT"]
ANALYZE_STAGES = ["READ FILES", "LEVEL / PEAK", "SPECTRUM", "ROLE DETECT", "VOICE ID", "READY"]
N_BANDS = 48
_EDGES = np.geomspace(40, 16000, N_BANDS + 1)
_FFT_N = 4096
_WIN = np.hanning(_FFT_N)

# telemetry token colours (first matching prefix wins)
_TOKEN_COLORS = (
    ("HPF", CYAN), ("LPF", CYAN), ("EQ", BLUE), ("RES-CUT", VIOLET), ("ALIGN", MAGENTA), ("DE-BLEED", MAGENTA),
    ("EXP", AMBER), ("GATE", AMBER), ("COMP", AMBER), ("VERB", VIOLET), ("VOX", GREEN), ("FADER", GREEN),
    ("RIDE", GREEN),
)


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
            "QPushButton{background:rgba(255,77,109,36);color:#FFD0DA;border:1px solid rgba(255,77,109,190);"
            "border-radius:3px;font:bold 11px 'Consolas';padding:7px 18px;letter-spacing:2px}"
            "QPushButton:hover{background:rgba(255,77,109,90)}"
        )
        self.btn.clicked.connect(self.abort.emit)
        self.timer = QTimer(self)
        self.timer.setInterval(33)
        self.timer.timeout.connect(self._tick)
        self.mode = "mix"
        rng = np.random.default_rng(7)
        self._parts = rng.random((90, 4))  # x, y, depth, speed
        self._rain = rng.random((46, 3))  # code-rain columns: x, speed, phase
        self._glyphs = "0123456789ABCDEF<>{}[]();=+*/#%&$@"
        self._ops = ["MOV", "FFT", "BIQ", "SOS", "LUFS", "LIM", "CMP", "EQ", "HPF", "XOR", "PUSH", "CALL", "MIX", "RMS", "DFT"]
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

    @property
    def stages(self) -> list[str]:
        return ANALYZE_STAGES if self.mode == "analyze" else STAGES

    def start(self, mode: str = "mix"):
        self.mode = mode
        self._gen = getattr(self, "_gen", 0) + 1
        self.reset()
        if mode == "analyze":
            self.log("ANALYSIS CORE ONLINE · 입력 스캔 시작")
        else:
            self.log("MIX CORE ONLINE · 렌더 엔진 연결")
        self.setGeometry(self.parentWidget().rect())
        self.raise_()
        self.show()
        self.timer.start()

    def finish(self, ok: bool):
        self.done = True
        self.frac = 1.0 if ok else self.frac
        if self.mode == "analyze":
            self.stage = len(ANALYZE_STAGES) - 1
            self.log("ANALYSIS COMPLETE ✓ 분석 완료" if ok else "PROCESS HALTED")
        else:
            self.log("MIX COMPLETE ✓ 저장 완료" if ok else "PROCESS HALTED")
        gen = getattr(self, "_gen", 0)
        QTimer.singleShot(1500 if ok else 300, lambda: self._gen == gen and self._close())

    def _close(self):
        self.timer.stop()
        self.hide()

    def log(self, line: str):
        self.queue.append(line)

    # ---- inputs (GUI thread)
    def on_progress(self, frac: float, msg: str):
        self.frac = max(0.0, min(1.0, frac))
        self.msg = msg
        if self.mode == "analyze":
            if "남/여" in msg:
                st = 4
            elif "자동 판별" in msg:
                st = 3
            else:
                st = 1 if frac < 0.5 else 2
        elif "MP3" in msg:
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
            self.log(f"▶ STAGE {st + 1}/6  {self.stages[st]}")

    def on_data(self, kind: str, data):
        if kind == "plan":
            self.log(f"{len(data)} CHANNELS ARMED · 채널 스트립 구성")
            for i, (t, p) in enumerate(data, 1):
                self.names[t.key] = t.name
                self.log(plan_line(i, t, p))
        elif kind == "names":
            self.names.update(data)
            self.log(f"{len(data)} CHANNELS ONLINE · 입력 신호 스캔")
        elif kind == "roles":
            for line in data:
                self.log(line)
        elif kind == "log":
            self.log(str(data))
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
        self.btn.move(self.width() - self.btn.sizeHint().width() - 28, 16)
        super().resizeEvent(e)

    # ---- painting
    def paintEvent(self, e):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        w, h = self.width(), self.height()
        t = time.monotonic() - self.t0
        self._backdrop(p, w, h, t)
        self._decor(p, w, h, t)

        spec_h = max(96, int(h * 0.2))
        body_top, body_bot = 78, h - spec_h - 34
        left_w = int(w * 0.42)
        reactor = QRectF(0, body_top, left_w, body_bot - body_top - 60)
        self._reactor(p, reactor, t)
        self._stages(p, QRectF(28, body_bot - 50, left_w - 28, 40))
        bob = 3 * math.sin(t * 0.9)
        self._panel(p, QRectF(left_w + 14, body_top + bob, w - left_w - 42, body_bot - body_top - 96), -9, Qt.Axis.YAxis,
                    lambda r: self._telemetry(p, r))
        self._panel(p, QRectF(left_w + 14, body_bot - 86 - bob, w - left_w - 42, 80), -9, Qt.Axis.YAxis,
                    lambda r: self._meters(p, r))
        self._panel(p, QRectF(28, h - spec_h - 18, w - 56, spec_h), 7, Qt.Axis.XAxis, lambda r: self._spectrum(p, r))
        self._hud_chrome(p, w, h, t)
        self._ticker(p, w, h, t)
        p.end()

    def _backdrop(self, p: QPainter, w: int, h: int, t: float):
        bg = QLinearGradient(0, 0, 0, h)
        bg.setColorAt(0.0, QColor(3, 8, 22, 250))
        bg.setColorAt(0.6, QColor(4, 18, 42, 250))
        bg.setColorAt(1.0, QColor(8, 10, 34, 250))
        p.fillRect(self.rect(), bg)
        for cx, cy, rad, col in ((0.25, 0.42, 0.55, QColor(0, 160, 255, 46)),
                                 (0.82 + 0.03 * math.sin(t * 0.3), 0.3, 0.4, QColor(120, 60, 255, 40))):
            rg = QRadialGradient(QPointF(w * cx, h * cy), max(w, h) * rad)
            rg.setColorAt(0, col)
            rg.setColorAt(1, QColor(0, 0, 0, 0))
            p.fillRect(self.rect(), rg)
        # perspective grid floor scrolling toward the viewer
        hor = h * 0.58
        vx = w * 0.5
        p.save()
        p.setClipRect(QRectF(0, hor, w, h - hor))
        for i in range(-14, 15):
            x2 = vx + i * w * 0.16
            p.setPen(QPen(QColor(0, 200, 255, 30), 1))
            p.drawLine(QPointF(vx + i * 14, hor), QPointF(x2, h))
        off = (t * 0.35) % 1.0
        for k in range(14):
            z = (k + off) / 14.0
            y = hor + (h - hor) * z * z
            p.setPen(QPen(QColor(0, 200, 255, int(10 + 40 * z)), 1))
            p.drawLine(QPointF(0, y), QPointF(w, y))
        p.restore()
        # particles drifting upward
        for x, y0, d, sp in self._parts:
            y = (y0 - t * (0.01 + 0.03 * sp)) % 1.0
            a = int(40 + 90 * d)
            p.setPen(QPen(QColor(120, 220, 255, a), 1 + 1.4 * d))
            p.drawPoint(QPointF(x * w + 8 * math.sin(t * 0.5 + y0 * 9), y * h))
        # scan beam + scanlines
        bx = ((t * 0.18) % 1.3 - 0.15) * w
        sg = QLinearGradient(bx - 120, 0, bx + 120, 0)
        sg.setColorAt(0, QColor(0, 229, 255, 0))
        sg.setColorAt(0.5, QColor(0, 229, 255, 26))
        sg.setColorAt(1, QColor(0, 229, 255, 0))
        p.fillRect(QRectF(bx - 120, 0, 240, h), sg)
        p.setPen(QPen(QColor(0, 0, 0, 36), 1))
        for y in range(0, h, 4):
            p.drawLine(0, y, w, y)

    def _glyph_col(self, seed: int, n: int) -> str:
        g = self._glyphs
        return "".join(g[(seed * 7 + i * 13 + seed // 3) % len(g)] for i in range(n))

    def _decor(self, p: QPainter, w: int, h: int, t: float):
        """Pure eye-candy: falling code, hex dumps, radar and an oscilloscope trace (behind the real panels)."""
        p.setFont(QFont("Consolas", 8))
        step = 12
        rows = h // step + 2
        for x, sp, ph in self._rain:
            head = int(((t * (6 + 22 * sp)) + ph * 100) % (rows + 18))
            for k in range(14):
                row = head - k
                if not 0 <= row < rows:
                    continue
                a = int(150 * (1 - k / 14) ** 2)
                ch = self._glyphs[(int(x * 997) + row * 31 + int(t * (8 + 6 * sp)) * (k < 2)) % len(self._glyphs)]
                p.setPen(QColor(255, 255, 255, a) if k == 0 else QColor(0, 229, 255, a // 2))
                p.drawText(QPointF(x * w, row * step), ch)
        # hex dump streams on both edges
        tick = int(t * 9)
        for side in (0, 1):
            x0 = 14 if side == 0 else w - 92
            for i in range(0, (h - 120) // 11):
                v = (tick * 2654435761 + i * 40503 + side * 977) & 0xFFFFFFFF
                p.setPen(QColor(0, 200, 255, 38 + (i * 7 + tick) % 40))
                p.drawText(QPointF(x0, 96 + i * 11), f"{(v >> 16) & 0xFFFF:04X} {v & 0xFFFF:04X} {(v >> 8) & 0xFF:02X}")
        # radar sweep (top right)
        c = QPointF(w - 92, 150)
        R = 46
        p.setPen(QPen(QColor(0, 229, 255, 90), 1))
        for r in (R, R * 0.66, R * 0.33):
            p.drawEllipse(c, r, r)
        p.drawLine(QPointF(c.x() - R, c.y()), QPointF(c.x() + R, c.y()))
        p.drawLine(QPointF(c.x(), c.y() - R), QPointF(c.x(), c.y() + R))
        ang = (t * 140) % 360
        for k in range(24):
            a = math.radians(ang - k * 3)
            p.setPen(QPen(QColor(61, 255, 143, int(130 * (1 - k / 24))), 2))
            p.drawLine(c, QPointF(c.x() + math.cos(a) * R, c.y() - math.sin(a) * R))
        for i in range(5):
            a, rr = (i * 71 + 13) % 360, R * (0.3 + 0.12 * i)
            q = math.radians(a)
            blink = int(120 + 120 * math.sin(t * 3 + i))
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(QColor(255, 176, 32, max(0, blink)))
            p.drawEllipse(QPointF(c.x() + math.cos(q) * rr, c.y() - math.sin(q) * rr), 2.5, 2.5)
        p.setBrush(Qt.BrushStyle.NoBrush)
        # oscilloscope strip (below radar)
        pts = []
        for i in range(0, 120):
            xx = w - 150 + i
            yy = 232 + 14 * math.sin(i * 0.22 + t * 6) * math.sin(i * 0.05 + t) + 5 * math.sin(i * 0.9 + t * 11)
            pts.append(QPointF(xx, yy))
        p.setPen(QPen(QColor(0, 229, 255, 170), 1.3))
        p.drawPolyline(pts)
        p.setPen(QPen(QColor(0, 229, 255, 60), 1))
        p.drawRect(QRectF(w - 152, 214, 124, 36))

    def _ticker(self, p: QPainter, w: int, h: int, t: float):
        """Endless scrolling pseudo-assembly ticker along the bottom edge."""
        p.setFont(QFont("Consolas", 8))
        n = int(t * 14)
        line = "   ".join(
            f"0x{(n * 977 + i * 6151) & 0xFFFFF:05X} {self._ops[(n + i * 5) % len(self._ops)]} "
            f"R{(i + n) % 16:02d},{(n * 3 + i * 17) & 0xFF:02X}" for i in range(26))
        off = -((t * 90) % 260)
        p.setPen(QColor(0, 229, 255, 120))
        p.drawText(QPointF(off, h - 6), line)

    def _hud_chrome(self, p: QPainter, w: int, h: int, t: float):
        # corner brackets
        p.setPen(QPen(CYAN, 2))
        L = 26
        for (x, y, dx, dy) in ((10, 10, 1, 1), (w - 10, 10, -1, 1), (10, h - 10, 1, -1), (w - 10, h - 10, -1, -1)):
            p.drawLine(QPointF(x, y), QPointF(x + dx * L, y))
            p.drawLine(QPointF(x, y), QPointF(x, y + dy * L))
        # title + status windows
        p.setFont(QFont("Bahnschrift", 13, QFont.Weight.Bold))
        p.setPen(TEXT)
        title = "ANALYSIS CORE" if self.mode == "analyze" else "MIX CORE"
        p.drawText(30, 36, f"X32 AUTOMIX  //  {title}")
        el = int(time.monotonic() - self.t0)
        peak = max(self.shown_lv.values()) if self.shown_lv else -90.0
        chips = [("T+", f"{el // 60:02d}:{el % 60:02d}", CYAN), ("CH", f"{len(self.names):02d}", BLUE),
                 ("STAGE", f"{min(self.stage + 1, 6)}/6", AMBER),
                 ("PEAK", "—" if peak < -80 else f"{peak:+.1f} dB", RED if peak > -3 else GREEN)]
        p.setFont(QFont("Consolas", 9))
        x = 30
        for k, v, col in chips:
            wd = p.fontMetrics().horizontalAdvance(f"{k} {v}") + 22
            r = QRectF(x, 46, wd, 20)
            p.setBrush(QColor(0, 30, 50, 140))
            p.setPen(QPen(col, 1))
            p.drawRect(r)
            p.setPen(MUTED)
            p.drawText(QPointF(x + 8, 60), k)
            p.setPen(col)
            p.drawText(QPointF(x + 8 + p.fontMetrics().horizontalAdvance(k + " "), 60), v)
            x += wd + 8
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.setPen(MUTED)
        p.drawText(QPointF(x + 6, 60), self.msg[:80])

    def _panel(self, p: QPainter, r: QRectF, angle: float, axis, draw):
        """Draw `draw(r)` on a floating panel tilted in perspective around `axis`."""
        p.save()
        c = r.center()
        tr = QTransform()
        tr.translate(c.x(), c.y())
        tr.rotate(angle, axis, 1000)
        tr.translate(-c.x(), -c.y())
        p.setWorldTransform(tr, True)
        draw(r)
        p.restore()

    def _glow_arc(self, p, r: QRectF, start: float, span: float, color: QColor, width: float):
        c = QColor(color)
        c.setAlpha(45)
        p.setPen(QPen(c, width * 3.2, Qt.PenStyle.SolidLine, Qt.PenCapStyle.FlatCap))
        p.drawArc(r, int(start * 16), int(span * 16))
        p.setPen(QPen(color, width, Qt.PenStyle.SolidLine, Qt.PenCapStyle.FlatCap))
        p.drawArc(r, int(start * 16), int(span * 16))

    def _ring3d(self, p: QPainter, c: QPointF, rad: float, axis, angle: float, tilt_z: float, color: QColor):
        p.save()
        tr = QTransform()
        tr.translate(c.x(), c.y())
        tr.rotate(tilt_z)
        tr.rotate(angle, axis, 700)
        p.setWorldTransform(tr, True)
        r = QRectF(-rad, -rad, 2 * rad, 2 * rad)
        col = QColor(color)
        col.setAlpha(60)
        p.setPen(QPen(col, 7))
        p.drawEllipse(r)
        p.setPen(QPen(color, 1.6))
        p.drawEllipse(r)
        for a in range(0, 360, 90):
            q = math.radians(a)
            p.setBrush(color)
            p.drawEllipse(QPointF(math.cos(q) * rad, math.sin(q) * rad), 3.5, 3.5)
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.restore()

    def _reactor(self, p: QPainter, area: QRectF, t: float):
        c = area.center()
        rad = min(area.width(), area.height()) / 2 - 16
        if rad < 40:
            return
        sq = lambda r: QRectF(c.x() - r, c.y() - r, 2 * r, 2 * r)  # noqa: E731
        final = len(self.stages) - 2
        col = AMBER if self.stage == final else (GREEN if self.done else CYAN)

        # crosshair + rotating lock reticle
        p.setPen(QPen(QColor(0, 229, 255, 70), 1))
        p.drawLine(QPointF(c.x() - rad - 26, c.y()), QPointF(c.x() + rad + 26, c.y()))
        p.drawLine(QPointF(c.x(), c.y() - rad - 26), QPointF(c.x(), c.y() + rad + 26))
        for k in range(4):
            self._glow_arc(p, sq(rad + 14), t * 30 + k * 90 + 8, 60, CYAN_DIM, 1.6)

        # core glow
        grad = QRadialGradient(c, rad * 0.6)
        pulse = 0.5 + 0.5 * math.sin(t * 3.0)
        grad.setColorAt(0, QColor(col.red(), col.green(), col.blue(), int(90 + 60 * pulse)))
        grad.setColorAt(1, QColor(0, 0, 0, 0))
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(grad)
        p.drawEllipse(sq(rad * 0.6))
        p.setBrush(Qt.BrushStyle.NoBrush)

        # tick ring (slow spin)
        p.save()
        p.translate(c)
        p.rotate(t * 12)
        for i in range(72):
            a = math.radians(i * 5)
            r1 = rad if i % 6 else rad - 10
            p.setPen(QPen(QColor(150, 235, 255, 170 if i % 6 == 0 else 55), 1.4))
            p.drawLine(QPointF(math.cos(a) * r1, math.sin(a) * r1),
                       QPointF(math.cos(a) * (rad - 4), math.sin(a) * (rad - 4)))
        p.restore()

        # 3D gyroscope rings
        self._ring3d(p, c, rad * 0.9, Qt.Axis.XAxis, t * 55, 0, BLUE)
        self._ring3d(p, c, rad * 0.9, Qt.Axis.YAxis, t * 70 + 40, 0, VIOLET)
        self._ring3d(p, c, rad * 0.78, Qt.Axis.XAxis, -t * 85, 45, CYAN)

        # progress arc
        p.setPen(QPen(QColor(0, 229, 255, 36), 9))
        p.drawEllipse(sq(rad * 0.62))
        self._glow_arc(p, sq(rad * 0.62), 90, -360 * self.shown, col, 6)

        p.setPen(QColor(255, 255, 255))
        p.setFont(self.big)
        p.drawText(sq(rad * 0.5), Qt.AlignmentFlag.AlignCenter, f"{int(self.shown * 100)}%")
        p.setFont(self.mono)
        p.setPen(col)
        p.drawText(QRectF(c.x() - rad, c.y() + rad * 0.34, 2 * rad, 20),
                   Qt.AlignmentFlag.AlignCenter, self.stages[self.stage])

    def _stages(self, p: QPainter, r: QRectF):
        names = self.stages
        n = len(names)
        cw = r.width() / n
        p.setFont(QFont("Consolas", 7))
        for i, name in enumerate(names):
            box = QRectF(r.x() + i * cw + 2, r.y(), cw - 4, r.height())
            if i < self.stage or self.done:
                fill, pen, txt = QColor(0, 229, 255, 36), CYAN_DIM, TEXT
            elif i == self.stage:
                a = int(80 + 90 * (0.5 + 0.5 * math.sin(time.monotonic() * 6)))
                fill, pen, txt = QColor(0, 229, 255, a), CYAN, QColor(255, 255, 255)
            else:
                fill, pen, txt = QColor(255, 255, 255, 8), QColor(80, 130, 170, 120), QColor(110, 150, 185)
            p.setPen(QPen(pen, 1))
            p.setBrush(fill)
            # chamfered "sci-fi" box
            c = 7
            poly = [QPointF(box.left() + c, box.top()), QPointF(box.right(), box.top()),
                    QPointF(box.right(), box.bottom() - c), QPointF(box.right() - c, box.bottom()),
                    QPointF(box.left(), box.bottom()), QPointF(box.left(), box.top() + c)]
            from PySide6.QtGui import QPolygonF
            p.drawPolygon(QPolygonF(poly))
            p.setPen(txt)
            p.drawText(box, Qt.AlignmentFlag.AlignCenter | Qt.TextFlag.TextWordWrap, name)
        p.setBrush(Qt.BrushStyle.NoBrush)

    def _frame(self, p: QPainter, r: QRectF, title: str):
        """Holographic panel: faint cyan glass, bright corner brackets, title tag."""
        g = QLinearGradient(0, r.top(), 0, r.bottom())
        g.setColorAt(0, QColor(0, 200, 255, 40))
        g.setColorAt(1, QColor(0, 70, 140, 24))
        p.setBrush(g)
        p.setPen(QPen(QColor(0, 229, 255, 90), 1))
        p.drawRect(r)
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.setPen(QPen(CYAN, 2))
        L = 14
        for (x, y, dx, dy) in ((r.left(), r.top(), 1, 1), (r.right(), r.top(), -1, 1),
                               (r.left(), r.bottom(), 1, -1), (r.right(), r.bottom(), -1, -1)):
            p.drawLine(QPointF(x, y), QPointF(x + dx * L, y))
            p.drawLine(QPointF(x, y), QPointF(x, y + dy * L))
        p.setFont(QFont("Consolas", 8, QFont.Weight.Bold))
        p.setPen(CYAN)
        p.drawText(QPointF(r.left() + 6, r.top() - 6), "◢ " + title)

    def _draw_tokens(self, p: QPainter, x: float, y: float, text: str, base: QColor):
        fm = p.fontMetrics()
        parts = text.split("  ")
        for i, tok in enumerate(parts):
            if not tok:
                x += fm.horizontalAdvance("  ")
                continue
            col = base
            if i > 0:
                col = next((c for pre, c in _TOKEN_COLORS if tok.lstrip().startswith(pre)), base)
            p.setPen(col)
            p.drawText(QPointF(x, y), tok)
            x += fm.horizontalAdvance(tok + "  ")

    def _telemetry(self, p: QPainter, r: QRectF):
        self._frame(p, r, "TELEMETRY · 적용 중인 처리" if self.mode == "mix" else "TELEMETRY · 입력 분석")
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
            y = r.top() + 18 + i * lh
            if line.startswith("▶"):
                p.setPen(AMBER)
                p.drawText(QPointF(r.left() + 10, y), line)
            elif "COMPLETE" in line:
                p.setPen(GREEN)
                p.drawText(QPointF(r.left() + 10, y), line)
            elif "ONLINE" in line or "ARMED" in line:
                p.setPen(CYAN)
                p.drawText(QPointF(r.left() + 10, y), line)
            else:
                self._draw_tokens(p, r.left() + 10, y, line, TEXT if last else QColor(150, 190, 215))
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
            base = r.bottom() - 18
            bh = (r.height() - 26) * f
            col = RED if v > -3 else AMBER if v > -12 else GREEN
            p.fillRect(QRectF(x + 1, r.top() + 6, bw - 3, r.height() - 24), QColor(0, 229, 255, 14))
            p.fillRect(QRectF(x + 1, base - bh, bw - 3, bh), col)
            p.fillRect(QRectF(x + 1, base - bh - 1, bw - 3, 2), QColor(255, 255, 255, 220))
            p.setPen(MUTED)
            p.setFont(QFont("Consolas", 7))
            p.drawText(QRectF(x, r.bottom() - 15, bw, 12), Qt.AlignmentFlag.AlignCenter, f"{i + 1}")

    def _spectrum(self, p: QPainter, r: QRectF):
        self._frame(p, r, "MASTER SPECTRUM  40Hz — 16kHz" if self.mode == "mix" else "INPUT SPECTRUM  40Hz — 16kHz")
        bw = (r.width() - 16) / N_BANDS
        mid = r.top() + (r.height() - 8) * 0.64
        up, down = mid - r.top() - 8, r.bottom() - mid - 6
        for i in range(N_BANDS):
            f = max(0.0, min(1.0, (self.bands[i] + 80) / 74))
            cap = max(0.0, min(1.0, (self.caps[i] + 80) / 74))
            x = r.left() + 8 + i * bw
            seg = 5
            n = int(up * f // seg)
            for s in range(n):
                fr = s * seg / up
                c = QColor(CYAN) if fr < 0.55 else QColor(AMBER) if fr < 0.8 else QColor(MAGENTA)
                y = mid - (s + 1) * seg
                p.fillRect(QRectF(x + 1, y + 1, bw - 3, seg - 2), c)
                if s < down / seg and fr < 0.6:  # mirrored reflection, fading out
                    c2 = QColor(c)
                    c2.setAlpha(max(0, int(90 * (1 - s * seg / max(down, 1)))))
                    p.fillRect(QRectF(x + 1, mid + s * seg + 2, bw - 3, seg - 2), c2)
            p.fillRect(QRectF(x + 1, mid - up * cap - 2, bw - 3, 2), QColor(255, 255, 255, 220))
        p.setPen(QPen(QColor(0, 229, 255, 120), 1))
        p.drawLine(QPointF(r.left() + 6, mid), QPointF(r.right() - 6, mid))
