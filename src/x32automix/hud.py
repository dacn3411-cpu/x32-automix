"""Sci-fi / holographic "mix core" HUD shown over the main window while a mix renders or files are analysed.

Style: holographic cyan on deep navy, perspective-tilted floating panels, 3D gyroscope rings, a grid floor,
coloured telemetry tokens and mirrored level/spectrum bars.
Every number, curve and meter shown comes from the engine while it works: the EQ curve each strip really applies,
compressor / gate gain reduction, fader / pan / vocal-ride, the master leveler, glue compressor and limiter,
running LUFS and peak, the spectrum before and after mastering, and the reference-match target vs result.
Behind the panels only plain ambience is drawn (grid, light beam) and it carries no text.
"""
from __future__ import annotations

import math
import time

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt, QTimer, Signal
from PySide6.QtGui import QColor, QFont, QLinearGradient, QPainter, QPen, QPolygonF, QRadialGradient, QTransform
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

LINE_COLORS = [CYAN, MAGENTA, GREEN, AMBER, VIOLET, BLUE, QColor(255, 120, 90), QColor(120, 255, 220)]
F_LO, F_HI = 20.0, 20000.0


def _lx(f, r: QRectF) -> float:
    """x position of frequency f (log axis 20 Hz .. 20 kHz) inside r."""
    return r.left() + r.width() * (math.log10(max(f, F_LO)) - math.log10(F_LO)) / (math.log10(F_HI) - math.log10(F_LO))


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
        self._gen = 0
        self._parts = np.random.default_rng(7).random((60, 4))  # ambient motes (no text, no data)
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
        self.pre_bands = np.full(N_BANDS, -90.0)  # same audio before the master gain/limiter
        self.pre_target = np.full(N_BANDS, -90.0)
        self.show_pre = False
        self.names: dict[str, str] = {}
        self.roles: dict[str, str] = {}
        self.levels: dict[str, float] = {}
        self.shown_lv: dict[str, float] = {}
        self.run_peak: dict[str, float] = {}
        self.hist: dict[str, list[float]] = {}
        self.lines: list[str] = []
        self.queue: list[str] = []
        self.typing = ""
        self.typed = 0
        self.faders_seen = False
        self.eq: dict[str, tuple] = {}
        self.strip: dict[str, dict] = {}
        self.gr_hist: dict[str, list[float]] = {}
        self.faders: dict[str, float] = {}
        self.pans: dict[str, float] = {}
        self.focus: str | None = None
        self.focus_t = 0.0
        self.mst: dict = {}
        self.glue: dict = {}
        self.lim_hist: list[float] = []
        self.glue_hist: list[float] = []
        self.ref: dict | None = None
        self.ref_result: list | None = None
        self.stats: dict[str, dict] = {}
        self._last_pass = -1

    @property
    def stages(self) -> list[str]:
        return ANALYZE_STAGES if self.mode == "analyze" else STAGES

    def start(self, mode: str = "mix"):
        self.mode = mode
        self._gen += 1
        self.reset()
        self.log("ANALYSIS CORE ONLINE · 입력 스캔 시작" if mode == "analyze" else "MIX CORE ONLINE · 렌더 엔진 연결")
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
        gen = self._gen
        QTimer.singleShot(1500 if ok else 300, lambda: self._gen == gen and self._close())

    def _close(self):
        self.timer.stop()
        self.hide()

    def log(self, line: str):
        self.queue.append(line)

    # ---- inputs (GUI thread). Every kind below is produced by the engine from real processing.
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
                self.roles[t.key] = ROLES[t.role].label if t.role in ROLES else t.role
                self.log(plan_line(i, t, p))
        elif kind == "names":
            self.names.update(data)
            self.log(f"{len(data)} CHANNELS ONLINE · 입력 신호 스캔")
        elif kind == "roles":
            for line in data:
                self.log(line)
        elif kind == "log":
            self.log(str(data))
        elif kind == "eq":
            self.eq = data
        elif kind == "pans":
            self.pans = data
        elif kind == "faders":
            self.faders_seen = True
            self.stage = 1
            self.faders = data
            self.log("▶ STAGE 2/6  AUTO BALANCE · 리드보컬 기준 페이더")
            for k, db in data.items():
                if math.isfinite(db):
                    self.log(f"   FADER {self.names.get(k, k)[:12]:<12} {db:+6.1f} dB  PAN {self.pans.get(k, 0):+.2f}")
        elif kind == "ride_plan":
            name, info, used = data
            if used:
                self.log(f"   RIDE {name[:12]:<12} {info['min_db']:+.1f}…{info['max_db']:+.1f} dB (보컬-밴드 {info['target_diff_db']:+.1f} dB 유지)")
        elif kind == "levels":
            self.levels.update(data)
            for k, v in data.items():
                h = self.hist.setdefault(k, [])
                h.append(v)
                del h[:-160]
                self.run_peak[k] = max(self.run_peak.get(k, -120.0), v)
        elif kind == "strip":
            for k, d in data.items():
                self.strip.setdefault(k, {}).update(d)
                tr = d.get("gr_trace")
                if tr:
                    h = self.gr_hist.setdefault(k, [])
                    h.extend(tr)
                    del h[:-120]
        elif kind == "glue":
            self.glue = data
            if data.get("trace"):
                self.glue_hist.extend(data["trace"])
                del self.glue_hist[:-120]
        elif kind == "master":
            if data["pass"] != self._last_pass:
                self._last_pass = data["pass"]
                what = "측정" if data["pass"] < 2 else "최종 출력"
                self.log(f"▶ MASTER PASS {data['pass'] + 1}/3 · {what} · GAIN {data['gain_db']:+.1f} dB → 목표 {data['target']:.1f} LUFS")
                self.lim_hist.clear()
            self.mst = data
            if data.get("trace"):
                self.lim_hist.extend(data["trace"])
                del self.lim_hist[:-120]
        elif kind == "reference":
            self.ref = data
            self.log(f"REFERENCE LOCK · {data['name'][:30]} · 목표 {data['target_lufs'] if data['target_lufs'] is not None else '—'} LUFS · 폭 ×{data['width']:.2f} · 글루 {data['glue_ratio']:.1f}:1")
        elif kind == "ref_result":
            self.ref_result = data
            self.log("REFERENCE RESULT · 최종 출력 스펙트럼 측정 완료")
        elif kind == "track_stats":
            self.stats = data
            self.log(f"TRACK STATS · {len(data)}채널 피크/LUFS/노이즈/스펙트럼 계산 완료")
        elif kind == "bands":
            stage, arr = data
            self.target = arr
            self.show_pre = False
        elif kind == "bands_pair":
            self.pre_target, self.target = data
            self.show_pre = True

    # ---- animation
    def _tick(self):
        now = time.monotonic()
        self.shown += (self.frac - self.shown) * 0.12
        self.bands = np.maximum(self.target, self.bands - 1.8)
        self.pre_bands = np.maximum(self.pre_target, self.pre_bands - 1.8)
        self.caps = np.maximum(self.bands, self.caps - 0.5)
        for k, v in self.levels.items():
            cur = self.shown_lv.get(k, -90.0)
            self.shown_lv[k] = v if v > cur else cur - 1.2
        # strip inspector follows the loudest channel, staying on it for at least 2 s
        if self.shown_lv and now - self.focus_t > 2.0:
            lead = max(self.shown_lv, key=self.shown_lv.get)
            if lead != self.focus:
                self.focus, self.focus_t = lead, now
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

        spec_h = max(110, int(h * 0.22))
        body_top, body_bot = 78, h - spec_h - 34
        left_w = int(w * 0.38)
        reactor = QRectF(0, body_top, left_w, body_bot - body_top - 60)
        self._reactor(p, reactor, t)
        self._stages(p, QRectF(28, body_bot - 50, left_w - 28, 40))
        rx, rw = left_w + 14, w - left_w - 42
        r1h = max(170, int((body_bot - body_top) * 0.40))
        bob = 3 * math.sin(t * 0.9)
        w1 = rw * 0.60
        self._panel(p, QRectF(rx, body_top + bob, w1 - 6, r1h), -8, Qt.Axis.YAxis,
                    lambda r: self._inspector(p, r) if self.mode == "mix" else self._envelope(p, r))
        self._panel(p, QRectF(rx + w1, body_top + bob, rw - w1, r1h), -8, Qt.Axis.YAxis,
                    lambda r: self._master(p, r) if self.mode == "mix" else self._scan_side(p, r))
        tl_top = body_top + r1h + 18
        self._panel(p, QRectF(rx, tl_top, rw, body_bot - 92 - tl_top), -8, Qt.Axis.YAxis,
                    lambda r: self._telemetry(p, r))
        self._panel(p, QRectF(rx, body_bot - 86 - bob, rw, 80), -8, Qt.Axis.YAxis, lambda r: self._meters(p, r))
        sw = w - 56
        if self.ref is not None and self.mode == "mix":
            self._panel(p, QRectF(28, h - spec_h - 18, sw * 0.58, spec_h), 6, Qt.Axis.XAxis, lambda r: self._spectrum(p, r))
            self._panel(p, QRectF(28 + sw * 0.58 + 10, h - spec_h - 18, sw * 0.42 - 10, spec_h), 6, Qt.Axis.XAxis,
                        lambda r: self._reference(p, r))
        else:
            self._panel(p, QRectF(28, h - spec_h - 18, sw, spec_h), 6, Qt.Axis.XAxis, lambda r: self._spectrum(p, r))
        self._hud_chrome(p, w, h, t)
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
        hor, vx = h * 0.58, w * 0.5
        p.save()
        p.setClipRect(QRectF(0, hor, w, h - hor))
        for i in range(-14, 15):
            p.setPen(QPen(QColor(0, 200, 255, 26), 1))
            p.drawLine(QPointF(vx + i * 14, hor), QPointF(vx + i * w * 0.16, h))
        off = (t * 0.35) % 1.0
        for k in range(14):
            z = (k + off) / 14.0
            p.setPen(QPen(QColor(0, 200, 255, int(8 + 36 * z)), 1))
            y = hor + (h - hor) * z * z
            p.drawLine(QPointF(0, y), QPointF(w, y))
        p.restore()
        for x, y0, d, sp in self._parts:  # ambient light motes
            y = (y0 - t * (0.01 + 0.03 * sp)) % 1.0
            p.setPen(QPen(QColor(120, 220, 255, int(30 + 80 * d)), 1 + 1.4 * d))
            p.drawPoint(QPointF(x * w + 8 * math.sin(t * 0.5 + y0 * 9), y * h))
        bx = ((t * 0.18) % 1.3 - 0.15) * w
        sg = QLinearGradient(bx - 120, 0, bx + 120, 0)
        sg.setColorAt(0, QColor(0, 229, 255, 0))
        sg.setColorAt(0.5, QColor(0, 229, 255, 22))
        sg.setColorAt(1, QColor(0, 229, 255, 0))
        p.fillRect(QRectF(bx - 120, 0, 240, h), sg)
        p.setPen(QPen(QColor(0, 0, 0, 36), 1))
        for y in range(0, h, 4):
            p.drawLine(0, y, w, y)

    def _hud_chrome(self, p: QPainter, w: int, h: int, t: float):
        p.setPen(QPen(CYAN, 2))
        L = 26
        for (x, y, dx, dy) in ((10, 10, 1, 1), (w - 10, 10, -1, 1), (10, h - 10, 1, -1), (w - 10, h - 10, -1, -1)):
            p.drawLine(QPointF(x, y), QPointF(x + dx * L, y))
            p.drawLine(QPointF(x, y), QPointF(x, y + dy * L))
        p.setFont(QFont("Bahnschrift", 13, QFont.Weight.Bold))
        p.setPen(TEXT)
        p.drawText(30, 36, "X32 AUTOMIX  //  " + ("ANALYSIS CORE" if self.mode == "analyze" else "MIX CORE"))
        el = int(time.monotonic() - self.t0)
        peak = max(self.shown_lv.values()) if self.shown_lv else -90.0
        chips = [("T+", f"{el // 60:02d}:{el % 60:02d}", CYAN), ("CH", f"{len(self.names):02d}", BLUE),
                 ("STAGE", f"{min(self.stage + 1, 6)}/6", AMBER),
                 ("PEAK", "—" if peak < -80 else f"{peak:+.1f} dB", RED if peak > -3 else GREEN)]
        p.setFont(QFont("Consolas", 9))
        x = 30
        for k, v, col in chips:
            wd = p.fontMetrics().horizontalAdvance(f"{k} {v}") + 22
            p.setBrush(QColor(0, 30, 50, 140))
            p.setPen(QPen(col, 1))
            p.drawRect(QRectF(x, 46, wd, 20))
            p.setPen(MUTED)
            p.drawText(QPointF(x + 8, 60), k)
            p.setPen(col)
            p.drawText(QPointF(x + 8 + p.fontMetrics().horizontalAdvance(k + " "), 60), v)
            x += wd + 8
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.setPen(MUTED)
        p.drawText(QPointF(x + 6, 60), self.msg[:80])

    def _panel(self, p: QPainter, r: QRectF, angle: float, axis, draw):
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
        p.setPen(QPen(QColor(0, 229, 255, 70), 1))
        p.drawLine(QPointF(c.x() - rad - 26, c.y()), QPointF(c.x() + rad + 26, c.y()))
        p.drawLine(QPointF(c.x(), c.y() - rad - 26), QPointF(c.x(), c.y() + rad + 26))
        grad = QRadialGradient(c, rad * 0.6)
        pulse = 0.5 + 0.5 * math.sin(t * 3.0)
        grad.setColorAt(0, QColor(col.red(), col.green(), col.blue(), int(90 + 60 * pulse)))
        grad.setColorAt(1, QColor(0, 0, 0, 0))
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(grad)
        p.drawEllipse(sq(rad * 0.6))
        p.setBrush(Qt.BrushStyle.NoBrush)
        # level ring: the loudest channel's real level, 0 dBFS at the full circle (-60 dB at the bottom)
        lead = max(self.shown_lv.values()) if self.shown_lv else -90.0
        frac = max(0.0, min(1.0, (lead + 60) / 60))
        p.setPen(QPen(QColor(255, 255, 255, 30), 3))
        p.drawEllipse(sq(rad + 14))
        self._glow_arc(p, sq(rad + 14), 90, -360 * frac, RED if lead > -3 else AMBER if lead > -12 else GREEN, 3)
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
        self._ring3d(p, c, rad * 0.9, Qt.Axis.XAxis, t * 55, 0, BLUE)
        self._ring3d(p, c, rad * 0.9, Qt.Axis.YAxis, t * 70 + 40, 0, VIOLET)
        self._ring3d(p, c, rad * 0.78, Qt.Axis.XAxis, -t * 85, 45, CYAN)
        p.setPen(QPen(QColor(0, 229, 255, 36), 9))
        p.drawEllipse(sq(rad * 0.62))
        self._glow_arc(p, sq(rad * 0.62), 90, -360 * self.shown, col, 6)
        p.setPen(QColor(255, 255, 255))
        p.setFont(self.big)
        p.drawText(sq(rad * 0.5), Qt.AlignmentFlag.AlignCenter, f"{int(self.shown * 100)}%")
        p.setFont(self.mono)
        p.setPen(col)
        p.drawText(QRectF(c.x() - rad, c.y() + rad * 0.34, 2 * rad, 20), Qt.AlignmentFlag.AlignCenter,
                   self.stages[self.stage])

    def _stages(self, p: QPainter, r: QRectF):
        names = self.stages
        cw = r.width() / len(names)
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
            c = 7
            poly = [QPointF(box.left() + c, box.top()), QPointF(box.right(), box.top()),
                    QPointF(box.right(), box.bottom() - c), QPointF(box.right() - c, box.bottom()),
                    QPointF(box.left(), box.bottom()), QPointF(box.left(), box.top() + c)]
            p.drawPolygon(QPolygonF(poly))
            p.setPen(txt)
            p.drawText(box, Qt.AlignmentFlag.AlignCenter | Qt.TextFlag.TextWordWrap, name)
        p.setBrush(Qt.BrushStyle.NoBrush)

    def _frame(self, p: QPainter, r: QRectF, title: str):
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

    # ---- small plotting helpers
    def _curve(self, p, r: QRectF, fx, ys, ymin, ymax, color, width=1.8, fill=False, zero=None):
        """Plot ys (dB) against frequencies fx (Hz) on the log axis in r."""
        pts = []
        for f, y in zip(fx, ys):
            yy = r.bottom() - r.height() * (max(ymin, min(ymax, float(y))) - ymin) / (ymax - ymin)
            pts.append(QPointF(_lx(f, r), yy))
        if len(pts) < 2:
            return
        if fill:
            z = r.bottom() - r.height() * ((zero if zero is not None else ymin) - ymin) / (ymax - ymin)
            poly = [QPointF(pts[0].x(), z)] + pts + [QPointF(pts[-1].x(), z)]
            g = QLinearGradient(0, r.top(), 0, r.bottom())
            c1, c2 = QColor(color), QColor(color)
            c1.setAlpha(90)
            c2.setAlpha(10)
            g.setColorAt(0, c1)
            g.setColorAt(1, c2)
            p.setPen(Qt.PenStyle.NoPen)
            p.setBrush(g)
            p.drawPolygon(QPolygonF(poly))
            p.setBrush(Qt.BrushStyle.NoBrush)
        glow = QColor(color)
        glow.setAlpha(50)
        p.setPen(QPen(glow, width * 3))
        p.drawPolyline(pts)
        p.setPen(QPen(color, width))
        p.drawPolyline(pts)

    def _fgrid(self, p, r: QRectF, ymin, ymax, ystep, unit="dB"):
        p.setFont(QFont("Consolas", 7))
        v = math.ceil(ymin / ystep) * ystep
        while v <= ymax:
            y = r.bottom() - r.height() * (v - ymin) / (ymax - ymin)
            p.setPen(QPen(QColor(0, 229, 255, 70 if v == 0 else 28), 1))
            p.drawLine(QPointF(r.left(), y), QPointF(r.right(), y))
            p.setPen(MUTED)
            p.drawText(QPointF(r.left() + 2, y - 2), f"{v:+.0f}" if ymin < 0 < ymax else f"{v:.0f}")
            v += ystep
        for f in (50, 100, 200, 500, 1000, 2000, 5000, 10000):
            x = _lx(f, r)
            p.setPen(QPen(QColor(0, 229, 255, 24), 1))
            p.drawLine(QPointF(x, r.top()), QPointF(x, r.bottom()))
            p.setPen(MUTED)
            p.drawText(QPointF(x + 2, r.bottom() - 2), f"{f / 1000:g}k" if f >= 1000 else f"{f}")

    def _hbar(self, p, r: QRectF, label: str, val: float, vmin: float, vmax: float, text: str, color: QColor,
              from_right=False):
        p.setFont(QFont("Consolas", 8))
        p.setPen(MUTED)
        p.drawText(QRectF(r.left(), r.top(), 44, r.height()), Qt.AlignmentFlag.AlignVCenter, label)
        bar = QRectF(r.left() + 46, r.top() + 3, r.width() - 46 - 62, r.height() - 6)
        p.fillRect(bar, QColor(0, 229, 255, 20))
        f = max(0.0, min(1.0, (val - vmin) / (vmax - vmin)))
        if from_right:
            p.fillRect(QRectF(bar.right() - bar.width() * f, bar.top(), bar.width() * f, bar.height()), color)
        else:
            p.fillRect(QRectF(bar.left(), bar.top(), bar.width() * f, bar.height()), color)
        p.setPen(TEXT)
        p.drawText(QRectF(bar.right() + 4, r.top(), 60, r.height()), Qt.AlignmentFlag.AlignVCenter, text)

    def _trace(self, p, r: QRectF, vals: list[float], vmax: float, color: QColor):
        """Gain-reduction history: hangs down from the top of r (0 dB at the top)."""
        if len(vals) < 2:
            return
        pts = [QPointF(r.left() + r.width() * i / (len(vals) - 1),
                       r.top() + r.height() * min(1.0, max(0.0, v / vmax))) for i, v in enumerate(vals)]
        poly = [QPointF(pts[0].x(), r.top())] + pts + [QPointF(pts[-1].x(), r.top())]
        c = QColor(color)
        c.setAlpha(70)
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(c)
        p.drawPolygon(QPolygonF(poly))
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.setPen(QPen(color, 1.4))
        p.drawPolyline(pts)

    # ---- mixing: the strip the engine is processing right now
    def _inspector(self, p: QPainter, r: QRectF):
        k = self.focus
        if k is None or k not in self.names:
            self._frame(p, r, "STRIP INSPECTOR · 적용 중인 필터/다이내믹스")
            return
        idx = list(self.names).index(k) + 1
        self._frame(p, r, f"STRIP CH{idx:02d} · {self.names[k][:14]} [{self.roles.get(k, '')}]")
        curve = QRectF(r.left() + 8, r.top() + 10, r.width() * 0.58, r.height() - 18)
        self._fgrid(p, curve, -18, 18, 6)
        if k in self.eq:
            fx, db = self.eq[k]
            self._curve(p, curve, fx, db, -18, 18, CYAN, fill=True, zero=0)
        p.setFont(QFont("Consolas", 7))
        p.setPen(MUTED)
        p.drawText(QPointF(curve.left() + 40, curve.top() + 10), "적용 중인 필터 응답 (HPF/EQ/공진 컷)")
        s = self.strip.get(k, {})
        mx = curve.right() + 10
        rows = QRectF(mx, r.top() + 12, r.right() - mx - 8, 18)
        in_db, out_db = s.get("in_db", -90), s.get("out_db", -90)
        self._hbar(p, rows, "IN", in_db, -60, 0, f"{in_db:5.1f}", GREEN)
        rows.translate(0, 21)
        self._hbar(p, rows, "OUT", out_db, -60, 0, f"{out_db:5.1f}", GREEN if out_db < -3 else RED)
        rows.translate(0, 21)
        gr = s.get("gr_db", 0.0)
        self._hbar(p, rows, "COMP", gr, 0, 18, f"-{gr:4.1f} dB", AMBER)
        rows.translate(0, 21)
        if "gate_db" in s or "exp_db" in s:  # only strips that really have a gate / expander
            gate = s.get("gate_db", s.get("exp_db", 0.0))
            self._hbar(p, rows, "GATE" if "gate_db" in s else "EXP", -gate, 0, 25, f"{gate:5.1f} dB", MAGENTA)
            rows.translate(0, 21)
        fd = self.faders.get(k)
        pn = self.pans.get(k)
        ride = s.get("ride_db")
        p.setFont(QFont("Consolas", 8))
        p.setPen(TEXT)
        txt = f"FADER {fd:+.1f} dB" if fd is not None and math.isfinite(fd) else "FADER —"
        p.drawText(QPointF(rows.left(), rows.top() + 12), txt)
        if pn is not None:
            p.drawText(QPointF(rows.left(), rows.top() + 28), "PAN " + ("C" if abs(pn) < 0.02 else f"{'L' if pn < 0 else 'R'}{abs(pn) * 100:.0f}"))
        if ride is not None:
            p.setPen(GREEN)
            p.drawText(QPointF(rows.left() + 92, rows.top() + 28), f"RIDE {ride:+.1f} dB")
        h = self.gr_hist.get(k, [])
        if h:
            self._trace(p, QRectF(rows.left(), rows.top() + 34, rows.width() - 6, max(8, r.bottom() - rows.top() - 44)),
                        h[-60:], 12, AMBER)

    # ---- mixing: master section
    def _master(self, p: QPainter, r: QRectF):
        self._frame(p, r, "MASTER BUS · 실측값")
        m, g = self.mst, self.glue
        lufs = m.get("lufs", g.get("lufs"))
        p.setFont(QFont("Bahnschrift", 24, QFont.Weight.DemiBold))
        p.setPen(GREEN if lufs is not None and math.isfinite(lufs) else MUTED)
        p.drawText(QPointF(r.left() + 12, r.top() + 38),
                   "—" if lufs is None or not math.isfinite(lufs) else f"{lufs:.1f}")
        p.setFont(QFont("Consolas", 8))
        p.setPen(MUTED)
        tgt = m.get("target")
        p.drawText(QPointF(r.left() + 12, r.top() + 52), "LUFS 누적" + (f"  → 목표 {tgt:.1f}" if tgt is not None else ""))
        if m:
            pk = m.get("peak_db", -90)
            p.setPen(RED if pk > m.get("ceiling", -1) + 0.05 else TEXT)
            p.drawText(QPointF(r.left() + r.width() * 0.52, r.top() + 24), f"PEAK {pk:+.1f} dBFS")
            p.setPen(TEXT)
            p.drawText(QPointF(r.left() + r.width() * 0.52, r.top() + 40), f"GAIN {m.get('gain_db', 0):+.1f} dB")
            p.drawText(QPointF(r.left() + r.width() * 0.52, r.top() + 56), f"PASS {m.get('pass', 0) + 1}/{m.get('of', 3)}")
        y = r.top() + 62
        rowh = (r.bottom() - y - 8) / 2
        gx = QRectF(r.left() + 8, y, r.width() - 16, rowh - 4)
        self._hbar(p, gx, "GLUE", g.get("gr_db", 0.0), 0, 10, f"-{g.get('gr_db', 0.0):4.1f}", AMBER)
        if self.glue_hist:
            self._trace(p, QRectF(gx.left() + 46, gx.bottom() - 1, gx.width() - 108, rowh - 8), self.glue_hist[-60:], 10, AMBER)
        lm = QRectF(r.left() + 8, y + rowh, r.width() - 16, rowh - 4)
        lg = m.get("gr_db", 0.0)
        self._hbar(p, lm, "LIMIT", lg, 0, 10, f"-{lg:4.1f}", RED)
        if self.lim_hist:
            self._trace(p, QRectF(lm.left() + 46, lm.bottom() - 1, lm.width() - 108, max(6, r.bottom() - lm.bottom() - 6)),
                        self.lim_hist[-60:], 10, RED)
        if g.get("leveler_db"):
            p.setFont(QFont("Consolas", 7))
            p.setPen(GREEN)
            p.drawText(QPointF(r.left() + r.width() * 0.52, r.top() + 72), f"LEVELER {g['leveler_db']:+.1f} dB")

    # ---- analysis
    def _envelope(self, p: QPainter, r: QRectF):
        self._frame(p, r, "INPUT ENVELOPE · 채널별 실측 레벨 이력")
        plot = QRectF(r.left() + 30, r.top() + 12, r.width() - 40, r.height() - 24)
        p.setFont(QFont("Consolas", 7))
        for db in (0, -12, -24, -36, -48):
            y = plot.bottom() - plot.height() * (db + 60) / 60
            p.setPen(QPen(QColor(0, 229, 255, 30), 1))
            p.drawLine(QPointF(plot.left(), y), QPointF(plot.right(), y))
            p.setPen(MUTED)
            p.drawText(QPointF(r.left() + 3, y + 3), f"{db}")
        top = sorted(self.run_peak, key=self.run_peak.get, reverse=True)[:8]
        for i, k in enumerate(top):
            h = self.hist.get(k, [])
            if len(h) < 2:
                continue
            pts = [QPointF(plot.left() + plot.width() * j / max(len(h) - 1, 1),
                           plot.bottom() - plot.height() * max(0.0, min(1.0, (v + 60) / 60))) for j, v in enumerate(h)]
            p.setPen(QPen(LINE_COLORS[i % len(LINE_COLORS)], 1.4))
            p.drawPolyline(pts)

    def _scan_side(self, p: QPainter, r: QRectF):
        if self.stats and self.focus in self.stats:
            k = self.focus
            st = self.stats[k]
            idx = list(self.names).index(k) + 1 if k in self.names else 0
            self._frame(p, r, f"TRACK STATS · CH{idx:02d} {self.names.get(k, '')[:10]}")
            plot = QRectF(r.left() + 8, r.top() + 10, r.width() - 16, r.height() * 0.55)
            self._fgrid(p, plot, -90, -20, 20)
            fx = st["freqs"]
            self._curve(p, plot, fx, st["band_db"], -90, -20, MAGENTA, fill=True, zero=-90)
            p.setFont(QFont("Consolas", 8))
            p.setPen(TEXT)
            y = plot.bottom() + 16
            p.drawText(QPointF(r.left() + 10, y), f"PEAK {st['peak_db']:+.1f} dBFS   LUFS {st['lufs']:.1f}")
            p.drawText(QPointF(r.left() + 10, y + 15), f"NOISE {st['noise_db']:.0f} dB   ACTIVE {st['active'] * 100:.0f}%")
            return
        self._frame(p, r, "SCAN TABLE · 실시간 피크")
        top = sorted(self.run_peak, key=self.run_peak.get, reverse=True)[:8]
        rowh = (r.height() - 14) / 8
        for i, k in enumerate(top):
            row = QRectF(r.left() + 8, r.top() + 8 + i * rowh, r.width() - 16, rowh)
            pk = self.run_peak[k]
            self._hbar(p, row, f"{self.names.get(k, k)[:5]}", pk, -60, 0, f"{pk:5.1f}", LINE_COLORS[i % len(LINE_COLORS)])

    def _draw_tokens(self, p: QPainter, x: float, y: float, text: str, base: QColor):
        fm = p.fontMetrics()
        for i, tok in enumerate(text.split("  ")):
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
        self._frame(p, r, "TELEMETRY · 엔진 이벤트" if self.mode == "mix" else "TELEMETRY · 입력 분석")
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
            elif "COMPLETE" in line or "RESULT" in line:
                p.setPen(GREEN)
                p.drawText(QPointF(r.left() + 10, y), line)
            elif "ONLINE" in line or "ARMED" in line or "LOCK" in line:
                p.setPen(CYAN)
                p.drawText(QPointF(r.left() + 10, y), line)
            else:
                self._draw_tokens(p, r.left() + 10, y, line, TEXT if last else QColor(150, 190, 215))
        p.restore()

    def _meters(self, p: QPainter, r: QRectF):
        self._frame(p, r, "CHANNEL LEVELS + COMP GR")
        keys = list(self.names)[:32]
        if not keys:
            return
        bw = (r.width() - 16) / len(keys)
        for i, k in enumerate(keys):
            v = self.shown_lv.get(k, -90.0)
            f = max(0.0, min(1.0, (v + 60) / 60))
            x = r.left() + 8 + i * bw
            base = r.bottom() - 18
            bh = (r.height() - 30) * f
            col = RED if v > -3 else AMBER if v > -12 else GREEN
            p.fillRect(QRectF(x + 1, r.top() + 6, bw - 3, r.height() - 24), QColor(0, 229, 255, 14))
            p.fillRect(QRectF(x + 1, base - bh, bw - 3, bh), col)
            p.fillRect(QRectF(x + 1, base - bh - 1, bw - 3, 2), QColor(255, 255, 255, 220))
            gr = self.strip.get(k, {}).get("gr_db", 0.0)
            if gr > 0.1:  # real compressor gain reduction hanging from the top
                p.fillRect(QRectF(x + 1, r.top() + 6, bw - 3, min(r.height() - 24, gr / 12 * (r.height() - 24))),
                           QColor(255, 64, 200, 170))
            p.setPen(MUTED)
            p.setFont(QFont("Consolas", 7))
            p.drawText(QRectF(x, r.bottom() - 15, bw, 12), Qt.AlignmentFlag.AlignCenter, f"{i + 1}")

    def _spectrum(self, p: QPainter, r: QRectF):
        if self.mode == "analyze":
            title = "INPUT SPECTRUM · 전 채널 합산  40Hz — 16kHz"
        elif self.show_pre:
            title = "MASTER SPECTRUM · 막대=출력 / 선=마스터 게인·리미터 이전"
        else:
            title = "MIX BUS SPECTRUM  40Hz — 16kHz"
        self._frame(p, r, title)
        bw = (r.width() - 16) / N_BANDS
        mid = r.top() + (r.height() - 8) * 0.64
        up, down = mid - r.top() - 8, r.bottom() - mid - 6
        for i in range(N_BANDS):
            f = max(0.0, min(1.0, (self.bands[i] + 80) / 74))
            cap = max(0.0, min(1.0, (self.caps[i] + 80) / 74))
            x = r.left() + 8 + i * bw
            seg = 5
            n = int(up * f // seg)
            for s_ in range(n):
                fr = s_ * seg / up
                c = QColor(CYAN) if fr < 0.55 else QColor(AMBER) if fr < 0.8 else QColor(MAGENTA)
                p.fillRect(QRectF(x + 1, mid - (s_ + 1) * seg + 1, bw - 3, seg - 2), c)
                if s_ < down / seg and fr < 0.6:
                    c2 = QColor(c)
                    c2.setAlpha(max(0, int(90 * (1 - s_ * seg / max(down, 1)))))
                    p.fillRect(QRectF(x + 1, mid + s_ * seg + 2, bw - 3, seg - 2), c2)
            p.fillRect(QRectF(x + 1, mid - up * cap - 2, bw - 3, 2), QColor(255, 255, 255, 220))
        if self.show_pre:
            pts = [QPointF(r.left() + 8 + (i + 0.5) * bw,
                           mid - up * max(0.0, min(1.0, (self.pre_bands[i] + 80) / 74))) for i in range(N_BANDS)]
            p.setPen(QPen(QColor(255, 255, 255, 230), 1.6))
            p.drawPolyline(pts)
        p.setPen(QPen(QColor(0, 229, 255, 120), 1))
        p.drawLine(QPointF(r.left() + 6, mid), QPointF(r.right() - 6, mid))

    def _reference(self, p: QPainter, r: QRectF):
        ref = self.ref
        self._frame(p, r, f"REFERENCE MATCH · {ref['name'][:22]}")
        plot = QRectF(r.left() + 8, r.top() + 10, r.width() - 16, r.height() - 28)
        self._fgrid(p, plot, -18, 12, 6)
        fx = ref["freqs"]
        self._curve(p, plot, fx, ref["target"], -18, 12, MAGENTA, 2.0)
        self._curve(p, plot, fx, ref["mix"], -18, 12, BLUE, 1.4)
        self._curve(p, plot, fx, ref["eq"], -18, 12, AMBER, 1.4)
        if self.ref_result is not None:
            self._curve(p, plot, fx, self.ref_result, -18, 12, GREEN, 2.0)
        p.setFont(QFont("Consolas", 7))
        x = plot.left() + 4
        for lab, col in (("레퍼런스", MAGENTA), ("내 믹스", BLUE), ("적용 EQ", AMBER), ("결과", GREEN)):
            p.setPen(col)
            p.drawText(QPointF(x, r.bottom() - 4), lab)
            x += 62
