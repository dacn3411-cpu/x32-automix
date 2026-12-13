"""Full-window HUD shown over the main window while a job runs.

Two looks, both driven by real data (progress callback, strip plans, per-channel
levels and the spectrum of the blocks being read or written):
- "analyze": frosted-glass "analysis core" while the show is scanned
- "mix":     sci-fi holographic "mix core" (cyan HUD) while a mix renders
"""
from __future__ import annotations

import math
import time

import numpy as np
from PySide6.QtCore import QPointF, QRectF, Qt, QTimer, Signal
from PySide6.QtGui import (QColor, QConicalGradient, QFont, QLinearGradient, QPainter, QPainterPath, QPen,
                           QPolygonF, QRadialGradient)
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

# sci-fi palette: holographic cyan on deep navy, amber/red alerts
HOLO = QColor(0, 229, 255)
HOLO_DIM = QColor(0, 150, 190)
HOLO_FAINT = QColor(0, 229, 255, 40)
HOLO_TEXT = QColor(190, 248, 255)
HOLO_WARN = QColor(255, 176, 32)
HOLO_HOT = QColor(255, 60, 90)

STAGES = ["CHANNEL STRIPS", "AUTO BALANCE", "MIX BUS + VERB", "BUS GLUE", "MASTER / LIMIT", "EXPORT"]
ANALYZE_STAGES = ["LEVEL / LUFS SCAN", "SPECTRUM MAP", "ROLE DETECT", "VOICE ID"]
N_BANDS = 48
_EDGES = np.geomspace(40, 16000, N_BANDS + 1)
_FFT_N = 4096
_WIN = np.hanning(_FFT_N)


# ------------------------------------------------------------------ decorative code (pure eye candy)

def _fake_code(n: int, seed: int = 7) -> list[str]:
    """Plausible-looking DSP/asm lines for the scrolling code panels. Decoration only."""
    r = np.random.default_rng(seed)
    pats = [
        lambda: f"0x{r.integers(0, 2**32):08X}:  " + " ".join(f"{b:02X}" for b in r.integers(0, 256, 6)),
        lambda: f"mov    r{r.integers(0, 16)}, [bus+0x{r.integers(0, 65536):04X}]",
        lambda: f"vfmadd ymm{r.integers(0, 16)}, ymm{r.integers(0, 16)}, [coef+{r.integers(0, 64) * 32}]",
        lambda: f"biquad.ch{r.integers(1, 33):02d}.process(f={r.integers(40, 16000)}Hz, q={r.uniform(0.3, 4):.2f})",
        lambda: f"lufs.k_weight(blk={r.integers(0, 99999):05d}) -> {r.uniform(-40, -8):+.2f} LU",
        lambda: f"fft[{r.integers(0, 2048):04d}] = {r.uniform(-1, 1):+.4f}{r.uniform(-1, 1):+.4f}i",
        lambda: f"comp.gr[{r.integers(1, 33):02d}]  {r.uniform(-9, 0):+5.1f} dB  atk {r.integers(1, 30)}ms",
        lambda: f"limiter.lookahead  tp={r.uniform(-2, -0.1):+.2f} dBTP  ok",
        lambda: f"jnz    .L{r.integers(100, 999)}    ; block loop",
        lambda: f"osc  /ch/{r.integers(1, 33):02d}/mix/fader  ,f  {r.uniform(0, 1):.4f}",
        lambda: f"verb.plate.tail[{r.integers(0, 8)}] *= {r.uniform(0.5, 0.99):.3f}",
        lambda: f"sync  ▸ frame {r.integers(0, 10**7):07d}  crc {r.integers(0, 2**16):04X}  OK",
    ]
    return [pats[int(r.integers(0, len(pats)))]() for _ in range(n)]


CODE_LINES = _fake_code(400)
_HEX = "0123456789ABCDEF"


def _rain_columns(n: int, length: int, seed: int = 3) -> list[tuple[str, float, float]]:
    """(chars, speed px/s, phase) for each background code-rain column."""
    r = np.random.default_rng(seed)
    cols = []
    for _ in range(n):
        s = "".join(_HEX[i] for i in r.integers(0, 16, length))
        cols.append((s, float(r.uniform(40, 160)), float(r.uniform(0, 1000))))
    return cols


RAIN = _rain_columns(160, 60)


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


def analyze_stage(frac: float, msg: str) -> int:
    """Index into ANALYZE_STAGES for an analysis progress message."""
    if "남/여" in msg:
        return 3
    if "판별" in msg:
        return 2
    return 1 if frac >= 0.5 else 0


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
        self.btn.clicked.connect(self.abort.emit)
        self.timer = QTimer(self)
        self.timer.setInterval(33)
        self.timer.timeout.connect(self._tick)
        self.gen = 0
        self.mode = "mix"
        self.reset()

    @property
    def stages(self) -> list[str]:
        return ANALYZE_STAGES if self.mode == "analyze" else STAGES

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

    def start(self, mode: str = "mix"):
        self.gen += 1  # a pending close from the previous job must not hide this one
        self.mode = mode
        self.reset()
        if mode == "analyze":
            self.btn.setStyleSheet(
                "QPushButton{background:rgba(255,77,109,40);color:#FFD0DA;border:1px solid rgba(255,77,109,160);"
                "border-radius:12px;font:bold 11px 'Segoe UI';padding:7px 18px}"
                "QPushButton:hover{background:rgba(255,77,109,90)}"
            )
            self.log("ANALYSIS CORE ONLINE · 멀티트랙 스캔 시작")
            self.log(f"▶ STAGE 1/{len(ANALYZE_STAGES)}  {ANALYZE_STAGES[0]}")
        else:
            self.btn.setStyleSheet(
                "QPushButton{background:rgba(255,60,90,30);color:#FFC2CE;border:1px solid #FF3C5A;"
                "border-radius:0px;font:bold 11px 'Consolas';padding:7px 18px;letter-spacing:2px}"
                "QPushButton:hover{background:rgba(255,60,90,90)}"
            )
            self.log("MIX CORE ONLINE · 렌더 엔진 연결")
        self.resizeEvent(None)
        self.setGeometry(self.parentWidget().rect())
        self.raise_()
        self.show()
        self.timer.start()

    def finish(self, ok: bool):
        self.done = True
        self.frac = 1.0 if ok else self.frac
        if ok:
            self.log("ANALYSIS COMPLETE ✓ 트랙 판별 완료" if self.mode == "analyze" else "MIX COMPLETE ✓ 저장 완료")
        else:
            self.log("PROCESS HALTED")
        gen = self.gen
        QTimer.singleShot(1400 if ok else 300, lambda: self._close(gen))

    def _close(self, gen: int | None = None):
        if gen is not None and gen != self.gen:
            return
        self.timer.stop()
        self.hide()

    def log(self, line: str):
        self.queue.append(line)

    # ---- inputs (GUI thread)
    def on_progress(self, frac: float, msg: str):
        self.frac = max(0.0, min(1.0, frac))
        self.msg = msg
        if self.mode == "analyze":
            st = analyze_stage(frac, msg)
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
            self.log(f"▶ STAGE {st + 1}/{len(self.stages)}  {self.stages[st]}")

    def on_data(self, kind: str, data):
        if kind == "tracks":
            self.log(f"{len(data)} TRACKS LINKED · 입력 채널 연결")
            for i, t in enumerate(data, 1):
                self.names[t.key] = t.name
                self.log(f"CH{i:02d} {t.name[:16]:<16} SR OK  READ")
        elif kind == "plan":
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
        if e is not None:
            super().resizeEvent(e)

    def _shown_lines(self, rows: int) -> list[str]:
        cursor = "█" if int(time.monotonic() * 4) % 2 else ""
        out = self.lines + ([self.typing[: self.typed] + cursor] if self.typing else [])
        return out[-rows:]

    # ---- shared eye candy
    def _code_rain(self, p: QPainter, col: QColor, t: float):
        """Falling hex columns over the whole backdrop."""
        w, h = self.width(), self.height()
        lh = 13
        step = 22
        sprites = self._rain_sprites(col, lh)
        for ci, x in enumerate(range(6, w, step)):
            _, speed, phase = RAIN[ci % len(RAIN)]
            pm = sprites[ci % len(sprites)]
            span = pm.height()
            y0 = (phase + t * speed) % (h + span) - span
            p.drawPixmap(int(x), int(y0), pm)

    def _rain_sprites(self, col: QColor, lh: int) -> list:
        """Pre-rendered rain columns (text layout every frame is far too slow): fading tail, bright head."""
        key = (col.rgb(), lh)
        if getattr(self, "_rain_key", None) == key:
            return self._rain_cache
        from PySide6.QtGui import QPixmap
        font = QFont("Consolas", 9)
        out = []
        for chars, _, _ in RAIN[:24]:
            n = len(chars)
            pm = QPixmap(14, n * lh)
            pm.fill(Qt.GlobalColor.transparent)
            q = QPainter(pm)
            q.setFont(font)
            for i, ch in enumerate(chars):
                c = QColor(col)
                c.setAlpha(170 if i == n - 1 else int(8 + 40 * i / n))
                q.setPen(c)
                q.drawText(QPointF(1, (i + 1) * lh - 2), ch)
            q.end()
            out.append(pm)
        self._rain_key, self._rain_cache = key, out
        return out

    def _code_stream(self, p: QPainter, r: QRectF, t: float, hi: QColor, lo: QColor, speed: float = 60.0):
        """Fast-scrolling fake code inside r (frame drawn by caller)."""
        p.save()
        p.setClipRect(r.adjusted(6, 6, -6, -6))
        p.setFont(QFont("Consolas", 8))
        lh = 13
        rows = int(r.height() // lh) + 2
        pos = t * speed
        first = int(pos // lh)
        off = pos % lh
        for i in range(rows):
            line = CODE_LINES[(first + i) % len(CODE_LINES)]
            y = r.top() + 16 + i * lh - off
            # rows near the bottom glow brighter, like a live feed
            k = i / max(rows - 1, 1)
            c = QColor(hi if k > 0.85 else lo)
            c.setAlpha(int(70 + 170 * k))
            p.setPen(c)
            p.drawText(QPointF(r.left() + 10, y), line)
        # sweeping highlight bar
        by = r.top() + (t * 90) % r.height()
        hb = QColor(hi)
        hb.setAlpha(28)
        p.fillRect(QRectF(r.left(), by, r.width(), lh), hb)
        p.restore()

    # ---- painting
    def paintEvent(self, e):
        p = QPainter(self)
        p.setRenderHint(QPainter.RenderHint.Antialiasing)
        if self.mode == "analyze":
            self._paint_glass(p)
        else:
            self._paint_scifi(p)
        p.end()

    # ================================================================== glass look (analysis)
    def _paint_glass(self, p: QPainter):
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
        self._code_rain(p, QColor(216, 200, 255), t)

        # header
        p.setFont(QFont("Segoe UI", 12, QFont.Weight.Bold))
        p.setPen(QColor(255, 255, 255))
        p.drawText(24, 34, "X32 AutoMix  ·  Analysis Core")
        p.setFont(self.mono)
        p.setPen(CYAN_DIM)
        el = int(t)
        p.drawText(24, 50, f"T+{el // 60:02d}:{el % 60:02d}   {self.msg}")

        spec_h = max(90, int(h * 0.2))
        body_top, body_bot = 70, h - spec_h - 30
        left_w = int(w * 0.42)
        self._reactor(p, QRectF(0, body_top, left_w, body_bot - body_top - 60), t)
        self._stages(p, QRectF(24, body_bot - 50, left_w - 24, 40))
        right_w = w - left_w - 34
        tel_w = right_w * 0.6
        tel_h = body_bot - body_top - 96
        self._telemetry(p, QRectF(left_w + 10, body_top, tel_w - 8, tel_h))
        code_r = QRectF(left_w + 10 + tel_w, body_top, right_w - tel_w, tel_h)
        self._frame(p, code_r, "SCAN KERNEL · LIVE")
        self._code_stream(p, code_r, t, QColor(255, 255, 255), QColor(196, 181, 253), 55)
        self._meters(p, QRectF(left_w + 10, body_bot - 86, w - left_w - 34, 80))
        self._spectrum(p, QRectF(24, h - spec_h - 16, w - 48, spec_h), "INPUT SPECTRUM (SUM)  40Hz — 16kHz")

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
        col = GREEN if self.done else PINK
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
                   Qt.AlignmentFlag.AlignCenter, self.stages[self.stage])

    def _stages(self, p: QPainter, r: QRectF):
        names = self.stages
        cw = r.width() / len(names)
        p.setFont(QFont("Consolas", 7))
        for i, name in enumerate(names):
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
        self._frame(p, r, "TELEMETRY · 분석 로그")
        p.setFont(self.mono)
        lh = 17
        shown = self._shown_lines(max(1, int((r.height() - 12) // lh)))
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

    def _spectrum(self, p: QPainter, r: QRectF, title: str):
        self._frame(p, r, title)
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

    # ================================================================== sci-fi HUD look (mix)
    def _paint_scifi(self, p: QPainter):
        w, h = self.width(), self.height()
        t = time.monotonic() - self.t0

        # deep space backdrop + vignette
        bg = QRadialGradient(QPointF(w * 0.35, h * 0.45), max(w, h) * 0.9)
        bg.setColorAt(0, QColor(4, 32, 52, 252))
        bg.setColorAt(0.55, QColor(2, 14, 28, 252))
        bg.setColorAt(1, QColor(0, 3, 8, 252))
        p.fillRect(self.rect(), bg)

        # perspective-free tactical grid
        p.setPen(QPen(QColor(0, 229, 255, 14), 1))
        step = 32
        for x in range(0, w, step):
            p.drawLine(x, 0, x, h)
        for y in range(0, h, step):
            p.drawLine(0, y, w, y)
        p.setPen(QPen(QColor(0, 229, 255, 30), 1))
        for x in range(0, w, step * 4):
            for y in range(0, h, step * 4):
                p.drawLine(x - 4, y, x + 4, y)
                p.drawLine(x, y - 4, x, y + 4)

        # moving scan band
        sy = (t * 140) % (h + 200) - 100
        sg = QLinearGradient(0, sy - 60, 0, sy + 4)
        sg.setColorAt(0, QColor(0, 229, 255, 0))
        sg.setColorAt(1, QColor(0, 229, 255, 34))
        p.fillRect(QRectF(0, sy - 60, w, 64), sg)
        p.setPen(QPen(QColor(0, 229, 255, 90), 1))
        p.drawLine(QPointF(0, sy + 4), QPointF(w, sy + 4))
        self._code_rain(p, HOLO, t)

        # screen corner brackets
        self._brackets(p, QRectF(8, 8, w - 16, h - 16), 28, QColor(0, 229, 255, 160), 2)

        # header bar with periodic RGB-split glitch
        p.setFont(QFont("Bahnschrift", 15, QFont.Weight.DemiBold))
        title = "X32 AUTOMIX  //  MIX CORE"
        glitch = (t % 2.7) < 0.18
        if glitch:
            j = int(t * 60) % 5 - 2
            p.setPen(QColor(255, 40, 80, 200))
            p.drawText(28 + 3 + j, 38, title)
            p.setPen(QColor(40, 255, 200, 200))
            p.drawText(28 - 3 - j, 38 + 1, title)
            for k in range(4):  # torn scanline slices
                yy = (int(t * 997) * (k + 3)) % h
                p.fillRect(QRectF(0, yy, w, 2 + k), QColor(0, 229, 255, 40))
        p.setPen(HOLO)
        p.drawText(28, 38, title)
        self._oscilloscope(p, QRectF(420, 14, max(0, w - 640), 40), t)
        blink = int(t * 2) % 2
        p.setBrush(HOLO_HOT if blink else QColor(255, 60, 90, 60))
        p.setPen(Qt.PenStyle.NoPen)
        p.drawEllipse(QPointF(300, 32), 4, 4)
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.setFont(QFont("Consolas", 9))
        p.setPen(HOLO_WARN)
        p.drawText(310, 36, "LIVE RENDER")
        el = int(t)
        p.setPen(HOLO_DIM)
        p.drawText(28, 56, f"T+{el // 60:02d}:{el % 60:02d}.{int(t * 10) % 10}   SYS ▸ {self.msg}")
        # fake-but-honest hex ticker: hashes of elapsed frames, purely decorative
        hx = " ".join(f"{(int(t * 30) * 2654435761 + i * 97) & 0xFFFF:04X}" for i in range(8))
        p.setPen(QColor(0, 229, 255, 70))
        p.drawText(QRectF(0, 56, w - 28, 16), Qt.AlignmentFlag.AlignRight, hx)

        spec_h = max(100, int(h * 0.22))
        body_top, body_bot = 80, h - spec_h - 34
        left_w = int(w * 0.42)
        self._holo_core(p, QRectF(16, body_top, left_w - 16, body_bot - body_top - 62), t)
        self._holo_stages(p, QRectF(28, body_bot - 50, left_w - 28, 38), t)
        right_w = w - left_w - 42
        tel_w = right_w * 0.6
        tel_h = body_bot - body_top - 112
        self._holo_telemetry(p, QRectF(left_w + 14, body_top + 10, tel_w - 10, tel_h))
        code_r = QRectF(left_w + 14 + tel_w, body_top + 10, right_w - tel_w, tel_h)
        self._holo_frame(p, code_r, "DSP KERNEL // STREAM")
        self._code_stream(p, code_r, t, QColor(235, 252, 255), QColor(0, 200, 230), 80)
        self._holo_meters(p, QRectF(left_w + 14, body_bot - 88, w - left_w - 42, 82))
        self._holo_spectrum(p, QRectF(28, h - spec_h - 18, w - 56, spec_h))

    def _oscilloscope(self, p: QPainter, r: QRectF, t: float):
        """Header scope: a waveform synthesized from the live spectrum bands."""
        if r.width() < 60:
            return
        p.setPen(QPen(QColor(0, 229, 255, 40), 1))
        p.drawRect(r)
        p.drawLine(QPointF(r.left(), r.center().y()), QPointF(r.right(), r.center().y()))
        amps = np.clip((self.bands[::6] + 80) / 74, 0, 1)
        n = int(r.width() // 3)
        xs = np.linspace(0, 1, n)
        y = np.zeros(n)
        for i, a in enumerate(amps):
            y += a * np.sin(2 * np.pi * (xs * (2 + i * 3) + t * (1.5 + i * 0.7)))
        y /= max(len(amps), 1)
        pts = [QPointF(r.left() + xs[i] * r.width(), r.center().y() - y[i] * r.height() * 0.9) for i in range(n)]
        for wdt, a in ((5, 40), (1.4, 230)):
            p.setPen(QPen(QColor(0, 229, 255, a), wdt))
            p.drawPolyline(QPolygonF(pts))
        p.setFont(QFont("Consolas", 7))
        p.setPen(QColor(0, 229, 255, 140))
        p.drawText(QPointF(r.left() + 4, r.top() + 10), "SCOPE  MASTER L+R")

    @staticmethod
    def _brackets(p: QPainter, r: QRectF, n: float, col: QColor, width: float):
        p.setPen(QPen(col, width, Qt.PenStyle.SolidLine, Qt.PenCapStyle.SquareCap))
        l, tp, rt, b = r.left(), r.top(), r.right(), r.bottom()
        for (x, y, dx, dy) in ((l, tp, 1, 1), (rt, tp, -1, 1), (l, b, 1, -1), (rt, b, -1, -1)):
            p.drawLine(QPointF(x, y), QPointF(x + dx * n, y))
            p.drawLine(QPointF(x, y), QPointF(x, y + dy * n))

    def _holo_frame(self, p: QPainter, r: QRectF, title: str):
        """Chamfered tactical panel with glowing corner brackets and a title tab."""
        c = 12
        path = QPainterPath()
        path.moveTo(r.left() + c, r.top())
        path.lineTo(r.right(), r.top())
        path.lineTo(r.right(), r.bottom() - c)
        path.lineTo(r.right() - c, r.bottom())
        path.lineTo(r.left(), r.bottom())
        path.lineTo(r.left(), r.top() + c)
        path.closeSubpath()
        g = QLinearGradient(0, r.top(), 0, r.bottom())
        g.setColorAt(0, QColor(0, 60, 90, 120))
        g.setColorAt(1, QColor(0, 20, 36, 150))
        p.setBrush(g)
        p.setPen(QPen(QColor(0, 229, 255, 70), 1))
        p.drawPath(path)
        p.setBrush(Qt.BrushStyle.NoBrush)
        self._brackets(p, r.adjusted(-3, -3, 3, 3), 14, HOLO, 2)
        # title tab
        p.setFont(QFont("Consolas", 8, QFont.Weight.Bold))
        tw = p.fontMetrics().horizontalAdvance(title) + 20
        tab = QPolygonF([QPointF(r.left() + 18, r.top() - 16), QPointF(r.left() + 18 + tw, r.top() - 16),
                         QPointF(r.left() + 26 + tw, r.top()), QPointF(r.left() + 18, r.top())])
        p.setBrush(QColor(0, 229, 255, 40))
        p.setPen(QPen(QColor(0, 229, 255, 150), 1))
        p.drawPolygon(tab)
        p.setBrush(Qt.BrushStyle.NoBrush)
        p.setPen(HOLO)
        p.drawText(QPointF(r.left() + 28, r.top() - 4), title)

    def _holo_arc(self, p, r: QRectF, start: float, span: float, color: QColor, width: float):
        for mult, alpha in ((4.0, 25), (2.2, 60)):
            c = QColor(color)
            c.setAlpha(alpha)
            p.setPen(QPen(c, width * mult, Qt.PenStyle.SolidLine, Qt.PenCapStyle.FlatCap))
            p.drawArc(r, int(start * 16), int(span * 16))
        p.setPen(QPen(color, width, Qt.PenStyle.SolidLine, Qt.PenCapStyle.FlatCap))
        p.drawArc(r, int(start * 16), int(span * 16))

    def _holo_core(self, p: QPainter, area: QRectF, t: float):
        c = area.center()
        rad = min(area.width(), area.height()) / 2 - 14
        if rad < 40:
            return
        sq = lambda r: QRectF(c.x() - r, c.y() - r, 2 * r, 2 * r)  # noqa: E731
        col = QColor(61, 255, 143) if self.done else (HOLO_WARN if self.stage == 4 else HOLO)

        # crosshair + range rings
        p.setPen(QPen(QColor(0, 229, 255, 45), 1, Qt.PenStyle.DashLine))
        p.drawLine(QPointF(c.x() - rad - 30, c.y()), QPointF(c.x() + rad + 30, c.y()))
        p.drawLine(QPointF(c.x(), c.y() - rad - 20), QPointF(c.x(), c.y() + rad + 20))
        for rr in (1.0, 0.62, 0.34):
            p.drawEllipse(sq(rad * rr))

        # radar sweep
        sweep = QConicalGradient(c, -t * 90)
        sweep.setColorAt(0.0, QColor(0, 229, 255, 110))
        sweep.setColorAt(0.12, QColor(0, 229, 255, 0))
        sweep.setColorAt(1.0, QColor(0, 229, 255, 0))
        p.setPen(Qt.PenStyle.NoPen)
        p.setBrush(sweep)
        p.drawEllipse(sq(rad))

        # core glow + pulse
        grad = QRadialGradient(c, rad * 0.5)
        pulse = 0.5 + 0.5 * math.sin(t * 4.0)
        grad.setColorAt(0, QColor(col.red(), col.green(), col.blue(), int(90 + 70 * pulse)))
        grad.setColorAt(0.6, QColor(col.red(), col.green(), col.blue(), 30))
        grad.setColorAt(1, QColor(0, 0, 0, 0))
        p.setBrush(grad)
        p.drawEllipse(sq(rad * 0.5))
        p.setBrush(Qt.BrushStyle.NoBrush)

        # outer graduated ring with degree labels (slow spin)
        p.save()
        p.translate(c)
        p.rotate(-t * 8)
        p.setFont(QFont("Consolas", 7))
        for i in range(120):
            a = math.radians(i * 3)
            major = i % 10 == 0
            r1 = rad + (10 if major else 5)
            p.setPen(QPen(QColor(0, 229, 255, 200 if major else 70), 1.2))
            p.drawLine(QPointF(math.cos(a) * (rad + 2), math.sin(a) * (rad + 2)),
                       QPointF(math.cos(a) * r1, math.sin(a) * r1))
        p.restore()

        # counter-rotating hologram segments
        for k, (rr, spd, n, span) in enumerate(((0.9, -50, 3, 60), (0.74, 80, 5, 28), (0.42, -140, 8, 14))):
            for j in range(n):
                self._holo_arc(p, sq(rad * rr), t * spd + j * 360 / n, span, HOLO_DIM, 2 if k else 3)

        # orbiting particles on three tilted ellipses
        p.setPen(Qt.PenStyle.NoPen)
        for k, (tilt, spd, cnt) in enumerate(((20, 0.9, 10), (-35, -0.6, 8), (70, 1.3, 6))):
            ca, sa = math.cos(math.radians(tilt)), math.sin(math.radians(tilt))
            for j in range(cnt):
                a = t * spd + j * 2 * math.pi / cnt
                ex, ey = math.cos(a) * rad * 0.95, math.sin(a) * rad * 0.35
                px, py = c.x() + ex * ca - ey * sa, c.y() + ex * sa + ey * ca
                front = math.sin(a) > 0
                p.setBrush(QColor(235, 252, 255, 230) if front else QColor(0, 229, 255, 90))
                p.drawEllipse(QPointF(px, py), 2.6 if front else 1.6, 2.6 if front else 1.6)
        p.setBrush(Qt.BrushStyle.NoBrush)

        # level-reactive hexagon: radius follows overall output level
        lv = max(self.shown_lv.values(), default=-90.0)
        k = max(0.0, min(1.0, (lv + 50) / 50))
        hr = rad * (0.24 + 0.08 * k)
        hexa = QPolygonF([QPointF(c.x() + hr * math.cos(math.radians(60 * i + t * 30)),
                                  c.y() + hr * math.sin(math.radians(60 * i + t * 30))) for i in range(6)])
        p.setPen(QPen(QColor(col.red(), col.green(), col.blue(), 180), 1.5))
        p.drawPolygon(hexa)

        # progress arc
        p.setPen(QPen(QColor(0, 229, 255, 30), 10))
        p.drawEllipse(sq(rad * 0.82))
        self._holo_arc(p, sq(rad * 0.82), 90, -360 * self.shown, col, 5)
        # progress head marker
        ang = math.radians(90 - 360 * self.shown)
        hp = QPointF(c.x() + math.cos(ang) * rad * 0.82, c.y() - math.sin(ang) * rad * 0.82)
        p.setBrush(QColor(255, 255, 255))
        p.setPen(Qt.PenStyle.NoPen)
        p.drawEllipse(hp, 4, 4)
        p.setBrush(Qt.BrushStyle.NoBrush)

        # readouts
        p.setPen(QColor(235, 252, 255))
        p.setFont(QFont("Bahnschrift", 44, QFont.Weight.DemiBold))
        p.drawText(sq(rad * 0.6), Qt.AlignmentFlag.AlignCenter, f"{int(self.shown * 100)}%")
        p.setFont(QFont("Consolas", 9, QFont.Weight.Bold))
        p.setPen(col)
        p.drawText(QRectF(c.x() - rad, c.y() + rad * 0.3, 2 * rad, 18),
                   Qt.AlignmentFlag.AlignCenter, f"◆ {self.stages[self.stage]} ◆")
        p.setFont(QFont("Consolas", 8))
        p.setPen(HOLO_DIM)
        p.drawText(QRectF(c.x() - rad, c.y() - rad * 0.42, 2 * rad, 14),
                   Qt.AlignmentFlag.AlignCenter, f"OUT {lv:+.1f} dB" if lv > -89 else "OUT  --.- dB")

    def _holo_stages(self, p: QPainter, r: QRectF, t: float):
        names = self.stages
        cw = r.width() / len(names)
        p.setFont(QFont("Consolas", 7, QFont.Weight.Bold))
        for i, name in enumerate(names):
            x0, x1 = r.x() + i * cw, r.x() + (i + 1) * cw - 3
            chev = QPolygonF([QPointF(x0, r.top()), QPointF(x1 - 8, r.top()), QPointF(x1, r.center().y()),
                              QPointF(x1 - 8, r.bottom()), QPointF(x0, r.bottom()),
                              QPointF(x0 + (8 if i else 0), r.center().y())])
            if i < self.stage or self.done:
                fill, pen, txt = QColor(0, 229, 255, 55), HOLO_DIM, HOLO_TEXT
            elif i == self.stage:
                a = int(110 + 90 * (0.5 + 0.5 * math.sin(t * 7)))
                fill, pen, txt = QColor(0, 229, 255, a), HOLO, QColor(0, 20, 30)
            else:
                fill, pen, txt = QColor(0, 229, 255, 8), QColor(0, 229, 255, 50), QColor(0, 150, 190, 150)
            p.setPen(QPen(pen, 1))
            p.setBrush(fill)
            p.drawPolygon(chev)
            p.setPen(txt)
            p.drawText(QRectF(x0 + 8, r.top(), x1 - x0 - 16, r.height()),
                       Qt.AlignmentFlag.AlignCenter | Qt.TextFlag.TextWordWrap, name)
        p.setBrush(Qt.BrushStyle.NoBrush)

    def _holo_telemetry(self, p: QPainter, r: QRectF):
        self._holo_frame(p, r, "TELEMETRY // 적용 중인 처리")
        p.setFont(self.mono)
        lh = 17
        shown = self._shown_lines(max(1, int((r.height() - 12) // lh)))
        p.save()
        p.setClipRect(r.adjusted(6, 4, -6, -4))
        for i, line in enumerate(shown):
            last = i == len(shown) - 1
            y = r.top() + 18 + i * lh
            if line.startswith("▶"):
                p.fillRect(QRectF(r.left() + 4, y - 13, r.width() - 8, lh - 1), QColor(255, 176, 32, 28))
                p.setPen(HOLO_WARN)
            elif "COMPLETE" in line:
                p.setPen(QColor(61, 255, 143))
            elif "HALTED" in line:
                p.setPen(HOLO_HOT)
            else:
                p.setPen(QColor(235, 252, 255) if last else QColor(120, 210, 230))
            p.drawText(QPointF(r.left() + 12, y), line)
        p.restore()

    def _holo_meters(self, p: QPainter, r: QRectF):
        self._holo_frame(p, r, "CHANNEL LEVELS")
        keys = list(self.names)[:32]
        if not keys:
            return
        bw = (r.width() - 16) / len(keys)
        inner_h = r.height() - 26
        for i, k in enumerate(keys):
            v = self.shown_lv.get(k, -90.0)
            f = max(0.0, min(1.0, (v + 60) / 60))
            x = r.left() + 8 + i * bw
            p.fillRect(QRectF(x + 1, r.top() + 6, bw - 3, inner_h), QColor(0, 229, 255, 14))
            # segmented LED ladder
            segs = max(6, int(inner_h // 4))
            lit = int(segs * f)
            for s in range(lit):
                fr = s / segs
                col = HOLO_HOT if fr > 0.92 else HOLO_WARN if fr > 0.78 else HOLO
                yy = r.top() + 6 + inner_h - (s + 1) * (inner_h / segs)
                p.fillRect(QRectF(x + 1, yy + 1, bw - 3, inner_h / segs - 1), col)
            p.setPen(QColor(0, 180, 210))
            p.setFont(QFont("Consolas", 7))
            p.drawText(QRectF(x, r.bottom() - 15, bw, 12), Qt.AlignmentFlag.AlignCenter, f"{i + 1}")

    def _holo_spectrum(self, p: QPainter, r: QRectF):
        self._holo_frame(p, r, "MASTER SPECTRUM // 40Hz — 16kHz")
        inner = r.adjusted(10, 8, -10, -18)
        # dB guide lines
        p.setFont(QFont("Consolas", 7))
        for db in (-12, -24, -48):
            y = inner.bottom() - inner.height() * (db + 80) / 74
            p.setPen(QPen(QColor(0, 229, 255, 30), 1, Qt.PenStyle.DotLine))
            p.drawLine(QPointF(inner.left(), y), QPointF(inner.right(), y))
            p.setPen(QColor(0, 150, 190, 140))
            p.drawText(QPointF(inner.right() - 26, y - 2), f"{db}")
        bw = inner.width() / N_BANDS
        top_pts = []
        for i in range(N_BANDS):
            f = max(0.0, min(1.0, (self.bands[i] + 80) / 74))
            cap = max(0.0, min(1.0, (self.caps[i] + 80) / 74))
            x = inner.left() + i * bw
            hh = inner.height() * f
            g = QLinearGradient(0, inner.bottom(), 0, inner.bottom() - inner.height())
            g.setColorAt(0, QColor(0, 120, 170, 200))
            g.setColorAt(0.6, QColor(0, 229, 255, 230))
            g.setColorAt(1, QColor(235, 252, 255, 255))
            p.fillRect(QRectF(x + 1, inner.bottom() - hh, bw - 3, hh), g)
            # faint glow halo
            p.fillRect(QRectF(x - 1, inner.bottom() - hh - 2, bw + 1, hh + 2), QColor(0, 229, 255, 18))
            cy = inner.bottom() - inner.height() * cap - 2
            p.fillRect(QRectF(x + 1, cy, bw - 3, 2), HOLO_WARN if cap > 0.85 else QColor(255, 255, 255, 220))
            top_pts.append(QPointF(x + bw / 2, inner.bottom() - hh))
        # envelope line over the bars
        if top_pts:
            p.setPen(QPen(QColor(235, 252, 255, 160), 1.2))
            p.drawPolyline(QPolygonF(top_pts))
        # frequency labels
        p.setPen(QColor(0, 150, 190, 160))
        for hz, lab in ((100, "100"), (1000, "1k"), (10000, "10k")):
            i = float(np.searchsorted(_EDGES, hz))
            p.drawText(QPointF(inner.left() + i * bw, r.bottom() - 5), lab)
