"""Tkinter desktop app: load recording -> assign roles -> render mix."""
from __future__ import annotations

import json
import os
import queue
import subprocess
import sys
import threading
import time
import tkinter as tk
from pathlib import Path
from tkinter import filedialog, messagebox, ttk

from . import __version__
from .engine import Cancelled, MixSettings, Project, analyze, render
from .roles import LABEL_TO_KEY, ROLES
from .sources import SourceError, discover

ROLE_LABELS = [p.label for p in ROLES.values()]
TARGETS = {"-14 LUFS (유튜브/스트리밍)": -14.0, "-16 LUFS (애플뮤직/팟캐스트)": -16.0,
           "-18 LUFS (여유 있게)": -18.0, "-23 LUFS (방송 EBU R128)": -23.0}
FORMATS = {"WAV 24비트": "wav24", "WAV 16비트": "wav16", "FLAC": "flac"}
COLS = ("no", "name", "role", "trim", "pan", "peak", "lufs")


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


class App(ttk.Frame):
    def __init__(self, root: tk.Tk):
        super().__init__(root, padding=8)
        self.root = root
        self.project: Project | None = None
        self.q: queue.Queue = queue.Queue()
        self.cancel = threading.Event()
        self.worker: threading.Thread | None = None
        self.last_output: Path | None = None
        self._last_progress = 0.0
        root.title(f"X32 AutoMix {__version__}")
        root.geometry("1040x720")
        root.minsize(860, 560)
        self.pack(fill="both", expand=True)
        self._build()
        root.protocol("WM_DELETE_WINDOW", self._on_close)
        self.after(100, self._poll)

    # ------------------------------------------------------------------ layout
    def _build(self):
        bar = ttk.Frame(self)
        bar.pack(fill="x")
        self.action_buttons: list[ttk.Button] = []  # disabled while a job runs

        def action(parent, text, cmd):
            b = ttk.Button(parent, text=text, command=cmd)
            self.action_buttons.append(b)
            return b

        action(bar, "X-Live 세션 폴더 열기", self.open_folder).pack(side="left")
        action(bar, "오디오 파일 열기", self.open_files).pack(side="left", padx=4)
        ttk.Separator(bar, orient="vertical").pack(side="left", fill="y", padx=6)
        action(bar, "역할 템플릿 불러오기", self.load_template).pack(side="left")
        action(bar, "역할 템플릿 저장", self.save_template).pack(side="left", padx=4)
        self.info = ttk.Label(self, text="녹음 폴더(X-Live 세션: 00000001.WAV…) 또는 트랙별 WAV 파일을 여세요.")
        self.info.pack(fill="x", pady=(6, 4))

        mid = ttk.Frame(self)
        mid.pack(fill="both", expand=True)
        self.tree = ttk.Treeview(mid, columns=COLS, show="headings", selectmode="extended")
        heads = {"no": ("#", 40), "name": ("트랙 이름", 220), "role": ("역할", 150), "trim": ("트림 dB", 70),
                 "pan": ("팬", 60), "peak": ("입력 피크", 80), "lufs": ("입력 LUFS", 80)}
        for c, (h, w) in heads.items():
            self.tree.heading(c, text=h)
            self.tree.column(c, width=w, anchor="w" if c in ("name", "role") else "center",
                             stretch=c == "name")
        sb = ttk.Scrollbar(mid, orient="vertical", command=self.tree.yview)
        self.tree.configure(yscrollcommand=sb.set)
        self.tree.pack(side="left", fill="both", expand=True)
        sb.pack(side="left", fill="y")
        self.tree.bind("<Double-1>", self._edit_cell)
        self.tree.tag_configure("unused", foreground="#999999")

        bulk = ttk.Frame(self)
        bulk.pack(fill="x", pady=4)
        ttk.Label(bulk, text="선택한 트랙들의 역할:").pack(side="left")
        self.bulk_role = ttk.Combobox(bulk, values=ROLE_LABELS, state="readonly", width=18)
        self.bulk_role.pack(side="left", padx=4)
        action(bulk, "적용", self._apply_bulk).pack(side="left")
        ttk.Label(bulk, text="  (셀을 더블클릭하면 이름/역할/트림/팬을 바꿀 수 있습니다. 팬: 자동, C, L30, R70)",
                  foreground="#666").pack(side="left")

        opts = ttk.LabelFrame(self, text="믹스 설정", padding=6)
        opts.pack(fill="x", pady=4)
        ttk.Label(opts, text="목표 음량").grid(row=0, column=0, sticky="w")
        self.target = ttk.Combobox(opts, values=list(TARGETS), state="readonly", width=26)
        self.target.current(0)
        self.target.grid(row=0, column=1, sticky="w", padx=4)
        ttk.Label(opts, text="출력 형식").grid(row=0, column=2, sticky="w", padx=(12, 0))
        self.fmt = ttk.Combobox(opts, values=list(FORMATS), state="readonly", width=12)
        self.fmt.current(0)
        self.fmt.grid(row=0, column=3, sticky="w", padx=4)
        self.reverb = tk.BooleanVar(value=True)
        ttk.Checkbutton(opts, text="리버브", variable=self.reverb).grid(row=0, column=4, padx=(12, 0))
        ttk.Label(opts, text="양(dB)").grid(row=0, column=5)
        self.reverb_db = tk.DoubleVar(value=0.0)
        ttk.Spinbox(opts, from_=-12, to=6, increment=1, textvariable=self.reverb_db, width=5).grid(row=0, column=6)
        self.glue = tk.BooleanVar(value=True)
        ttk.Checkbutton(opts, text="버스 컴프", variable=self.glue).grid(row=0, column=7, padx=(12, 0))
        self.stems = tk.BooleanVar(value=False)
        ttk.Checkbutton(opts, text="트랙별 스템도 저장", variable=self.stems).grid(row=1, column=4, columnspan=3, sticky="w", padx=(12, 0), pady=(6, 0))
        ttk.Label(opts, text="구간 시작(초)").grid(row=1, column=0, sticky="w", pady=(6, 0))
        self.start_s = tk.StringVar(value="0")
        ttk.Entry(opts, textvariable=self.start_s, width=8).grid(row=1, column=1, sticky="w", padx=4, pady=(6, 0))
        ttk.Label(opts, text="길이(초, 비우면 끝까지)").grid(row=1, column=2, sticky="w", padx=(12, 0), pady=(6, 0))
        self.dur_s = tk.StringVar(value="")
        ttk.Entry(opts, textvariable=self.dur_s, width=8).grid(row=1, column=3, sticky="w", padx=4, pady=(6, 0))

        run = ttk.Frame(self)
        run.pack(fill="x", pady=4)
        self.btn_preview = action(run, "미리듣기 30초 렌더", lambda: self.start_render(True))
        self.btn_preview.pack(side="left")
        self.btn_render = action(run, "믹스 렌더", lambda: self.start_render(False))
        self.btn_render.pack(side="left", padx=4)
        self.btn_cancel = ttk.Button(run, text="취소", command=self.cancel.set, state="disabled")
        self.btn_cancel.pack(side="left")
        self.btn_open = ttk.Button(run, text="결과 폴더 열기", state="disabled",
                                   command=lambda: self.last_output and open_folder(self.last_output.parent))
        self.btn_open.pack(side="right")
        self.prog = ttk.Progressbar(self, maximum=1.0)
        self.prog.pack(fill="x")
        self.status = ttk.Label(self, text="")
        self.status.pack(fill="x")

    # ------------------------------------------------------------------ loading
    def open_folder(self):
        d = filedialog.askdirectory(title="X-Live 세션 폴더 또는 WAV 폴더 선택")
        if d:
            self._load([d])

    def open_files(self):
        fs = filedialog.askopenfilenames(title="오디오 파일 선택",
                                         filetypes=[("Audio", "*.wav *.WAV *.flac *.FLAC *.aif *.AIF *.aiff *.AIFF "
                                                               "*.w64 *.W64 *.rf64 *.RF64"), ("All", "*.*")])
        if fs:
            self._load(list(fs))

    def _load(self, paths):
        if self._busy():
            return
        self.status.config(text="여는 중…")
        # slow SD cards / network folders: scan in the worker, not on the UI thread
        self._run(lambda: self.q.put(("loaded", discover(paths))))

    def _loaded(self, streams):
        self.project = Project(streams)
        p = self.project
        self.info.config(text=f"{', '.join(s.label for s in streams)}  |  {len(p.tracks)}트랙, "
                              f"{p.duration_s / 60:.1f}분, {p.fs} Hz")
        self._refresh()
        self._run(self._job_analyze)

    def _job_analyze(self):
        analyze(self.project, self._progress, self.cancel)
        self.q.put(("analyzed", None))

    # ------------------------------------------------------------------ table
    def _refresh(self):
        self.tree.delete(*self.tree.get_children())
        if not self.project:
            return
        for i, t in enumerate(self.project.tracks):
            st = t.stats
            peak = f"{st.peak_db:.1f}" if st and st.peak_db > -200 else "-"
            lufs = f"{st.loudness:.1f}" if st and st.loudness > -200 else "-"
            self.tree.insert("", "end", iid=str(i), values=(
                i + 1, t.name, ROLES[t.role].label, f"{t.gain_db:+.1f}", _fmt_pan(t.pan), peak, lufs),
                tags=("unused",) if t.role == "unused" else ())

    def _edit_cell(self, ev):
        if not self.project or self._busy():
            return
        row = self.tree.identify_row(ev.y)
        col = self.tree.identify_column(ev.x)
        if not row or not col or col == "#0":
            return
        ci = int(col[1:]) - 1
        if not 0 <= ci < len(COLS) or COLS[ci] not in ("name", "role", "trim", "pan"):
            return
        cname = COLS[ci]
        t = self.project.tracks[int(row)]
        box = self.tree.bbox(row, col)
        if not box:  # cell scrolled out of view
            return
        x, y, w, h = box
        if cname == "role":
            w_ = ttk.Combobox(self.tree, values=ROLE_LABELS, state="readonly")
            w_.set(ROLES[t.role].label)
        else:
            w_ = ttk.Entry(self.tree)
            w_.insert(0, {"name": t.name, "trim": f"{t.gain_db:g}", "pan": _fmt_pan(t.pan)}[cname])
            w_.select_range(0, "end")
        w_.place(x=x, y=y, width=w, height=h)
        w_.focus_set()

        done = [False]

        def commit(_=None):
            # Return/ComboboxSelected destroy the widget, which fires FocusOut once more
            if done[0] or not w_.winfo_exists():
                return
            done[0] = True
            v = w_.get()
            try:
                if cname == "name":
                    t.name = v.strip() or t.name
                elif cname == "role":
                    t.role = LABEL_TO_KEY[v]
                elif cname == "trim":
                    t.gain_db = max(-24.0, min(24.0, float(v)))
                elif cname == "pan":
                    t.pan = _parse_pan(v)
            except (ValueError, KeyError, IndexError):
                pass
            w_.destroy()
            self._refresh()
            self.tree.selection_set(row)

        w_.bind("<Return>", commit)
        w_.bind("<FocusOut>", commit)
        def cancel_edit(_=None):
            done[0] = True
            w_.destroy()

        w_.bind("<Escape>", cancel_edit)
        if cname == "role":
            w_.bind("<<ComboboxSelected>>", commit)

    def _apply_bulk(self):
        if not self.project or not self.bulk_role.get() or self._busy():
            return
        for iid in self.tree.selection():
            self.project.tracks[int(iid)].role = LABEL_TO_KEY[self.bulk_role.get()]
        self._refresh()

    # ------------------------------------------------------------------ templates
    def save_template(self):
        if not self.project or self._busy():
            return
        f = filedialog.asksaveasfilename(defaultextension=".json", filetypes=[("역할 템플릿", "*.json")],
                                         initialfile="x32_roles.json")
        if f:
            Path(f).write_text(json.dumps(self.project.to_template(), ensure_ascii=False, indent=2), encoding="utf-8")

    def load_template(self):
        if self._busy():
            return
        if not self.project:
            messagebox.showinfo("안내", "먼저 녹음을 여세요.")
            return
        f = filedialog.askopenfilename(filetypes=[("역할 템플릿", "*.json")])
        if f:
            try:
                n = self.project.apply_template(json.loads(Path(f).read_text(encoding="utf-8")))
            except Exception as e:  # noqa: BLE001
                messagebox.showerror("템플릿 오류", str(e))
                return
            self._refresh()
            self.status.config(text=f"템플릿 적용: {n}개 트랙")

    # ------------------------------------------------------------------ render
    def _settings(self, preview: bool) -> MixSettings | None:
        try:
            start = float(self.start_s.get() or 0)
            dur = 30.0 if preview else (float(self.dur_s.get()) if self.dur_s.get().strip() else None)
            reverb_db = float(self.reverb_db.get())
        except (ValueError, tk.TclError):
            messagebox.showerror("입력 오류", "구간 시작/길이와 리버브 양은 숫자로 입력하세요.")
            return None
        if start < 0 or (dur is not None and dur <= 0):
            messagebox.showerror("입력 오류", "구간 시작은 0 이상, 길이는 0보다 커야 합니다.")
            return None
        return MixSettings(target_lufs=TARGETS[self.target.get()], reverb=self.reverb.get(),
                           reverb_db=reverb_db, glue=self.glue.get(), start_s=start,
                           duration_s=dur, fmt=FORMATS[self.fmt.get()],
                           export_stems=self.stems.get() and not preview)

    def start_render(self, preview: bool):
        if not self.project or self._busy():
            return
        if not self.project.analyzed:
            messagebox.showinfo("안내", "분석이 끝난 뒤 렌더할 수 있습니다.")
            return
        st = self._settings(preview)
        if st is None:
            return
        ext = ".flac" if st.fmt == "flac" else ".wav"
        first = self.project.streams[0].files[0]
        default_dir = first.parent.parent if self.project.streams[0].is_xlive else first.parent
        name = ("preview" if preview else "automix") + ext
        out = filedialog.asksaveasfilename(initialdir=str(default_dir), initialfile=name, defaultextension=ext,
                                           filetypes=[("Audio", "*" + ext)])
        if not out:
            return
        self._run(lambda: self._job_render(st, Path(out)))

    def _job_render(self, st: MixSettings, out: Path):
        rep = render(self.project, st, out, self._progress, self.cancel)
        self.q.put(("rendered", (out, rep)))

    # ------------------------------------------------------------------ worker plumbing
    def _busy(self):
        return self.worker is not None and self.worker.is_alive()

    def _run(self, fn):
        self.cancel.clear()

        def wrap():
            try:
                fn()
            except Cancelled:
                self.q.put(("cancelled", None))
            except SourceError as e:
                self.q.put(("error", str(e)))
            except Exception as e:  # noqa: BLE001
                self.q.put(("error", f"{type(e).__name__}: {e}"))

        for b in self.action_buttons:
            b.config(state="disabled")
        self.btn_cancel.config(state="normal")
        self.worker = threading.Thread(target=wrap, daemon=True)
        self.worker.start()

    def _progress(self, frac, msg):
        now = time.monotonic()
        if now - self._last_progress >= 0.1 or frac >= 1.0:  # throttle: the UI only redraws every 100 ms
            self._last_progress = now
            self.q.put(("progress", (frac, msg)))

    def _on_close(self):
        if not self._busy():
            self.root.destroy()
            return
        if not messagebox.askyesno("종료", "작업 중입니다. 취소하고 종료할까요?"):
            return
        self.cancel.set()
        self.status.config(text="취소하고 정리하는 중…")
        self._close_when_idle()

    def _close_when_idle(self):
        # wait for the worker's cleanup (temp premaster, open files) before exiting
        if self._busy():
            self.after(100, self._close_when_idle)
        else:
            self.root.destroy()

    def _poll(self):
        progress = None
        try:
            for _ in range(500):
                kind, data = self.q.get_nowait()
                if kind == "progress":
                    progress = data
                    continue
                progress = None  # the finish message below sets the status text
                if self.worker is not None:
                    self.worker.join(timeout=2)
                for b in self.action_buttons:
                    b.config(state="normal")
                self.btn_cancel.config(state="disabled")
                if kind == "loaded":
                    self._loaded(data)
                elif kind == "analyzed":
                    self._refresh()
                    unused = sum(t.role == "unused" for t in self.project.tracks)
                    self.status.config(text=f"분석 완료. 신호가 거의 없는 {unused}개 채널은 '사용 안 함'으로 표시했습니다. "
                                            "각 트랙의 역할을 지정하세요.")
                elif kind == "rendered":
                    out, rep = data
                    self.last_output = out
                    self.btn_open.config(state="normal")
                    self.status.config(text=f"완료: {out.name}  {rep['result_lufs']} LUFS, 피크 {rep['result_peak_db']} dBFS")
                    messagebox.showinfo("완료", f"{out}\n\n결과 음량 {rep['result_lufs']} LUFS, 피크 {rep['result_peak_db']} dBFS\n"
                                              f"설정 리포트: {out.with_suffix('.report.txt').name}")
                elif kind == "cancelled":
                    self.status.config(text="취소했습니다.")
                    self.prog["value"] = 0
                elif kind == "error":
                    self.status.config(text="오류: " + data)
                    messagebox.showerror("오류", data)
        except queue.Empty:
            pass
        if progress is not None:
            self.prog["value"] = progress[0]
            self.status.config(text=progress[1])
        self.after(100, self._poll)


def main():
    root = tk.Tk()
    try:
        style = ttk.Style(root)
        if "vista" in style.theme_names():
            style.theme_use("vista")
        elif "clam" in style.theme_names():
            style.theme_use("clam")
    except tk.TclError:
        pass
    App(root)
    root.mainloop()


if __name__ == "__main__":
    main()
