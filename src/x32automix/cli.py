"""Command line interface: x32automix-cli INPUT... -o mix.wav [--roles roles.json]"""
from __future__ import annotations

import argparse
import json
import sys

from . import __version__
from .engine import MixSettings, Project, analyze, render
from .roles import ROLES
from .sources import discover


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="x32automix-cli", description="X32 멀티트랙 자동 믹스")
    ap.add_argument("inputs", nargs="+", help="X-Live 세션 폴더 또는 WAV 파일/폴더")
    ap.add_argument("-o", "--output", default="mix.wav")
    ap.add_argument("--roles", help="역할 템플릿 JSON (GUI에서 저장한 파일)")
    ap.add_argument("--set", action="append", default=[], metavar="CH=ROLE",
                    help="트랙 번호(1부터)=역할키, 예: --set 1=kick --set 5=lead_vocal")
    ap.add_argument("--target", type=float, default=-14.0, help="목표 LUFS (기본 -14)")
    ap.add_argument("--start", type=float, default=0.0)
    ap.add_argument("--duration", type=float, default=None)
    ap.add_argument("--no-reverb", action="store_true")
    ap.add_argument("--stems", action="store_true")
    ap.add_argument("--format", choices=["wav24", "wav16", "flac"], default="wav24")
    ap.add_argument("--list-roles", action="store_true")
    ap.add_argument("--version", action="version", version=__version__)
    a = ap.parse_args(argv)
    if a.list_roles:
        for k, p in ROLES.items():
            print(f"{k:16s} {p.label}")
        return 0
    proj = Project(discover(a.inputs))
    print(f"{len(proj.tracks)}개 트랙, {proj.duration_s:.1f}초, {proj.fs} Hz")
    analyze(proj, lambda f, m: print(f"\r{m}", end="", file=sys.stderr))
    print(file=sys.stderr)
    if a.roles:
        with open(a.roles, encoding="utf-8") as f:
            proj.apply_template(json.load(f))
    for s in a.set:
        ch, role = s.split("=", 1)
        if role not in ROLES:
            ap.error(f"알 수 없는 역할: {role} (--list-roles 참고)")
        proj.tracks[int(ch) - 1].role = role
    for i, t in enumerate(proj.tracks, 1):
        print(f"{i:3d} {t.name:24s} {ROLES[t.role].label}")
    st = MixSettings(target_lufs=a.target, start_s=a.start, duration_s=a.duration,
                     reverb=not a.no_reverb, export_stems=a.stems, fmt=a.format)
    rep = render(proj, st, a.output, lambda f, m: print(f"\r{f * 100:5.1f}% {m}   ", end="", file=sys.stderr))
    print(file=sys.stderr)
    print(f"완료: {a.output}  {rep['result_lufs']} LUFS, 피크 {rep['result_peak_db']} dBFS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
