"""Command line interface: x32automix-cli INPUT... -o mix.wav [--roles roles.json]"""
from __future__ import annotations

import argparse
import json
import sys

from . import __version__
from .engine import MixSettings, Project, analyze, render, mute_silent
from .roles import ROLES
from .sources import SourceError, discover


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="x32automix-cli", description="X32 멀티트랙 자동 믹스")
    ap.add_argument("inputs", nargs="*", help="X-Live 세션 폴더 또는 WAV 파일/폴더")
    ap.add_argument("-o", "--output", default="mix.wav")
    ap.add_argument("--roles", help="역할 템플릿 JSON (GUI에서 저장한 파일)")
    ap.add_argument("--set", action="append", default=[], metavar="CH=ROLE",
                    help="트랙 번호(1부터)=역할키, 예: --set 1=kick --set 5=lead_vocal")
    ap.add_argument("--target", type=float, default=-14.0, help="목표 LUFS (기본 -14)")
    ap.add_argument("--start", type=float, default=0.0)
    ap.add_argument("--duration", type=float, default=None)
    ap.add_argument("--no-reverb", action="store_true")
    ap.add_argument("--stems", action="store_true")
    ap.add_argument("--no-autofix", action="store_true", help="위상 정렬/보컬 익스팬더/블리드 제거 끄기")
    ap.add_argument("--edrum", action="store_true", help="전자드럼: 드럼 위상/블리드/게이트 처리 건너뛰기")
    ap.add_argument("--no-auto-level", action="store_true", help="보컬 라이딩/구간 레벨링 끄기")
    ap.add_argument("--reference", metavar="URL|파일", help="레퍼런스 곡(유튜브 링크 또는 오디오 파일)처럼 톤/음량 맞추기")
    ap.add_argument("--ref-strength", type=float, default=0.6, help="레퍼런스 반영 강도 0~1 (기본 0.6)")
    ap.add_argument("--no-ref-loudness", action="store_true", help="레퍼런스의 음량은 따르지 않기")
    ap.add_argument("--no-autoroles", action="store_true", help="소리로 역할 자동 판별하지 않기")
    ap.add_argument("--format", choices=["wav24", "wav16", "flac"], default="wav24")
    ap.add_argument("--list-roles", action="store_true")
    ap.add_argument("--version", action="version", version=__version__)
    a = ap.parse_args(argv)
    if a.list_roles:
        for k, p in ROLES.items():
            print(f"{k:16s} {p.label}")
        return 0
    if not a.inputs:
        ap.error("입력 파일 또는 폴더를 지정하세요.")
    sets = []
    for s in a.set:
        ch, sep, role = s.partition("=")
        if not sep or not ch.strip().isdigit():
            ap.error(f"--set 형식은 번호=역할 입니다 (예: 1=kick): {s}")
        if role not in ROLES:
            ap.error(f"알 수 없는 역할: {role} (--list-roles 참고)")
        sets.append((int(ch), role))
    try:
        proj = Project(discover(a.inputs))
    except SourceError as e:
        ap.error(str(e))
    for ch, _ in sets:
        if not 1 <= ch <= len(proj.tracks):
            ap.error(f"트랙 번호는 1~{len(proj.tracks)} 사이여야 합니다: {ch}")
    print(f"{len(proj.tracks)}개 트랙, {proj.duration_s:.1f}초, {proj.fs} Hz")
    analyze(proj, lambda f, m: print(f"\r{m}", end="", file=sys.stderr), auto_roles=not a.no_autoroles)
    print(file=sys.stderr)
    if a.roles:
        with open(a.roles, encoding="utf-8") as f:
            proj.apply_template(json.load(f))
        mute_silent(proj)
    for ch, role in sets:
        proj.tracks[ch - 1].role, proj.tracks[ch - 1].role_conf = role, None
    for i, t in enumerate(proj.tracks, 1):
        auto = f"  (자동 판별 {t.role_conf * 100:.0f}%)" if t.role_conf is not None else ""
        print(f"{i:3d} {t.name:24s} {ROLES[t.role].label}{auto}")
    st = MixSettings(target_lufs=a.target, start_s=a.start, duration_s=a.duration,
                     reverb=not a.no_reverb, export_stems=a.stems, fmt=a.format, auto_fix=not a.no_autofix,
                     edrum=a.edrum, auto_level=not a.no_auto_level, ref_strength=a.ref_strength,
                     ref_loudness=not a.no_ref_loudness)
    if a.reference:
        from . import reference
        try:
            st.reference = reference.load_reference(a.reference, lambda f, m: print(f"\r레퍼런스 {f * 100:3.0f}% {m}   ", end="", file=sys.stderr))
        except reference.ReferenceError as e:
            ap.error(str(e))
        print(file=sys.stderr)
        print(f"레퍼런스: {st.reference.summary()}")
    rep = render(proj, st, a.output, lambda f, m: print(f"\r{f * 100:5.1f}% {m}   ", end="", file=sys.stderr))
    print(file=sys.stderr)
    print(f"완료: {a.output}  {rep['result_lufs']} LUFS, 피크 {rep['result_peak_db']} dBFS")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
