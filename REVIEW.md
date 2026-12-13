# 리뷰 가이드 (외부 리뷰어 / AI IDE용)

이 문서는 코드 검수자가 빠르게 핵심을 짚을 수 있도록 설계 결정과 알려진 한계를 정리한 것입니다.

## 구조

| 파일 | 역할 |
|---|---|
| `src/x32automix/sources.py` | 입력 탐색. X-Live 세션(8자리 16진수 WAV 연속 파일) 이어 붙이기, 개별 파일, 블록 리더 |
| `src/x32automix/roles.py` | 역할별 프리셋(HPF, EQ, 컴프, 게이트, 목표 LU, 팬, 리버브 센드)과 이름 기반 역할 추측 |
| `src/x32automix/dsp.py` | 스트리밍 DSP: RBJ 바이쿼드, 컴프/게이트, 룩어헤드 리미터, 컨볼루션 리버브, BS.1770 라우드니스 |
| `src/x32automix/engine.py` | 분석 → 계획 → 렌더 파이프라인, 리포트 |
| `src/x32automix/gui.py` | Tkinter GUI (작업 스레드 + 큐 폴링) |
| `src/x32automix/cli.py` | CLI |
| `src/x32automix/selftest.py` | 빌드된 앱 점검(`--selftest`), CI에서 실행 |
| `packaging/` | PyInstaller 빌드 스크립트, Inno Setup 스크립트 |
| `.github/workflows/` | CI(3 OS 테스트), 태그 푸시 시 설치파일 빌드 및 Release |

## 핵심 설계 결정 (검토 요청)

1. **메모리 일정한 스트리밍 처리**: 모든 프로세서는 블록 간 상태를 유지합니다(`sosfilt` zi, `lfilter` zi, 리미터 히스토리,
   리버브 꼬리). 테스트가 블록 크기와 무관하게 같은 결과인지 확인합니다(`test_sos_filter_block_invariance`,
   `test_limiter_ceiling_and_block_invariance`, `test_reverb_streaming_equals_full_convolution`).
2. **채널 스트립을 두 번 실행**(레벨 측정 패스, 믹스 패스): 트랙별 임시 파일을 만들지 않기 위한 선택. 처리가 결정적이므로 결과는 같습니다.
   CPU를 더 쓰는 대신 디스크 사용은 스테레오 임시 파일 1개뿐입니다.
3. **어택/릴리즈 스무딩 = 1-pole 어택 → 지수 릴리즈 피크 홀드**(`dsp.AttackRelease`, `dsp.ReleaseHold`): `y[n] = max(x[n], a·y[n-1])`를
   로그 영역 누적 최대값으로 벡터화. 짧은 트랜지언트 뒤에도 설정한 릴리즈 시간을 지킵니다(이전의 max(빠른, 느린 1-pole) 근사는 짧은 펄스 뒤 어택 속도로 닫혔음).
   고전적인 분기형 스무더와 완전히 같지는 않습니다(상승 구간에서 느린 필터가 약간 뒤따라옴). 검토 포인트.
4. **룩어헤드 리미터**: r = 필요한 감쇄량, h = 전방 최대(L), a = 후방 평균(L) → a[i] ≥ r[i] 보장. 감쇄량은 4배 오버샘플링 트루피크(`dsp.TruePeak`)에서 계산.
5. **밸런스**: 처리된 채널 라우드니스(게이팅 포함)를 측정해 `ANCHOR_LUFS(-20) + 역할 target_lu - 공유 보정 + 사용자 트림`이 되도록 페이더 설정.
   마스터에서 목표 LUFS로 다시 맞추므로 앵커 값은 내부 기준일 뿐입니다.
6. **자동 공진 컷만, 부스트 없음**: 라이브 마이크에서 부스트는 블리드/노이즈를 키우기 쉬워서 의도적으로 컷만 합니다.
7. **미사용 채널 자동 판별**: 피크 < -60 dBFS 또는 라우드니스 < -70 LUFS.
8. **X-Live 판별**: 폴더에 `^[0-9A-F]{8}\.WAV$` 파일이 있으면 그 파일들만 한 세션으로 보고 16진수 순으로 이어 붙임(번호가 빠지면 오류).
   파일을 직접 여러 개 골라도 같은 폴더의 분할 파일은 하나로 묶음. 카드 루트의 `X_LIVE/` 아래도 찾음.

## 알려진 한계 / 개선 후보

- 위상 정렬(킥 인/아웃, 스네어 탑/바텀), 블리드 억제, 피드백 링 제거 없음.
- 곡 단위 자동화/구간별 밸런스 없음(전체 공연에 고정 설정).
- 프리셋 값은 일반적인 시작점이며 실제 X32 녹음으로 청감 튜닝이 더 필요.
- X32 씬(.scn) 내보내기 미구현(리포트 텍스트로만 제공).
- 코드 서명/공증 없음.

## 확인 방법

```bash
python -m pip install -e ".[dev]"
python -m pytest -q
python -m x32automix                      # GUI
python packaging/build.py && dist/X32AutoMix/X32AutoMix --selftest
```
