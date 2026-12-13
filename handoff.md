# Handoff: 막대를 눕힌 기하에서 wide_l20 확인 → 사전등재 보완 → 확증 9 런 abl5

**Last session close**: 2026-12-14 06:56 (12-13 18:08 시작, 클럭 고정 · 표적기 떨림 · 서보 두 개 교체 · 재정렬 · wide_l20)
**상태**: ready — 회의록 `2026-12-13-1808-mover-vibration-wide-l20.md` 는 Draft (학생 검토 전)

## 세션 시작의 순서
1. `date` → `git pull` → `git log --oneline 265f9fc..HEAD` 로 이 세션 커밋 (`bc6f77c` · `09890d5` · `21bc20f` · 종료 커밋) 과 그 뒤 커밋을 **전부** 확인
2. 이 파일 · 위 회의록 · `logs/experiments/2026-12-13-tracking-ablation.md` 정독 → 아래 시퀀스를 계획으로 보고 → 승인 후 착수. **답은 전부 한국어**
3. 런 도중 · **학생이 루프를 돌리는 동안 (Enter 대기 포함)** 에는 젯슨에서 분석 · 편집 · 커밋을 하지 않음. 학생이 끝을 알린 뒤 `pgrep -af "track_run|vision_run|target_mover|track_with_mover"` 로 확인
4. 재부팅했으면 학생이 `sudo jetson_clocks` 를 다시 실행함 (런 머리 `cpu_clocks.fixed` 로 확인)

## 다음 작업 시퀀스 (단일)
1. **wide_l20 확인 (학생 실행, 에이전트 판정)**: 06:50 에 학생이 경로 모서리를 「막대를 조금 눕혀서」 고치기로 함 (카메라 확인 안 함). 레이저 arm OFF · 혼 확인 뒤 한 줄로 실행
   `.venv/bin/python tools/vision_run.py --run-id $(date +%Y-%m-%d-%H%M)-moveronly-l20-cam --seconds 90 --width 1280 --height 720 --fps 60 --exposure-us 2000 --gain 8 --sensor-mode 4 --hsv-low 0 120 40 --hsv-high 20 255 254 --max-area 40000 & sleep 4; .venv/bin/python mover/target_mover.py wide_l20 --direction-checked; wait`
   - 판정: 로그 PASS · 재생 중 공 검출 100 % (06:41 은 9.7 · 29.7 · 49.6 s 에 오른쪽 아래 (1035, 640) 에서 놓침) · 좌우 1.5 ~ 30 Hz 합계 ≤ 4.1 px (06:41 = 2.7 px) · 경로가 레이저 작업 영역 안 (`calib.work_area_angle_range`)
   - 대역 계산은 회의록 측정 절의 방법 (60 Hz 재표본 · FFT, 1.5 Hz 아래 제외)
2. **사전등재 보완 (실험 기록, 승인 후 commit)**: 궤적 wide_x2 → wide_l20 과 이유 (새 0번 서보가 빠를 때 떪, 회의록 측정 표) · 런 이름 `abl5` · abl4 런 전부는 탐색 기록 (확증에서 제외) · learned 는 wide_l20 을 학습에 안 씀 (wide_x2 와 같은 조건) · 판정 기준은 그대로
3. **확증 9 런 (학생 실행)**: 매 런 전 arm OFF → 혼 확인 → 손 빼기 → arm ON → Enter. **p-c1 뒤 q 로 멈추고** 에이전트 점검 (레이저 ON ≥ 95 % · 작업 영역 밖 · 추적 불안정 횟수 · 경로) 뒤 이어 감
   `for x in p-c1 kf_lag-c1 learned-c1 p-c2 kf_lag-c2 learned-c2 p-c3 kf_lag-c3 learned-c3; do m=${x%-*}; r=${x#*-}; read -p "다음 $m $r: Enter=시작, q=끝 " k; [ "$k" = q ] && break; case $m in p) o="--kp 12";; kf_lag) o="--feedback";; learned) o="--feedback --model models/pred.npz";; esac; .venv/bin/python tools/track_with_mover.py --pattern wide_l20 -- --run-id $(date +%Y-%m-%d-%H%M)-abl5-$m-$r --mode $m $o --beam on --seconds 85 --exposure-us 2000 --gain 8 --sensor-mode 4 --hsv-low 0 120 40 --hsv-high 20 255 254 --max-area 40000; done`
4. **판정**: `check_log` (ctrl 100 · cam 60 · mover 50) → VOID 만 다시 → `tools/track_eval.py` → 사전등재 기준 (3 회 범위 겹침) 으로 수치 표 먼저 보고 → 승인 뒤 실험 기록 §3
5. **이월**: 영상 → 구동 지연 실측 (latency 60 ms 가정) → `docs/design/17` 갱신 → 규칙 개정 후보 승격 (이 회의록 3 + 이전 회의록)

## 핵심 진입점
- `mover/target_mover.py` (`PATTERNS` 의 `wide_l20` · `--align` · `--release`) · `mover/calib.json` (`09890d5`, 새 서보 맵)
- `tools/track_with_mover.py` · `tools/track_run.py` · `tools/track_eval.py` · `tools/check_log.py` · `tools/vision_run.py` · `src/logger.py` (`cpu_clocks`)

## 확정 (재론 불요)
- 비교 조건: p kp 12 · kf_lag + 피드백 · learned + 피드백. 궤적 wide_l20 (06:32 · 06:35 학생)
- CPU 클럭 고정 (18:11 학생) · 혼은 매 런 전 확인 (03:34) · 막대는 원인 아님 (04:54) · 서보 두 개 교체 · 재정렬 (05:52)
- 원인: 새 0번 서보가 움직일 때 출렁임 (명령 박자 · 정지 헌팅은 기록으로 배제, 06:29)

## 미결 (결정할 사람)
- abl4 런 처리 — 학생 · 권고: 탐색 기록으로만 남김
- 정렬 「수평 왼쪽」 점의 2500 µs 상한 — 학생 · 권고: wide_l20 은 0번 최고 138° 라 확인만
- 에이전트 가정 — 학생 확인: 떨림 기준 4.1 px · 대역 경계 1.5 Hz · 끊긴 런 t0 추정 · 이전 handoff 의 가정 (되돌림 6.0 · latency 60 ms 등)

## 환경 유의
- 버스 7 PCA9685 #1 = 0x40: ch0 pan · ch1 tilt · ch12 · 13 표적기 · ch15 레이저. 전 채널 일괄 쓰기 금지. 서보 여분 없음 (06:12)
- 레이저: 사람 · 눈높이 조준 금지, 판 뒤 막는 판 유지, 작업 영역에 손 넣기 전 arm OFF. 서보 · 레이저 명령은 학생이 입력함
- 카메라는 프로그램 하나만 열 수 있음. 오린에 `pip install opencv-python` 금지. IP · 계정은 `.env` 에만
