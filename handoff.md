# Handoff: 추종 비교 확증을 막대 기하부터 다시 — 피드백 켬, p kp 12, wide_x2

**Last session close**: 2026-12-13 04:07 (12-12 21:04 시작, 학습 · 시차 보정 · 탐색 2 바퀴 · 피드백 · 확증 9 런 (무효 4 · 막대 사고))
**상태**: ready — 회의록 `2026-12-12-2104-predictor-parallax-ablation.md` 는 Draft (학생 검토 전). 마감 2026-12-14 (월)

## 세션 시작의 순서
1. `date` → `git pull` → `git log --oneline 2e357ee..HEAD` 로 이 세션 마지막 커밋 뒤의 커밋을 **전부** 확인 (세션 종료 커밋 포함)
2. 이 파일 · 위 회의록 · `logs/experiments/2026-12-13-tracking-ablation.md` 를 정독 → 아래 시퀀스를 계획으로 보고 → 승인 후 착수. **답은 전부 한국어**
3. 런 도중에는 젯슨에서 분석 · 편집 · 커밋을 하지 않음 (`pgrep -af "track_run|target_mover|track_with_mover"` 로 먼저 확인)

## 다음 작업 시퀀스 (단일)
1. **막대 고정 (학생)**: 원래 각도는 기억할 수 없음 (학생 04:04). 대신 카메라로 확인함. 막대를 단단히 고정함
2. **확인 런 1 개 (학생 실행)**: 아래 루프의 p 한 런. 에이전트가 판정할 것
   - 공 경로가 화면과 작업 영역 안에 있는지
   - 정지 자세 (70 ~ 84.5 s) 에서 공이 보이는지
   - 레이저 ON 비율. 참고로 옛 기하는 u 149 ~ 997 · v 74 ~ 526 px, 정지 위치 (153, 197), 지름 190 px
3. **클럭 결정 (학생)**: `sudo jetson_clocks` 로 CPU 클럭을 고정할지 정함. 에이전트 권고: 고정함
   - 근거: 9 런을 어차피 모두 다시 돌리므로 조건이 깨지지 않고, 무효 빈발의 후보 원인을 함께 줄임
4. **확증 9 런 (학생 실행, 새 기하 · 같은 클럭)**: 런 이름은 `abl4` 로 새로 붙임
   `for x in p-c1 kf_lag-c1 learned-c1 p-c2 kf_lag-c2 learned-c2 p-c3 kf_lag-c3 learned-c3; do m=${x%-*}; r=${x#*-}; read -p "다음 $m $r: Enter=시작, q=끝 " k; [ "$k" = q ] && break; case $m in p) o="--kp 12";; kf_lag) o="--feedback";; learned) o="--feedback --model models/pred.npz";; esac; .venv/bin/python tools/track_with_mover.py --pattern wide_x2 -- --run-id $(date +%Y-%m-%d-%H%M)-abl4-$m-$r --mode $m $o --beam on --seconds 85 --exposure-us 2000 --gain 8 --sensor-mode 4 --hsv-low 0 120 40 --hsv-high 20 255 254 --max-area 40000; done`
5. **판정**: 로그 3 종에 `check_log` (ctrl 100 · cam 60 · mover 50) → VOID 런만 다시 돌림 → `tools/track_eval.py` → 사전등재 기준 (3 회 범위 겹침) 으로 보고 → 승인 뒤 실험 기록 §3 작성
6. **이월**: 영상 → 구동 지연 실측 (latency 60 ms 가정) → `docs/design/17` 갱신 (적분 동결 · 시차 · 피드백) → 규칙 개정 후보 승격 (이 회의록 4 + 이전) → 이전 handoff 의 이월 항목

## 핵심 진입점
- `tools/track_with_mover.py` (추종 + 표적기 한 명령) · `tools/track_run.py` · `tools/track_eval.py` (재생 구간 오차 · 명중) · `tools/check_log.py`
- `src/track/` (`runner` 의 `closed_mid_tick` · `servo_cmd` 작업 영역 자르기 · `controller` 피드백 · `predictor`) · `src/sensing/calib.py` (`BallPlaneAim` · `work_area_angle_range`)
- `models/pred.npz` (GRU 4,994 개, 되돌림 6.0 지름) · `train/` (WSL GPU 학습, `train/README.md`)

## 확정 (재론 불요)
- 비교 조건: p kp 12 (03:20) · kf_lag + 피드백 · learned + 피드백 (03:13, kfb 0.3 · ki 2.0), wide_x2 (시험 전용, 학습에서 뺌)
- 램프 45 °/s · 800 °/s² (00:32) · 시차 보정 h 60 mm (12-12 17:55 학생 측정) · 작업 영역 자르기 + r6 (02:04)
- 손 녹화 안 함 (22:18) · 보고서 없음 (23:32) · 학습은 WSL GPU (22:07 · 23:04) · 측정 런 preview OFF (21:43)

## 미결 (결정할 사람)
- 막대 고정 재현 방법 · 클럭 고정 — 학생 · 권고: 위 1 ~ 3 단계
- 무효 빈발 원인 (프레임 1 개 손실 · 틱 지연, 03:53:11 두 프로세스 동시) — 에이전트 가정: CPU 클럭 변동 (미확인)
- 에이전트 가정 — 학생 확인: 되돌림 6.0 (×1.25) · `i_freeze_lag_deg` 1.5° · 작업 영역 여유 1 mm · latency 60 ms · 피드백 이득 기본값 · 범위 겹침 판정 · 5 % 중단 기준

## 환경 유의
- 버스 7 PCA9685 #1 = 0x40: ch0 pan · ch1 tilt · ch12 · 13 표적기 · ch15 레이저. 전 채널 일괄 쓰기 금지
- 레이저: 사람 · 눈높이 조준 금지, 판 뒤 막는 판 유지, 작업 영역에 손 넣기 전 arm OFF. 서보 · 레이저 명령은 학생이 입력함
- 카메라는 프로그램 하나만 열 수 있음. 오린에 `pip install opencv-python` 금지. 젯슨에서 학습하지 않음. IP · 계정은 `.env` 에만
