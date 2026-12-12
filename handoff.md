# Handoff: 첫 레이저 점등 (게이트 경유) 완료 → 조준 보정 → 게이트 틱 간격 → 기록 정리 → 이월

**Last session close**: 2026-12-12 16:41 (12-11 03:55 시작, 스모크 · 표적기 젯슨 구동 · 레이저 서보 보정 · r4 · r5 · 한계 · 틱 진단 · LED 시험 → 16:38 레이저 게이트 런 PASS by 학생 눈 · 로그)
**상태**: ready — 회의록 `2026-12-11-0356-smoke-mover-jetson.md` 는 Draft (학생 검토 전)

## 세션 시작의 순서
1. `date` → `git pull` → `git log --oneline 629f535..HEAD` 로 노트북 · 오린 커밋을 **전부** 확인 (첫 줄 = 이 세션의 종료 `notes:` 커밋)
2. 이 파일 · 위 회의록 정독 → 아래 시퀀스를 계획으로 보고 → 승인 후 착수. **답은 전부 한국어** (진행 중 글 포함)
3. 젯슨을 재부팅했으면 `cat /sys/devices/platform/bus@0/c250000.i2c/power/control` 이 `on` 인지 확인 → 아니면 학생이 `echo on | sudo tee …/power/control` (도구도 경고함)

## 다음 작업 시퀀스 (단일)
1. **회의록 검토** (학생) + 기록용 질문 두 개: 16:25 「YwRobot 이 문제」 의 내용, I2C PM udev 규칙 여부
2. **조준 보정**: 다른 세션이 12-12 03 시쯤 만든 미커밋 파일 (`docs/design/17_…` · `src/track/` · `tools/aim_calib.py` · `tools/track_run.py` · `train/` · `tests/_runner.py` · `tests/test_track_*.py`) 의 출처 · 사용 여부를 학생에게 확인 → 읽고 검토 · `--fake` 시험 → 계획 (목표 / 단계 / 검증: 격자 사이 검증점 잔차 [px] · [deg]) 승인 → 학생 입회 실행 (빔은 게이트 경유, 손 넣기 전 arm OFF, 서보 · 레이저 명령은 학생이 입력)
3. **게이트 틱 간격**: 긴 게이트 런 4 개 중 3 개 VOID (1557 · 1627 · 1638, 최대 16 ~ 21 ms). 실제 런의 큰 간격 시점에 단계별 시간을 남기는 계측 계획 → 원인이 하나가 될 때까지 고치지 않음 (§5-2). 추적 런을 측정으로 쓰기 전에 끝냄
4. **실험 기록 정리** (승인 뒤): `logs/experiments/2026-12-11-integrated-smoke.md` 결과 절 · 틱 프로브 (E1 ~ E15, c · g 런, 스크립트는 scratch 에만 있음) · LED / 레이저 게이트 런 기록
5. **문서 반영** (한 커밋): `02` 결정 행 (이 회의록의 결정 + 이전 이월) · `cad/README` (새 그림 `breadboard_j5_led` · `_testA` · `_testB` · `breadboard_j11_ch15_w8` · `breadboard_j5_laser`) · `docs/parts-list.md` · `03` 2 절 → 대조 필드 수
6. **이월** (차례대로): 규칙 개정 후보 승격 (이 회의록 5 + 이전 38) → 04:07 ch12 · 13 무동작 · 해제 뒤 팔 안 쓰러짐 확인 → 카메라 int01 검출 0 (불 켜짐) → 2 단계 시스템 식별 (지연 L · 각속도) · D2 `docs/frames.md` → 1424 런 가림 중 작은 오검출 (20 ~ 44 px)

## 핵심 진입점
- `tools/laser_gate_run.py` (카메라 → 추적 → `LaserGate` → ch15, 100 Hz, 틱당 칩 전송 3) · `src/pca9685.py` (`snapshot` · `state(block)` · `bus_runtime_pm`) · `src/safety.py` · `hw/limits.py` · `src/sensing/calib.py` · `hw/laser_calib.json` · `mover/calib.json`
- 레이저 게이트 명령: `.venv/bin/python tools/laser_gate_run.py --run-id $(date +%Y-%m-%d-%H%M)-lasergate --seconds 60 --exposure-us 2000 --gain 8 --sensor-mode 4 --hsv-low 0 120 40 --hsv-high 20 255 254 --max-area 40000`
- J5 그림: `cad/j5_led_swap.py` (`draw_j5_base`) · `j5_led_tests.py` · `j5_laser_restore.py`. 현재 배선 = `breadboard_j5_laser.png` (= `breadboard_jetson_integrated.png`)

## 확정 (재론 불요)
- r3 (표적기 젯슨 ch12 · 13) 12-11 05:07 · r4 (카메라 로그 = 프레임 손실 판정) 12-12 01:50 · r5 (침입 감지 없음, 손 넣기 전 arm OFF / 선 뽑기) 02:31 — 학생
- 레이저 한계 pan −26..+24° · tilt −20..+7° · 작업 영역 x −200..200 · y 50..250 mm (02:59) · 판 500 × 300 · 레이저 발 (0, 200) mm — 학생 실측 · 승인
- 레이저 보정 pan 2227.05 µs (펄스↑ 오른쪽) · tilt 1561.29 µs (펄스↑ 아래), 아래 서보 = ch0 pan · 위 = ch1 tilt / 표적기 정렬 맵 `mover/calib.json` · 보이는 상자 q1 80..140 · q2 −105..−15
- 런은 tmux `rig` (학생 입력, 에이전트 감시) / 응답 한국어 고정 (15:01) / 배선 지시는 그림으로 (16:15) / LED 재런 없이 레이저로 (16:34) — 학생
- 1638 레이저 런: arm ON / OFF 가 같은 틱, 결정 = 읽기 6000 / 6000, 레이저 점을 공으로 잡지 않음 (학생 눈 확인 16:40)

## 미결 (결정할 사람)
- I2C-7 PM 을 재부팅 뒤에도 `on` (udev 규칙) — 학생 · 권고: udev 규칙
- 미커밋 다른 세션 파일 사용 여부 — 학생 / 틱 간격 VOID 대응 — 에이전트 계획 → 학생 승인
- 에이전트 가정 — 학생 확인: OpenCV 2 스레드 · GIL 1 ms (효과 미확정) · r4 1.75 배 · 「높이 20 cm」 = 판 아랫변 기준 · 레이저 ≤ 40 mA · 이전 이월 가정 (표적기 ±20° 등, 12-11 handoff)
- 서보 4 개를 9 V 1 A + YwRobot 하나로 (전류 미측정) — 학생 · 권고: 떨림 · 멈춤이 보이면 5 V 3 A 강압 모듈

## 환경 유의
- 젯슨 헤더 · CSI 는 젯슨 전원을 끄고 꽂음. 버스 1 (27 · 28 번) 에는 아무것도 연결 안 함. 버스 7 PCA9685 #1 = 0x40: ch0 pan · ch1 tilt · ch12 · 13 표적기 · ch15 레이저. 전 채널 일괄 쓰기 금지
- 레이저: arm = J5 YwRobot 버튼. 사람 · 눈높이 조준 금지, 판 뒤 막는 판 유지, 작업 영역에 손 넣기 전 arm OFF. 구동 도구가 펄스를 내는 채로 자리를 뜨면 J7 OFF
- 오린에 `pip install opencv-python` 금지 (§8). IP · 계정은 `.env` 에만. 루트 `tmux-client-*.log` 는 커밋 안 함
