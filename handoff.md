# Handoff: 카메라 180° · 레이저 방향 정정 완료 → 전체 aim 캘리브레이션 → 닿는 범위 판단 → 추적 전 정비

**Last session close**: 2026-12-12 19:05 (16:51 시작, 코드 검토 · 수정 → 1752 캘리브레이션 무효 → 카메라 flip 2 · 레이저 방향 정정 → 1838 방향 확인 → aim_calib 수정 · `--preview`)
**상태**: ready — 회의록 `2026-12-12-1651-aim-calib-camera-flip.md` 는 Draft (학생 검토 전)

## 세션 시작의 순서
1. `date` → `git pull` → `git log --oneline 1130706..HEAD` 로 이 세션 마지막 코드 커밋 뒤의 커밋을 **전부** 확인 (세션 종료 커밋 포함)
2. 이 파일 · 위 회의록 정독 → 아래 시퀀스를 계획으로 보고 → 승인 후 착수. **답은 전부 한국어**
3. 젯슨을 재부팅했으면 `cat /sys/devices/platform/bus@0/c250000.i2c/power/control` 이 `on` 인지 확인

## 다음 작업 시퀀스 (단일)
1. **회의록 검토** (학생) + 질문 하나: 1752 런 첫 약 8 초 (tilt −19°) 에 레이저 점이 판 위 끝을 넘었는지
2. **전체 aim 캘리브레이션** (학생 입력, 에이전트 감시, 빔은 게이트 경유):
   `.venv/bin/python tools/aim_calib.py --run-id $(date +%Y-%m-%d-%H%M)-aimcal --beam on --exposure-us 2000 --gain 8 --sensor-mode 4 --hsv-low 0 120 40 --hsv-high 20 255 254 --max-area 40000 --tilt -20 -1 --preview 8090`
   - 카메라는 tilt ≈ −0.3° 위를 못 봄 (1838) → `--tilt -20 -1`. `hw/aim_map.json` 은 지금 없음 (무효 맵은 `logs/runs/2026-12-12-1752-aimcal-aim_map.json`)
   - 확인: 제외된 점과 이유, fit / check RMS (기준 15 / 30 px), 카메라 로그가 이제 VOID 가 아닌지 (점 탐색 10 ms), 미리보기 화면
3. **닿는 범위 보고 → 학생 결정**: 레이저 tilt −20° 가 공 이동 범위 아래 약 20 % 에 못 닿음, 설계 1° = 판 위 4.8 mm (줄자 기하 7.0 mm, 1.46 배). 맵 실측으로 다시 재고 선택지 (tilt 한계 · 작업 영역 · 레이저 / 카메라 재조준) 를 추천과 함께 제시
4. **실물 `--preview` 비용**: 캘리브레이션 또는 빔 OFF 추적 런에서 ON / OFF 의 `proc_ms` · 제어 최대 Δt (탐색 1 회씩)
5. **추적 전 정비** (각각 계획 → 승인): 적분 포화 (램프가 제한하는 동안 I 동결) → 게이트 틱 간격 진단 (이월, 긴 런 VOID) → `train/dataset.py` 가 flip 0 / 2 로그를 섞지 않게 (로그 머리의 파이프라인으로 구분)
6. **기록** (승인 뒤, 한 커밋): `logs/experiments/` 에 1752 (무효) · 1838 기록, 이전 이월 (`2026-12-11-integrated-smoke` 결과 · 틱 프로브 · LED / 게이트 런), `02` 결정 행 (두 회의록의 결정), `cad/README` · `docs/parts-list.md` (이전 이월)
7. **이월** (차례대로): 규칙 개정 후보 승격 (이 회의록 4 + 이전 43) → `laser_align` 질문 문구 (처음 움직인 방향 · 레이저 뒤 기준) → 04:07 ch12 · 13 무동작 → 카메라 int01 검출 0 → 2 단계 시스템 식별 (지연 L) · D2 `docs/frames.md` → 1424 작은 오검출

## 핵심 진입점
- `tools/aim_calib.py` (`reject_reason` · `quality_problem`) · `tools/track_run.py` · `src/track/` (`runner` · `spot.detect_spot_whole` · `preview` · `build.camera_mode`) · `src/sensing/calib.py` (aim 맵 · 사용 검사 11 필드) · `src/camera.py` (`RIG_FLIP_METHOD`) · `hw/limits.py` · `hw/laser_calib.json`
- 라이브 뷰 (센서만, 런 중에는 못 씀): scratch `live.py` 는 다음 세션에 없을 수 있음 → 런 중에는 `--preview PORT`, VS Code 포트 탭에서 전달

## 확정 (재론 불요)
- 카메라 영상 180° 회전 (`flip-method=2`) — 학생 18:09 · 18:11 · 18:27. 이전 로그는 flip 0 (파이프라인 문자열에 남음)
- 레이저 방향 pan 펄스↑ = 왼쪽 · tilt 펄스↑ = 위 (1838 카메라로 확인), 한계 pan −24..+26° · tilt −20..+7° (18:27) · 작업 영역 x −200..200 · y 50..250 mm
- 레이저 ON 허용 (17:01) · 추적 램프 20 °/s · 200 °/s² (17:04 / 17:52) · 코드 저작 학생 + AI (Mac, 도구 · 모델 미기록)
- 런은 tmux `rig` (학생 입력, 에이전트 감시) / 응답 한국어 / 배선 지시는 그림으로 — 학생

## 미결 (결정할 사람)
- 닿는 범위 · 1.46 배 대응 — 학생 · 권고: 전체 캘리브레이션 실측 뒤
- 에이전트 가정 — 학생 확인: 가속 200 °/s² · aim_calib 기준 (봉우리 100 · sd 3 · 15 / 30 px) · preview (10 fps · 밝기 4) · 1752 y ≈ 340 mm 추정 · 이전 이월 (OpenCV 2 스레드 · r4 1.75 배 · 레이저 ≤ 40 mA 등)
- I2C-7 PM udev 규칙 · 서보 4 개 전원 (9 V 1 A + YwRobot) — 학생 (이월)

## 환경 유의
- 버스 7 PCA9685 #1 = 0x40: ch0 pan · ch1 tilt · ch12 · 13 표적기 · ch15 레이저. 버스 1 에는 아무것도 연결 안 함. 전 채널 일괄 쓰기 금지
- 레이저: arm = J5 YwRobot 버튼. 사람 · 눈높이 조준 금지, 판 뒤 막는 판 유지, 작업 영역에 손 넣기 전 arm OFF
- 카메라는 프로그램 하나만 열 수 있음 (뷰어 · 런 동시 불가). 오린에 `pip install opencv-python` 금지. IP · 계정은 `.env` 에만
