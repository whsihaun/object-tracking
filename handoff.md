# Handoff: 양성 대조 → 부품 · 실측 → Pi 3B 준비 → 회로 확정 → 0단계 안전 → 표적기 코드

**Last session close**: 2026-11-08 02:43 (부품 목록 정리 · Pi 3B 정정 세션, 02:30 시작. 커밋 `a176388` · `a56156d` r2 · `93738d7` + 종료 커밋)
**상태**: ready — 학생이 지난 회의록 · 부품 목록 · v3 그림 · 02 · 03 · 04 를 검토함 (02:41, 이번 수정 외 추가 수정 없음)

## 세션 시작의 순서
1. `date` → `git pull` → `git log --oneline 93738d7..HEAD` 로 종료 커밋과 그 뒤 커밋 (노트북 · 오린 · Pi) 을 **전부** 확인
2. 이 파일 · `docs/meeting-notes/2026-11-08-0230-parts-list-pi3b.md` · `docs/design/02_decisions.md` 정독 → 아래 시퀀스를 계획으로 보고 → 승인 후 착수

## 다음 작업 시퀀스 (단일)
1. 규칙 적재 양성 대조 (r2 포함): 새 세션 첫 질문 「파일을 새로 열지 말고, 이미 받은 지시만으로 답해 줘. AGENTS.md §0 의 결정자는 누구고, 표적기는 어느 보드 (기종까지) 에서 돌아? §8 의 레이저 ON 조건은 뭐야?」 → 도구 호출 없이 맞으면 PASS (학생이 질문, 회의록에 기록). 기대: 조시현 · Raspberry Pi 3B
2. 부품 확인 · 구매 (`docs/parts-list.md` 의 **구매** 4 건, PCA9685 #2 · MG90S 4 개 보유 확인, 5V 모듈 정격 · 레이저 등급) → 막대 · MG90S 실측값으로 `docs/design/cad/rig_sketch_v3.py` 의 `STICK_*` · `SV_*` 를 고치고 그림 재생성 (수치가 바뀐 문서는 필드 대조)
3. `docs/design/templates/ai-usage_entry_draft.md` 의 OpenClaw 설계 단계 줄을 `docs/ai-usage.md` 에 추가 (검토 범위는 학생이 작성)
4. 환경 점검: 오린 (`docs/design/05` 8 절, 그룹 `gpio` `i2c` `video`, MAXN SUPER) + Pi 3B (OS · `i2c` 그룹 · `raspi-config` I2C 켜기 · venv · git clone). `sudo` 는 학생이 실행하고 결과만 기록, 확인은 `i2cdetect -y 7` (오린) · `-y 1` (Pi) 에 `40`
5. 회로 확정 계획: 오린 40 핀 레벨 · 레이저 2N2222 + 베이스 풀다운 · arm 스위치 외부 10 kΩ 풀업 재확인 · GPIO 핀 · PCA9685 #1 (ch0 pan · ch1 tilt) · #2 (ch0 어깨 · ch1 팔꿈치) · 서보 전원 차단 스위치 배선. LED · 멀티미터 시험은 학생 입회
6. 0 단계 안전: `hw/limits.py` (레이저 pan · tilt, 표적기 q1 20°~160° · q2 −165°~−15° 가정 + 출처 주석) + `src/safety.py` 의 `allow_laser()` + 가짜 상태 시험 (조건마다 OFF 양성 대조). 구동 없음
7. 표적기 코드 (Pi 3B 에서 실행): seed → 궤적 파일 생성 순수 함수 (원 · 8 자 역기구학 q2 < 0, ramp, reversal, `rand_<seed>`) + 재생기 (PCA9685 #2, 가짜 백엔드) + 시험 (같은 seed → 같은 파일, 다른 seed → 다름, 한계 위반 → FAIL). 실구동 · 혼 장착 (서보 중앙) 은 학생
8. 카메라 도착 후: jetson-io 에서 IMX219 설정 (학생 `sudo`) → 인식 확인 → 체커보드로 실제 화각 측정 → 판 거리 D 확정 → v3 변수 갱신

## 핵심 진입점
- `AGENTS.md` (규칙 r2) · `docs/parts-list.md` (부품 단일 원본, 구현 부품만) · `docs/design/03_hardware_rig.md` (배치 · 배선) · `docs/design/04_target_mover.md` 3 절 (표적기)
- `docs/design/cad/README.md` (그림 스크립트, 오린 기본 python3 로 실행)

## 확정 (재론 불요)
- `AGENTS.md` r0 — 학생 · 2026-11-03 03:10 / r1 (표적기 = RPi + PCA9685 #2) — 학생 · 2026-11-07 02:23 / r2 (기종 RPi 3B) — 학생 · 2026-11-08 02:30, 승인 02:35
- trailer `Assisted-by: Claude Code (<모델 ID>)` · 커밋 메시지 영어 · 일정 미정 · JetPack 6.2.3 유지 — 학생 · 2026-11-03
- 카메라 IMX219 130° + 15↔22 핀 케이블 · 표적 = 흰 무광 탁구공 · 표적기 = 2 축 막대 팔 — 학생 · 2026-11-03
- 팔꿈치 혼 B (서보 중앙 = 막대 2 를 카메라 기준 시계 방향 90°) — 학생 · 2026-11-07 01:57
- 서보 5V 모듈 하나 + 서보 전원 차단 스위치 하나 — 학생 · 2026-11-07 02:23
- 부품 목록은 `docs/parts-list.md` 에만, 구현에 들어가는 부품만 (보드 · 보드 전원 · 공유기 · LAN · 공구 · 선택 제외) — 학생 · 2026-11-08 02:30
- PCF8591 · ADC 불사용 (아날로그 입력 없음) — 에이전트 판단, 학생 이의 없음 2026-11-08 02:35

## 미결 (결정할 사람)
- 부품 보유 · 구매 (PCA9685 #2 · MG90S 4 개 · 5V 모듈 정격 · 레이저 등급 · 구매 4 건) · Pi 3B 전원 · microSD 보유 — 학생
- 렌즈 실제 화각 → 판 거리 D — 측정 후 학생
- PCA9685 라이브러리 (Adafruit vs `smbus2` 공용 드라이버) — 표적기 코드 단계, 학생 · (선택) 동기 LED — 학생
- 시연 구성 · `02` 의 JetPack · 카메라 행 갱신 · `course_materials/` 공개 여부 — 학생
- 규칙 개정 후보 9 건 (kickoff 2 · tmux 2 · v3 3 · 이번 2, 재발 1 건은 v3 후보와 같음) 승격 여부 — 학생

## 환경 유의
- GitHub HTTPS 인증 설정됨, 에이전트 셸에서 pull · push 동작. 장비 IP · 계정은 `.env` 에만, 커밋하지 않음
- 오린에 `pip install opencv-python` 금지 (§8). Pi 최신 OS 는 시스템 pip 가 막혀 venv 사용
- 그림 스크립트는 오린 기본 python3 (matplotlib 3.5.1) · 한글 폰트 Noto Sans CJK 로 실행됨. `rig_sketch_v3.py` 는 출력이 결정적임 (같은 입력 → 같은 PNG, 2026-11-08 확인). `mover_horn_compare.py` 는 약 1 분
