# Handoff: 회로 확정 → 0단계 안전 → 표적기 코드

**Last session close**: 2026-11-03 04:54 (tmux 확인만 한 세션, 프로젝트 작업 없음. 마지막 작업 커밋 `d9ccf7f`, 그 뒤 세션 종료 커밋 2 개)
**상태**: ready

## 세션 시작의 순서
1. 시작 시각을 `date` 로 읽음 → `git pull` → `git log --oneline d9ccf7f..HEAD` 로 종료 커밋 2 개와 그 뒤 커밋 (노트북 · 오린 양쪽) 을 **전부** 확인
2. 이 파일과 `docs/design/02_decisions.md` 의 권고 · 미결 정독 → 「다음 작업 시퀀스」 를 계획으로 보고 → 학생 승인 후 착수

## 다음 작업 시퀀스 (단일)
1. 규칙 적재 양성 대조: 새 세션 첫 질문 「파일을 새로 열지 말고, 이미 받은 지시만으로 답해 줘. AGENTS.md §0 의 결정자는 누구고, §8 의 레이저 ON 조건은 뭐야?」 → 도구 호출 없이 맞으면 PASS (학생이 질문, 결과를 회의록에 기록)
2. `docs/design/templates/ai-usage_entry_draft.md` 의 OpenClaw 설계 단계 줄을 `docs/ai-usage.md` 에 추가 (검토 범위는 학생이 작성)
3. 오린 환경 점검 (`docs/design/05` 8 절): 사용자 그룹 `gpio` `i2c` `video`, 전원 모드 MAXN SUPER 전환 — `sudo` 항목은 학생이 실행하고 결과만 기록
4. 회로 확정 계획: 오린 나노 40 핀 헤더의 레벨 시프터 여부 (캐리어 보드 문서) · 레이저 구동 (2N2222 + 베이스 풀다운) · arm 스위치 외부 10 kΩ 풀업 (Jetson.GPIO 는 내부 풀업 미지원) · GPIO 핀 · PCA9685 ch0~ch3 배선. `03_hardware_rig.md` 의 「내부 풀업」 정정 포함. LED · 멀티미터 시험은 학생 입회
5. 0 단계 안전: `hw/limits.py` (레이저 pan · tilt, 표적기 어깨 · 팔꿈치 잠정 한계 + 출처 주석) + `src/safety.py` 의 `allow_laser()` + 가짜 상태 시험 (조건마다 OFF 양성 대조). 구동 없음
6. 표적기 코드 `mover/target_mover.py`: 궤적 생성 순수 함수 (원 · 8 자 역기구학, ramp, reversal, `rand_<seed>`) + 가짜 PCA9685 + 시험 (같은 seed → 같은 궤적, 다른 seed → 다름, 한계 위반 → FAIL). 실구동은 학생
7. 카메라 도착 후: jetson-io 에서 IMX219 설정 (학생 `sudo`) → 인식 확인 → 체커보드로 실제 화각 측정 → 리그 스케치 v3 (판 거리, 2 축 표적기)

## 핵심 진입점
- `AGENTS.md` (규칙) · `docs/design/00_README.md` (설계 지도) · `docs/design/02_decisions.md` (결정 기록)
- `docs/design/04_target_mover.md` 3 절 (2 축 표적기 상세안) · `docs/meeting-notes/2026-11-02-1713-kickoff-r0.md`

## 확정 (재론 불요)
- `AGENTS.md` r0 (§0 · §8) — 학생 · 2026-11-03 03:10 · `docs/meeting-notes/2026-11-02-1713-kickoff-r0.md`
- 커밋 trailer 사용 (`Assisted-by: Claude Code (<모델 ID>)`), 커밋 메시지 영어 — 학생 · 2026-11-03 03:10 · 같은 회의록
- 일정 미정, 시간 나는 대로 진행 · JetPack 6.2.3 유지 — 학생 · 2026-11-03 03:06 · 같은 회의록
- 카메라 IMX219 8 MP 130° 고정 초점 + 15 핀↔22 핀 케이블 (「제로 카메라 케이블」) — 학생 · 2026-11-03 03:54 · 같은 회의록
- 표적 = 흰 무광 탁구공, 손은 시연 · 녹화 데이터만 — 학생 · 2026-11-03 04:19 (손 범위 03:06) · 같은 회의록
- 표적기 = 2 축 막대 팔, CAD 없음 (MG90S ch2 · ch3), 코드는 에이전트 · 구동은 학생 — 학생 · 2026-11-03 04:40 · 같은 회의록

## 미결 (결정할 사람)
- 시연 구성 (`02` 권고: 같은 seed 기준선 → 전체 시스템 · 손 자유 추적 · 화면 오버레이) — 학생
- `02_decisions.md` 의 JetPack 행 · 카메라 행 갱신 — 학생 승인 후 에이전트
- 케이블 구매 · MG90S 4 개 보유 · 5 V 모듈 정격 (≥ 3 A 권장) · 레이저 등급과 전류 — 학생 확인
- 렌즈 실제 화각 → 카메라와 판 사이 거리 — 측정 후 학생
- `course_materials/` · 대화 전체 원문을 공개 저장소에 둘지 — 학생
- 규칙 개정 후보 4 건 (회의록 `2026-11-02-1713-kickoff-r0.md` 2 건 · `2026-11-03-0454-tmux-mouse.md` 2 건) 승격 여부 — 학생

## 환경 유의
- GitHub HTTPS 인증은 학생이 설정함 (2026-11-03). 에이전트 셸에서 pull · push 가 동작함을 확인함
- 장비 IP · 계정은 `.env` 에만 둠. 커밋하지 않음
- 오린에 `pip install opencv-python` 금지 (§8)
- tmux 3.2a: `~/.tmux.conf` 에 `set -g mouse on` 있음, 적용 확인함 (2026-11-03). 열려 있던 세션은 `tmux source-file ~/.tmux.conf`
