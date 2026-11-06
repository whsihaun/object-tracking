# Object Tracking + Laser Pointing — 인수인계 패키지 v2 (2026-11-02)

> v2 (22:xx): 과목 자료 전체 사본(`course_materials/`), 대화 전체 원문(`14_full_conversation_transcript.md`), 처음 받은 첨부 원본, 대체된 결과물, 에이전트 작업 메모까지 모두 포함.

## 이 패키지는

- **목적**: Jetson Orin Nano에서 과목 저장소(esd2026-starter 기반)로 작업할 Claude Code가 지금까지의 설계 논의를 이어받도록 한다.
- **작성**: OpenClaw 에이전트 "Object Tracking" (Discord #object-tracking, 모델 claude-opus-5-5). 2026-10-08 ~ 11-02 마스터(조시현)와 나눈 논의를 기능별로 정리했다.
- **결정자**: 마스터. 표의 "마스터(위임)"은 에이전트가 낸 결정안을 마스터가 위임·승인한 항목이다.
- **성격**: 참고 자료다. 과목 규칙의 단일 원본은 저장소의 `AGENTS.md`이고, 여기 내용 중 무엇을 규칙으로 옮길지는 마스터가 정한다 (초안: `templates/AGENTS_section0_section8_draft.md`).
- **수치**: 치수·화각·지연·각도 분해능 대부분이 **가정값**이다. 실측 전에는 결론이나 보고서에 쓰지 않는다.
- **상태**: 코드 없음, 하드웨어 미조립. 설계와 결정만 있다.

## 저장소에 두는 위치 (권장)

이 폴더 전체를 저장소의 `docs/design/` 으로 복사한다. 그다음 `templates/` 의 세 초안(AGENTS §0·§8, handoff, AI 사용 기록)을 마스터가 검토해 해당 파일에 반영한다.

## 파일 지도

| 파일 | 내용 | 언제 읽나 |
|---|---|---|
| `01_project_overview.md` | 주제, 목표, 최종 시스템 구성, 실제 기술 근거, 원본 문서에서 바뀐 점 | 처음 |
| `02_decisions.md` | 확정 / 권고(미확정) / 철회 / 미결 결정 기록 | 매 세션 시작 |
| `03_hardware_rig.md` | 리그 배치·치수, 배선, 부품, 오린·MG90S 사양 | 조립·배선·한계값 작업 |
| `04_target_mover.md` | 표적(탁구공)을 움직이는 서보 표적기, 손 사용 범위, 토크 계산 | 표적기 제작·궤적 코드 |
| `05_jetson_setup_and_workflow.md` | JetPack 설치, 성능 고정, 패키지, 카메라, 개발 흐름, 종료 방법 | 환경 설정 |
| `06_vision_detection.md` | 카메라 설정, 표적 검출, 레이저 점 검출, 시차, 배경판 근거 | 1단계·5단계 |
| `07_estimation_and_control.md` | 좌표·캘리브레이션, 칼만, AI 예측기, 지연 보상, 제어, Ruckig | 3~6단계 |
| `08_safety.md` | 레이저 안전 서브시스템 (가장 먼저 구현) | 0단계, 구동 코드 전부 |
| `09_roadmap_and_evaluation.md` | 단계·완료 기준, 지표, ablation, 로그 필드 | 계획 세울 때 |
| `10_course_workflow_mapping.md` | 과목 형상관리 규칙 요약과 이 프로젝트에 맞춘 대응 | 저장소 착수 전 |
| `11_references.md` | 논문·특허·문서·프로젝트 출처 (확인 여부 표시) | 근거 필요할 때 |
| `12_open_items_and_next_steps.md` | 마스터 확인이 필요한 것, 권장 첫 작업 순서 | 매 세션 시작 |
| `13_design_discussion_log.md` | 설계 논의의 프롬프트 원문 기록과 논의 흐름 | 회고·AI 사용 기록 |
| `14_full_conversation_transcript.md` | 마스터 메시지와 에이전트 답변 **전체 원문** (Discord) | 근거를 원문으로 확인할 때 |
| `images/` | 리그 스케치, 팔 CAD 도면, 소프트웨어 구조도, 배선도 | |
| `cad/` | 그림 생성 스크립트, 표적기 팔 STEP/STL | |
| `templates/` | AGENTS §0·§8 초안, handoff 초안, AI 사용 기록 한 줄 초안 | 저장소 착수 때 |
| `course_materials/` | 과목 사이트 13쪽 전체(Markdown + 원본 HTML), esd2026-starter·esd2026-example-beam 저장소 사본과 전체 이력(git bundle) | 과목 규칙 원문 확인 |
| `archive/` | 처음 받은 원본 문서 9개, Discord 첨부 원본(zip + md 6개), 대체된 결과물(리그 스케치 v1 · v2) | 이력 확인용 |
| `../parts-list.md` | 전체 부품 목록 (보유 · 구매 상태, 2026-11-07 신설, 단일 원본) | 구매 · 조립 |
| `agent_notes/` | OpenClaw 에이전트의 날짜별 작업 메모 원본 | 결정 경위 추적 |

## 현재 상태 한눈에

- **확정**: Orin Nano 단독 · JetPack 6.2.2 · 카메라 고정(정면) + 레이저 팬틸트 1세트 + 레이저 점 피드백 · 검출은 고전 방법 우선 · AI = 학습 예측기(칼만 CA + GRU 잔차) · 강화학습·MPC 미채택 · 2자유도 제어 + Ruckig 100Hz · MG90S + PCA9685 50Hz · arm 스위치 + 침입 감지
- **확정 (11-03, 과목 저장소 세션)**: 표적 = 흰 무광 탁구공 · 배경판 채택 · 표적기 = 2축 막대 팔 (CAD 없음, MG90S 2개) · 손은 시연·데이터 수집·녹화 재생 비교에만
- **권고 (11-03)**: 시연 구성 — 같은 seed 궤적으로 기준선과 전체 시스템을 순서대로 실행 · 손 자유 추적 · 화면 오버레이 (`02` 권고)
- **확인됨 (11-02)**: 오린 JetPack 6.2.3 (R36.5.2) · Python 3.10.12 · 메모리 8GB · 전원 모드 25W (MAXN SUPER로 바꿀 예정)
- **미결**: 렌즈 화각 · CSI 22핀 케이블 · 레이저 등급 · 5V 모듈 정격 전류 · 남는 서보 수 · GPIO 핀 번호

## 이 저장소의 에이전트에게

- 세션 시작 때 `02_decisions.md` 와 `12_open_items_and_next_steps.md` 의 미결을 먼저 보고, 지금 작업이 어느 미결에 걸리는지 계획 보고에 적는다.
- 서보·레이저를 움직이는 명령은 실행하지 않는다. 명령과 "정상이면 보일 동작 · 중단 기준"까지만 내고 실행은 마스터가 한다 (과목 §3-1).
- `sudo` 가 필요한 명령(`nvpmodel`, `jetson_clocks`, `apt`)은 마스터가 직접 실행한다.
- 레이저 안전 조건을 끄거나 우회하는 코드를 쓰지 않는다 (`08_safety.md`).
- 이 패키지의 가정값은 측정으로 바꾼 뒤 실험 기록에 남기고, 규칙 파일에는 수치를 넣지 않는다.
