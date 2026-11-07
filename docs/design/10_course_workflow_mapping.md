# 10. 과목 형상관리 규칙과 이 프로젝트의 대응

출처: 임베디드시스템설계 2026-2 「AI 에이전트와 함께하는 프로젝트 형상관리」 <https://yongsoojoo.github.io/esd2026-agent-workflow/>, 템플릿 `esd2026-starter` (2026-10-08 읽음). 이 문서는 요약이고, 규칙 원본은 저장소의 `AGENTS.md`.

## 1. 과목이 요구하는 것 (요약)

- 다섯 파일을 git으로 관리: `AGENTS.md`(규칙 단일 원본, 150행 안팎), `handoff.md`(다음 세션 진입점, 50행 이내, 매번 덮어씀), `docs/meeting-notes/`(세션마다 1편, **학생 프롬프트 전부 원문·시각과 함께**, 교수 평가), `logs/experiments/`(사전등재 → 결과), `docs/ai-usage.md`(세션마다 한 줄, 필수).
- 작업 순환: 계획 → 승인 → 실행 → 결과 보고 → 승인 → 문서화. 결정에는 결정자와 시각, 에이전트가 정한 것은 "가정".
- 하드웨어 안전: 구동 명령은 사람 입회(에이전트는 명령과 정상 동작·중단 기준만), 한계는 `hw/limits.py` 한 파일 + 기계 stopper, sudo 최소화, 레이저는 LED로 먼저.
- 측정: baseline, 탐색 1 → 확증 3, 같은 입력, 실제 적용값 로그, `check_log.py`, 시뮬레이터 복제 주의.
- Claude Code는 `CLAUDE.md` 에 `@AGENTS.md` 한 줄, 세션 종료는 `/session-close`.
- 규칙이 적재됐는지 양성 대조 질문으로 확인 ("AGENTS.md §3의 1번 조항 제목은?" → "구동 명령은 사람 입회 하에").
- 커밋 접두어: `ctrl sim hw test exp report notes handoff rules`. force-push 금지.
- 문체: 회의록·handoff·실험 기록·보고서는 "~함"체. 코드·주석·커밋은 영어(한국어로 정했으면 섞지 않음).

## 2. 이 프로젝트와 부딪히는 점과 대응안

| 과목 전제 | 이 프로젝트 | 대응안 (마스터 결정 필요) |
|---|---|---|
| Raspberry Pi 3 B+/4 | Jetson Orin Nano (사용 허가). 표적기만 Raspberry Pi 3B (2026-11-07 · 기종 2026-11-08, `AGENTS.md` r1 · r2) | §0에 오린 명시. Pi 전용 항목 대체: `vcgencmd get_throttled` → `tegrastats`/`jtop`·`nvpmodel -q` 기록, `raspi-config` → 표적기 Pi 의 I2C 켜기에만 (학생 sudo), 320×240 권고 → 720p 가능하지만 처리 시간 측정 후 결정, `pigpiod` → 해당 없음(PCA9685) |
| 에이전트는 sudo 안 씀 | `nvpmodel`, `jetson_clocks`, `apt` 필요 | 마스터가 직접 실행하고 handoff "환경 유의"에 기록 |
| 한계는 `hw/limits.py` | 원본 문서는 config.yaml에 튜닝값 | 한계 상수만 `hw/limits.py`, 튜닝값·플래그는 config |
| 변환은 `src/sensing/calib.py` 한 곳 | 원본 문서 `geometry.py` | 이름을 과목 경로로 맞춤 (`09` 코드 구조) |
| 결정은 회의록·handoff에 결정자·시각 | 이 패키지의 `02_decisions.md` | 결정 기록은 `docs/design/02_decisions.md` 에 두고, handoff "확정(재론 불요)"는 거기서 요약 |
| `AGENTS.md` 가 유일한 규칙 파일 | 원본 `AGENT.md` (역할·원칙 문서) | `AGENT.md` 는 규칙 파일로 쓰지 않음 (archive). 필요한 원칙만 §0·§8 초안에 반영 |
| 수치는 규칙 파일에 두지 않음 | 이 패키지에 가정 수치 다수 | 수치는 설계 문서·실험 기록에만 |
| 손 외란은 비교에 쓰지 않음 | 손 표적 아이디어 | 손은 시연·데이터·녹화 재생 비교만 (`04`) |

## 3. 개발 구성 선택

- 구성 A(노트북 편집 → push → 오린 pull → SSH 실행)로 시작. 오린이 8GB면 필요할 때 구성 B(오린 위 Claude Code, 승인 모드 필수) 추가. 구성 C(원격 SSH 확장으로 에이전트 연결)는 피한다.
- 마스터 계획(2026-11-02): 오린에 Claude Code를 설치하고 과목 저장소를 clone해 오린에서 작업 → 구성 B. `05_jetson_setup_and_workflow.md` 6절 주의사항을 따른다.

## 4. AI 사용 기록과 이 설계 논의

- 이 패키지를 만든 OpenClaw 논의(Discord, 2026-10-08 ~ 11-02)도 **AI 사용**에 해당한다. `docs/ai-usage.md` 에 한 줄 남기는 것을 권장 (`templates/ai-usage_entry_draft.md`). "검토한 범위"는 마스터가 직접 쓴다.
- 이 논의의 프롬프트 원문은 `13_design_discussion_log.md` 에 시각과 함께 정리했다. 과목 회의록과 같은 형식이라 회고(프롬프트 분석)에 쓸 수 있다. 정확한 처리 기준은 강의 공지를 따른다.
