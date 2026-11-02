# esd2026-example-beam — 1 축 ball-on-beam 재구성 사례

> **이 저장소는 교육용 재구성입니다.** 실제 연구 프로젝트에서 AI 코딩 에이전트와 일한 **과정의 흐름**을 임베디드 예제 (1 축 ball-on-beam,
> Raspberry Pi 4) 로 옮겨 다시 꾸몄습니다. 사건 · 대화 · 인물 (학생 · 지도교수 · 에이전트) · 시각은 재구성한 것이며 실제 기록이 아닙니다.
> 회의록과 보고서의 **모든 수치는 이 저장소의 시뮬레이터를 실행해 얻은 값**이고 `python3 sim/reproduce.py --all` 로 재현됩니다
> (재실행 뒤 `git status` 가 깨끗하면 재현된 것입니다). 실물 장치에 관한 수치는 모두 「예시값 (실측 아님)」 으로 표시했습니다.
> 커밋 시각은 이 재구성을 만든 실제 시각이고, 회의록의 Day 번호 · `[HH:MM]` 은 이야기 속 시각입니다. 에이전트는 특정 제품 · 모델이 아닌
> 「코딩 에이전트」 로만 적었습니다 (도구 어댑터 파일 `CLAUDE.md` · `.gemini/` · `.kiro/` · `.claude/` 는 과목 템플릿과 같게 두었습니다).

## 무엇을 보여 주는 저장소인가

학생 한 명이 25 일 동안 에이전트와 진행한 프로젝트를 git 이력으로 따라갈 수 있게 만들었습니다. 코드보다 **과정**을 보는 저장소입니다.

- **규칙이 사고에서 자라는 모습**: `AGENTS.md` 는 Day 1 에 과목 템플릿의 축약판 (r0) 으로 시작해 r9 까지 바뀝니다. 개정마다 계기를
  사고 · 지시 · 기록 갱신으로 나눠 §9 에 적었습니다
- **`handoff.md` 가 세션 사이의 단일 진입점인 모습**: 세션마다 덮어썼고, 팽창 (Day 5) · 가지치기 (Day 10) · 「세션 시작의 순서」 (Day 17) ·
  결정자 표기 (Day 22) 가 이력에 남아 있습니다
- **회의록 = 세션 종료 때 에이전트가 쓰고 학생이 검토한 기록**: 학생이 입력한 프롬프트를 전부 원문 그대로 옮겼고, 검토에서 잡은 누락도 기록했습니다
- **결과 선보고 · 탐색 1 회 → 확증 · 첫 이상에서 멈추는 디버깅 · 실패한 사전등재의 보존**

## 왜 프롬프트를 전부 기록하나요

회의록의 「프롬프트 기록」 은 학생이 입력한 프롬프트를 짧은 승인까지 전부 남깁니다. 결과물만으로는 알 수 없는 것 — 계획을 먼저
요구했는지, 근거를 물었는지, 질문으로 방향을 바꿨는지, 에이전트의 가정을 잡아냈는지 — 를 **나중에 분석**하기 위해서입니다.
이 사례의 Day 25 회고 (`docs/retrospective.md` 「프롬프트 분석」) 가 그 분석의 예이며, `python3 tools/prompt_stats.py` 로 수치를 다시 낼 수 있습니다.

과목에서는 도구의 대화 내보내기를 `docs/sessions/` 에 보관하는 것이 **선택**입니다. 이 저장소에는 대화가 재구성된 것이므로 대화 원본을 두지 않았습니다.

> 팁: 저장소 폴더를 Obsidian vault 로 열면 회의록 · handoff · 실험 기록을 링크로 오가며 볼 수 있습니다 (`.obsidian/` 은 `.gitignore` 에 있습니다).

## 읽는 순서

1. `git log --reverse --format='%s'` — Day 순서로 이야기가 다시 재생됩니다
2. 아래 표의 회의록 → 그 Day 의 커밋 (`git log --grep '\[Day 03\]'`) → `AGENTS.md` §9
3. `docs/retrospective.md` — 규칙 개정의 계기 분류 · 반복된 실패 유형 · 문서 비용 · 프롬프트 분석

| Day | 회의록 | 사건 | 규칙 |
|---|---|---|---|
| 1 | `day01-1400-kickoff.md` | 규칙 축약 이식, 첫 폐루프, AI trailer 미사용 결정 | r0 |
| 2 | `day02-1530-smoke-vacuous-pass.md` | `sudo` 가 `HOME` 을 바꿔 smoke PASS 7 개가 공허함 | r1 |
| 3 | `day03-1610-end-stop-collision.md` | guard 의 두 번째 변환 경로 → 공이 stopper 에 닿음, 스윕이 별건 발견 | r2 |
| 4 | `day04-1430-sim-pivot.md` | 로그 + 시뮬레이터로 피벗, 앵커 선행, 무승인 재측정 (기존 규칙 위반) | — |
| 5 | `day05-1500-anchor-room-map.md` | 앵커 대조, 여지 지도, 표준 좌표 재정의, FF 기각 | — |
| 7 | `day07-1400-filter-sweep-replication.md` | 정수 미분 창의 동일 출력, n = 3 동어반복, 같은 날 근거 철회 | r3 · r4 |
| 8 | `day08-1530-arm-asymmetry.md` | ToF budget 비대칭, 맹목 검사, 지난 학기 조건, 검토에서 추정 시각 | r5 |
| 9 | `day09-1600-matched-disturbance.md` | 「각 60 초」 비교의 방향 역전 (기존 규칙 위반) | — |
| 10 | `day10-1500-log-gap.md` | SD 카드 로그 결손 → 정착 오판정, 기준 런 고정 | r6 |
| 12 | `day12-1430-field-level-regression.md` | 해시 6/8 DIFFER → 필드 단위 8/8 OK | r7 |
| 15 | `day15-1400-report-skeleton.md` | 보고서 골격, 작성 가이드, 검토에서 프롬프트 누락 | — |
| 17 | `day17-1500-cross-review.md` | Pi 에서 한 커밋의 인계 누락, 데이터시트 「없음」 오판 | r8 |
| 22 | `day22-1300-correction-round.md` | 정정이 만든 오류, 사라진 문장, 추정 시각, 결정자 없는 「동결」 | r9 |
| 25 | `day25-1500-retrospective.md` | 회고 · 프롬프트 분석 | — |

## 재현

```
python3 sim/reproduce.py --all                 # 모든 Day 의 수치 (results/ · refs/ 재생성)
python3 sim/reproduce.py --day 07              # 한 Day 만
python3 -m unittest discover -s tests -t .     # 단위 시험
python3 tools/smoke.py                         # 불변식 + 10 항목 (sim 백엔드)
python3 tools/regress.py                       # refs/day17 대비 필드 단위 회귀
python3 tools/prompt_stats.py                  # 회의록 프롬프트 통계
```

Python 3 표준 라이브러리만 씁니다 (작성 환경 Python 3.14).

## 폴더

```
AGENTS.md · CLAUDE.md · .gemini/ · .kiro/steering/ · .claude/commands/   규칙 원본과 도구 어댑터, /session-close
handoff.md                    다음 세션의 단일 진입점
docs/meeting-notes/           회의록 14 편 (+ TEMPLATE.md) — 세션 종료 때 에이전트 작성, 학생 검토
docs/design/                  플랜트 모델 · 지표 · 좌표계
docs/ai-usage.md · docs/writing-guide.md · docs/retrospective.md
logs/experiments/             사전등재 → 결과 (실패한 사전등재 포함)
report/report.md              최종 보고서
sim/  ctrl/  hw/  tools/  tests/  config/   시뮬레이터 · 제어기 · 장치 인터페이스 · 도구 · 시험
results/dayNN/  refs/          재현 출력 · 회귀 기준
```

## 이 저장소가 아닌 것

- **튜닝된 해답이 아닙니다**: 이득은 이 저장소의 가상 플랜트에 대한 시뮬레이터 파라미터입니다. 실물 장치의 이득은 장치마다 다시 맞춰야 합니다
- **실물 코드가 아닙니다**: `hw/` 의 Raspberry Pi 백엔드는 실행해 본 적 없는 골격입니다 (UNTESTED 표시)
- **과목 템플릿이 아닙니다**: 과목 템플릿은 이 사례의 Day 를 *(사례: Day N)* 으로 가리키는 별도 저장소입니다

## 라이선스

- 문서 (Markdown · HTML 의 본문) 는 [CC BY 4.0](LICENSE-docs), 코드 (Python · CSS · JavaScript · 설정 파일) 는 [MIT](LICENSE) 입니다. Copyright (c) 2026 Yongsoo Joo
