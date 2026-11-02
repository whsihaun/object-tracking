# 실험: baseline (arm A) vs 개선 (arm B, anti-windup)

**파일명**: `logs/experiments/day08-arm-comparison.md` · **회의록**: `docs/meeting-notes/day08-1530-arm-asymmetry.md`

## 1. 사전등재 (실행 전, Day 8 [15:36])

- **질문 / 가설**: 표준 좌표에서 개선 arm 의 정착 · 복귀가 baseline 보다 짧음
- **비교 대상**: A = baseline PID, B = baseline + anti-windup (clamp)
- **정합 축**: 표준 좌표, 복제 i = 1…10 (잡음 seed · 시작 ±5 mm · 펄스 위상) 을 두 arm 에 똑같이
- **공통 조건**: 양 arm 모두 deadband 보상 ON (팀 규칙), budget 33 ms, PWM 50 Hz, 서보 한계 35°
- **단계**: 확증 n = 10 (탐색은 Day 5 여지 지도)
- **판정 기준**: 복귀 평균이 30 % 이상 짧고 ±1 sd 구간이 겹치지 않으면 「개선」

> **정정 (Day 8 [16:58], 1 절 원문은 고치지 않음)**: 「deadband 보상 ON (팀 규칙)」 은 지난 학기 실험 과목의 규칙을 옮겨 적은 오기였음.
> 런 33 건의 실제 적용값은 전부 OFF. 이 프로젝트는 개인 과제이며 deadband 를 보상하지 않음

## 2. 실행 기록

| 판 | 조건 | 시각 | 실제 적용값 | 판정 |
|---|---|---|---|---|
| 실행 그대로 | A 33 ms · B 20 ms (Pi 의 새 드라이버 기본값) | Day 8 [15:50] | budget_us 33000 / 20000 | **VOID** — 공통 조건 비대칭 |
| 정합 | A · B 모두 33 ms | Day 8 [16:40] | budget_us 33000 / 33000, deadband OFF 33/33 | 유효 |

재현: `python3 sim/reproduce.py --day 08`, 런별 설정 · 실제 적용값 `results/day08/run_metas.jsonl`, 대조 `python3 tools/check_arms.py --self-test`

## 3. 결과 (정합 판, n = 10)

| 지표 | A | B | B / A |
|---|---|---|---|
| 정착 5 % [s] | 1.63 ± 0.43 | 1.29 ± 0.02 | 0.789 |
| overshoot [%] | 11.75 ± 0.79 | 8.97 ± 0.87 | 0.763 |
| 복귀 [s] | 1.88 ± 0.38 | 0.90 ± 0.09 | 0.481 |

(참고, VOID 판: 정착 0.541 · overshoot 0.239 · 복귀 0.444)

**판정**: 개선 — 복귀 52 % 단축, ±1 sd 구간 비중첩

## 4. 다음
- 외란 복귀를 「같은 외란 시퀀스」 로 별도 확인 (Day 9)
