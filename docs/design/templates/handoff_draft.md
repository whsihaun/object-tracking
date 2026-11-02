# Handoff: 설계 인수인계 후 저장소 착수 (r0)

**Last session close**: 2026-11-02 OpenClaw 설계 논의 종료 (이 저장소 첫 세션 전, commit 없음)
**상태**: ready

## 세션 시작의 순서
1. git pull → git log 로 지금까지 커밋 전부 확인 (노트북·오린 양쪽)
2. `docs/design/00_README.md` → `02_decisions.md` → `12_open_items_and_next_steps.md` 정독 → 다음 작업 시퀀스를 계획으로 보고 → 마스터 승인 후 착수

## 다음 작업 시퀀스 (단일)
1. `docs/design/templates/AGENTS_section0_section8_draft.md` 를 마스터와 검토해 AGENTS.md §0·§8 확정 → `rules:` 단독 커밋 (r0) → 양성 대조 질문으로 적재 확인
2. `docs/ai-usage.md` 에 OpenClaw 설계 논의 한 줄 추가 (검토한 범위는 마스터가 작성)
3. 오린 환경 점검표(`docs/design/05` 8절) 확인 — sudo 항목은 마스터가 실행, 결과만 기록
4. `hw/limits.py` 에 레이저 pan/tilt 잠정 한계와 출처 주석, `src/safety.py` 의 `allow_laser()` 골격과 가짜 상태 시험 작성 (구동 없음)

## 핵심 진입점
- `docs/design/02_decisions.md` — 결정 기록
- `docs/design/08_safety.md` — 안전 조건 표
- `docs/design/09_roadmap_and_evaluation.md` — 단계·완료 기준·로그 필드

## 확정 (재론 불요)
- 보드 Jetson Orin Nano 단독, JetPack 6.2.2 — 마스터 · 2026-10
- 카메라 고정(정면) + 레이저 팬틸트 1세트 + 레이저 점 피드백 — 마스터(위임) · 2026-10-28 16:41 · `docs/design/02`
- AI = 학습 예측기(칼만 CA + GRU 잔차), 강화학습 미채택 — 마스터 · 2026-10-19 / 마스터(위임) · 2026-10-28
- 2자유도 제어 + Ruckig 100Hz, MPC 미채택 — 마스터(위임) · 2026-10-28
- 탑다운 아레나 구성은 철회됨 (표적은 카메라 정면 공간에서 움직임) — 마스터 · 2026-10-28 16:50

## 미결 (결정할 사람)
- 배경판 채택·크기·색 — 마스터 · 에이전트 권고: 채택, 60×45cm, 무광 어두운 색
- 표적기 1서보 막대 팔 vs 2링크 팔 — 마스터 · 에이전트 권고: 1서보 (남는 서보 수 확인 필요)
- 손 사용 범위 — 마스터 · 에이전트 권고: 시연·데이터·녹화 재생 비교만
- 렌즈 화각, CSI 케이블, 레이저 등급, 5V 모듈 전류, 오린 메모리 — 마스터가 실물 확인

## 환경 유의
- 재부팅 후 `sudo jetson_clocks` 다시 (마스터)
- 오린에 `pip install opencv-python` 금지
- 오린 위 Claude Code는 명령 승인 모드 유지, 측정 런 중에는 에이전트 작업 중지
