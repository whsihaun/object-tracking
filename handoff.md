# Handoff: 회의록 검토 → run_report 중단 런 처리 → free 모드 점검

**Last session close**: 2026-12-15 (12-14 12:47 시작 — abl6 확증 · 지연 실측 · rand_sweep 재학습 · GPU 스텝 · 시연 스크립트)
**상태**: ready — 회의록 `2026-12-14-1247-abl6-latency-randsweep-gpu-demo.md` 는 Draft (학생 검토 전)

## 세션 시작의 순서
1. `date` → `git pull` → `git log --oneline baad5ab..HEAD` 로 이 세션 커밋 (`62535f0` ~ `42ab94c`, 종료 커밋) 과 그 뒤 커밋을 **전부** 확인
2. 이 파일 · 위 회의록 · `logs/experiments/2026-12-14-rand-sweep.md` 정독 → 아래 시퀀스를 계획으로 보고 → 승인 후 착수. **답은 전부 한국어**
3. 런 도중 · 학생이 루프를 돌리는 동안 (Enter 대기 포함) 에는 젯슨에서 분석 · 편집 · 커밋을 하지 않음. `pgrep -af "track_run|vision_run|target_mover|track_with_mover|latency_run|demo.sh|free.sh"` 로 확인
4. 재부팅했으면 학생이 `sudo jetson_clocks` 를 다시 실행함 (런 머리 `cpu_clocks.fixed` 로 확인)

## 다음 작업 시퀀스 (단일)
1. **회의록 검토 (학생)**: 프롬프트 68 개 · 시각 · 결정자 · 가정 (아래 미결). `[PC 계정명]` 가림을 원문으로 되돌릴지도
2. **`tools/run_report.py` 중단 런 처리 (계획 승인 후)**: Ctrl-C 로 끝난 런은 `track_run` 요약이 `{"exit": "interrupted"}` 뿐이라 `KeyError: 't0_monotonic_s'` 로 멈춤 → `free.sh` 끝에 traceback · `result: FAILED`
   - 시험 입력 (양성 대조): `logs/runs/2026-12-14-1950-free-new77-*` (실제 중단 런). 기대: 표가 나오고 `exit interrupted` 를 적음
   - `demo.sh` (track_with_mover 경유) 도 같은지 가짜 런으로 확인 (지금은 가정)
3. **free 모드 점검 (학생 실행)**: `./free.sh check` (빔 끔) 로 손이 공으로 검출되지 않는지 · 추적 불안정 OFF 횟수 확인. 그 뒤 시연은 `DUR=60 ./free.sh` 처럼 시간으로 끝내기 (2 를 고치기 전에는 Ctrl-C 하면 끝 표가 안 나옴)
4. **이월**: 01:50 시연 런의 점 검출 27.6 ms 한 프레임 — 다시 나면 계측을 계획으로 · 규칙 개정 후보 승격 (이 회의록 4 + 이전 회의록)

## 핵심 진입점
- `demo.sh` · `free.sh` · `tools/run_report.py` · `tools/track_with_mover.py` · `tools/track_run.py` (`--gru-backend` · `--gru-sync` · `--free`)
- `src/track/predictor.py` · `src/track/gru_trt.py` · `models/pred_rs_h512.npz` · `tools/latency_run.py` · `tools/track_eval.py` · `tools/check_log.py`

## 확정 (재론 불요)
- 채택 모델: learned_new h512 + 피드백 · 77 ms · GPU (TensorRT) spin · OpenBLAS 1 스레드. 확증 없이 씀, H2 는 n = 1 (19:41 학생)
- `TrackConfig.latency_ms` 기본 60, 77 은 `--latency-ms 77` (new77) 에서만 (14:51 학생). 실측 L50 77.1 ± 0.4 ms
- abl6 확증 (wide_l20_u110): learned 2.93 ± 0.03 < p 5.53 ± 0.43 < kf_lag 6.23 ± 0.14 mm (13:48 기록)
- `./demo.sh` 기본 = new77 1 런 (학생 지적 20:11). 시연 유효 3 런 4.29 ± 0.02 mm

## 미결 (결정할 사람)
- 에이전트 가정 확인 — 학생: GPU 채택 CPU 여유 1 %p · 벤치 부하 근사 · rs2 표적기 지연 10 s · 주 지표 재생 구간 h = 77 ms · 크기 선택 2 % 선 · 빠른 구간 100 mm/s
- 14:03 표적기 단독 런의 목적 — 학생 · 권고: 분석에 쓰지 않음
- 정렬 「수평 왼쪽」 점의 2500 µs 상한 — 학생 · 권고: 확인만

## 환경 유의
- 버스 7 PCA9685 #1 = 0x40: ch0 pan · ch1 tilt · ch12 · 13 표적기 · ch15 레이저. 전 채널 일괄 쓰기 금지
- GPU 엔진 빌드 약 3 s → `track_with_mover --mover-delay 10`. torch 는 `tv/` 임시 venv 에만. 오린에 `pip install opencv-python` 금지
- 레이저: 사람 · 눈높이 조준 금지, 판 뒤 막는 판 유지, 작업 영역에 손 넣기 전 arm OFF. 서보 · 레이저 명령은 학생이 입력함
- 카메라는 프로그램 하나만 열 수 있음. IP · 계정은 `.env` 에만
