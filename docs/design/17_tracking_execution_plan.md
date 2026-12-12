# 17. 추적 실행 코드 계획 — 표적 추종 레이저 루프 + 학습 예측기

- **작성**: 학생 + AI 공동 (맥 세션 research 에이전트, 도구 · 모델 기록 없음; 학생 답 2026-12-12 17:01), 2026-12-12 (작성 시각 기록 없음, 파일 시각 03:09 ~ 03:21; 원본 커밋 `db6e418`). 마스터 지시: 「레이저 트래킹 본격 실행쪽 코드 작성, 딥러닝 예측기 학습 코드 포함 (학습은 WSL), 학습 테스트는 젯슨에서 안 함」
- **분담**: 레이저 시험 쪽 (`tools/laser_gate_run.py`, `hw/limits.py` · `src/sensing/calib.py` 수정 중) 은 과목 세션이 맡음. 이 계획은 **실행 쪽** 만 다루며 그 파일들을 고치지 않음 — 읽어서 씀
- **검토 · 정정**: Claude Code (claude-opus-5-5) 2026-12-12 16:51 ~ (학생이 계획 승인 17:07 「진행해」): 속도 한계를 `hw/limits.py` 로 · aim map 을 `calib.py` 로 · 맵 사용 조건 검사 · 점 ROI 와 놓친 점 수 · 한계 양성 대조 시험 (커밋 `56bacf0` ~ `6c970af`). 아래는 그 뒤의 상태
- **근거 설계**: `07` (좌표 · 캘리브레이션 · 칼만 · AI 예측기 · 제어), `09` (단계 · ablation · 로그 필드), `15` (레이저 점 검출), `08` (안전)

## 1. 목표

카메라로 공을 추적하고, 레이저 pan · tilt (ch0 · ch1) 를 **실제로 구동**해 레이저 점을 공 위에 유지함. 같은 실행 도구 안에서 ablation 단계 (P 센터링 → 피드포워드 → +칼만 → +지연 예측 → +레이저 점 피드백 → +학습 예측기) 를 플래그 하나로 바꿈.

## 2. 구조

```
tools/aim_calib.py      격자 캘리브레이션: pan/tilt 격자 명령 → 레이저 점 (u, v) 검출 → hw/aim_map.json
tools/track_run.py      실행: 카메라 → 공 · 레이저 점 검출 → 칼만 → 예측 → 제어 → ch0/ch1 + 게이트 → ch15
src/track/config.py     TrackConfig (모드 · 이득 · 지연 — 튜닝값). 서보 속도 · 가속도는 hw/limits.py LASER_TRACK_MAX_* 이하만 받음
src/sensing/calib.py    AimMap: (u, v) ↔ (pan, tilt) 2 차 다항식 맵 (양방향), 야코비안, 저장 · 사용 조건 검사 (aim_map_problems)
src/track/calib_grid.py 격자 캘리브레이션의 격자점 · 검증점 계획 (변환 아님)
src/track/spot.py       레이저 점 검출 (예측 ROI, top-hat, 밝기 가중 중심, 「없음」 판정) + 공 마스크용 점 지우기
src/track/predictor.py  예측기: none / kalman CA / learned (CA + GRU 잔차, numpy 추론, 분포 밖이면 CA 로 되돌림)
src/track/controller.py 2 자유도 제어: 피드포워드 (맵) + 레이저 점 PI 피드백 (anti-windup), P 센터링 기준선
src/track/servo_cmd.py  pan/tilt 명령: LASER_PAN/TILT_DEG (또는 그 안의 --pan/--tilt) 자르기 → 속도 · 가속도 램프 (≤ LASER_TRACK_MAX_*) → calib.laser_us → PCA9685Servos
train/dataset.py        카메라 로그 CSV → (특징 창, 지연 h, CA 잔차) 샘플. src/kalman 을 그대로 오프라인 재생
train/train.py          PyTorch GRU 학습 (WSL), numpy 가중치 .npz 내보내기 + torch ↔ numpy 일치 검사
train/evaluate.py       같은 녹화 재생 비교: none / CA / learned 의 지연 h 뒤 예측 오차 RMS [px] · [mm] (numpy 만)
```

`07` 의 `src/predictor.py` · `src/detect_laser.py` 자리를 `src/track/` 로 묶음. **변환 한 곳 원칙 (§5-5)**: 레이저 각 ↔ 펄스, 각 → 판 위 조준점은 계속 `src/sensing/calib.py` 만 씀. 새 변환 (영상 ↔ 레이저 각) 도 `src/sensing/calib.py` 로 옮김 (2026-12-12, 원래 `src/track/aim_map.py`). 안전 게이트의 작업 영역 검사는 계속 `calib.laser_aim_mm` (각 → 판 mm) 을 씀 — aim map 에는 mm 가 없음. 옮긴 뒤 grep 감사: `calib.py` 밖의 물리량 변환 0 곳 (칩 카운트 ↔ µs 2 곳 · px 원판 판정 1 곳은 물리량 변환 아님)

## 3. 좌표 · 캘리브레이션 (aim map)

- 카메라 내부 파라미터 · 판 호모그래피 없이 **영상 → 레이저 각을 직접** 맞춤: 레이저를 pan × tilt 격자 (기본 5 × 5, `LASER_PAN/TILT_DEG` 안, 조준점이 `LASER_WORK_AREA_MM` 안인 점만) 로 보내고, 각 점에서 안정 대기 후 최신 프레임들에서 레이저 점 (u, v) 을 검출 → `pan, tilt = f(u, v)` 와 역함수 `u, v = g(pan, tilt)` 를 2 차 다항식 최소자승으로 맞춤 (`07` 2 절 3 번). 시차 · 렌즈 왜곡 · 서보 비선형을 함께 흡수
- 검증: 격자 사이 점 (기본 4 개) 을 따로 찍어 잔차 [px] · [deg] 를 기록 (`09` 3 단계 완료 기준)
- 한계: 맵은 **판 평면** 에서 맞춤. 공은 판 앞 약 100 mm (레이저–공 300 mm, 레이저–판 400 mm, 마스터 실측) 라 공 위에서는 시차만큼 치우침 → 레이저 점 피드백 (PI 적분) 이 정적 치우침을 없앰. 공 지름 [px] 으로 깊이를 추정한 보정은 5 단계 측정 뒤 별도 계획
- 레이저 점을 보려면 레이저가 켜져야 함 → 캘리브레이션도 `LaserGate` 를 거침 (공이 보이고 추적 안정 · 조준점 작업 영역 안 · arm ON). 게이트가 OFF 면 그 격자점은 「점 없음」 으로 기록하고 건너뜀
- 저장: 모든 점을 돈 런 (exit normal · stop 「policy done」) 만 맵을 저장함. 중단 · 오류 · `--seconds` 초과 런은 맞춘 결과만 요약에 남기고 저장하지 않음. `--fake` 는 `hw/` 에 쓰지 않음 (`--out-map` 필수)
- 사용 조건 (`calib.aim_map_problems`, 10 필드 대조): 맵을 만든 장치 (가짜 / 실물), 그때의 `hw/laser_calib.json` 6 값 (pan · tilt 각 us_ref · deg_ref · us_per_deg — 맵의 각은 그 boresight 기준), 카메라 모드 (width · height · sensor_mode). 하나라도 다르거나 없으면 `track_run` 이 거부함. `--fake` 는 `--aim-map` 을 주지 않으면 시뮬레이터 맵을 씀

## 4. 실행 루프 (`tools/track_run.py`)

스레드 셋 (`laser_gate_run.py` 와 같은 틀):

1. **vision** (프레임마다): 최신 프레임 → ① 레이저 점 검출 (게이트 ON 일 때만. ROI = 「L 전의 명령 각」 과 「지금 명령 각」 의 역맵 위치를 둘 다 덮는 원, 반경 80 px + 두 위치 거리의 절반, 최대 4 배 — 화면의 점은 L 전 명령의 위치에 있음) → ② 점 자리를 공 색 중앙값으로 덮음 (`--mask-spot`, 레이저 점이 공 마스크에 구멍을 내 검출이 끊기면 게이트가 꺼졌다 켜지는 진동이 생길 위험) → ③ `detect_target.detect` → ④ `TargetTracker.step` [px] → ⑤ 학습 예측기 특징 갱신 → 스냅샷 교체
2. **control** (100 Hz): 스냅샷 → 예측기가 `now + L_act` 의 공 위치 (u*, v*) → 제어기가 (pan, tilt) 명령 → `servo_cmd` (각 한계 자르기 · 램프 · 펄스, 50 Hz 로 씀) → `SafetyState(명령 각, calib.laser_aim_mm(명령 각), 추적 상태)` → `LaserGate.update` → ch15 읽기 확인 → 로그 1 행
3. **watchdog**: `SAFETY_WATCHDOG_S` 동안 틱 없으면 `gate.trip` (래치)

- 모드 (`--mode`): `p` (P 센터링: 피드포워드 없음, 점 − 공 영상 오차 × 야코비안 × Kp) · `ff` (현재 검출 위치 → 맵, 피드백 없음) · `kf` (칼만 현재 추정) · `kf_lag` (칼만 `now + L_act` 외삽) · `learned` (CA 외삽 + GRU 잔차). 피드백은 `--feedback` 로 `ff` 이상에 얹음 (09 ablation 순서)
- 지연: L 은 `--latency-ms` 로 줌. 예측 시점 = `now + L`, 예측 거리 h = `now + L − frame_t`. `frame_t` 는 프레임 **도착** 시각 (`src/camera.py` 캡처 스레드) 이라 센서 노출 → 도착 지연은 h 에 자동으로 들어가지 않음 → L 에 「카메라 노출 → 도착」 + 「명령 → 서보 반응」 을 함께 넣음. 점 ROI 의 지연도 같은 L 을 씀 (`07` 4 절). L 측정 (계단 명령 → 점 이동 시작 프레임) 은 2 단계 측정 결과를 씀 (아직 없음 → 미측정 표시, 기본값 = 가정)
- 서보: Ruckig 는 오린에 없음 → `07` 6 절의 대체안 (틱당 속도 · 가속도 변화량 제한 램프). 상한 = `hw/limits.py` `LASER_TRACK_MAX_SPEED_DEG_S` 20 deg/s (학생 계획 승인 2026-12-12 17:07, 승인된 align 속도와 같음) · `LASER_TRACK_MAX_ACC_DEG_S2` 200 deg/s² (에이전트 가정, 학생 확인). `--max-speed` · `--max-acc` 는 낮추기만 됨. 첫 실행은 `--pan` · `--tilt` 로 좁은 범위 (§3-3)
- 빔: 실행에서 레이저 ON 허용 (학생 결정 2026-12-12, 메시지 뒤 실측 17:01: 「레이저 주변에 안새도록 다 방지처리」). 명령줄에 `--beam on` 을 적어 로그 설정에 남김 (기본값은 off 그대로). 게이트 조건 · 학생 입력 (§3-1) · 손 넣기 전 arm OFF 는 그대로
- 지표: 요약의 `err_*` · `hit_rate` 는 점과 공을 둘 다 찾은 프레임만 셈. 「레이저 ON · 공 검출 · 점 없음」 프레임 수 (`spot_missed_on_ball`) 를 함께 보고함 (`hit` = 오차 ≤ `calib.HIT_RADIUS_MM` 20 mm)
- 종료: 정상 · Ctrl-C · SIGTERM · 예외 · `--seconds` 시간 제한 → 게이트 close (ch15 OFF, 읽기 확인) → 서보 ch0/ch1 full OFF (`--hold` 면 마지막 펄스 유지) → 요약에 ch15 상태 · 서보 해제 결과
- 표적기는 별도 프로세스 (`mover/target_mover.py`) 로 따로 돌림. 이 도구는 표적기 로그를 읽지 않음 (§8)

## 5. 레이저 점 검출 (`src/track/spot.py`)

`15` 5 절 추천 조합의 1 차 판: 예측 ROI (기본 반경 80 px) 에서 회색조 white top-hat (타원 커널) → 임계 = max(평균 + k·σ, 최소 밝기) → 가장 밝은 연결 성분 → 밝기 가중 중심 (서브픽셀) → 면적 · 최대 밝기 기준 미달이면 「없음」. 공 위 · 판 위 임계 분리와 ON/OFF 변조 차분은 다음 판.

## 6. 학습 예측기 (`07` 5 절: CA 외삽 + 소형 GRU 잔차)

- **데이터**: 표적기 seed 궤적 · 손으로 움직인 공의 카메라 로그 (`vision_run` / `laser_gate_run` / `track_run` 의 `-cam` CSV: `frame_ts, u_px, v_px, detected, diameter_px`). 정답 = 녹화 속 미래 위치 (라벨링 없음)
- **샘플**: 프레임 k 에서 `src/kalman` 을 그대로 오프라인 재생한 사후 상태. 입력 = 최근 N = 16 프레임의 [u − u_k, v − v_k, vel_u, vel_v, dt, hit] + 지연 h, 출력 = 실제 위치(t_k + h) − CA 외삽(t_k + h) [px]. h 는 범위 [20, 150] ms 에서 무작위로 뽑아 하나의 모델이 여러 지연을 다룸. 단위는 공 지름 [px] 로 나눠 정규화 (거리 변화에 덜 민감)
- **분할**: 런 (파일) 단위로 train / val (같은 런의 이웃 프레임이 섞이면 누수)
- **모델**: GRU (hidden 32, 1 층) → 선형 2. 파라미터 약 4 천 개. 오린 CPU 에서 numpy 로 추론 (onnxruntime · torch 설치 불필요)
- **내보내기**: `.npz` (가중치 + 정규화 통계 + N · h 범위 · 학습 런 목록 + 검증 RMS). `train.py` 가 내보낸 뒤 numpy 추론과 torch 출력을 val 배치에서 비교해 최대 차 > 1e-4 면 실패
- **실행 시 안전장치**: 입력이 학습 범위 밖 (특징 |z| > 6) 이거나 잔차가 공 지름 0.5 배를 넘으면 그 틱은 CA 로 되돌림 (`07` 5 절), 되돌린 횟수를 로그
- **평가 (`train/evaluate.py`)**: 같은 val 런을 none / CA / learned 에 똑같이 넣어 h 별 예측 오차 RMS [px] · 공 크기 [mm] 표. **주의**: `train.py` 는 val 런으로 best epoch 를 고르므로 val 수치는 낙관적임 → 보고서 수치는 학습 · 선택에 쓰지 않은 별도 test 런으로 냄 (코드 미반영, 데이터가 모이면 계획). 실물 추종 비교는 `track_run` 모드 ablation 으로 (같은 표적기 seed · 같은 횟수)
- **젯슨에서 하지 않음**: 학습 · 학습 시험. 젯슨에서는 추론 단위 시험 (작은 손 가중치) 만

## 7. 검증 (하드웨어 없이)

- 단위 시험 (`tests/test_track_units.py`, 25 개): aim map 맞춤 · 역맵 왕복 (알려진 2 차식 → 잔차 ≈ 0, 양성 대조: 잡음 넣으면 잔차 증가), 한계 박스 전체 스윕 (최대 0.253°, 양성 대조: 축을 바꾼 맵은 실패), 맵 사용 조건 10 필드 (하나씩 바꾸면 각각 걸림), 속도 · 가속도 상한과 좁은 범위, 점 검출 (합성 점 중심 오차 < 0.5 px, 점 없음 → None), 서보 명령 (한계 자르기 · 램프 · 펄스 변환), 제어기 (anti-windup, 점 없을 때 적분 정지), 예측기 (numpy GRU = 손 계산, 분포 밖 → CA)
- 통합 (`tests/test_track_sim.py`, 9 개): `track_run.py --fake` — 가짜 카메라가 **명령 각을 받아 레이저 점을 그림** (가짜 맵 + 가짜 서보 지연). 시작 1.5 s 뒤의 추종 오차 RMS 가 `kf_lag + 피드백` < 0.7 × `ff` (예측과 피드백을 함께 바꾼 비교임 — 각각의 효과는 아님). 한계: `edge` 경로로 tilt 상한에서 잘라 내기 · 작업 영역 밖 OFF, 명령 (23, −19.8)° 로 작업 영역 밖 OFF (각 런에서 ON 도 확인). 점 ROI: 느린 가짜 서보 (지연 0.5 s) 에서 예전 ROI 는 356 프레임 중 211 을 놓쳐 오차를 63.5 px (참 79.9) 로, 새 ROI 는 1 을 놓쳐 81.61 px (참 81.60) 로 기록. 맵: 실물 맵 거부 · 미완료 보정 미저장 · `--fake` 의 `hw/` 쓰기 거부
- 실물 (학생 입회, AGENTS.md §3-1: 서보 · 레이저를 움직이는 명령은 학생이 장치 옆에서 입력, 에이전트는 명령 · 정상 동작 · 중단 기준을 제시하고 tmux `rig` 를 지켜봄): ① 빔 OFF 로 `track_run --mode ff` 짧게 (좁은 `--pan` · `--tilt`, 서보가 공을 따라 움직이는지만, 30 s) ② `aim_calib` (빔 ON, 게이트 경유) ③ `track_run` 모드별 60 s. 런마다 시간 제한 · ch15 OFF 읽기 · 서보 해제 확인. 로그는 `logs/runs/` 에 두고 지우지 않음 (§4-5: 무효 런도 무효 표시만). ~~원격 실행 · `/tmp/research-runs` 로 옮긴 뒤 젯슨에서 지우기~~ (12-12 정정: §3-1 · §4-5 와 충돌)

## 8. 위험 · 미결

- L · 서보 최대 속도 미측정 (가정값으로 시작). 2 단계 L 측정은 카메라 노출 → 도착 지연까지 포함해야 함 (4 절)
- 적분 windup (관측, `--fake` 2026-12-12): 서보가 속도 상한에 걸려 명령을 못 따라가는 시작 구간 (명령 9.5° vs 실제 3.1°) 에 피드백 적분이 2.56° 까지 쌓였다가 약 1.3 s 에 풀림 — 그 구간 오차가 `ff` 보다 큼. 램프가 제한 중일 때 적분을 멈추는 수정은 별도 계획
- 시작 과도: 게이트는 명령 각만 보므로 서보가 공 쪽으로 도는 중에도 레이저가 켜짐 (각도 박스 안이라 판 위). 런 전체 RMS 에 이 구간이 섞임 → 실험 사전등재에서 평가 구간 (예: 시작 몇 s 뒤) 을 정함
- 틱당 I2C 전송: 서보를 쓰는 틱 14 회 · 아닌 틱 4 회 (코드 셈, 미측정). `laser_gate_run` 의 15:37 · 15:55 수정 (틱당 3 회 · OpenCV 2 스레드 · GIL 1 ms · I2C PM 경고) 이 아직 없음 → 게이트 틱 간격 진단 (handoff 3 번) 뒤 이식
- 레이저 점이 공 위에서 공 검출을 깨뜨릴 위험 → 점 덮기 (4 절) 로 시작, 효과는 측정으로 확인
- 공 검출 HSV 하한 0 (과목 세션 명령줄) 은 빨강 레이저 색과 겹침 → 점 면적이 `min_area` 보다 작으면 무관, 실측 확인
- 맵이 판 평면 기준 → 공 위 시차는 피드백으로 (위 3 절)
- 커밋: 원본을 그대로 `db6e418` 로 커밋하고 (출처 trailer), 정정은 그 뒤 커밋들로 함
