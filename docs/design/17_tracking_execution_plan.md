# 17. 추적 실행 코드 계획 — 표적 추종 레이저 루프 + 학습 예측기

- **작성**: research 에이전트 (맥 세션, 2026-12-12 03:3x). 마스터 지시: 「레이저 트래킹 본격 실행쪽 코드 작성, 딥러닝 예측기 학습 코드 포함 (학습은 WSL), 학습 테스트는 젯슨에서 안 함」
- **분담**: 레이저 시험 쪽 (`tools/laser_gate_run.py`, `hw/limits.py` · `src/sensing/calib.py` 수정 중) 은 과목 세션이 맡음. 이 계획은 **실행 쪽** 만 다루며 그 파일들을 고치지 않음 — 읽어서 씀
- **근거 설계**: `07` (좌표 · 캘리브레이션 · 칼만 · AI 예측기 · 제어), `09` (단계 · ablation · 로그 필드), `15` (레이저 점 검출), `08` (안전)

## 1. 목표

카메라로 공을 추적하고, 레이저 pan · tilt (ch0 · ch1) 를 **실제로 구동**해 레이저 점을 공 위에 유지함. 같은 실행 도구 안에서 ablation 단계 (P 센터링 → 피드포워드 → +칼만 → +지연 예측 → +레이저 점 피드백 → +학습 예측기) 를 플래그 하나로 바꿈.

## 2. 구조

```
tools/aim_calib.py      격자 캘리브레이션: pan/tilt 격자 명령 → 레이저 점 (u, v) 검출 → hw/aim_map.json
tools/track_run.py      실행: 카메라 → 공 · 레이저 점 검출 → 칼만 → 예측 → 제어 → ch0/ch1 + 게이트 → ch15
src/track/config.py     TrackConfig (모드 · 이득 · 지연 · 속도 한계 — 튜닝값, 한계 아님)
src/track/aim_map.py    (u, v) ↔ (pan, tilt) 2 차 다항식 맵 (양방향), 야코비안, 저장 · 검사
src/track/spot.py       레이저 점 검출 (예측 ROI, top-hat, 밝기 가중 중심, 「없음」 판정) + 공 마스크용 점 지우기
src/track/predictor.py  예측기: none / kalman CA / learned (CA + GRU 잔차, numpy 추론, 분포 밖이면 CA 로 되돌림)
src/track/controller.py 2 자유도 제어: 피드포워드 (맵) + 레이저 점 PI 피드백 (anti-windup), P 센터링 기준선
src/track/servo_cmd.py  pan/tilt 명령: LASER_PAN/TILT_DEG 자르기 → 속도 · 가속도 램프 → calib.laser_us → PCA9685Servos
train/dataset.py        카메라 로그 CSV → (특징 창, 지연 h, CA 잔차) 샘플. src/kalman 을 그대로 오프라인 재생
train/train.py          PyTorch GRU 학습 (WSL), numpy 가중치 .npz 내보내기 + torch ↔ numpy 일치 검사
train/evaluate.py       같은 녹화 재생 비교: none / CA / learned 의 지연 h 뒤 예측 오차 RMS [px] · [mm] (numpy 만)
```

`07` 의 `src/predictor.py` · `src/detect_laser.py` 자리를 `src/track/` 로 묶음. **변환 한 곳 원칙 (§5-5)**: 레이저 각 ↔ 펄스, 각 → 판 위 조준점은 계속 `src/sensing/calib.py` 만 씀. 새 변환 (영상 ↔ 레이저 각) 은 `src/track/aim_map.py` 에 두고, 과목 세션이 `calib.py` 편집을 끝내면 `calib.py` 로 옮길 후보로 적어 둠.

## 3. 좌표 · 캘리브레이션 (aim map)

- 카메라 내부 파라미터 · 판 호모그래피 없이 **영상 → 레이저 각을 직접** 맞춤: 레이저를 pan × tilt 격자 (기본 5 × 5, `LASER_PAN/TILT_DEG` 안, 조준점이 `LASER_WORK_AREA_MM` 안인 점만) 로 보내고, 각 점에서 안정 대기 후 최신 프레임들에서 레이저 점 (u, v) 을 검출 → `pan, tilt = f(u, v)` 와 역함수 `u, v = g(pan, tilt)` 를 2 차 다항식 최소자승으로 맞춤 (`07` 2 절 3 번). 시차 · 렌즈 왜곡 · 서보 비선형을 함께 흡수
- 검증: 격자 사이 점 (기본 4 개) 을 따로 찍어 잔차 [px] · [deg] 를 기록 (`09` 3 단계 완료 기준)
- 한계: 맵은 **판 평면** 에서 맞춤. 공은 판 앞 약 100 mm (레이저–공 300 mm, 레이저–판 400 mm, 마스터 실측) 라 공 위에서는 시차만큼 치우침 → 레이저 점 피드백 (PI 적분) 이 정적 치우침을 없앰. 공 지름 [px] 으로 깊이를 추정한 보정은 5 단계 측정 뒤 별도 계획
- 레이저 점을 보려면 레이저가 켜져야 함 → 캘리브레이션도 `LaserGate` 를 거침 (공이 보이고 추적 안정 · 조준점 작업 영역 안 · arm ON). 게이트가 OFF 면 그 격자점은 「점 없음」 으로 기록하고 건너뜀

## 4. 실행 루프 (`tools/track_run.py`)

스레드 셋 (`laser_gate_run.py` 와 같은 틀):

1. **vision** (프레임마다): 최신 프레임 → ① 레이저 점 검출 (명령 각 + 역맵으로 예측한 위치 주변 ROI, 게이트 ON 일 때만) → ② 점 자리를 공 색 중앙값으로 덮음 (`--mask-spot`, 레이저 점이 공 마스크에 구멍을 내 검출이 끊기면 게이트가 꺼졌다 켜지는 진동이 생길 위험) → ③ `detect_target.detect` → ④ `TargetTracker.step` [px] → ⑤ 학습 예측기 특징 갱신 → 스냅샷 교체
2. **control** (100 Hz): 스냅샷 → 예측기가 `now + L_act` 의 공 위치 (u*, v*) → 제어기가 (pan, tilt) 명령 → `servo_cmd` (각 한계 자르기 · 램프 · 펄스, 50 Hz 로 씀) → `SafetyState(명령 각, calib.laser_aim_mm(명령 각), 추적 상태)` → `LaserGate.update` → ch15 읽기 확인 → 로그 1 행
3. **watchdog**: `SAFETY_WATCHDOG_S` 동안 틱 없으면 `gate.trip` (래치)

- 모드 (`--mode`): `p` (P 센터링: 피드포워드 없음, 점 − 공 영상 오차 × 야코비안 × Kp) · `ff` (현재 검출 위치 → 맵, 피드백 없음) · `kf` (칼만 현재 추정) · `kf_lag` (칼만 `now + L_act` 외삽) · `learned` (CA 외삽 + GRU 잔차). 피드백은 `--feedback` 로 `ff` 이상에 얹음 (09 ablation 순서)
- 지연: `L_act` (명령 → 서보 반응) 는 `--latency-ms` 로 줌. 예측 시점 = `now + L_act` (프레임 나이는 `now − frame_t` 로 자동 포함, `07` 4 절). L 측정 (계단 명령 → 점 이동 시작 프레임) 은 2 단계 측정 결과를 씀 (아직 없음 → 미측정 표시, 기본값 = 가정)
- 서보: Ruckig 는 오린에 없음 → `07` 6 절의 대체안 (틱당 속도 · 가속도 변화량 제한 램프). 최대 속도 · 가속도는 측정 전이라 보수적 가정값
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
- **평가 (`train/evaluate.py`)**: 같은 val 런을 none / CA / learned 에 똑같이 넣어 h 별 예측 오차 RMS [px] · 공 크기 [mm] 표. 실물 추종 비교는 `track_run` 모드 ablation 으로 (같은 표적기 seed · 같은 횟수)
- **젯슨에서 하지 않음**: 학습 · 학습 시험. 젯슨에서는 추론 단위 시험 (작은 손 가중치) 만

## 7. 검증 (하드웨어 없이)

- 단위 시험 (`tests/test_track_*.py`): aim map 맞춤 · 역맵 왕복 (알려진 2 차식 → 잔차 ≈ 0, 양성 대조: 잡음 넣으면 잔차 증가), 점 검출 (합성 점 중심 오차 < 0.5 px, 점 없음 → None), 서보 명령 (한계 자르기 · 램프 · 펄스 변환), 제어기 (anti-windup, 점 없을 때 적분 정지), 예측기 (numpy GRU = 손 계산, 분포 밖 → CA), 게이트 연동 (명령 각이 한계 밖 → OFF)
- 통합: `track_run.py --fake` — 가짜 카메라가 **명령 각을 받아 레이저 점을 그림** (가짜 맵 + 가짜 서보 1 차 지연). 공이 원을 그릴 때 `kf_lag` 의 추종 오차 RMS 가 `ff` 보다 작아야 함 (양성 대조: `--latency-ms 0` 과 실제 가짜 지연 차이에서 `ff` 오차가 커지는지)
- 실물 (원격, 마스터 결정 2026-12-11 20:16 · 20:18): ① 빔 OFF 로 `track_run --mode ff` 짧게 (서보가 공을 따라 움직이는지만, 30 s) ② `aim_calib` (빔 ON, 게이트 경유) ③ `track_run` 모드별 60 s. 런마다 시간 제한 · ch15 OFF 읽기 · 서보 해제 확인. 로그는 `--out /tmp/research-runs/…` → 맥으로 복사 후 젯슨에서 치움

## 8. 위험 · 미결

- L_act · 서보 최대 속도 미측정 (가정값으로 시작)
- 레이저 점이 공 위에서 공 검출을 깨뜨릴 위험 → 점 덮기 (4 절) 로 시작, 효과는 측정으로 확인
- 공 검출 HSV 하한 0 (과목 세션 명령줄) 은 빨강 레이저 색과 겹침 → 점 면적이 `min_area` 보다 작으면 무관, 실측 확인
- 맵이 판 평면 기준 → 공 위 시차는 피드백으로 (위 3 절)
- 과목 저장소 커밋 방식 (trailer · 회의록) 은 마스터가 정함. 이 코드는 커밋하지 않은 채 두고 보고함
