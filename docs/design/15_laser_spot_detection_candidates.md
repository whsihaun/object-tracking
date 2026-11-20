# 15. 레이저 점 검출 — 공개 코드 후보 조사 (2026-11-21)

- **상태**: 에이전트 조사 · 추천. 학생 결정 전. 채택 · 구현 · 벤치는 별도 계획 승인 대상임
- **요청**: 학생 2026-11-21 「레이저 detect쪽 소프트웨어 github에서 받아서 튜닝할 거 있는지」 → 「코드 다 살펴보면서 어떤 것이 제일 좋을지 추천」 → 「그 후보만 따로 파일에 저장」
- **방법**: GitHub 검색 API (키워드: laser pointer detection · laser spot detection · laser dot detection · laser pointer tracking · laser tracker opencv · laser turret · laser spot centroid) 로 약 30 개를 찾고, 그중 7 개의 검출 경로 코드를 끝까지 읽음
- **한계**: **코드를 실행하지 않음**. 아래의 「~할 것」 은 코드 읽기 추정이며 측정이 아님 (§4-7). 표의 ○ △ ✕ 도 코드 읽기 판정임
- 관련 설계: `06_vision_detection.md` 3 절 (레이저 점 검출 순서) · 5 절 (피드백 신호 표)

## 1. 판단 기준 (이 프로젝트 조건)

| 기준 | 이유 |
|---|---|
| 서브픽셀 중심 | 레이저 점 − 표적 오차가 PI 피드백 신호임. 공 평면 1 px ≈ 0.8~1.0 mm (`03` 1 절, 가정) |
| 흰 공 위 포화 점 | 흰 공 위에서는 점 중심이 모든 채널에서 포화될 수 있음 → 색 조건만으로는 못 잡음 (`06` 3 절) |
| 「점 없음」 판정 | 점이 안 보이면 피드포워드만 써야 함 (`06` 5 절). 항상 무언가를 내놓는 검출기는 안 됨 |
| 움직이는 공 | 고정 카메라지만 표적 (흰 공) 이 움직임 |
| 실시간 (ROI) | 프레임 예산 안에서 표적 검출 등과 시간을 나눔 |
| 라이선스 | 이 저장소는 MIT. 복사할 코드는 MIT 와 맞아야 함 |
| 오린 의존성 | 오린에 `pip install opencv-python` 금지 (§8), 무거운 의존성은 부담 |

## 2. 비교 (코드 읽기 판정)

| 저장소 (읽은 커밋) | 서브픽셀 | 흰 공 포화 | 「없음」 판정 | 움직이는 공 | 실시간 | 라이선스 | 의존성 |
|---|---|---|---|---|---|---|---|
| [Longhodac/laser-detection](https://github.com/Longhodac/laser-detection) (`f743d03`, 2026-04-13) | ○ 가우시안 맞춤 | △ 국소 대비 가중 15% | ✕ 최댓값을 항상 후보에 넣음 | — | ✕ 정지 사진용 | ✕ 없음 | △ scikit-image, requirements 에 opencv-python |
| [sanette/laser](https://github.com/sanette/laser) (`d6f489d`, 2026-01-21) | ✕ 정수 픽셀 | ○ 밝기 차분 | ○ 점수 < 0.5 → 없음 | ✕ 공도 차분에 잡힘 | ○ | GPL-3.0 | ○ apt `python3-opencv` |
| [bradmontgomery/python-laser-tracker](https://github.com/bradmontgomery/python-laser-tracker) (`a0a837e`, 2016-08-25) | ✕ `int()` 로 버림 | ✕ 포화 중심은 채도 0 | ○ | — | ○ | MIT | ○ |
| [ADVRHumanoids/nn_laser_spot_tracking](https://github.com/ADVRHumanoids/nn_laser_spot_tracking) (`d3f3167`, 2025-11-11) | ✕ 박스 중심 | ○ 학습 | ○ 신뢰도 임계 | — | ✕ 전체 화면 YOLOv5-L6 · Faster R-CNN | BSD-3-Clause | ✕ torch · torch.hub · ROS1 |
| [tluca04/optomechanical-laser-alignment-testbench](https://github.com/tluca04/optomechanical-laser-alignment-testbench) (`b02ed78`, 2026-11-05) | △ 이진 윤곽 모멘트 | ○ 밝기만 씀 | △ 최대 밝기 < 180 일 때만 | ✕ 흰 공과 경쟁 | ○ | MIT | requirements 에 opencv-python |
| [YuxueYang1204/Laser-Dot-Detector](https://github.com/YuxueYang1204/Laser-Dot-Detector) (`ff6c4fc`, 2022-01-11) | ✕ 박스 | △ | ○ | — | ✕ 후보마다 ResNet50 | Apache-2.0 | ✕ torch 1.9.1 · opencv_python 4.5.3 고정 |
| [fvilmos/laser_guided_object_tracker](https://github.com/fvilmos/laser_guided_object_tracker) (`89100b7`, 2020-08-22) | ✕ 박스 중심 정수 | ✕ HSV | ○ | — | ○ | GPL-3.0 | ○ |

결론: **통째로 가져다 튜닝할 저장소는 없음**. 우리 조건 (짧은 고정 노출 · 흰 공 위 포화 · 움직이는 표적 · 예측 ROI · ON/OFF 변조) 을 다루는 것이 없음.

## 3. 저장소별 확인 내용

### 3.1 Longhodac/laser-detection — 설계 참고 1 순위
- 흐름: 전처리 (gray-world 화이트밸런스 · CLAHE · bilateral) → 점수 맵 (HSV · LAB a* · `r − 0.5g − 0.5b` · 국소 대비 z-score 를 0.35 / 0.25 / 0.25 / 0.15 로 합침) → 후보 (LoG/DoG · white top-hat · 방사 대칭) → NMS → 61 × 61 패치에서 2 단 가우시안 맞춤
- 가져올 것:
  - `detectors.py` `detect_tophat`: 타원 커널 (반지름 5) top-hat, 임계 = 평균 + k·σ (기본 k = 4)
  - `fgf_full.py`: Wan et al. 2018 「Star Centroiding Based on Fast Gaussian Fitting for Star Sensors」 의 로그-가우시안 선형 최소자승 닫힌 해 (1 단 = 밝은 픽셀 5 개, 2 단 = SNR > 3 픽셀). 63 줄
- 문제:
  - `eval/labels.json` 이 `[]` — 실제 영상 평가 없음. 시험은 합성 점 3 개, 기준은 「중심 오차 1 px 이내」 라 서브픽셀 근거가 아님
  - 점수 맵을 매 영상 백분위 95~99.9 로 0~1 에 맞추고 최댓값 위치를 항상 후보에 넣음 → 레이저가 꺼져 있어도 무언가를 검출할 것 (추정)
  - 가우시안 모델에 배경 오프셋 항이 없음 → 밝은 바탕 (흰 공) · 꼭대기가 평평한 포화 점에서 치우치거나 실패 후 가중 중심으로 돌아갈 것 (추정)
  - 전처리가 영상마다 밝기를 바꿈 → 노출 고정 · 실제 값 기록 원칙 (§4-4) 과 맞지 않음
  - 라이선스 없음 → 코드 복사 불가. 논문 수식으로 직접 구현해야 함

### 3.2 sanette/laser — 선택 로직 참고
- 흐름: 배경 10 프레임 평균 → 회색조 차분 (가우시안 블러) → 임계 이상 상위 10 후보 → 점수 `(밝기/laserIntensity + 5 · exp(−(예측 거리/jitterDist)²/2)) / 6` → 0.5 이상이면 채택. 예측은 최근 점 열 ("snake")
- 가져올 것: 예측 위치 근접도와 밝기를 합친 점수, 임계 미달 → 「없음」
- 문제: 중심이 정수 픽셀 (argmax). 화면의 0.1 % (`globalMotionThreshold = 0.001`) 이상이 변하면 그 프레임을 버림 → 움직이는 공 (수천 px) 때문에 공이 움직이는 동안 버려질 것 (추정). 보정 값 파일을 `yaml.load` (Loader 지정 없음) 로 읽음. GPL-3.0

### 3.3 bradmontgomery/python-laser-tracker — 기준선 후보
- 흐름: HSV 채널별 임계 (기본 H 20~160 반전 = 빨강, S ≥ 100, V ≥ 200) → AND → 가장 큰 윤곽 → 모멘트 중심을 `int()` 로 버림
- 쓸 곳: 「색 임계만」 기준선 (§4-1). MIT 라 출처를 적고 옮길 수 있음
- 문제: 포화된 점 중심은 채도가 0 이라 마스크가 고리 모양이 될 것 (추정)

### 3.4 ADVRHumanoids/nn_laser_spot_tracking — 딥러닝 단계에서만
- 흐름: 전체 화면 YOLOv5 (small · large) 또는 Faster R-CNN → 박스 → ROS1 노드에서 점구름과 맞춰 3D. `benchmark/` 에 HSV + `SimpleBlobDetector` 고전 기준선 (bradmontgomery 에서 가져옴) 과 COCO 평가
- 쓸 곳: 같은 라벨 세트에서 고전 · 신경망을 비교하는 평가 틀. 데이터셋 <https://zenodo.org/records/15230870>, 모델 <https://zenodo.org/records/10471835>
- 문제: 평가 지표가 bbox IoU 0.5 mAP 라 몇 px 짜리 점의 중심 오차를 재지 못함. 가중치를 `torch.load` (pickle) 로 열어 내려받은 파일을 실행하는 셈임. 데이터는 RealSense 실내 영상이라 도메인이 다름

### 3.5 나머지 (참고 불요)
- tluca04: 검출은 `max(180, 최대 밝기 − 15)` 이진화 + 윤곽 모멘트. 검출보다 하드웨어 (SG90 pan · tilt, 레이저를 NPN + 직렬 1 kΩ + 10 kΩ 풀다운으로 스위칭) 와 백래시 비교 실험 (n = 5) 이 참고됨
- YuxueYang: HLS 감마 보정 → Sobel 기울기 ∩ HSV → 경계점 거리 분산으로 원 판정 → 후보마다 ResNet50 특징 + sklearn 분류기. 무겁고 박스만 냄
- fvilmos: 「레이저로 공 추적」 이라 개념은 가깝지만 HSV + 윤곽 박스 중심 + 칼만 + PID 수준

## 4. 추천 조합 (`06` 3 절 순서에 대응, 에이전트 추천)

| 단계 | 방법 | 출처 |
|---|---|---|
| 후보 영역 | 레이저 명령 + 레이저 맵 + 측정 지연으로 예측한 위치, 에피폴라선 주변 ROI | `06` 원안 |
| 점수 | ROI 안 R (또는 밝기) 채널 white top-hat, 임계 = 평균 + k·σ. 색이 아니라 국소 대비라 포화에 견딤 | Longhodac 아이디어 |
| 공 위 / 판 위 | 표적 검출이 아는 공 원으로 안팎 임계를 따로 둠 | 이 프로젝트 고유 |
| 서브픽셀 | 밝기 가중 중심이 기본. 포화가 없을 때 배경을 뺀 로그-가우시안 맞춤을 비교군으로 | `06` 원안 + Wan 2018 |
| 선택 | 예측 위치 근접도 점수 또는 칼만 게이팅. 임계 미달이면 「없음」 (최댓값 강제 채택 안 함) | sanette 아이디어 |
| 기준선 | HSV 임계 + 최대 윤곽 | bradmontgomery (MIT) |

## 5. 다음 계획 후보 (승인 전)

합성 영상 벤치 (하드웨어 없음):
- 목표: 위 조합 · 기준선 · 변형을 같은 합성 입력으로 비교해 카메라 도착 전에 방법을 좁힘
- 단계: ① 합성 프레임 생성기 (어두운 판 · 흰 공 위에 중심을 아는 점, 포화 유무 · 잡음 · seed) ② 방법 4 개 (HSV 기준선 / top-hat + 가중 중심 / top-hat + 가우시안 맞춤 / 선택 로직) ③ 오린에서 중심 오차 RMS [px] · 검출률 · 점 없는 프레임 오검출률 · ROI 당 ms
- 검증: 양성 대조 (큰 오프셋 → 오차 증가, 점 없음 → 「없음」), seed 를 바꾼 복제 (§4-6), `logs/experiments/` 사전등재
- 범위 밖: 실제 카메라 · 레이저 튜닝. 합성 결과는 방법 선택 근거일 뿐 보고서 수치로 쓰지 않음
