# 15. 레이저 점 검출 — 공개 코드 후보 조사 (2026-11-21)

- **상태**: 에이전트 조사 · 추천. 학생 결정 전. 채택 · 구현 · 벤치는 별도 계획 승인 대상임
- **요청**: 학생 2026-11-21 「레이저 detect쪽 소프트웨어 github에서 받아서 튜닝할 거 있는지」 → 「코드 다 살펴보면서 어떤 것이 제일 좋을지 추천」 → 「그 후보만 따로 파일에 저장」 → 「우리가 레이저만 따라가는 환경인데 깃헙 프로젝트 그 환경에 적합한지 다시 검토」 (재검토, 6 절 개정 기록)
- **방법**: GitHub 검색 API 로 찾음. 1 차 키워드 = laser pointer detection · laser spot detection · laser dot detection · laser pointer tracking · laser tracker opencv · laser turret · laser spot centroid (약 30 개 중 7 개). 재검토 때 laser turret 계열 (카메라 + 서보 레이저) 저장소 8 개를 더 받음. 받은 15 개 중 14 개는 코드 (또는 README) 를 읽었고, Nassif101 은 구현이 없어 제외함 (2 절)
- **한계**: **코드를 실행하지 않음**. 아래의 「~할 것」 은 코드 읽기 추정이며 측정이 아님 (§4-7). 표의 ○ △ ✕ 도 코드 읽기 판정임. 다른 저장소가 적은 측정값은 그 저장소의 주장이며 우리 측정이 아님
- 관련 설계: `06_vision_detection.md` 3 절 (레이저 점 검출 순서) · 5 절 (피드백 신호 표), `07_estimation_and_control.md` 2 절 (레이저 맵)

## 1. 판단 기준 (이 프로젝트 조건)

| 기준 | 이유 |
|---|---|
| 환경 일치 | 카메라 고정 + 서보 레이저 + 같은 카메라로 자기 레이저 점을 봄 (§8 구성). 이 셋이 같아야 루프 구조를 참고할 수 있음 |
| 서브픽셀 중심 | 레이저 점 − 표적 오차가 PI 피드백 신호임. 공 평면 1 px ≈ 0.8~1.0 mm (`03` 1 절, 가정) |
| 흰 공 위 포화 점 | 흰 공 위에서는 점 중심이 모든 채널에서 포화될 수 있음 → 색 조건만으로는 못 잡음 (`06` 3 절) |
| 「점 없음」 판정 | 점이 안 보이면 피드포워드만 써야 함 (`06` 5 절). 항상 무언가를 내놓는 검출기는 안 됨 |
| 움직이는 공 | 고정 카메라지만 표적 (흰 공) 이 움직임 |
| 실시간 (ROI) | 프레임 예산 안에서 표적 검출 등과 시간을 나눔 |
| 라이선스 | 이 저장소는 MIT. 복사할 코드는 MIT 와 맞아야 함. 라이선스가 없으면 아이디어만 참고함 |
| 오린 의존성 | 오린에 `pip install opencv-python` 금지 (§8), 무거운 의존성은 부담 |

## 2. 환경 분류 (재검토)

| 분류 | 저장소 (읽은 커밋) | 라이선스 | 무엇을 보고 무엇을 움직이나 | 우리와의 관계 |
|---|---|---|---|---|
| **A. 같은 환경** | [fvilmos/laser_guided_object_tracker](https://github.com/fvilmos/laser_guided_object_tracker) (`89100b7`, 2020-08-22) | GPL-3.0 | 고정 카메라로 레이저 점 + 공을 매 프레임 검출, 오차로 스테퍼 속도 | 루프 구조 참고 (3.1) |
| | [tluca04/optomechanical-laser-alignment-testbench](https://github.com/tluca04/optomechanical-laser-alignment-testbench) (`b02ed78`, 2026-11-05) | MIT | 고정 웹캠으로 레이저 점을 보고 SG90 pan · tilt 를 단계 이동해 중앙 (또는 빨간 물체) 에 맞춤 | 서보 처리 참고 (3.2) |
| | [dheeraj283/Object-Tracker](https://github.com/dheeraj283/Object-Tracker) (`ced69bf`, 2025-06-26) | MIT | 서보 각 격자를 돌며 레이저 점을 검출해 각 ↔ 픽셀 쌍 수집 | 캘리브레이션 절차 참고 (3.3) |
| B. 카메라 고정, 점은 안 봄 (픽셀 → 각 개루프) | [chenalan02/LaserPointerMotionDetection](https://github.com/chenalan02/LaserPointerMotionDetection) (`3514994`, 2023-09-16) | 없음 | YOLOv8n · 배경 차분 → 조이스틱으로 정한 네 귀퉁이 각 사이 선형 `map()` | 우리 피드포워드에 해당. 맵이 거침 (3.4) |
| | [Usamah1998/Laser-Turret-using-OpenCV](https://github.com/Usamah1998/Laser-Turret-using-OpenCV) (`1766d91`, 2022-06-05) | 없음 | 손가락 간격으로 거리 추정 → `atan(x / z)` | 〃 |
| | [Pulkit-10-0/Object-Tracking-Laser-Turret](https://github.com/Pulkit-10-0/Object-Tracking-Laser-Turret) (`2b6060c`, 2025-08-18) | 없음 | 노란색 HSV → 화면 0~w 를 0~180° 로 선형 `np.interp` | 〃 |
| | [nisamaasoglu/BOZGUN](https://github.com/nisamaasoglu/BOZGUN) (`c7c5751`, 2026-11-02) | MIT | HSV 표적 → 선형 `np.interp`, 레이저 연속 ON 4 s 상한 | 〃 |
| C. 카메라가 레이저와 같이 움직임 (2026-10-28 에 버린 구조) | [DuncNam/pan-tilt-tracker](https://github.com/DuncNam/pan-tilt-tracker) (`d946be7`, 2026-08-09) | 없음 | MG996R pan · tilt 에 카메라 · 레이저 공동 장착, 오차 = 물체 − (화면 중앙 + 고정 boresight 오프셋), 속도형 PID | 루프 구조 해당 없음 |
| | [darrturner5/Camera-Guided-Laser-Tracking](https://github.com/darrturner5/Camera-Guided-Laser-Tracking) (`1143f77`, 2026-03-01) | 없음 | README 만 있음. MG90 pan · tilt, 오차 = 물체 − 화면 중앙, PD | 〃 (오차 정의로 보아 카메라가 같이 움직이는 구조로 추정) |
| D. 사람이 든 포인터 · 사진 속 점 (레이저를 직접 제어하지 않음) | Longhodac · sanette · bradmontgomery · ADVRHumanoids · YuxueYang1204 | 3 절 표 | 위치를 모르는 점을 화면 전체에서 찾음 | 검출 부품만 참고 (3.5) |
| 제외 | [Nassif101/Mosquito-Laser-Defence-Turret](https://github.com/Nassif101/Mosquito-Laser-Defence-Turret) (`f507620`, 2026-11-04) | MIT | README 가 「구현 없음, 계획 단계」 라고 밝힘. 카메라 pan · tilt 구조 | 읽을 코드 없음 |

- 커밋은 2026-11-21 에 GitHub API 로 조회한 기본 브랜치 최신 커밋이며, 받은 코드도 같은 날 받음
- **결론**: 검출이 정교한 저장소 (D) 는 환경이 다르고, 환경이 같은 저장소 (A) 는 검출이 단순함. 14 개 중 우리 환경만의 이점 — ① 레이저 명령을 알아서 점 위치를 예측할 수 있음 ② 레이저를 직접 켜고 끌 수 있음 (ON/OFF 변조 차분) ③ 배경판이 멈춰 있음 — 을 쓰는 저장소는 없음 (변조는 14 개 전체를 grep 해 확인함)

## 3. 검출 비교 (코드 읽기 판정)

| 저장소 (읽은 커밋) | 분류 | 서브픽셀 | 흰 공 포화 | 「없음」 판정 | 움직이는 공 | 실시간 | 라이선스 | 의존성 |
|---|---|---|---|---|---|---|---|---|
| fvilmos (`89100b7`) | A | ✕ 박스 중심 정수 | △ YCrCb 의 Y = 255 (밝기 포화) 만 봄. 공도 포화되면 경쟁 | ○ | ○ 공을 따로 검출 | ○ | GPL-3.0 | ○ |
| tluca04 (`b02ed78`) | A | △ 이진 윤곽 모멘트 | ○ 밝기만 씀 | △ 최대 밝기 < 180 일 때만 | ✕ 흰 공과 경쟁 | ○ | MIT | requirements 에 opencv-python |
| dheeraj283 (`ced69bf`) | A | △ 이진 윤곽 모멘트 | ✕ BGR [0,0,250]~[240,240,255] → 세 채널 모두 포화된 중심은 빠짐 | ○ | — | — 캘리브레이션 전용 | MIT | ○ |
| [Longhodac/laser-detection](https://github.com/Longhodac/laser-detection) (`f743d03`, 2026-04-13) | D | ○ 가우시안 맞춤 | △ 국소 대비 가중 15% | ✕ 최댓값을 항상 후보에 넣음 | — | ✕ 정지 사진용 | ✕ 없음 | △ scikit-image, requirements 에 opencv-python |
| [sanette/laser](https://github.com/sanette/laser) (`d6f489d`, 2026-01-21) | D | ✕ 정수 픽셀 | ○ 밝기 차분 | ○ 점수 < 0.5 → 없음 | ✕ 공도 차분에 잡힘 | ○ | GPL-3.0 | ○ apt `python3-opencv` |
| [bradmontgomery/python-laser-tracker](https://github.com/bradmontgomery/python-laser-tracker) (`a0a837e`, 2016-08-25) | D | ✕ `int()` 로 버림 | ✕ 포화 중심은 채도 0 | ○ | — | ○ | MIT | ○ |
| [ADVRHumanoids/nn_laser_spot_tracking](https://github.com/ADVRHumanoids/nn_laser_spot_tracking) (`d3f3167`, 2025-11-11) | D | ✕ 박스 중심 | ○ 학습 | ○ 신뢰도 임계 | — | ✕ 전체 화면 YOLOv5-L6 · Faster R-CNN | BSD-3-Clause | ✕ torch · torch.hub · ROS1 |
| [YuxueYang1204/Laser-Dot-Detector](https://github.com/YuxueYang1204/Laser-Dot-Detector) (`ff6c4fc`, 2022-01-11) | D | ✕ 박스 | △ | ○ | — | ✕ 후보마다 ResNet50 | Apache-2.0 | ✕ torch 1.9.1 · opencv_python 4.5.3 고정 |

B · C 그룹은 레이저 점을 검출하지 않으므로 이 표에서 뺌.

결론: **통째로 가져다 튜닝할 저장소는 없음**. 우리 조건 (짧은 고정 노출 · 흰 공 위 포화 · 움직이는 표적 · 예측 ROI · ON/OFF 변조) 을 모두 다루는 것이 없음. 환경이 같은 A 그룹은 모두 밝기 (포화) 기준으로 점을 찾으며 색상 (hue) 조건을 쓰지 않음 — 짧은 고정 노출에서 공은 포화되지 않고 점만 포화될 것이라는 우리 계획과 맞음 (가설, 측정 필요).

## 4. 저장소별 확인 내용

### 4.1 fvilmos — 우리 루프의 최소판 (A, 루프 구조 참고)
- 흐름: 매 프레임 `medianBlur 7` → YCrCb `inRange` (레이저 = Y 255 · Cr ≥ 50 · Cb ≥ 105, 공 = 별도 범위) → 윤곽 → `boundingRect` 중심 (정수). 공 위치를 `cv2.KalmanFilter(4, 2)` 등속 모델 (dt = 1 프레임) 로 보정 후 1 단계 앞 예측 → `오차 = 예측 공 − 레이저 점` 을 그대로 스테퍼 속도 명령으로 보냄
- 우리 대응: 「P 센터링 기준선」 과 거의 같음. 피드포워드 · 레이저 맵 · 지연 측정 · 지연 보상은 없음
- 가져올 것: 「표적 예측 − 관측 레이저 점」 을 오차로 쓰는 구조. 코드가 짧아 직접 구현함 (GPL 이라 복사하지 않음)
- 문제: 정수 중심, 고정 임계. 점을 놓치면 일정 프레임 뒤 원점으로 돌아가며 레이저를 끄지 않음 (레이저를 제어하지 않음)

### 4.2 tluca04 — 서보 다루는 법 참고 (A, MIT)
- 흐름: 캡처 스레드가 최신 프레임과 그 시각을 보관 → 밝기 `max(180, 최대 밝기 − 15)` 이진화 → 윤곽 모멘트. 정지 표적 센터링용 단계 이동 루프: 이동 후 `0.18 s + 0.04 s/°` 가 지난 프레임만 씀 → 오차 3 샘플 중앙값 → 데드존 히스테리시스 (13 px 넘으면 움직이고 10 px 이하면 멈춤) → 단계 = `KP 0.7 × 오차 × deg/px (0.072 · 0.058)` 를 0.8~3° 로 자름
- 가져올 것 (MIT, 출처를 적고 옮길 수 있음):
  - 최신 프레임 + 시각 보관 (우리 캡처 스레드 원안과 같음)
  - 이동 후 안정 대기 전 프레임 버리기 → 캘리브레이션 · 계단 응답 측정 때 사용
  - 백래시 대응: 항상 같은 방향에서 접근 (목표를 3° 넘겼다가 되돌아옴). 저장소에 n = 5 비교 데이터가 있음 (그 저장소의 주장)
  - 데드존 히스테리시스, 3 샘플 중앙값
- 쓰면 안 되는 것: 점을 놓치면 레이저를 켠 채 나선형으로 훑어 찾음 → 우리 안전 규칙 (가림 타임아웃 → 레이저 OFF, `08`) 과 반대
- 한계: 움직이는 표적 추적이 아님. 흰 공이 있으면 최대 밝기 임계가 공과 경쟁할 것 (추정)
- 하드웨어 참고: 레이저를 NPN + 직렬 1 kΩ + 10 kΩ 풀다운으로 스위칭함

### 4.3 dheeraj283 — 캘리브레이션 절차의 원형 (A, MIT)
- 흐름: pan 0~120° · tilt 30~100° 를 10° 간격 (13 × 8 = 104 점) 으로 움직이며 각 점에서 `sleep 0.6 s` → `cap.read()` 1 회 → 빨강 BGR 임계 → 최대 윤곽 모멘트 → (각, 픽셀) 쌍 저장. 맵은 쌍 중 좌우상하 끝점 4 개만 써서 선형으로 만듦
- 우리 대응: `07` 2 절의 격자 이동 레이저 맵과 같은 절차. 우리는 5 × 5 격자 + 2 차 다항식이라 더 정밀함 (계획)
- 함정: 대기 뒤 `cap.read()` 를 한 번만 하므로 버퍼에 남은 이동 전 프레임을 읽을 수 있음 (추정). 우리는 `drop=true max-buffers=1` 과 프레임 타임스탬프로 막을 계획임 (`06` 1 절)

### 4.4 B 그룹 — 우리 피드포워드에 해당 (점을 보지 않음)
- 네 저장소 모두 표적 픽셀을 각으로 바로 바꾸고 레이저 점을 관측하지 않음. 맵은 선형 (chenalan02 · Pulkit-10-0 · BOZGUN) 또는 `atan` (Usamah1998) 이며 카메라–레이저 시차 · 렌즈 왜곡을 다루지 않음
- chenalan02 는 조이스틱으로 레이저를 화면 네 귀퉁이에 맞춰 각을 기록함 → 사람이 하는 4 점 캘리브레이션
- BOZGUN: 레이저 연속 ON 시간을 4 s 로 제한하는 장치와 시험 (`tests/test_core.py`) 이 있음. 우리 워치독과 비슷한 발상이지만, 안전 조건 추가는 계획 승인 대상이라 참고로만 적음

### 4.5 D 그룹 — 검출 부품만 참고
- **Longhodac** (1 차 조사의 「설계 참고 1 순위」 → 재검토 후 「부품 두 개만 참고」 로 내림): 전체 화면 다중 스케일 검출은 위치를 아는 우리에게 불필요함
  - 흐름: 전처리 (gray-world 화이트밸런스 · CLAHE · bilateral) → 점수 맵 (HSV · LAB a* · `r − 0.5g − 0.5b` · 국소 대비 z-score 를 0.35 / 0.25 / 0.25 / 0.15 로 합침) → 후보 (LoG/DoG · white top-hat · 방사 대칭) → NMS → 61 × 61 패치에서 2 단 가우시안 맞춤
  - 가져올 것 (아이디어만): `detectors.py` `detect_tophat` 의 타원 커널 (반지름 5) top-hat + 임계 = 평균 + k·σ (기본 k = 4), `fgf_full.py` 의 Wan et al. 2018 「Star Centroiding Based on Fast Gaussian Fitting for Star Sensors」 로그-가우시안 선형 최소자승 닫힌 해 (1 단 = 밝은 픽셀 5 개, 2 단 = SNR > 3 픽셀)
  - 문제: `eval/labels.json` 이 `[]` 이라 실제 영상 평가 없음 (시험은 합성 점 3 개, 기준 「중심 오차 1 px 이내」). 최댓값 위치를 항상 후보에 넣어 레이저가 꺼져도 무언가를 검출할 것 (추정). 가우시안 모델에 배경 오프셋 항이 없어 흰 공 위 · 포화 점에서 치우칠 것 (추정). 영상마다 밝기를 바꾸는 전처리는 노출 고정 원칙 (§4-4) 과 맞지 않음. 라이선스 없음 → 논문 수식으로 직접 구현
- **sanette**: 배경 10 프레임 평균 → 회색조 차분 → 상위 10 후보 → 점수 `(밝기/laserIntensity + 5 · exp(−(예측 거리/jitterDist)²/2)) / 6` → 0.5 이상이면 채택. 가져올 것은 예측 근접도 + 밝기 점수와 임계 미달 → 「없음」. 화면의 0.1 % 이상이 변하면 프레임을 버려 움직이는 공 때문에 버려질 것 (추정). `yaml.load` (Loader 없음). GPL-3.0
- **bradmontgomery**: HSV 채널별 임계 → AND → 최대 윤곽 → 모멘트 중심 `int()`. 「색 임계만」 기준선 (§4-1) 용. MIT. 포화된 점 중심은 채도 0 이라 마스크가 고리 모양이 될 것 (추정)
- **ADVRHumanoids**: 전체 화면 YOLOv5 · Faster R-CNN → 박스 → ROS1 3D. 고전 · 신경망을 같은 라벨에서 비교하는 평가 틀 (`benchmark/`) 만 참고. bbox IoU 0.5 mAP 라 점 중심 오차를 재지 못함. 가중치를 `torch.load` (pickle) 로 염. 데이터 <https://zenodo.org/records/15230870>, 모델 <https://zenodo.org/records/10471835>
- **YuxueYang1204**: HLS 감마 → Sobel ∩ HSV → 원 판정 → 후보마다 ResNet50 + sklearn. 무겁고 박스만 냄

## 5. 추천 조합 (재검토 후, `06` 3 절 순서에 대응, 에이전트 추천)

| 역할 | 방법 | 출처 |
|---|---|---|
| 루프 구조 · 기준선 | 표적 칼만 예측 − 관측 레이저 점 오차 피드백 (= P 센터링) | fvilmos 구조, 직접 구현 |
| 후보 영역 | 레이저 명령 + 레이저 맵 + 측정 지연으로 예측한 위치, 에피폴라선 주변 ROI | `06` 원안 |
| 점 검출 1 차 | 예측 ROI 안에서 밝기 포화 / 국소 대비 (white top-hat, 임계 = 평균 + k·σ). 색상 조건 대신 | fvilmos · tluca04 (밝기 기준) + Longhodac top-hat 아이디어 |
| 공 위 / 판 위 | 표적 검출이 아는 공 원으로 안팎 임계를 따로 둠 | 이 프로젝트 고유 |
| 서브픽셀 | 밝기 가중 중심이 기본. 포화가 없을 때 배경을 뺀 로그-가우시안 맞춤을 비교군으로 | `06` 원안 + Wan 2018 |
| 선택 · 「없음」 | 예측 근접도 점수 또는 칼만 게이팅. 임계 미달이면 「없음」 (최댓값 강제 채택 안 함) | sanette 아이디어 |
| 점 검출 2 차 | ON/OFF 변조 차분 (14 개 중 아무도 안 씀. 레이저를 직접 켜고 끄는 우리만 가능) | `06` 원안 |
| 서보 처리 · 측정 | 최신 프레임 + 시각, 이동 후 안정 대기, 같은 방향 접근, 데드존 히스테리시스 | tluca04 (MIT) |
| 캘리브레이션 | 격자 이동 → 안정 대기 → 최신 프레임에서 점 검출 → 쌍 수집 → 2 차 다항식 | dheeraj283 절차 + `07` 2 절 |
| 기준선 (검출) | HSV 임계 + 최대 윤곽 | bradmontgomery (MIT) |
| 버릴 것 | 전체 화면 다중 스케일 · 신경망 검출 (위치를 아니까 불필요), 레이저를 켠 채 하는 탐색 | Longhodac · ADVR · tluca04 |

## 6. 다음 계획 후보 (승인 전)

합성 영상 벤치 (하드웨어 없음):
- 목표: 위 조합 · 기준선 · 변형을 같은 합성 입력으로 비교해 카메라 도착 전에 방법을 좁힘
- 단계: ① 합성 프레임 생성기 (어두운 판 · 흰 공 위에 중심을 아는 점, 포화 유무 · 잡음 · seed) ② 방법 4 개 (HSV 기준선 / top-hat + 가중 중심 / top-hat + 가우시안 맞춤 / 선택 로직) ③ 오린에서 중심 오차 RMS [px] · 검출률 · 점 없는 프레임 오검출률 · ROI 당 ms
- 검증: 양성 대조 (큰 오프셋 → 오차 증가, 점 없음 → 「없음」), seed 를 바꾼 복제 (§4-6), `logs/experiments/` 사전등재
- 범위 밖: 실제 카메라 · 레이저 튜닝. 합성 결과는 방법 선택 근거일 뿐 보고서 수치로 쓰지 않음

## 7. 개정 기록

| 판 | 시각 | 내용 |
|---|---|---|
| r0 | 2026-11-21 (`e139765`) | 1 차 조사 7 개 (검출기 중심) |
| r1 | 2026-11-21 03:49 착수 | 학생 요청 「레이저만 따라가는 환경인데 … 다시 검토」 에 따라 환경 분류 (2 절) 추가, 저장소 8 개 추가 (코드 6 · README 만 1 (darrturner5) · 구현 없어 제외 1 (Nassif101)), A 그룹 3 개 상세 (4.1~4.3), 추천 조합 갱신 (5 절). Longhodac 을 「설계 참고 1 순위」 에서 「부품 두 개만 참고」 로 내림. **정정**: r0 의 fvilmos 「HSV」 는 오기이며 코드는 `COLOR_BGR2YCR_CB` 로 변환한 뒤 Y = 255 를 봄 (`utils.py` 314 행, 재검토 때 다시 확인) |
