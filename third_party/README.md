# third_party — 젯슨 코드의 base (외부 저장소 원본)

- **결정**: base = MikeBertin/aegis (원본 전체) + RichardPu/jetson-rlgl (카메라 코드 출처, 코드만) — 학생 · 2026-12-01 세션 (질문 창 선택, 시각은 그 세션 회의록)
- **근거** (에이전트 조사, 2026-12-01): 약 50 개 선별 · 12 개 정독, 코드 실행 안 함. 「고정 카메라가 공 + 자기 레이저 점을 봄」 구조를 통째로 갖춘 MIT 저장소는 없음.
  aegis 는 조사한 MIT 저장소 중 오린 나노 + PCA9685 에서 하드웨어 추상 + 가짜 드라이버 · 칼만 · PID · 안전 상태기계 · 시험 구조를 함께 갖춘 유일한 것 (레이저 점 검출 조사는 `docs/design/15_laser_spot_detection_candidates.md`)

## 규칙
1. **이 폴더 안의 파일은 고치지 않음.** 받은 그대로 둬서 「무엇을 가져와 어떻게 바꿨는지」 를 diff 로 보임
2. 고쳐 쓰는 코드는 `src/` 에 사본으로 두고, 파일 머리에 출처 (저장소 · 커밋 · 원본 경로 · 저작권자 · MIT) 를 적음
3. 바뀌지 않은 모듈을 그대로 쓸 때도 이 폴더를 직접 import 하지 않고 `src/` 에 사본을 둠 (경로 · 의존성이 원본 저장소 구조에 묶이지 않게)
4. **오린에서 이 폴더의 `requirements.txt` · `setup.sh` 를 실행하지 않음** — aegis 는 `opencv-python` · `ultralytics` 를, rlgl `setup.sh` 는 시스템 패키지를 설치함 (`AGENTS.md` §8: 오린에 `pip install opencv-python` 금지)
5. 이 폴더의 시험 (aegis `tests/`, rlgl `hardware_tests/`) 은 우리 시험이 아니며 돌리지 않음. rlgl `hardware_tests/` 는 서보 · 레이저를 구동하는 GUI 라 특히 실행 금지 (§3-1)

## 들여온 것

| 폴더 | 원본 | 커밋 (커밋 시각 UTC) | 라이선스 | 들여온 범위 |
|---|---|---|---|---|
| `aegis/` | <https://github.com/MikeBertin/aegis> | `aac9e3a99bd328ce25c7738314b41a8a704000a4` (2026-09-27 20:09) | MIT, Copyright (c) 2026 Mike Bertin (`aegis/LICENSE`) | 전체 97 파일, 4.9 MB (그림 · GIF 약 4 MB 포함) |
| `jetson-rlgl/` | <https://github.com/RichardPu/jetson-rlgl> | `10896d81571a062bcdc594e167c5afe59253721b` (2026-05-05 01:30) | 코드는 MIT, Copyright (c) 2026 Richard Pu (`jetson-rlgl/LICENSE`, 모델 · 폰트 · 3D 파일은 MIT 범위 밖이라고 명시) | 비바이너리 17 파일, 435 KB |

**jetson-rlgl 에서 뺀 것** (24 파일, 약 91 MB): `yolov8n-pose.pt` · `yolov8s-pose.pt` · `yolov8n-pose.engine` · `yolov8s-pose.engine` (AGPL-3.0, Ultralytics) ·
`3D_files/*.stl` · `*.3mf` (CC BY-NC-SA 4.0) · `assets/fonts/*.ttf` (SIL OFL 1.1, 라이선스 글 `OFL.txt` 는 들여옴) · `assets/sounds/*.mp3` · `*.wav`.
제외 확장자: `.pt .engine .stl .3mf .mp3 .wav .ttf`

**받은 방법 · 확인** (2026-12-01 20:33): `gh api repos/<저장소>/tarball/<커밋>` 을 새 빈 폴더에 풀어 복사함 (코드 실행 안 함).
GitHub 트리 API 와 파일마다 경로 · 크기 대조 — aegis 97 파일 (194 필드) · rlgl 17 파일 (34 필드) 불일치 0, git blob SHA-1 도 114 개 모두 일치.
양성 대조: 임시 사본의 한 파일에 한 줄을 더하면 크기 불일치 1, `LICENSE` 를 지우면 누락 1 로 잡힘.

## 무엇을 어디에 쓰나

| 원본 | 우리 쪽 | 상태 |
|---|---|---|
| `aegis/src/aegis/hardware/base.py` · `mock.py` | `src/actuators.py` (서보 · 레이저 출력 인터페이스 + 가짜) | 0 단계 |
| `aegis/src/aegis/safety_fsm.py` (설정 · 사유 · 감사 로그 · 래치 패턴) | `src/safety.py` `allow_laser()` | 0 단계 |
| `jetson-rlgl/hardware.py` `Camera` · `_gstreamer_pipeline` | `src/camera.py` | 0 단계 (실제 카메라는 카메라 단계) |
| `aegis/src/aegis/hardware/pca9685.py` | PCA9685 실제 드라이버 | D3 (라이브러리) 결정 뒤 |
| `aegis/src/aegis/kalman.py` · `controller.py` | 칼만 · PI 제어 | 4 · 5 단계 |
| 그 밖 (YOLO · CNN · 스테레오 · 탄도 · 너프 · 게임 · UI) | 쓰지 않음 | — |

## 원본과 우리 구조가 다른 점 (가져올 때 주의)
- aegis 는 **카메라가 짐벌 위**에 있다고 가정함 (조준 오차 = 화면 중심 기준, `tracking.py` 의 화각 선형 변환). 우리는 카메라 고정 + 레이저 점 관측이라 이 부분은 쓰지 않음
- aegis 는 프레임마다 도는 단일 루프 (`pipeline.py`) · `time.time()` 시각. 우리는 캡처 스레드 + 100 Hz 제어 스레드 · `time.monotonic` (`docs/design/images/system_architecture.png`)
- rlgl `Camera` 는 GStreamer 가 안 열리면 V4L2 · 기본 카메라로 몰래 바꾸고, 노출 · 화이트밸런스를 잠그지 않음 → 우리 사본에서 고침 (§4-4)
