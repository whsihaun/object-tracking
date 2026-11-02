# 05. Jetson 환경 설정과 개발 흐름

## 1. JetPack 6.2.2 설치

- JetPack 6.2.2 (Jetson Linux 36.5, Ubuntu 22.04, Python 3.10). 실제 오린은 apt 업그레이드로 **6.2.3 (R36.5.2)** 이 설치됨 (2026-11-02 확인). 6.2.x 같은 계열이라 이 문서 내용은 그대로 적용. JetPack 7.x도 오린 나노를 지원하지만 자료가 적어 비권장.
- 오린 나노 개발자 키트는 **SDK Manager 없이** 된다: JetPack 6.2.1 SD 카드 이미지를 Balena Etcher(맥·윈도우 가능)로 굽기 → 부팅 → APT로 6.2.2 업그레이드.
- 공장 펌웨어가 오래돼 검은 화면·UEFI 셸이면 NVIDIA 시작 가이드의 펌웨어 업데이트 경로를 먼저 따른다.
- 참고 (2026-10-08 확인): SDK Manager 호스트는 Ubuntu(x86_64·arm64)와 Windows 10/11(x86_64)만 지원하고 macOS는 없다. WSL2 + usbipd로 플래싱하는 공식 절차가 있으며, WSL 안에서 SDK Manager를 돌리는 방식은 JetPack 7.1부터 막혔지만 6.x는 해당 없음.
- 크로스 컴파일(WSL2 Ubuntu에서 aarch64용 C++/CUDA)은 가능하지만 이 프로젝트는 Python이라 불필요. TensorRT 엔진은 반드시 오린에서 만든다 (GPU·TensorRT 버전에 묶임).

## 2. 성능 고정 (지연 예측 정확도에 필수) — 마스터가 직접 실행

```bash
sudo nvpmodel -q                       # 모드 목록
sudo nvpmodel -m <MAXN_SUPER 모드 번호>
sudo jetson_clocks                     # 클럭 고정 (재부팅 후 다시 실행)
sudo pip3 install jetson-stats         # jtop 모니터링
```

클럭이 오르내리면 처리 시간이 흔들려 지연 보상이 부정확해진다. 런마다 실제 모드·클럭을 로그 머리에 남긴다.

## 3. 패키지

JetPack 기본(CUDA, cuDNN, TensorRT, VPI, 멀티미디어 API, GStreamer 지원 OpenCV) + 아래:

```bash
sudo apt install -y python3-pip i2c-tools
pip3 install Jetson.GPIO adafruit-blinka adafruit-circuitpython-pca9685 adafruit-circuitpython-servokit
pip3 install filterpy ruckig OneEuroFilter pyserial
sudo usermod -aG i2c,gpio,dialout,video $USER   # 재로그인 필요
```

- **오린에 `pip install opencv-python` 금지**: JetPack의 GStreamer 지원 OpenCV를 덮어써 CSI 카메라 파이프라인이 깨진다. 노트북용과 오린용 의존성 파일을 나눈다.
- venv를 쓰면 `python3 -m venv --system-site-packages .venv` (시스템 OpenCV를 같이 쓰기 위해).
- DeepStream·GXF·Holoscan은 설치하지 않는다. 딥러닝(YOLO26n 등)은 필요해질 때 JetPack 6.x용 휠로 추가. Ultralytics 문서는 JetPack 6에서 TensorRT 10.x 런타임 유지를 권한다.
- Jetson.GPIO 그룹·udev 규칙은 Jetson.GPIO 문서 절차를 따른다.

## 4. I2C (PCA9685)

```bash
i2cdetect -l
sudo i2cdetect -y -r 7       # 40핀 3·5번 = 버스 7, PCA9685는 0x40
```

```python
import board, busio
from adafruit_pca9685 import PCA9685
i2c = busio.I2C(board.SCL, board.SDA)
pca = PCA9685(i2c); pca.frequency = 50
```

## 5. 카메라 (IMX219)

- 22핀 케이블, 전원 끈 상태에서 연결. 확인: `nvgstcapture-1.0` 또는 아래 파이프라인.
- 자동 노출·화이트밸런스 잠금. 지원 센서 모드는 `nvarguscamerasrc` 시작 로그로 확인 (1280×720@60은 확인 필요).

```python
gst = ("nvarguscamerasrc sensor-id=0 "
       "exposuretimerange='2000000 2000000' gainrange='1 4' aelock=true awblock=true ! "
       "video/x-raw(memory:NVMM), width=1280, height=720, framerate=60/1, format=NV12 ! "
       "nvvidconv ! video/x-raw, format=BGRx ! videoconvert ! video/x-raw, format=BGR ! "
       "appsink drop=true max-buffers=1 sync=false")
cap = cv2.VideoCapture(gst, cv2.CAP_GSTREAMER)
```

- `drop=true max-buffers=1`: 버퍼 지연 제거 (항상 최신 프레임). 노출 시간 단위는 ns. Picamera2는 젯슨에서 동작하지 않음.

## 6. 개발 흐름

- **구성 A (기본)**: 노트북에서 편집 → git push → 오린에서 git pull → SSH로 실행. 노트북 Python도 3.10으로 맞춘다 (예: uv로 3.10 가상환경).
- **구성 B (선택)**: 오린에 Claude Code를 설치해 오린에서 직접 작업. Claude Code 요구사항은 Ubuntu 20.04+, ARM64, RAM 4GB+ (2026-10-08 확인) → 오린 나노 설치 가능, 4GB 모델은 최소 사양이라 영상 처리와 동시 실행 시 빠듯함.
  - 명령 실행마다 묻는 기본 승인 모드 유지, 자동 승인 금지. 서보·레이저 구동 명령은 마스터가 실행.
  - 측정 런 중에는 에이전트 작업을 쉬게 한다 (CPU를 나눠 써서 제어 주기가 흔들릴 수 있음, 추정).
  - 대화 기록은 오린에만 남는다. 노트북 세션과 이어 주는 것은 `handoff.md` 와 git뿐.
- **구성 C (비권장)**: 에디터 원격 SSH 확장으로 에이전트까지 원격 연결. 메모리 사용과 연결 끊김 문제. 에이전트 없이 SSH로 파일만 고치는 것은 문제없음.
- 하드웨어 없이 개발: `camera.py`, `actuators.py` 에 실제/가짜 백엔드를 두고 노트북에서는 녹화 영상·합성 표적으로 돌린다. Jetson.GPIO·PCA9685 라이브러리는 오린에서만 import.
- git에 올리는 것: 코드, 설정 기본값, 문서, 오린에서 측정한 캘리브레이션 결과(오린에서 커밋). 올리지 않는 것: 원시 로그 CSV·녹화 영상(필요 시 rsync), 장비 IP·비밀번호·토큰.
- 기기를 옮기기 전에 반드시 push.

## 7. 끄는 법

```bash
sudo poweroff        # SSH가 바로 끊겨도 종료는 진행됨
```

- 10~20초 뒤 팬이 멈추고 ping 응답이 없으면 어댑터를 뺀다.
- 그냥 뽑으면 보드 고장보다 SD 카드 파일 시스템 손상이 위험. `apt upgrade`·펌웨어 업데이트 중에는 절대 뽑지 않는다. 완전히 멈춰 SSH도 안 되면 뽑아도 되고, 다음 부팅 때 검사가 돈다.
- 서보 전원(9V)은 비상시 언제든 뽑아도 된다.

## 8. 동작 확인 체크리스트

- [ ] JetPack 6.2.2 부팅, `cat /etc/nv_tegra_release`
- [ ] MAXN SUPER + `jetson_clocks`
- [ ] 카메라 영상 출력, 목표 fps 유지
- [ ] `i2cdetect` 에서 PCA9685 0x40
- [ ] 서보 동시 구동 시 오린 리셋 없음 (마스터 입회)
- [ ] GPIO로 LED(레이저 대신) ON/OFF
- [ ] arm 스위치 GPIO 입력 읽힘
