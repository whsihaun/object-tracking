# SETUP_ORIN.md — Jetson Orin Nano 환경 설정

## 1. JetPack 버전

- **JetPack 6.2.2 (Jetson Linux 36.5, Ubuntu 22.04)** 사용
  - 이유: 튜토리얼·예제·사전 빌드 휠 대부분이 JetPack 6 기준, 문제 해결 자료가 많음
  - JetPack 7.2.x도 오린 나노를 지원하지만 최근 지원이라 자료가 적음 → 이번 프로젝트에선 비권장
- 설치: JetPack 6.2.1 SD 카드 이미지를 Balena Etcher로 굽기 → 부팅 후 APT로 6.2.2 업그레이드
- 공장 펌웨어가 오래돼 부팅이 안 되면(검은 화면, UEFI 셸) NVIDIA 시작 가이드의 펌웨어 업데이트 경로 먼저

## 2. 성능 고정 (지연 예측 정확도를 위해 필수)

```bash
sudo nvpmodel -m <MAXN_SUPER 모드 번호>   # nvpmodel -q 로 모드 목록 확인
sudo jetson_clocks                         # 클럭 고정
```

- 클럭이 오르내리면 처리 시간이 흔들려 지연 보상이 부정확해진다
- 모니터링: `jtop` (`sudo pip3 install jetson-stats`)

## 3. 설치하지 않는 것

- DeepStream, GXF, Holoscan: 이 프로젝트 규모에 불필요. 필요해지면 나중에 apt로 추가

## 4. 필요한 패키지

JetPack 기본(CUDA, cuDNN, TensorRT, VPI, 멀티미디어 API, GStreamer 지원 OpenCV) + 아래:

```bash
sudo apt install -y python3-pip i2c-tools
pip3 install Jetson.GPIO                      # 보통 기본 설치됨
pip3 install adafruit-blinka adafruit-circuitpython-pca9685 adafruit-circuitpython-servokit
pip3 install filterpy ruckig OneEuroFilter pyserial
sudo usermod -aG i2c,gpio,dialout $USER       # 재로그인 필요
```

- 딥러닝(YOLO, MediaPipe 등)은 필요해질 때 JetPack 6.x용 PyTorch/TensorRT 휠로 추가
- Jetson.GPIO 사용 시 그룹/udev 규칙은 Jetson.GPIO 문서 절차를 따른다

## 5. I2C (PCA9685)

```bash
i2cdetect -l                 # 버스 목록
sudo i2cdetect -y -r 7       # 40핀 3·5번 = 버스 7, PCA9685는 0x40
```

```python
import board, busio
from adafruit_pca9685 import PCA9685
i2c = busio.I2C(board.SCL, board.SDA)
pca = PCA9685(i2c); pca.frequency = 50
```

## 6. UART (버스 서보일 경우)

```bash
ls /dev/ttyTHS*              # 40핀 8·10번 = /dev/ttyTHS1
```
- 시리얼 콘솔이 해당 포트를 쓰고 있으면 비활성화 필요 여부 확인
- 버스 서보 반이중 변환 필요 (`HARDWARE.md` 4절)

## 7. 카메라 (IMX219, CSI)

- 22핀 케이블, 전원 끈 상태에서 연결
- 확인: `nvgstcapture-1.0` 또는 아래 파이프라인
- 자동 노출/화이트밸런스를 잠가 HSV 검출이 흔들리지 않게 한다

```python
gst = ("nvarguscamerasrc sensor-id=0 "
       "exposuretimerange='2000000 2000000' gainrange='1 4' aelock=true awblock=true ! "
       "video/x-raw(memory:NVMM), width=1280, height=720, framerate=60/1, format=NV12 ! "
       "nvvidconv ! video/x-raw, format=BGRx ! videoconvert ! video/x-raw, format=BGR ! "
       "appsink drop=true max-buffers=1 sync=false")
cap = cv2.VideoCapture(gst, cv2.CAP_GSTREAMER)
```

- `drop=true max-buffers=1`: 버퍼링으로 생기는 지연 제거 (항상 최신 프레임)
- 노출 시간 단위는 ns. 짧을수록 모션 블러 감소, 레이저 점 대비 증가
- 지원 센서 모드(해상도/fps)는 `nvarguscamerasrc`가 시작할 때 로그로 출력됨
- Picamera2는 젯슨에서 동작하지 않음

## 8. 동작 확인 체크리스트

- [ ] JetPack 6.2.2 부팅, `cat /etc/nv_tegra_release`
- [ ] MAXN SUPER + `jetson_clocks`
- [ ] 카메라 영상 출력, 목표 fps 유지
- [ ] `i2cdetect`에서 PCA9685 0x40
- [ ] 서보 4개 동시 구동 시 오린 리셋 없음
- [ ] GPIO로 레이저 ON/OFF
- [ ] (버스 서보) `/dev/ttyTHS1` 또는 `/dev/ttyUSB0`로 서보 응답
