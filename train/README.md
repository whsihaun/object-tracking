# train/ — 학습 예측기 (WSL 전용)

설계: `docs/design/17_tracking_execution_plan.md` 6 절. **젯슨에서 학습 · 학습 시험을 돌리지 않음** (CPU 과부하). 젯슨은 `src/track/predictor.GRUModel` (numpy) 로 추론만 함.

## WSL 준비
```bash
git clone <저장소> && cd object-tracking          # src/ 를 import 하므로 저장소 루트에서 실행
python3 -m venv .venv-train && . .venv-train/bin/activate
nvidia-smi                                                                  # GPU: 우상단 CUDA Version 확인
pip install numpy torch --index-url https://download.pytorch.org/whl/cu128 # GPU (CUDA ≥ 12.8). GPU 없으면 .../whl/cpu
python -c "import torch; print(torch.cuda.is_available(), torch.cuda.get_device_capability(0), torch.cuda.get_arch_list())"
```
마지막 줄은 True 여야 하고, 장치의 `(major, minor)` 가 아키 목록에 `sm_<major><minor>` 로 있어야 함.
RTX 50 계열 (Blackwell, sm_120) 은 cu128 이상 빌드만 지원함 — cu124 빌드는 `is_available()` 가 True 인데도
첫 GPU 연산에서 `no kernel image is available` 로 죽음 (2026-12-12 RTX 5070 Ti 에서 겪음).
`--device auto` (기본) 는 torch 가 GPU 에서 돌 수 있으면 (아키 포함) GPU 로, 아니면 이유를 출력하고 CPU 로 학습함.
`--device cuda` 는 그 경우 exit 1.
학습이 끝나면 모델을 CPU 로 옮겨 val RMS · 내보내기 · numpy 대조를 하므로 결과 파일은 장치와 무관함.
쓴 장치 · 학습 시간은 모델 meta (`device`, `device_name`, `train_s`) 에 남음.

## 데이터
젯슨 카메라 로그 (`frame_ts, u_px, v_px, detected, diameter_px` 가 있는 CSV) 를 `data/` 에 복사:
```bash
rsync -av sihaun-jetson:object-tracking/logs/runs/'*cam*-orin.csv' data/
```
표적기 seed 궤적 (`mover/target_mover.py`) 과 손으로 움직인 공 녹화를 섞으면 좋음. 서보 · 레이저 없이 `tools/vision_run.py` 만으로 모을 수 있음.

## 학습 → 평가 → 젯슨으로
```bash
python -m train.train --logs 'data/*.csv' --out models/pred.npz          # val 은 run 파일 단위
python -m train.evaluate --logs 'data/<val run>.csv' --model models/pred.npz --h-ms 20 50 80 120
scp models/pred.npz sihaun-jetson:object-tracking/models/
```
`train.train` 은 내보낸 numpy 추론과 torch 출력을 비교해 최대 차가 1e-4 를 넘으면 exit 1.
젯슨 실행: `tools/track_run.py --mode learned --model models/pred.npz ...`
