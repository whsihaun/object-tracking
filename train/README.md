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
rsync -av sihaun-jetson@sihaun-jetson:object-tracking/logs/runs/'*cam*-orin.csv' data/
```
표적기 seed 궤적 (`mover/target_mover.py`) 과 손으로 움직인 공 녹화를 섞으면 좋음. 서보 · 레이저 없이 `tools/vision_run.py` 만으로 모을 수 있음.

## 학습 → 평가 → 젯슨으로
```bash
python -m train.train --logs 'data/*.csv' --out models/pred.npz          # val 은 run 파일 단위
python -m train.evaluate --logs 'data/<val run>.csv' --model models/pred.npz --h-ms 20 50 80 120
scp models/pred.npz sihaun-jetson@sihaun-jetson:object-tracking/models/
```
`train.train` 은 내보낸 numpy 추론과 torch 출력을 비교해 최대 차가 1e-4 를 넘으면 exit 1.
젯슨 실행: `tools/track_run.py --mode learned --model models/pred.npz ...`

## 스트리밍 GRU (`--kind stream`, rand_sweep 비교 — `logs/experiments/2026-12-14-rand-sweep.md`)
프레임마다 GRU 1 스텝, 은닉 상태를 트랙 시작부터 이어 감 (`src/track/predictor.StreamGRUModel`, numpy float32).
젯슨 측정 (탐색): 은닉 1024 → 프레임당 0.43 / 0.55 ms (중앙 / p99), 출력층 0.13 / 0.18 ms.
학습은 잘린 BPTT: 트랙 구간을 `--piece` 프레임 조각으로 자르고 (epoch 마다 무작위 시작점), 조각마다 0 은닉에서
`--chunk` 프레임씩 진행, 손실은 조각의 `--warmup` 번째 프레임부터 셈. 검증은 구간 전체를 0 은닉에서 돌림 (실행 때와 같음).
내보낸 numpy float32 스텝과 torch 의 차가 긴 검증 구간에서 1e-3 공 지름 (0.04 mm) 을 넘으면 exit 1.

녹화 19 런 (학습 16 · 검증 3, 무효 1526-s2 · 1532-s4 는 뺌) 으로 은닉 256 · 512 · 1024 를 학습:
```bash
git pull                                                   # 코드와 녹화 로그 (logs/runs/2026-12-14-*-rec-rs-*)
L=logs/runs/2026-12-14
LOGS=$(echo $L-{1524-rec-rs-s1,1633-rec-rs-s2,1529-rec-rs-s3,1636-rec-rs-s4,1534-rec-rs-s5,1537-rec-rs-s6,1540-rec-rs-s7,1542-rec-rs-s8,1545-rec-rs-s9,1548-rec-rs-s10,1609-rec-rs-s11,1612-rec-rs-s12,1615-rec-rs-s13,1617-rec-rs-s14,1620-rec-rs-s15,1623-rec-rs-s16,1625-rec-rs-s101,1628-rec-rs-s102,1630-rec-rs-s103}-orin.csv)
ls $LOGS | wc -l                                           # 19 이어야 함
for H in 256 512 1024; do
  python -m train.train --kind stream --hidden $H --logs $LOGS --val-runs rs-s101- rs-s102- rs-s103- \
      --out models/pred_rs_h$H.npz 2>&1 | tee models/pred_rs_h$H.log
done
scp models/pred_rs_h*.npz models/pred_rs_h*.log sihaun-jetson@sihaun-jetson:object-tracking/models/
```
기본값: epoch 100 · 조각 32 개씩 · lr 1e-3 (AdamW, weight decay 1e-4, cosine) · `--piece 2048` · `--chunk 128` ·
`--warmup 60` (1 s) · 출력층 폭 32 · dropout 0.1 · 입력 ±6 σ 에서 자름 · dt · hit 의 척도 하한 0.004 s · 0.5 (에이전트 가정).
줄마다 바로 터미널에 나옴 (`| tee` 로 보내도): 로그 읽기 → epoch 마다 `epoch k/100 … 남은 시간` → 검증 RMS →
numpy 대조 → 마지막 줄 `result: OK` 또는 `result: FAILED`. 각 로그 끝의 `val RMS [px]` 줄 (hold · CA · learned) 과
`numpy float32 vs torch` 줄을 확인.

학습 없이 내보낸 파일만 다시 검사 (`--check`, torch 필요, 학습 때와 같은 `$LOGS` 를 같은 순서로):
```bash
python -m train.train --check models/pred_rs_h1024.npz --logs $LOGS     # 검증 RMS 가 meta 와 같고 numpy 대조 통과면 result: OK
```

오프라인 비교 (젯슨, 같은 녹화를 실행 코드 `Predictor` 로 재생, 시간 측정 포함):
```bash
.venv/bin/python -m train.evaluate --logs logs/runs/2026-12-14-16{25,28,30}-rec-rs-s10?-orin.csv \
    --model old=models/pred.npz h256=models/pred_rs_h256.npz h512=models/pred_rs_h512.npz h1024=models/pred_rs_h1024.npz \
    --h-ms 60 77 100 --json logs/experiments/rs-offline.json
```
torch 가 있는 Python 에서 `tests/test_train_stream.py` 가 합성 로그로 두 종류 (window · stream) 학습을 끝까지 돌려 봄 (torch 없으면 SKIP).
