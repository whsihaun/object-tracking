# cad

| 파일 | 내용 | 실행 |
|---|---|---|
| `rig_sketch_v3.py` | 리그 배치 스케치 v3 — 등각 · 측면 · 평면 · 카메라 시점 · 표적기 정면 (⑤-a) · 옆 단면 적층 (⑤-b) → `images/rig_sketch_v3.png`. 도달 영역 · 막대 길이 검사 (assert) 포함 | `python3 docs/design/cad/rig_sketch_v3.py` |
| `mover_horn_compare.py` | 팔꿈치 혼 A (일직선) vs B (90° 꺾음) 도달 영역 · 궤적 · 관절각 비교 → `images/mover_horn_compare.png` (약 1 분) | `python3 docs/design/cad/mover_horn_compare.py` |
| `circuit_full.py` | 사는 부품 없는 안 (arm = 레이저용 YwRobot 버튼 · 레이저 = 2N2222 + PCA9685 #1 ch15) 의 전체 배선도, 쪽마다 한 장 → `images/circuit_full_jetson.png` · `images/circuit_full_mover.png`. 연결선 목록 = 넷리스트로 핀 · 전원 · GND · 레벨 시프터 · 베이스 전류 · LED 전류 검사 + `docs/parts-list.md` 행 대조 + 양성 대조 11 개 (2026-12-01) | `python3 docs/design/cad/circuit_full.py` |
| `circuit_breadboard.py` | `circuit_full.py` 회로의 빵판 조립도 (구멍 단위), 쪽마다 한 장 → `images/breadboard_jetson.png` · `images/breadboard_mover.png`. 점퍼선 표 · 부품 자리 표 · 조립 순서 · 전원 넣기 전 확인 · 가정 포함. v2 = 학생 사진 (`images/breadboard_parts_photo.jpg`: 400 구멍 빵판 · MB102 YwRobot · T-Cobbler Plus V2.2 · 무지개 리본) 기준, 세운 빵판 (1 번 줄 위). 빵판 배치를 넷리스트로 다시 세워 circuit_full 단자 쌍 전부 (젯슨 1830 · 표적기 595) 의 「같은 넷인가」 를 대조 + 저항 띠 해독 + T형 실크 40 개 ↔ PI_HEADER + 한 구멍 한 다리 · YwRobot (1~13 줄 · 레일 1~15 줄) · T형 몸체 밑 금지 + J2 줄 h 열이어도 통과 + 양성 대조 16 개 (2026-12-09) | `python3 docs/design/cad/circuit_breadboard.py` |
| `diagrams.py` | 소프트웨어 구조도 · 배선도 v2 → `images/system_architecture.png`, `images/wiring.png` | `python3 docs/design/cad/diagrams.py` |
| `arm_cad.py` | 2링크 표적기 팔 CAD v1 (CadQuery) → 도면 PNG + STEP/STL. **참고용** — 실제는 막대 팔 (CAD 없음), MG90S 근사 치수 `SV_*` 를 v3 가 같이 씀 | `uv run --python 3.11 --with cadquery --with matplotlib python arm_cad.py` |
| `bracket` · `link1` · `link2` · `ball_mount` `.step/.stl` | CAD v1 팔 부품 (4mm 기준, MG90S 치수 근사). 프린팅 · 판재 가공은 하지 않음 | — |

- v3 · 비교 · 배선 스크립트는 결과를 `../images/` 에 바로 쓴다. matplotlib · numpy 만 필요 (오린 기본 python3 로 실행 확인, 2026-11-07).
- 한글 폰트는 AppleGothic → NanumGothic → Noto Sans CJK 순으로 설치된 것을 고른다 (`arm_cad.py` 는 아직 AppleGothic 고정).
- 치수 가정값은 각 스크립트 맨 위 변수에 모여 있다. v2 스크립트는 `../archive/superseded/`.
