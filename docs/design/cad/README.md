# cad

| 파일 | 내용 | 실행 |
|---|---|---|
| `rig_sketch_v2.py` | 리그 배치 4면 스케치 (`images/rig_sketch_v2.png`) | `uv run --with matplotlib python rig_sketch_v2.py` |
| `diagrams.py` | 소프트웨어 구조도·배선도 | `uv run --with matplotlib python diagrams.py` |
| `arm_cad.py` | 2링크 표적기 팔 CAD (CadQuery) → 도면 PNG + STEP/STL | `uv run --python 3.11 --with cadquery --with matplotlib python arm_cad.py` |
| `bracket` · `link1` · `link2` · `ball_mount` `.step/.stl` | 팔 부품 (4mm 기준, MG90S 치수 근사) | 3D 프린팅 또는 도면 1:1 출력해 판재 가공 |

- 스크립트는 결과를 자기 폴더에 쓴다. 한글 폰트는 macOS `AppleGothic` 기준이라 리눅스(오린)에서는 `plt.rcParams["font.family"]` 를 설치된 한글 폰트(예: NanumGothic)로 바꾼다.
- 치수 가정값은 각 스크립트 맨 위 변수에 모여 있다.
