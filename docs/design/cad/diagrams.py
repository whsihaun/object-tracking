"""System architecture and wiring diagrams for the handoff package.

Run: uv run --with matplotlib python hardware/diagrams.py
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

plt.rcParams["font.family"] = "AppleGothic"
plt.rcParams["axes.unicode_minus"] = False
OUT = Path(__file__).parent


def block(ax, x, y, w, h, title, body="", fc="#eef3ff", ec="#2f6fdf"):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.15",
                                fc=fc, ec=ec, lw=1.4))
    ax.text(x + w / 2, y + h - 0.28, title, ha="center", va="top", fontsize=11, fontweight="bold")
    if body:
        ax.text(x + w / 2, y + h - 0.75, body, ha="center", va="top", fontsize=8.5, linespacing=1.4)


def arrow(ax, p0, p1, text="", color="k", ls="-", off=(0, 0.15), fs=8):
    ax.annotate("", xy=p1, xytext=p0,
                arrowprops=dict(arrowstyle="-|>", color=color, lw=1.3, ls=ls, shrinkA=2, shrinkB=2))
    if text:
        ax.text((p0[0] + p1[0]) / 2 + off[0], (p0[1] + p1[1]) / 2 + off[1], text,
                ha="center", va="bottom", fontsize=fs, color=color)


# ---------------- system architecture ----------------
fig, ax = plt.subplots(figsize=(17, 10))
ax.set_xlim(0, 17); ax.set_ylim(0, 10); ax.axis("off")
ax.set_title("소프트웨어 구조 (목표) — 스레드·데이터 흐름", fontsize=15, fontweight="bold")

block(ax, 0.3, 6.6, 3.0, 2.6, "캡처 스레드",
      "nvarguscamerasrc\n1280×720@60 (확인 필요)\n노출·게인 고정, AE/AWB 잠금\n최신 프레임만 + 타임스탬프")
block(ax, 4.0, 6.6, 3.4, 2.6, "검출",
      "표적: 동적 ROI → 색 + 배경 차분\n→ 외곽 원 맞춤 → 중심·크기\n레이저 점: 예측 위치 주변\ntop-hat / (필요 시) ON·OFF 변조")
block(ax, 8.1, 6.6, 3.0, 2.6, "좌표 변환 (한 모듈)",
      "px → 표적면 mm (호모그래피)\n표적 깊이로 시차 보정\nmm → 레이저 각 (격자 맵)\n과목: src/sensing/calib.py")
block(ax, 11.8, 6.6, 4.9, 2.6, "추정 · 예측",
      "칼만 CA (축별, dt = 타임스탬프 차)\n게이팅, 가림 시 예측만\nAI: CA 외삽 + 소형 GRU 잔차\n→ 지연 L 뒤 위치", fc="#fff4e6", ec="#e07a2f")

block(ax, 8.1, 2.9, 8.6, 2.9, "제어 스레드 — 100Hz 고정 (perf_counter)",
      "목표 = 예측 위치 ((지금 - 촬영 시각) + 측정 지연 L 만큼 앞)\n"
      "피드포워드: 격자 캘리브레이션 맵 → pan/tilt\n"
      "피드백: (표적 중심 - 레이저 점) PI, anti-windup, 점이 보일 때만\n"
      "Ruckig 저크 제한 궤적 (측정 서보 성능의 70~80%)\n"
      "→ PCA9685 ch0·ch1 (50Hz) → MG90S 레이저 팬틸트", fc="#eefaf0", ec="#3a9d5d")

block(ax, 0.3, 2.9, 3.6, 2.9, "안전 감시 (매 주기)",
      "allow_laser(state) 하나로 판단\narm 스위치 · 각도 한계 · 작업 영역\n추적 안정 · 가림 타임아웃\n침입 감지 · 워치독 · 종료 처리\n→ GPIO → 2N2222 → 레이저",
      fc="#fdecec", ec="#d62828")
block(ax, 4.4, 2.9, 3.2, 2.9, "로거 스레드",
      "CSV (큐로 받아 별도 기록)\nt, tick, frame_ts, u_px, v_px,\ndetected, pan_deg, tilt_deg,\nlaser_on, proc_ms + α\n실제 적용 노출·게인 기록", fc="#f4f4f4", ec="#777777")

block(ax, 0.3, 0.2, 7.3, 2.1, "표적기 프로세스 (별도)",
      "시드 고정 궤적 재생 (원·8자·속도 램프·반전)\nPCA9685 ch2(·ch3) → 표적기 서보\n명령 로그는 평가 전용 — 추적 코드는 읽지 않음",
      fc="#f3eefe", ec="#7a5bd6")
ax.text(12.4, 1.2, "분석(오프라인): 로그 무결성 검사 → 지표·비교표\n예측기 비교는 같은 녹화 궤적 재생으로",
        ha="center", fontsize=10, bbox=dict(fc="#fffbe6", ec="#c9a227", boxstyle="round,pad=0.5"))

arrow(ax, (3.3, 7.9), (4.0, 7.9), "프레임+ts")
arrow(ax, (7.4, 7.9), (8.1, 7.9), "px")
arrow(ax, (11.1, 7.9), (11.8, 7.9), "mm")
arrow(ax, (14.2, 6.6), (14.2, 5.8), "추정·예측 상태", off=(1.1, -0.15))
arrow(ax, (9.6, 6.6), (9.6, 5.8), "레이저 점 오차", off=(-1.0, -0.15))
arrow(ax, (8.1, 4.3), (7.6, 4.3), "", color="#777777")
arrow(ax, (8.1, 3.4), (3.9, 3.4), "명령·상태", color="#d62828", off=(0, -0.45))
arrow(ax, (4.0, 7.2), (3.9, 5.8), "침입 감지", color="#d62828", off=(-0.75, 0))
arrow(ax, (7.6, 1.2), (10.2, 1.2), "평가용 로그", color="#7a5bd6", ls="--")
fig.savefig(OUT / "system_architecture.png", dpi=120, bbox_inches="tight")

# ---------------- wiring ----------------
fig, ax = plt.subplots(figsize=(17, 10))
ax.set_xlim(0, 17); ax.set_ylim(0, 10); ax.axis("off")
ax.set_title("배선도 (요약) — 서보 전원과 오린 전원 분리, GND 전부 공통", fontsize=15, fontweight="bold")

block(ax, 0.3, 7.6, 2.6, 1.6, "19V 어댑터", "키트 동봉", fc="#f4f4f4", ec="#777777")
block(ax, 4.0, 4.6, 4.2, 4.6, "Jetson Orin Nano",
      "40핀 (3.3V 로직)\n\n1번 3.3V\n3번 SDA (I2C 버스 7)\n5번 SCL\n6번 GND\nGPIO A (핀 미정) → 레이저\nGPIO B (핀 미정) ← arm 스위치",
      fc="#eefaf0", ec="#3a9d5d")
block(ax, 10.0, 5.6, 3.2, 3.6, "PCA9685 (0x40)",
      "VCC ← 3.3V (로직)\nV+ ← 5V (서보 전원)\nch0 레이저 pan\nch1 레이저 tilt\nch2 표적기 어깨\nch3 표적기 팔꿈치 (선택)")
block(ax, 14.0, 5.6, 2.7, 3.6, "서보", "MG90S × 2 (레이저)\nMG90S × 1~2 (표적기)\n50Hz PWM", fc="#eef3ff", ec="#2f6fdf")
block(ax, 10.0, 1.4, 3.2, 2.6, "9V 어댑터 → 5V 모듈", "서보 4개 기준 3A 이상 권장\n(정격 전류 확인 필요)", fc="#fff4e6", ec="#e07a2f")
block(ax, 4.0, 0.4, 4.2, 3.4, "레이저 스위칭",
      "5V → arm 스위치(회로1) → 레이저(+)\n레이저(-) → 2N2222 컬렉터\n이미터 → GND\nGPIO A → 1kΩ → 베이스\n(1N4148 역전압 보호는 선택)", fc="#fdecec", ec="#d62828")
block(ax, 0.3, 0.4, 3.1, 3.4, "arm 스위치 (2회로 토글)",
      "회로1: 레이저 5V 직렬 차단\n회로2: GPIO B ↔ GND\n(내부 풀업으로 상태 읽기)\n손 닿는 앞쪽에", fc="#ffe9a8", ec="#c9a227")

arrow(ax, (2.9, 8.4), (4.0, 8.4), "배럴잭")
arrow(ax, (8.2, 7.6), (10.0, 7.6), "3.3V · SDA · SCL · GND")
arrow(ax, (13.2, 7.4), (14.0, 7.4), "PWM")
arrow(ax, (11.6, 4.0), (11.6, 5.6), "V+ 5V", off=(0.45, -0.1))
arrow(ax, (10.0, 2.4), (8.2, 2.4), "5V", color="#e07a2f")
arrow(ax, (6.1, 4.6), (6.1, 3.8), "GPIO A", off=(0.5, -0.1), color="#d62828")
arrow(ax, (3.4, 2.0), (4.0, 2.0), "", color="#c9a227")
arrow(ax, (2.2, 3.8), (4.0, 5.2), "GPIO B", color="#c9a227", off=(-0.4, 0.1))
ax.text(13.45, 0.4, "원칙\n• GND는 오린·PCA9685·서보 전원·레이저 모두 공통\n• 서보 전원과 오린 전원 분리 (서보 순간 전류로 오린 리셋 방지)\n"
        "• 서로 다른 전원의 5V끼리 연결 금지\n• GPIO 핀 번호는 Jetson.GPIO 문서에서 출력 가능 핀 확인 후 결정",
        fontsize=9.5, va="bottom", ha="left", bbox=dict(fc="#fffbe6", ec="#c9a227", boxstyle="round,pad=0.5"))
fig.savefig(OUT / "wiring.png", dpi=120, bbox_inches="tight")
print("ok")
