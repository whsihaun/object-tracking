"""System architecture and wiring diagrams.

v2 (2026-11-07): target mover on a separate Raspberry Pi + second PCA9685; one servo
power kill switch; arm-switch pull-up drawn as external.
v2.1 (2026-11-08): Pi model corrected to 3B (micro-USB 5 V 2.5 A supply); wiring unchanged.
Run: python3 docs/design/cad/diagrams.py -> docs/design/images/{system_architecture,wiring}.png
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import FancyBboxPatch

for _fam in ("AppleGothic", "NanumGothic", "Noto Sans CJK KR", "Noto Sans CJK JP"):
    if any(f.name == _fam for f in font_manager.fontManager.ttflist):
        plt.rcParams["font.family"] = _fam
        break
plt.rcParams["axes.unicode_minus"] = False
OUT = Path(__file__).resolve().parent.parent / "images"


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
      "→ PCA9685 #1 ch0·ch1 (50Hz) → MG90S 레이저 팬틸트", fc="#eefaf0", ec="#3a9d5d")

block(ax, 0.3, 2.9, 3.6, 2.9, "안전 감시 (매 주기)",
      "allow_laser(state) 하나로 판단\narm 스위치 · 각도 한계 · 작업 영역\n추적 안정 · 가림 타임아웃\n침입 감지 · 워치독 · 종료 처리\n→ GPIO → 2N2222 → 레이저",
      fc="#fdecec", ec="#d62828")
block(ax, 4.4, 2.9, 3.2, 2.9, "로거 스레드",
      "CSV (큐로 받아 별도 기록)\nt, tick, frame_ts, u_px, v_px,\ndetected, pan_deg, tilt_deg,\nlaser_on, proc_ms + α\n실제 적용 노출·게인 기록", fc="#f4f4f4", ec="#777777")

block(ax, 0.3, 0.2, 7.3, 2.1, "표적기 — Raspberry Pi 3B (별도 보드)",
      "시드 고정 궤적 재생 (원·8자·속도 램프·반전)\nPCA9685 #2 ch0 어깨 · ch1 팔꿈치\n명령 로그는 평가 전용 — 추적 코드는 읽지 않음 (보드가 달라 물리적으로 분리)",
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
fig, ax = plt.subplots(figsize=(20, 11.5))
ax.set_xlim(0, 20); ax.set_ylim(0, 11.5); ax.axis("off")
ax.set_title("배선도 (요약) v2 — Jetson = 카메라 · 레이저, Raspberry Pi = 표적기 · 서보 전원 분리 · GND 공통",
             fontsize=15, fontweight="bold")

block(ax, 0.3, 9.2, 2.6, 1.6, "19V 어댑터", "키트 동봉", fc="#f4f4f4", ec="#777777")
block(ax, 3.5, 4.6, 4.4, 6.2, "Jetson Orin Nano",
      "40핀 (3.3V 로직)\n\n1번 3.3V → PCA9685 #1 VCC\n3번 SDA · 5번 SCL (I2C 버스 7)\n6번 GND\n"
      "GPIO A (핀 미정) → 레이저\nGPIO B (핀 미정) ← arm 스위치\n\nCSI ← IMX219 130°\n(22핀 ↔ 15핀 케이블)",
      fc="#eefaf0", ec="#3a9d5d")
block(ax, 8.8, 7.4, 3.3, 3.4, "PCA9685 #1 (0x40)",
      "Jetson 옆\nVCC ← Jetson 3.3V\nV+ ← 서보 5V\nch0 레이저 pan\nch1 레이저 tilt")
block(ax, 12.7, 8.2, 2.9, 2.6, "레이저 서보", "MG90S × 2\n(팬틸트 키트)\n50Hz PWM", fc="#eef3ff", ec="#1f5fd6")
block(ax, 16.4, 4.6, 3.3, 6.2, "Raspberry Pi 3B",
      "표적기 전용, 배경판 뒤\n40핀 (3.3V 로직)\n\n1번 3.3V → PCA9685 #2 VCC\n3번 SDA (GPIO2)\n5번 SCL (GPIO3)\n(I2C 버스 1)\n6번 GND\n"
      "(선택) GPIO → 330Ω → 동기 LED\n\n전원: micro-USB 5V 2.5A 어댑터\n(서보 전원과 분리)",
      fc="#eefaf0", ec="#3a9d5d")
block(ax, 12.7, 4.0, 3.2, 3.4, "PCA9685 #2 (0x40)",
      "Pi 옆 (판 뒤)\nVCC ← Pi 3.3V\nV+ ← 서보 5V\nch0 표적기 어깨\nch1 표적기 팔꿈치")
block(ax, 16.4, 0.4, 3.3, 3.4, "표적기 서보", "MG90S × 2 (어깨 · 팔꿈치)\n판 앞, 블록 · 판 관통\n구멍 Ø10 으로 서보선", fc="#eef3ff",
      ec="#1f5fd6")
block(ax, 8.8, 4.0, 3.3, 2.8, "서보 전원 차단 스위치",
      "작업자 쪽, 손 닿는 곳\n서보 4 개 전원을\n한 번에 끊음 (§3-3)", fc="#fdecec", ec="#d62828")
block(ax, 8.8, 0.4, 3.3, 3.0, "9V 어댑터 → 5V 모듈", "서보 4 개 기준 3A 이상 권장\n(정격 전류 확인 필요)", fc="#fff4e6",
      ec="#e07a2f")
block(ax, 3.5, 0.4, 4.4, 3.6, "레이저 스위칭",
      "5V → arm 스위치(회로1) → 레이저(+)\n레이저(-) → 2N2222 컬렉터\n이미터 → GND\nGPIO A → 1kΩ → 베이스\n(1N4148 역전압 보호는 선택)",
      fc="#fdecec", ec="#d62828")
block(ax, 0.3, 0.4, 2.9, 3.6, "arm 스위치 (2회로 토글)",
      "회로1: 레이저 5V 직렬 차단\n회로2: GPIO B ↔ GND\n외부 10kΩ 풀업 → 3.3V\n(내부 풀업 미지원 — 회로\n확정 때 재확인)\n손 닿는 앞쪽에",
      fc="#ffe9a8", ec="#c9a227")

arrow(ax, (2.9, 10.0), (3.5, 10.0), "배럴잭")
arrow(ax, (7.9, 9.4), (8.8, 9.4), "I2C 4 가닥")
arrow(ax, (12.1, 9.4), (12.7, 9.4), "PWM")
arrow(ax, (16.4, 5.7), (15.9, 5.7), "I2C 4 가닥", off=(0, 0.15))
arrow(ax, (14.3, 4.0), (16.4, 2.3), "PWM (짧게)", off=(-0.5, 0.0))
arrow(ax, (10.45, 3.4), (10.45, 4.0), "5V", off=(0.35, -0.2), color="#e07a2f")
arrow(ax, (10.45, 6.8), (10.45, 7.4), "V+ 5V", off=(0.55, -0.2), color="#e07a2f")
arrow(ax, (12.1, 5.0), (12.7, 5.0), "V+ 5V · GND\n(약 1 m)", off=(0.0, -0.95), color="#e07a2f")
arrow(ax, (8.8, 1.9), (7.9, 1.9), "5V", color="#e07a2f")
arrow(ax, (5.7, 4.6), (5.7, 4.0), "GPIO A", off=(0.55, -0.15), color="#d62828")
arrow(ax, (3.2, 2.2), (3.5, 2.2), "", color="#c9a227")
arrow(ax, (1.75, 4.0), (3.5, 5.4), "GPIO B", color="#c9a227", off=(-0.5, 0.1))
ax.plot([5.7, 5.7, 18.05, 18.05], [10.8, 11.15, 11.15, 10.8], color="#3a9d5d", lw=1.2, ls="--")
ax.text(11.9, 11.2, "Jetson ↔ Pi: LAN (Wi-Fi · 이더넷) 만 — 실시간 통신 없음", ha="center", va="bottom", fontsize=9.5,
        color="#3a9d5d")
fig.text(0.5, 0.01,
         "원칙  • GND 공통: Jetson · Pi · PCA9685 #1 · #2 · 서보 5V 모듈 · 레이저   • 서로 다른 전원의 5V 끼리 연결 금지, PCA9685 V+ 에 보드 5V 핀 연결 금지\n"
         "• 서보 전원은 Jetson · Pi 전원과 분리 (서보 순간 전류로 보드 리셋 방지)   • 두 PCA9685 는 서로 다른 I2C 버스라 둘 다 0x40   "
         "• GPIO 핀 번호는 출력 가능 핀 확인 후 결정 (회로 확정 단계)",
         ha="center", fontsize=10, bbox=dict(fc="#fffbe6", ec="#c9a227", boxstyle="round,pad=0.5"))
fig.savefig(OUT / "wiring.png", dpi=120, bbox_inches="tight")
print("ok")
