"""Rig layout sketch v2: v1 + 2-link planar servo arm that moves the target ball.

All dimensions in cm. Values marked as assumptions must be confirmed
(lens FOV, working distance) before building.
Run: uv run --with matplotlib python hardware/rig_sketch_v2.py
"""
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, Polygon, Circle, FancyBboxPatch
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

plt.rcParams["font.family"] = "AppleGothic"
plt.rcParams["axes.unicode_minus"] = False

# --- layout parameters (cm) ---
D_BOARD = 80.0          # camera lens -> backboard front face
BOARD_W, BOARD_H, BOARD_T = 60.0, 45.0, 1.8
MARGIN = 5.0            # work area inset from board edge
AXIS_H = 20.0           # optical axis height above base plank
CAM_Y, LASER_Y = -3.0, 3.0   # camera / laser pivot lateral position (baseline 6 cm)
BAND_NEAR, BAND_FAR = 15.0, 5.0  # target band: 5-15 cm in front of board
HFOV, VFOV = 62.0, 37.0  # assumption: IMX219 stock lens, 16:9 mode
PLANK_X0, PLANK_X1, PLANK_W = -16.0, 97.0, 30.0
PEND_LEN, PEND_AMP = 25.0, 15.0
# target mover: 2-link planar arm parallel to the board
ARM_GAP = 8.0           # arm plane in front of board face
L1 = L2 = 14.0          # link lengths
SH_Z = 8.0              # shoulder height above plank (board centre line y=0)
Q1, Q2 = 70.0, -60.0    # example pose (deg): shoulder from horizontal, elbow relative
STEP_DEG = 0.44          # assumption: PCA9685 4.9 us step / MG90S ~11 us per deg

bx0 = D_BOARD
bx1 = D_BOARD + BOARD_T
band_x0, band_x1 = D_BOARD - BAND_NEAR, D_BOARD - BAND_FAR
pend_x = D_BOARD - 10.0
arm_x = D_BOARD - ARM_GAP
_q1, _q12 = math.radians(Q1), math.radians(Q1 + Q2)
elb_y, elb_z = L1 * math.cos(_q1), SH_Z + L1 * math.sin(_q1)
ball_y, ball_z = elb_y + L2 * math.cos(_q12), elb_z + L2 * math.sin(_q12)
C_ARM = "#111111"
wa_y = BOARD_W / 2 - MARGIN
wa_z0, wa_z1 = MARGIN, BOARD_H - MARGIN

C_WOOD = "#d8b98a"
C_BOARD = "#3b3b3b"
C_CAM = "#2f6fdf"
C_LASER = "#d62828"
C_ELEC = "#3a9d5d"
C_TARGET = "#f2a541"


def dim(ax, p0, p1, text, offset=(0, 0), color="k", fs=9):
    ax.annotate("", xy=p1, xytext=p0,
                arrowprops=dict(arrowstyle="<->", color=color, lw=1))
    mx, my = (p0[0] + p1[0]) / 2 + offset[0], (p0[1] + p1[1]) / 2 + offset[1]
    ax.text(mx, my, text, ha="center", va="center", fontsize=fs, color=color,
            bbox=dict(fc="white", ec="none", pad=0.5))


def box3d(ax, x0, x1, y0, y1, z0, z1, color, alpha=0.9):
    v = [(x0, y0, z0), (x1, y0, z0), (x1, y1, z0), (x0, y1, z0),
         (x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1)]
    faces = [[v[i] for i in f] for f in
             [(0, 1, 2, 3), (4, 5, 6, 7), (0, 1, 5, 4),
              (2, 3, 7, 6), (1, 2, 6, 5), (0, 3, 7, 4)]]
    ax.add_collection3d(Poly3DCollection(faces, facecolor=color,
                                         edgecolor="k", lw=0.3, alpha=alpha))


fig = plt.figure(figsize=(18, 12))
fig.suptitle("Object Tracking 리그 스케치 v2 — v1 + 서보 표적기(2링크 평면 팔)  (단위 cm, 가정값 포함)",
             fontsize=15, fontweight="bold")

# ---------------- 3D overview ----------------
ax3 = fig.add_subplot(2, 2, 1, projection="3d")
ax3.set_title("① 전체 모습 (등각)", fontsize=12)
box3d(ax3, PLANK_X0, PLANK_X1, -PLANK_W / 2, PLANK_W / 2, -1.8, 0, C_WOOD, 0.6)
box3d(ax3, -4, -2.2, -10, 10, 0, AXIS_H + 6, C_WOOD)                     # stand plate
box3d(ax3, -2.2, 0, CAM_Y - 1.5, CAM_Y + 1.5, AXIS_H - 1.5, AXIS_H + 1.5, C_CAM)  # camera
box3d(ax3, -2.2, 2.0, LASER_Y - 1.0, LASER_Y + 3.5, AXIS_H - 6, AXIS_H - 1, C_LASER, 0.6)  # pan-tilt
box3d(ax3, -1.5, 3.5, LASER_Y - 0.6, LASER_Y + 0.6, AXIS_H - 0.6, AXIS_H + 0.6, C_LASER)  # laser
box3d(ax3, -15, -5, -4, 4, 0, 3, C_ELEC)                                  # Jetson
box3d(ax3, -14, -8, 7, 12, 0, 1.2, C_ELEC)                                # PCA9685
box3d(ax3, bx0, bx1, -BOARD_W / 2, BOARD_W / 2, 0, BOARD_H, C_BOARD, 0.85)
for yb in (-BOARD_W / 2 + 4, BOARD_W / 2 - 4):                            # braces
    ax3.add_collection3d(Poly3DCollection(
        [[(bx1, yb, 0), (PLANK_X1, yb, 0), (bx1, yb, 18)]],
        facecolor=C_WOOD, edgecolor="k", lw=0.3))
box3d(ax3, arm_x + 3.5, bx0, -2, 2, SH_Z - 3, SH_Z + 3, C_WOOD)          # standoff
box3d(ax3, arm_x, arm_x + 3.5, -1.5, 1.5, SH_Z - 2, SH_Z + 2, "#5a7bd8")  # shoulder servo
box3d(ax3, arm_x - 3, arm_x, elb_y - 1.2, elb_y + 1.2, elb_z - 1.2, elb_z + 1.2, "#5a7bd8")
ax3.plot([arm_x, arm_x, arm_x - 1.5], [0, elb_y, ball_y], [SH_Z, elb_z, ball_z], color=C_ARM, lw=3)
ax3.scatter([arm_x - 1.5], [ball_y], [ball_z], s=140, color="white", edgecolor="k")
ax3.plot([1.5, arm_x - 1.5], [LASER_Y, ball_y], [AXIS_H, ball_z], color=C_LASER, lw=1, ls="--")
ax3.set_xlim(-20, 100); ax3.set_ylim(-50, 50); ax3.set_zlim(0, 60)
ax3.set_box_aspect((120, 100, 60))
ax3.view_init(elev=20, azim=-140)
ax3.set_xlabel("앞쪽 거리 x"); ax3.set_ylabel("좌우 y"); ax3.set_zlabel("높이 z")

# ---------------- side view ----------------
ax = fig.add_subplot(2, 2, 2)
ax.set_title("② 측면도 (옆에서 본 모습)", fontsize=12)
ax.add_patch(Rectangle((PLANK_X0, -1.8), PLANK_X1 - PLANK_X0, 1.8, fc=C_WOOD, ec="k"))
ax.add_patch(Rectangle((-4, 0), 1.8, AXIS_H + 6, fc=C_WOOD, ec="k"))
ax.add_patch(Rectangle((-2.2, AXIS_H - 1.5), 2.2, 3, fc=C_CAM, ec="k"))
ax.add_patch(Rectangle((-2.2, AXIS_H - 6), 4.2, 5, fc=C_LASER, ec="k", alpha=0.5))
ax.add_patch(Rectangle((-15, 0), 10, 3, fc=C_ELEC, ec="k"))
ax.text(-10, 4.5, "Jetson", ha="center", fontsize=8)
ax.add_patch(Rectangle((bx0, 0), BOARD_T, BOARD_H, fc=C_BOARD, ec="k"))
ax.add_patch(Polygon([(bx1, 0), (PLANK_X1, 0), (bx1, 18)], fc=C_WOOD, ec="k"))
ax.add_patch(Rectangle((band_x0, wa_z0), BAND_NEAR - BAND_FAR, wa_z1 - wa_z0,
                       fc=C_TARGET, alpha=0.2, ec=C_TARGET, ls="--"))
ax.add_patch(Rectangle((arm_x + 3.5, SH_Z - 3), ARM_GAP - 3.5, 6, fc=C_WOOD, ec="k"))
ax.add_patch(Rectangle((arm_x, SH_Z - 2), 3.5, 4, fc="#5a7bd8", ec="k"))
ax.add_patch(Rectangle((arm_x - 3, elb_z - 1.2), 3, 2.4, fc="#5a7bd8", ec="k"))
ax.plot([arm_x, arm_x, arm_x - 1.5], [SH_Z, elb_z, ball_z], color=C_ARM, lw=3)
ax.add_patch(Circle((arm_x - 1.5, ball_z), 2, fc="white", ec="k"))
half_v = math.tan(math.radians(VFOV / 2))
ax.plot([0, D_BOARD], [AXIS_H, AXIS_H + D_BOARD * half_v], color=C_CAM, lw=0.8)
ax.plot([0, D_BOARD], [AXIS_H, AXIS_H - D_BOARD * half_v], color=C_CAM, lw=0.8)
ax.text(30, AXIS_H + 13, f"카메라 수직 화각 {VFOV:.0f}° (가정)", color=C_CAM, fontsize=8, rotation=14)
ax.plot([2, arm_x - 1.5], [AXIS_H, ball_z], color=C_LASER, lw=1, ls="--")
ax.text(30, 23.5, "레이저 빔 → 공", color=C_LASER, fontsize=8)
dim(ax, (0, -6), (D_BOARD, -6), f"카메라 → 배경판 {D_BOARD:.0f} (가정)", (0, -2.5))

dim(ax, (8, 0), (8, AXIS_H), f"광축 높이 {AXIS_H:.0f}", (6, -4), fs=8)
dim(ax, (88, 0), (88, BOARD_H), f"판 높이 {BOARD_H:.0f}", (5, 0), fs=8)
dim(ax, (arm_x, 50), (bx0, 50), f"팔 평면: 판 앞 {ARM_GAP:.0f}", (0, 3), fs=8)
ax.text(arm_x - 4, SH_Z - 4.5, "표적기 어깨 서보\n(받침목으로 판에 고정)", fontsize=7, ha="right")
ax.set_xlim(-20, 100); ax.set_ylim(-12, 62); ax.set_aspect("equal")
ax.set_xlabel("x (cm)"); ax.set_ylabel("z (cm)"); ax.grid(alpha=0.25)

# ---------------- top view ----------------
ax = fig.add_subplot(2, 2, 3)
ax.set_title("③ 평면도 (위에서 본 모습)", fontsize=12)
ax.add_patch(Rectangle((PLANK_X0, -PLANK_W / 2), PLANK_X1 - PLANK_X0, PLANK_W,
                       fc=C_WOOD, ec="k", alpha=0.5))
ax.add_patch(Rectangle((-4, -10), 1.8, 20, fc=C_WOOD, ec="k"))
ax.add_patch(Rectangle((-2.2, CAM_Y - 1.5), 2.2, 3, fc=C_CAM, ec="k"))
ax.add_patch(Rectangle((-2.2, LASER_Y - 1.0), 4.2, 4.5, fc=C_LASER, ec="k", alpha=0.5))
ax.add_patch(Rectangle((-1.5, LASER_Y - 0.6), 5, 1.2, fc=C_LASER, ec="k"))
ax.add_patch(Rectangle((-15, -4), 10, 8, fc=C_ELEC, ec="k"))
ax.text(-10, 0, "Jetson", ha="center", va="center", fontsize=8, color="white")
ax.add_patch(Rectangle((-14, 7), 6, 5, fc=C_ELEC, ec="k"))
ax.text(-11, 13.5, "PCA9685\n+5V 모듈", ha="center", fontsize=7)
ax.add_patch(Rectangle((bx0, -BOARD_W / 2), BOARD_T, BOARD_W, fc=C_BOARD, ec="k"))
for yb in (-BOARD_W / 2 + 4, BOARD_W / 2 - 4):
    ax.plot([bx1, PLANK_X1], [yb, yb], color=C_WOOD, lw=4)
ax.add_patch(Rectangle((band_x0, -wa_y), BAND_NEAR - BAND_FAR, 2 * wa_y,
                       fc=C_TARGET, alpha=0.2, ec=C_TARGET, ls="--"))
ax.add_patch(Rectangle((arm_x + 3.5, -2), ARM_GAP - 3.5, 4, fc=C_WOOD, ec="k"))
ax.add_patch(Rectangle((arm_x, -1.5), 3.5, 3, fc="#5a7bd8", ec="k"))
ax.plot([arm_x, arm_x, arm_x - 1.5], [0, elb_y, ball_y], color=C_ARM, lw=3)
ax.add_patch(Circle((arm_x - 1.5, ball_y), 2, fc="white", ec="k"))
ax.annotate("", xy=(arm_x - 4, L1 + L2), xytext=(arm_x - 4, -(L1 + L2)),
            arrowprops=dict(arrowstyle="<->", color=C_TARGET, lw=1.2))
ax.text(arm_x - 12, -8, f"공 좌우 범위\n±{L1 + L2:.0f}", fontsize=8, ha="center", va="center")
half_h = math.tan(math.radians(HFOV / 2))
for s in (1, -1):
    ax.plot([0, D_BOARD], [CAM_Y, CAM_Y + s * D_BOARD * half_h], color=C_CAM, lw=0.8)
ax.text(42, -38, f"카메라 수평 화각 {HFOV:.0f}° (가정)\n판 밖으로 보이는 부분은 마스킹",
        color=C_CAM, fontsize=8, ha="center")
for yt in (-wa_y, wa_y):
    ax.plot([2, D_BOARD], [LASER_Y, yt], color=C_LASER, lw=0.8, ls=":")
pan_l = math.degrees(math.atan((wa_y - LASER_Y) / D_BOARD))
pan_r = math.degrees(math.atan((-wa_y - LASER_Y) / D_BOARD))
ax.text(40, 32, f"레이저 pan 범위\n약 {pan_r:.0f}° ~ +{pan_l:.0f}°", color=C_LASER, fontsize=8)
dim(ax, (6, CAM_Y), (6, LASER_Y), "기선 6", (4, 0), fs=8)
dim(ax, (92, -BOARD_W / 2), (92, BOARD_W / 2), f"판 폭 {BOARD_W:.0f}", (0, 8), fs=8)
ax.text(-12, -22, "arm 스위치\n(손 닿는 곳)", fontsize=8, ha="center",
        bbox=dict(fc="#ffe9a8", ec="k", boxstyle="round"))
ax.set_xlim(-20, 100); ax.set_ylim(-52, 52); ax.set_aspect("equal")
ax.set_xlabel("x (cm)"); ax.set_ylabel("y (cm)"); ax.grid(alpha=0.25)

# ---------------- camera view ----------------
ax = fig.add_subplot(2, 2, 4)
ax.set_title("④ 카메라 시점 (배경판 정면)", fontsize=12)
fw, fh = D_BOARD * half_h, D_BOARD * half_v
ax.add_patch(Rectangle((-fw + CAM_Y, AXIS_H - fh), 2 * fw, 2 * fh,
                       fc="#eef3ff", ec=C_CAM, lw=1.2))
ax.text(-fw + CAM_Y + 1, AXIS_H + fh - 3, "카메라 화면 (판 거리 기준)", color=C_CAM, fontsize=8)
ax.add_patch(Rectangle((-BOARD_W / 2, 0), BOARD_W, BOARD_H, fc=C_BOARD, ec="k"))
ax.add_patch(Rectangle((-wa_y, wa_z0), 2 * wa_y, wa_z1 - wa_z0, fc="none",
                       ec=C_TARGET, ls="--", lw=1.2))
ax.text(0, wa_z0 + 1.2, f"작업 영역 {2 * wa_y:.0f}×{wa_z1 - wa_z0:.0f} (레이저 허용 범위)",
        color=C_TARGET, fontsize=8, ha="center")
import numpy as np
th = np.linspace(0, math.pi, 100)
ax.plot((L1 + L2) * np.cos(th), SH_Z + (L1 + L2) * np.sin(th), color="#9fb4ff", ls="--", lw=1)
ax.text(-29, 38.5, f"표적기 도달 범위 (반경 {L1 + L2:.0f})", color="#9fb4ff", fontsize=7)
t = np.linspace(0, 2 * math.pi, 200)
ax.plot(10 * np.cos(t) - 8, 24 + 8 * np.sin(t), color="#f2a541", ls=":", lw=1.2)
ax.plot(15 * np.sin(t), 23 + 7 * np.sin(2 * t), color="#7ee08a", ls=":", lw=1.2)
ax.text(-21, 34, "궤적 예: 원", color="#f2a541", fontsize=7)
ax.text(5, 31.5, "8자(리사주)", color="#7ee08a", fontsize=7)
ax.add_patch(Rectangle((-1.5, SH_Z - 1.5), 3, 3, fc="#5a7bd8", ec="k"))
ax.add_patch(Rectangle((elb_y - 1.2, elb_z - 1.2), 2.4, 2.4, fc="#5a7bd8", ec="k"))
ax.plot([0, elb_y, ball_y], [SH_Z, elb_z, ball_z], color="#555555", lw=3)
ax.add_patch(Circle((ball_y, ball_z), 2, fc="white", ec="k"))
ax.plot([ball_y + 0.5], [ball_z + 0.4], "o", color=C_LASER, ms=4)
ax.text(ball_y - 1, ball_z + 3.2, "공 + 레이저 점", color="white", fontsize=7, ha="right")
ax.plot([9], [12], "o", color=C_LASER, ms=4)
ax.text(10.5, 10, "빗나간 점도 판 위에 보임", color="white", fontsize=7)
ax.plot([CAM_Y], [AXIS_H], "+", color=C_CAM, ms=12)
ax.set_xlim(-55, 55); ax.set_ylim(-12, 52); ax.set_aspect("equal")
ax.set_xlabel("y (cm)"); ax.set_ylabel("z (cm)"); ax.grid(alpha=0.25)

notes = (
    "가정·확인 필요\n"
    f"• 카메라 화각 {HFOV:.0f}°×{VFOV:.0f}° (IMX219 기본 렌즈, 16:9) → 렌즈 확인 후 판 거리 확정\n"
    f"• 서보 한 단계 ≈ {STEP_DEG}° → 표적면(판 앞 10cm)에서 약 "
    f"{math.tan(math.radians(STEP_DEG)) * (D_BOARD - 10) * 10:.0f} mm (서보 매핑 측정으로 확정)\n"
    f"• 기선 6cm에서 판과 표적면 깊이 차 10cm → 레이저 점 화면 위치 차 약 "
    f"{math.degrees(math.atan(6 / 70) - math.atan(6 / 80)):.1f}° (표적 거리로 보정)\n"
    "• 바닥판 하나에 카메라 받침·배경판을 같이 고정 → 옮겨도 캘리브레이션 유지\n"
    f"• 표적기: 2링크 평면 팔(MG90S 2개, 링크 {L1:.0f}+{L2:.0f}cm), 판 앞 {ARM_GAP:.0f}cm 평면에서만 움직임 → 공 깊이 일정, 시차 보정 1회. 서보 1개면 팔꿈치 고정 → 원호 운동\n"
    "• PCA9685: ch0-1 레이저 팬틸트, ch2-3 표적기. 서보 4개 → 5V 모듈 3A 이상 권장\n"
    "• 표적기는 별도 프로세스로 시드 고정 궤적 재생, 명령 로그는 평가에만 사용(추적기는 읽지 않음). 팔·서보는 무광 검정 처리\n"
    "• 배경판: 무광 어두운 단색, 레이저 최고 높이는 판 위 끝 - 5cm (눈높이 아래)"
)
fig.text(0.5, 0.01, notes, ha="center", va="bottom", fontsize=9.5,
         bbox=dict(fc="#fffbe6", ec="#c9a227", boxstyle="round,pad=0.6"))

plt.subplots_adjust(left=0.04, right=0.98, top=0.92, bottom=0.19, hspace=0.3, wspace=0.12)
out = Path(__file__).with_name("rig_sketch_v2.png")
fig.savefig(out, dpi=130)
print(out)
