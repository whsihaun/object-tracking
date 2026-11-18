"""Rig layout sketch v3: v2 updated with the decisions of 2026-11-03 and 2026-11-07.

Changes from v2:
- camera: IMX219 with a 130 deg (diagonal) lens instead of the 62 x 37 deg assumption
- target mover: two-axis arm from jumbo craft (ice-cream) sticks, no CAD, drawn at true size
- elbow horn mounted bent (option B, student 2026-11-07 01:57): servo centre = stick 2 at -90 deg
- all four MG90S servos drawn in blue with their driver
- target mover servos on a Raspberry Pi 3B + second PCA9685 behind the board (student 2026-11-07 02:06 / 02:18;
  board model corrected from Pi 4 to 3B 2026-11-08 02:30, same 85 x 56 mm footprint and 40-pin header);
  Jetson keeps the camera and the laser pan-tilt (PCA9685 ch0/ch1)
- one servo power kill switch for all four servos, operator side, camera stand positions
- 2026-11-14: triangular braces moved onto the plank edges (were drawn at +-26 cm, off the 30 cm plank);
  the servo power run behind the board moved inward to clear the right brace

Rig frame (cm): x = camera -> board, y = camera's left, z = up. Camera-view panels use
h = -y (camera's right). Arm detail panels use mm relative to the shoulder axis.
All values marked as assumptions must be measured before they become limits or calibration.
Run: python3 docs/design/cad/rig_sketch_v3.py   (matplotlib, numpy) -> docs/design/images/rig_sketch_v3.png
"""
import math
import textwrap
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
from matplotlib.patches import Rectangle, Polygon, Circle, Arc
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

for _fam in ("AppleGothic", "NanumGothic", "Noto Sans CJK KR", "Noto Sans CJK JP"):
    if any(f.name == _fam for f in font_manager.fontManager.ttflist):
        plt.rcParams["font.family"] = _fam
        break
plt.rcParams["axes.unicode_minus"] = False

# --- layout (cm) ---
D_BOARD = 80.0                     # camera lens -> board front face (assumption kept from v2)
STAND_ALT = (70.0, 60.0)           # optional stand screw positions if the lens allows a shorter D
BOARD_W, BOARD_H, BOARD_T = 60.0, 45.0, 1.8
MARGIN = 5.0                       # work area inset from board edge
AXIS_H = 20.0                      # optical axis height above plank (= laser beam height)
CAM_Y, LASER_Y = -3.0, 3.0         # baseline 6
PLANK_X0, PLANK_X1, PLANK_W = -16.0, D_BOARD + 17.0, 30.0
BRACE_T, BRACE_H = 1.8, 18.0               # triangular braces behind the board, same stock as the plank
BRACE_Y = PLANK_W / 2 - BRACE_T / 2        # brace centre: flush with the plank edges
PWR_Y = 12.2                               # servo power run along the plank, between PCA9685 #2 and the right brace

# --- lens (assumption until measured with a checkerboard) ---
LENS_DFOV = 130.0                  # deg, diagonal, seller spec
PIX_MM = 1.12e-3                   # IMX219 pixel pitch
SENSOR = (3280, 2464)              # active pixels
MODE_W = 1280                      # 1280x720 @ 60 fps mode
CROP_NARROW = (2560, 1440)         # if the 720p mode is a 2x2-binned centre crop
CROP_WIDE = (3280, 1845)           # if the 720p mode is full width 16:9, scaled

# --- arm parts (mm). Stick: typical jumbo craft stick, seller listings 150-153 x 18-19 x 1.5-2 -> MEASURE ---
STICK_LEN, STICK_W, STICK_T = 150.0, 18.0, 2.0
SV_L, SV_W, SV_H = 22.8, 12.2, 22.7       # MG90S body (cad/arm_cad.py values, datasheet approx.)
SV_SHAFT_OFF = 5.9                         # shaft axis -> near end of body
SV_TAB_L, SV_TAB_T, SV_TAB_FROM_TOP = 32.5, 2.5, 7.0
HORN_TOP = 10.0                            # body top -> horn arm top (stick seat)
HUB_R = 3.6
TAPE = 1.0                                 # double-sided foam tape
BLOCK_T = 10.0                             # wooden block between board and shoulder servo (assumption)
BALL_R_MM = 20.0
BALL_STANDOFF = 2.0                        # stick 2 front face -> ball surface (skewer + glue)
BACK, FRONT = 5.0, 5.0                     # stick overhang behind the horn axis / beyond the far axis
L1_MM = L2_MM = 140.0                      # axis -> axis, axis -> ball centre

# --- arm placement and limits (camera view: h = camera's right, z = up; cm) ---
SH_H, SH_Z = 0.0, 3.0                      # shoulder axis: bottom margin, centre
Q1_LIM = (20.0, 160.0)                     # shoulder from horizontal; servo centre = 90 (stick 1 up)
Q2_LIM = (-165.0, -15.0)                   # elbow, option B; servo centre = -90 (stick 2 bent clockwise)
R_MIN = 8.0                                # keep ball away from the shoulder block
WA_EDGE = 2.0                              # keep ball inside work area minus this margin
STEP_DEG = 0.44                            # assumption: PCA9685 4.9 us step / MG90S ~11 us per deg

# --- stiffness check of stick 1 (assumptions) ---
E_WOOD = 10000.0                           # N/mm^2, birch, assumption
M_ELBOW_SERVO, M_TIP = 13.4, 8.0           # g: MG90S datasheet; stick 2 + ball + skewer + glue (assumption)

L1, L2 = L1_MM / 10, L2_MM / 10
bx0, bx1 = D_BOARD, D_BOARD + BOARD_T
wa_h, wa_z0, wa_z1 = BOARD_W / 2 - MARGIN, MARGIN, BOARD_H - MARGIN
al_h, al_z0, al_z1 = wa_h - WA_EDGE, wa_z0 + WA_EDGE, wa_z1 - WA_EDGE

# ---------------- arm depth stack (mm from board face toward the camera) ----------------
D_SH_BODY = (BLOCK_T + TAPE, BLOCK_T + TAPE + SV_H)
D_SH_HUB = (D_SH_BODY[1], D_SH_BODY[1] + HORN_TOP)
D_STICK1 = (D_SH_HUB[1], D_SH_HUB[1] + STICK_T)
D_EL_BODY = (D_STICK1[1] + TAPE, D_STICK1[1] + TAPE + SV_H)
D_EL_HUB = (D_EL_BODY[1], D_EL_BODY[1] + HORN_TOP)
D_STICK2 = (D_EL_HUB[1], D_EL_HUB[1] + STICK_T)
D_BALL = D_STICK2[1] + BALL_STANDOFF + BALL_R_MM
BALL_GAP = D_BALL / 10                     # board face -> ball centre (cm)
ball_x = D_BOARD - BALL_GAP

stick_need = BACK + max(L1_MM, L2_MM) + FRONT
assert stick_need <= STICK_LEN + 1e-6, f"stick too short: need {stick_need} mm"

# out-of-plane deflection of stick 1 (cantilever from the shoulder horn, end moment from offset masses)
_off_servo = TAPE + SV_H / 2 + STICK_T / 2
_off_tip = D_BALL - (D_STICK1[0] + STICK_T / 2)
_moment = 9.81e-3 * (M_ELBOW_SERVO * _off_servo + M_TIP * _off_tip)            # N*mm


def deflection(t):
    return _moment * L1_MM ** 2 / (2 * E_WOOD * STICK_W * t ** 3 / 12)


DEFL = {t: deflection(t) for t in (1.5, 2.0)}

# arm parts at the servo-centre pose (q1 = 90: stick 1 up, q2 = -90: stick 2 to camera's right).
# Each part: (label, depth mm, h mm, z mm, kind) relative to the shoulder axis.
_body_h = (-(SV_L - SV_SHAFT_OFF), SV_SHAFT_OFF)          # shoulder body extends to camera's left
_body_c = sum(_body_h) / 2
_tab_d = lambda top: (top - SV_TAB_FROM_TOP - SV_TAB_T, top - SV_TAB_FROM_TOP)
ARM_PARTS = [
    ("block", (0.0, BLOCK_T), (-25.0, 25.0), (-25.0, 20.0), "wood"),
    ("sh_tabs", _tab_d(D_SH_BODY[1]), (_body_c - SV_TAB_L / 2, _body_c + SV_TAB_L / 2), (-SV_W / 2, SV_W / 2), "tab"),
    ("sh_body", D_SH_BODY, _body_h, (-SV_W / 2, SV_W / 2), "servo"),
    ("sh_hub", D_SH_HUB, (-HUB_R, HUB_R), (-HUB_R, HUB_R), "hub"),
    ("stick1", D_STICK1, (-STICK_W / 2, STICK_W / 2), (-BACK, L1_MM + FRONT), "stick"),
    ("el_tabs", _tab_d(D_EL_BODY[1]), (-SV_W / 2, SV_W / 2),
     (L1_MM + _body_c - SV_TAB_L / 2, L1_MM + _body_c + SV_TAB_L / 2), "tab"),
    ("el_body", D_EL_BODY, (-SV_W / 2, SV_W / 2), (L1_MM - (SV_L - SV_SHAFT_OFF), L1_MM + SV_SHAFT_OFF), "servo"),
    ("el_hub", D_EL_HUB, (-HUB_R, HUB_R), (L1_MM - HUB_R, L1_MM + HUB_R), "hub"),
    ("stick2", D_STICK2, (-BACK, L2_MM + FRONT), (L1_MM - STICK_W / 2, L1_MM + STICK_W / 2), "stick"),
]
BALL_HZ_MM = (L2_MM, L1_MM)


def rig_box(d, h, z):
    """mm (depth, h, z rel. shoulder) -> rig cm box (x0, x1, y0, y1, z0, z1)."""
    return (D_BOARD - d[1] / 10, D_BOARD - d[0] / 10,
            -(SH_H + h[1] / 10), -(SH_H + h[0] / 10),
            SH_Z + z[0] / 10, SH_Z + z[1] / 10)


# laser pan-tilt (rig cm): shelf, pan servo (shaft up), tilt servo (shaft along y), laser module
PT_PARTS = [
    ("shelf", (-2.2, 3.0, LASER_Y - 2.0, LASER_Y + 3.5, 15.4, 15.9), "wood"),
    ("pan", (-1.7, 0.6, LASER_Y - 0.61, LASER_Y + 0.61, 15.9, 15.9 + SV_H / 10), "servo"),
    ("tilt", (-1.7, 0.6, LASER_Y + 0.7, LASER_Y + 0.7 + SV_H / 10, AXIS_H - 0.61, AXIS_H + 0.61), "servo"),
    ("laser", (-1.0, 3.0, LASER_Y - 0.5, LASER_Y + 0.5, AXIS_H - 0.5, AXIS_H + 0.5), "laser"),
]
# Raspberry Pi 3B for the target mover (rig cm): behind the board on the plank, hidden from the camera
PI_BOX = (D_BOARD + BOARD_T + 2.0, D_BOARD + BOARD_T + 7.6, -4.25, 4.25, 0.3, 1.9)
PCA2_BOX = (PI_BOX[0], PI_BOX[0] + 2.5, 5.0, 11.2, 0.3, 1.5)   # second PCA9685 on the Pi's I2C bus 1
CABLE_HOLE_MM = (-20.0, -15.0, 5.0)        # h, z rel. shoulder, radius: through block + board
# behind the board (plan view): braces must stand on the plank and clear the Pi, PCA9685 #2 and the power run
assert BRACE_Y + BRACE_T / 2 <= PLANK_W / 2, "brace hangs off the plank"
assert BRACE_Y - BRACE_T / 2 > max(PI_BOX[3], PCA2_BOX[3], PWR_Y), "brace overlaps a part behind the board"


# ---------------- optics and workspace ----------------
def fov_equidistant(crop):
    """FOV (deg) of a crop for an equidistant lens model fitted to the diagonal spec."""
    half_diag = math.hypot(*SENSOR) / 2 * PIX_MM
    f = half_diag / math.radians(LENS_DFOV / 2)
    return tuple(2 * math.degrees(c / 2 * PIX_MM / f) for c in crop)


FOV_N = fov_equidistant(CROP_NARROW)
FOV_W = fov_equidistant(CROP_WIDE)


def frame_at(dist, fov):
    return tuple(2 * dist * math.tan(math.radians(a / 2)) for a in fov)


def mm_per_px(dist_cm, hfov):
    return dist_cm * 10 / (MODE_W / math.radians(hfov))


def ik(h, z):
    dh, dz = h - SH_H, z - SH_Z
    c = (dh * dh + dz * dz - L1 * L1 - L2 * L2) / (2 * L1 * L2)
    q2 = -math.acos(max(-1.0, min(1.0, c)))
    q1 = math.atan2(dz, dh) - math.atan2(L2 * math.sin(q2), L1 + L2 * math.cos(q2))
    return math.degrees(q1), math.degrees(q2)


GRID = 0.25
GH, GZ = np.meshgrid(np.arange(-32, 32 + GRID, GRID), np.arange(-2, 46 + GRID, GRID))


def reachable():
    dh, dz = GH - SH_H, GZ - SH_Z
    r2 = dh ** 2 + dz ** 2
    c = (r2 - L1 ** 2 - L2 ** 2) / (2 * L1 * L2)
    ok = ((np.abs(c) <= 1) & (np.sqrt(r2) > R_MIN) & (np.abs(GH) <= al_h)
          & (GZ >= al_z0) & (GZ <= al_z1))
    q2 = -np.arccos(np.clip(c, -1, 1))
    q1 = np.degrees(np.arctan2(dz, dh) - np.arctan2(L2 * np.sin(q2), L1 + L2 * np.cos(q2)))
    q1 = np.where(q1 < -90, q1 + 360, q1)
    q2 = np.degrees(q2)
    return ok & (q1 >= Q1_LIM[0]) & (q1 <= Q1_LIM[1]) & (q2 >= Q2_LIM[0]) & (q2 <= Q2_LIM[1])


def inside(mask, hs, zs):
    i = np.clip(np.round((np.asarray(zs) - GZ[0, 0]) / GRID).astype(int), 0, mask.shape[0] - 1)
    j = np.clip(np.round((np.asarray(hs) - GH[0, 0]) / GRID).astype(int), 0, mask.shape[1] - 1)
    return bool(mask[i, j].all())


REACH = reachable()
AREA = REACH.sum() * GRID ** 2
_t = np.linspace(0, 2 * math.pi, 400)
CIRC_C, CIRC_R = (8.0, 19.0), 9.0
circ_h, circ_z = CIRC_C[0] + CIRC_R * np.cos(_t), CIRC_C[1] + CIRC_R * np.sin(_t)
f8_h, f8_z = CIRC_C[0] + 9.0 * np.sin(_t), CIRC_C[1] + 1.0 + 5.0 * np.sin(2 * _t)
assert inside(REACH, circ_h, circ_z), "demo circle leaves the workspace"
assert inside(REACH, f8_h, f8_z), "demo figure-8 leaves the workspace"
assert inside(REACH, [SH_H + BALL_HZ_MM[0] / 10], [SH_Z + BALL_HZ_MM[1] / 10]), "servo-centre pose unreachable"

pan_l = math.degrees(math.atan((wa_h - LASER_Y) / D_BOARD))
pan_r = math.degrees(math.atan((-wa_h - LASER_Y) / D_BOARD))
tilt_up = math.degrees(math.atan((wa_z1 - AXIS_H) / D_BOARD))
tilt_dn = math.degrees(math.atan((wa_z0 - AXIS_H) / D_BOARD))
fr_n, fr_w = frame_at(D_BOARD, FOV_N), frame_at(D_BOARD, FOV_W)
mpp_n, mpp_w = mm_per_px(ball_x, FOV_N[0]), mm_per_px(ball_x, FOV_W[0])
step_mm = ball_x * 10 * math.tan(math.radians(STEP_DEG))
d_min = BALL_GAP + max(AXIS_H - wa_z0, wa_z1 - AXIS_H) / math.tan(math.radians(FOV_N[1] / 2))

print(f"FOV narrow {FOV_N[0]:.0f}x{FOV_N[1]:.0f}  wide {FOV_W[0]:.0f}x{FOV_W[1]:.0f} deg")
print(f"frame at board narrow {fr_n[0]:.0f}x{fr_n[1]:.0f}  wide {fr_w[0]:.0f}x{fr_w[1]:.0f} cm")
print(f"board -> ball centre {D_BALL:.1f} mm; stick needed {stick_need:.0f} of {STICK_LEN:.0f} mm")
print(f"stick 1 out-of-plane deflection: t=1.5 {DEFL[1.5]:.2f} mm, t=2.0 {DEFL[2.0]:.2f} mm")
print(f"mm/px at ball plane {mpp_n:.2f} .. {mpp_w:.2f}; servo step {step_mm:.1f} mm; D_min {d_min:.1f} cm")
print(f"workspace {AREA:.0f} cm2")

# ---------------- drawing helpers ----------------
C_WOOD, C_BOARD, C_CAM, C_LASER = "#d8b98a", "#3b3b3b", "#12a39a", "#d62828"
C_ELEC, C_TARGET, C_SERVO, C_TAB = "#3a9d5d", "#f2a541", "#1f5fd6", "#9db8ee"
C_ARM_STICK, C_HUB = "#c9a46a", "#e8e8e8"
C_EXT, C_STOP, C_REACH, C_PWR = "#8e44ad", "#ffe9a8", "#7fd1ae", "#b9770e"
KIND_COLOR = {"wood": C_WOOD, "tab": C_TAB, "servo": C_SERVO, "hub": C_HUB, "stick": C_ARM_STICK,
              "laser": C_LASER}


def dim(ax, p0, p1, text, offset=(0, 0), color="k", fs=8):
    ax.annotate("", xy=p1, xytext=p0, arrowprops=dict(arrowstyle="<->", color=color, lw=1))
    ax.text((p0[0] + p1[0]) / 2 + offset[0], (p0[1] + p1[1]) / 2 + offset[1], text,
            ha="center", va="center", fontsize=fs, color=color,
            bbox=dict(fc="white", ec="none", pad=0.5))


def servo_tag(ax, xy, text, xytext, fs=7.5):
    ax.annotate(text, xy=xy, xytext=xytext, fontsize=fs, color="white", fontweight="bold",
                ha="center", va="center", zorder=20,
                bbox=dict(fc=C_SERVO, ec="k", boxstyle="round,pad=0.25"),
                arrowprops=dict(arrowstyle="-", color=C_SERVO, lw=1.2))


def box3d(ax, x0, x1, y0, y1, z0, z1, color, alpha=0.9, zorder=1):
    v = [(x0, y0, z0), (x1, y0, z0), (x1, y1, z0), (x0, y1, z0),
         (x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1)]
    faces = [[v[i] for i in f] for f in
             [(0, 1, 2, 3), (4, 5, 6, 7), (0, 1, 5, 4), (2, 3, 7, 6), (1, 2, 6, 5), (0, 3, 7, 4)]]
    pc = Poly3DCollection(faces, facecolor=color, edgecolor="k", lw=0.3, alpha=alpha)
    pc.set_zorder(zorder)
    ax.add_collection3d(pc)


def rig_parts():
    """All mover + pan-tilt parts as (name, rig box, colour)."""
    out = [(n, rig_box(d, h, z), KIND_COLOR[k]) for n, d, h, z, k in ARM_PARTS]
    out += [(n, b, KIND_COLOR[k]) for n, b, k in PT_PARTS]
    return out


def draw_side(ax, parts):
    for n, (x0, x1, y0, y1, z0, z1), c in parts:
        ax.add_patch(Rectangle((x0, z0), x1 - x0, z1 - z0, fc=c, ec="k", lw=0.5, zorder=4))


def draw_top(ax, parts):
    for n, (x0, x1, y0, y1, z0, z1), c in sorted(parts, key=lambda p: p[1][5]):
        ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fc=c, ec="k", lw=0.5, zorder=4))


def draw_front_mm(ax, scale=1.0, origin=(0.0, 0.0), zbase=5):
    """Arm parts as seen from the camera (far parts first)."""
    for n, d, h, z, k in sorted(ARM_PARTS, key=lambda p: p[1][1]):
        ax.add_patch(Rectangle((origin[0] + h[0] * scale, origin[1] + z[0] * scale),
                               (h[1] - h[0]) * scale, (z[1] - z[0]) * scale,
                               fc=KIND_COLOR[k], ec="k", lw=0.6, zorder=zbase))
    for n, d, h, z, k in ARM_PARTS:            # hidden-line outline: servo bodies stay visible
        if k == "servo":
            ax.add_patch(Rectangle((origin[0] + h[0] * scale, origin[1] + z[0] * scale),
                                   (h[1] - h[0]) * scale, (z[1] - z[0]) * scale,
                                   fc="none", ec=C_SERVO, lw=1.6, ls="--", zorder=zbase + 2))
    ax.add_patch(Circle((origin[0] + BALL_HZ_MM[0] * scale, origin[1] + BALL_HZ_MM[1] * scale),
                        BALL_R_MM * scale, fc="white", ec="k", zorder=zbase + 1))


fig = plt.figure(figsize=(25, 15.5))
gs = fig.add_gridspec(2, 3, left=0.03, right=0.99, top=0.93, bottom=0.12, hspace=0.2, wspace=0.12)
fig.suptitle("Object Tracking 리그 스케치 v3 — 130° 렌즈 · 아이스크림 막대 2축 팔 (혼 B) · 표적기 = Raspberry Pi   "
             "파랑 = 서보 MG90S × 4  (단위 cm, 상세도 mm, 가정값 포함)",
             fontsize=16, fontweight="bold")
PARTS = rig_parts()
cam_box = (-2.2, 0, CAM_Y - 1.5, CAM_Y + 1.5, AXIS_H - 1.5, AXIS_H + 1.5)
sh_cm = rig_box(*ARM_PARTS[2][1:4])
el_cm = rig_box(*ARM_PARTS[6][1:4])
pan_cm, tilt_cm = PT_PARTS[1][1], PT_PARTS[2][1]
ball_y, ball_z = -(SH_H + BALL_HZ_MM[0] / 10), SH_Z + BALL_HZ_MM[1] / 10

# ---------------- ① 3D overview ----------------
ax3 = fig.add_subplot(gs[0, 0], projection="3d")
ax3.set_title("① 전체 모습 (등각)", fontsize=12)
ax3.computed_zorder = False
box3d(ax3, PLANK_X0, PLANK_X1, -PLANK_W / 2, PLANK_W / 2, -1.8, 0, C_WOOD, 0.6, 1)
for yb in (-BRACE_Y, BRACE_Y):
    pc = Poly3DCollection([[(bx1, yb, 0), (PLANK_X1, yb, 0), (bx1, yb, BRACE_H)]],
                          facecolor=C_WOOD, edgecolor="k", lw=0.3)
    pc.set_zorder(1)
    ax3.add_collection3d(pc)
box3d(ax3, bx0, bx1, -BOARD_W / 2, BOARD_W / 2, 0, BOARD_H, C_BOARD, 0.85, 2)
box3d(ax3, -4, -2.2, -10, 10, 0, AXIS_H + 6, C_WOOD, 0.9, 3)
box3d(ax3, -15, -5, -4, 4, 0, 3, C_ELEC, 0.9, 3)
box3d(ax3, -14, -8, 7, 12, 0, 1.2, C_ELEC, 0.9, 3)
box3d(ax3, *cam_box, C_CAM, 0.9, 4)
for i, (n, b, c) in enumerate(sorted(PARTS, key=lambda p: -p[1][0])):
    box3d(ax3, *b, c, 0.95, 5 + i)
ax3.scatter([ball_x], [ball_y], [ball_z], s=140, color="white", edgecolor="k", zorder=40)
ax3.plot([1.5, ball_x], [LASER_Y, ball_y], [AXIS_H, ball_z], color=C_LASER, lw=1, ls="--", zorder=41)
box3d(ax3, *PI_BOX, C_ELEC, 0.9, 1)
box3d(ax3, *PCA2_BOX, C_ELEC, 0.9, 1)
ax3.plot([-11, 6, PI_BOX[0] + 1, PI_BOX[0] + 1], [9.5, PWR_Y, PWR_Y, PCA2_BOX[3]], [1, 0.3, 0.3, 1],
         color=C_PWR, lw=1.2, ls="--", zorder=1)
ax3.text(D_BOARD - 6, ball_y + 12, ball_z + 14, "서보 2 (Pi)", color=C_SERVO, fontsize=9, fontweight="bold", zorder=42)
ax3.text(PI_BOX[1], 8, 8, "Pi (판 뒤)", color=C_ELEC, fontsize=8, fontweight="bold", zorder=42)
ax3.text(0, LASER_Y + 8, AXIS_H + 8, "ch0·ch1", color=C_SERVO, fontsize=9, fontweight="bold", zorder=42)
ax3.set_xlim(-20, 100); ax3.set_ylim(-50, 50); ax3.set_zlim(0, 60)
ax3.set_box_aspect((120, 100, 60))
ax3.view_init(elev=20, azim=-140)
ax3.set_xlabel("앞쪽 거리 x"); ax3.set_ylabel("좌우 y"); ax3.set_zlabel("높이 z")

# ---------------- ② side view ----------------
ax = fig.add_subplot(gs[0, 1])
ax.set_title("② 측면도 (옆에서 본 모습)", fontsize=12)
ax.add_patch(Rectangle((PLANK_X0, -1.8), PLANK_X1 - PLANK_X0, 1.8, fc=C_WOOD, ec="k"))
ax.add_patch(Rectangle((-4, 0), 1.8, AXIS_H + 6, fc=C_WOOD, ec="k"))
ax.add_patch(Rectangle((-15, 0), 10, 3, fc=C_ELEC, ec="k"))
ax.text(-10, 4.5, "Jetson", ha="center", fontsize=8)
ax.add_patch(Rectangle((bx0, 0), BOARD_T, BOARD_H, fc=C_BOARD, ec="k"))
ax.add_patch(Polygon([(bx1, 0), (PLANK_X1, 0), (bx1, BRACE_H)], fc=C_WOOD, ec="k"))
ax.add_patch(Rectangle((cam_box[0], cam_box[4]), 2.2, 3, fc=C_CAM, ec="k", zorder=3))
draw_side(ax, PARTS)
ax.add_patch(Circle((ball_x, ball_z), BALL_R_MM / 10, fc="white", ec="k", zorder=6))
ax.plot([ball_x, ball_x], [wa_z0, wa_z1], color=C_TARGET, ls="--", lw=1.2)
for fov, ls in ((FOV_N, "-"), (FOV_W, "--")):
    hv = math.tan(math.radians(fov[1] / 2))
    for s in (1, -1):
        ax.plot([0, D_BOARD], [AXIS_H, AXIS_H + s * D_BOARD * hv], color=C_CAM, lw=0.8, ls=ls)
ax.text(18, AXIS_H + 16, f"카메라 수직 화각 {FOV_N[1]:.0f}°(실선) ~ {FOV_W[1]:.0f}°(점선) — 추정",
        color=C_CAM, fontsize=8, rotation=17)
for zt in (wa_z0, wa_z1):
    ax.plot([2, D_BOARD], [AXIS_H, zt], color=C_LASER, lw=0.8, ls=":")
ax.text(38, 31.5, f"레이저 tilt 약 {tilt_dn:.0f}° ~ +{tilt_up:.0f}°", color=C_LASER, fontsize=8)
ax.plot([45, D_BOARD], [wa_z1, wa_z1], color=C_LASER, lw=0.6, ls="-.")
ax.text(50, wa_z1 + 1, f"레이저 최고 높이 {wa_z1:.0f} (판 위 끝 − 5)", color=C_LASER, fontsize=7)
servo_tag(ax, (pan_cm[1], (pan_cm[4] + pan_cm[5]) / 2), "ch0 pan", (10, 12))
servo_tag(ax, (tilt_cm[1], AXIS_H), "ch1 tilt", (10, 25.5))
servo_tag(ax, (sh_cm[0], (sh_cm[4] + sh_cm[5]) / 2), "어깨 (Pi)", (60, 6))
servo_tag(ax, (el_cm[0], (el_cm[4] + el_cm[5]) / 2), "팔꿈치 (Pi)", (58, 14))
ax.add_patch(Rectangle((PI_BOX[0], PI_BOX[4]), PI_BOX[1] - PI_BOX[0], PI_BOX[5] - PI_BOX[4],
                       fc=C_ELEC, ec="k", zorder=6))
ax.annotate("Raspberry Pi 3B\n+ PCA9685 #2\n(판 뒤, 표적기 전용)", xy=((PI_BOX[0] + PI_BOX[1]) / 2, PI_BOX[5]), xytext=(92, 24),
            fontsize=7, ha="center", arrowprops=dict(arrowstyle="->", lw=0.6), zorder=7)
dim(ax, (0, -6), (D_BOARD, -6), f"카메라 → 배경판 {D_BOARD:.0f} (가정 유지)", (0, -2.5))
dim(ax, (6, 0), (6, AXIS_H), f"광축 높이 {AXIS_H:.0f}", (5, -4), fs=8)
dim(ax, (90, 0), (90, BOARD_H), f"판 {BOARD_H:.0f}", (4, 0), fs=8)
dim(ax, (ball_x, 51), (bx0, 51), f"공 평면: 판 앞 {BALL_GAP:.1f} (적층 계산)", (-6, 3), fs=8)
ax.text(-18, 56, "작업자는 카메라 뒤 (레이저는 작업자 반대쪽을 향함)", fontsize=8,
        bbox=dict(fc=C_STOP, ec="k", boxstyle="round"))
ax.set_xlim(-20, 100); ax.set_ylim(-12, 62); ax.set_aspect("equal")
ax.set_xlabel("x (cm)"); ax.set_ylabel("z (cm)"); ax.grid(alpha=0.25)

# ---------------- ⑥ change list ----------------
ax = fig.add_subplot(gs[0, 2])
ax.axis("off")
ax.set_title("v2 → v3 바뀐 점", fontsize=12)
changes = [
    ("카메라", f"62°×37° 가정 → 130° 렌즈 (학생 11-03 03:54). 720p60 추정 화각 {FOV_N[0]:.0f}~{FOV_W[0]:.0f}° × "
              f"{FOV_N[1]:.0f}~{FOV_W[1]:.0f}°. 판 거리 {D_BOARD:.0f} 유지, 화면의 "
              f"{100 * (1 - BOARD_W / fr_n[0]):.0f}~{100 * (1 - BOARD_W / fr_w[0]):.0f}% 는 판 밖 → 마스킹"),
    ("받침 위치", f"받침 나사 자리 D = {D_BOARD:.0f} · {STAND_ALT[0]:.0f} · {STAND_ALT[1]:.0f} (좁은 화각 기준 최소 D ≈ {d_min:.0f})"),
    ("보드 분리", "Jetson = 카메라 · 레이저 (PCA9685 #1 ch0·ch1). Raspberry Pi 3B + PCA9685 #2 = 표적기 서보 2 개 전용, 판 뒤 "
                "(학생 11-07 02:06 · 02:18, 기종 11-08). "
                "두 보드는 LAN 으로만 연결 → 추적 코드가 표적기 명령을 물리적으로 못 읽음 (§8)"),
    ("표적기", f"점보 아이스크림 막대 {STICK_LEN:.0f}×{STICK_W:.0f}×{STICK_T:.0f} mm 2 개 (판매 표기, 실측 필요). "
              f"축 간격 {L1_MM:.0f} → 막대 {stick_need:.0f} mm 필요 (일반 114 mm 는 짧음)"),
    ("팔꿈치 혼 B", "확정 (학생 11-07 01:57): 서보 중앙에서 막대 2 를 카메라 기준 시계 방향 90°. 원 궤적 최대 반지름 4 → 약 10 cm"),
    ("모터 = 파랑", "MG90S 4 개: pan · tilt (Jetson 의 PCA9685 #1), 어깨 · 팔꿈치 (Pi 의 PCA9685 #2). 실제 크기, 가려진 부분은 점선"),
    ("적층 · 두께", f"판 → 공 중심 {D_BALL:.0f} mm (⑤-b). 두께 1.5~2 mm 에서 막대 1 앞뒤 처짐 약 {DEFL[2.0]:.1f}~{DEFL[1.5]:.1f} mm"),
    ("배선 · 안전", "표적기 서보선은 블록 · 판 관통 구멍으로 Pi 에 (1 m 연장선 없앰). 서보 5V 모듈 하나 + 차단 스위치 하나로 "
                  "서보 4 개 모두 차단. Pi 는 자기 micro-USB 전원. 작업자 = 카메라 뒤"),
    ("(선택)", "판 오른쪽 위 동기 LED: Pi 가 런 시작 때 깜빡임 → 표적기 로그와 카메라 시각 맞춤"),
]
y = 0.98
for head, body in changes:
    lines = textwrap.wrap(body, 56)
    ax.text(0.0, y, head, fontsize=10, fontweight="bold", va="top", transform=ax.transAxes,
            color=C_SERVO if head.startswith("모터") else "k")
    ax.text(0.17, y, "\n".join(lines), fontsize=9.2, va="top", transform=ax.transAxes, linespacing=1.4)
    y -= 0.041 * len(lines) + 0.022

# ---------------- ③ top view ----------------
ax = fig.add_subplot(gs[1, 0])
ax.set_title("③ 평면도 (위에서 본 모습)", fontsize=12)
ax.add_patch(Rectangle((PLANK_X0, -PLANK_W / 2), PLANK_X1 - PLANK_X0, PLANK_W, fc=C_WOOD, ec="k", alpha=0.5))
ax.add_patch(Rectangle((-4, -10), 1.8, 20, fc=C_WOOD, ec="k"))
for dx in (D_BOARD - STAND_ALT[0], D_BOARD - STAND_ALT[1]):
    ax.add_patch(Rectangle((dx - 4, -10), 1.8, 20, fc="none", ec="k", ls=":"))
    ax.text(dx - 3.1, -12.5, f"D={D_BOARD - dx:.0f}", fontsize=6.5, ha="center")
ax.text(-3.1, -12.5, f"D={D_BOARD:.0f}", fontsize=6.5, ha="center")
ax.add_patch(Rectangle((cam_box[0], cam_box[2]), 2.2, 3, fc=C_CAM, ec="k", zorder=3))
ax.add_patch(Rectangle((-15, -4), 10, 8, fc=C_ELEC, ec="k"))
ax.text(-10, 0, "Jetson", ha="center", va="center", fontsize=8, color="white")
ax.plot([-5, -2.2], [CAM_Y + 1, CAM_Y], color=C_CAM, lw=2)
ax.text(-9, -6.5, "CSI 케이블", fontsize=6.5, color=C_CAM, ha="center")
ax.add_patch(Rectangle((-14, 7), 6, 5, fc=C_ELEC, ec="k"))
ax.text(-11, 13.5, "PCA9685 (ch0·ch1)\n+ 서보 5V 모듈", ha="center", fontsize=7)
ax.plot([-8, 6, PI_BOX[0] + 1.2, PI_BOX[0] + 1.2], [9.5, PWR_Y, PWR_Y, PCA2_BOX[3]], color=C_PWR, lw=1.4, ls="--")
ax.text(40, 15.5, "서보 전원 5V·GND 2 가닥 (차단 스위치 경유, 약 1 m) → 판 아래 홈 → PCA9685 #2 V+", fontsize=7,
        color=C_PWR, ha="center")
ax.plot([D_BOARD - 1, PI_BOX[0] - 0.8, PCA2_BOX[0]], [0, 0, 7.0], color=C_EXT, lw=1.6)
ax.add_patch(Rectangle((PCA2_BOX[0], PCA2_BOX[2]), PCA2_BOX[1] - PCA2_BOX[0], PCA2_BOX[3] - PCA2_BOX[2],
                       fc=C_ELEC, ec="k", zorder=5))
ax.text(PCA2_BOX[1] + 0.5, (PCA2_BOX[2] + PCA2_BOX[3]) / 2, "PCA9685 #2\n(Pi I2C 1)", fontsize=6.5, va="center")
ax.add_patch(Rectangle((PI_BOX[0], PI_BOX[2]), PI_BOX[1] - PI_BOX[0], PI_BOX[3] - PI_BOX[2], fc=C_ELEC,
                       ec="k", zorder=5))
ax.text((PI_BOX[0] + PI_BOX[1]) / 2, PI_BOX[2] - 2, "Pi 3B\n(micro-USB\n5V 2.5A 별도)", fontsize=6.5, ha="center", va="top")
ax.text(40, -26, "Jetson ↔ Pi: LAN 만 (실시간 통신 없음)", fontsize=7, color=C_ELEC, ha="center")
ax.add_patch(Rectangle((bx0, -BOARD_W / 2), BOARD_T, BOARD_W, fc=C_BOARD, ec="k"))
for yb in (-BRACE_Y, BRACE_Y):
    ax.add_patch(Rectangle((bx1, yb - BRACE_T / 2), PLANK_X1 - bx1, BRACE_T, fc=C_WOOD, ec="k", zorder=4))
ax.plot([ball_x, ball_x], [-wa_h, wa_h], color=C_TARGET, ls="--", lw=1.2)
draw_top(ax, PARTS)
ax.add_patch(Circle((ball_x, ball_y), BALL_R_MM / 10, fc="white", ec="k", zorder=6))
for fov, ls in ((FOV_N, "-"), (FOV_W, "--")):
    hh = math.tan(math.radians(fov[0] / 2))
    for s in (1, -1):
        ax.plot([0, 48], [CAM_Y, CAM_Y + s * 48 * hh], color=C_CAM, lw=0.8, ls=ls)
ax.text(30, -48, f"카메라 수평 화각 {FOV_N[0]:.0f}°(실선) ~ {FOV_W[0]:.0f}°(점선), 추정\n판 밖은 마스킹",
        color=C_CAM, fontsize=8, ha="center")
for yt in (-wa_h, wa_h):
    ax.plot([2, D_BOARD], [LASER_Y, yt], color=C_LASER, lw=0.8, ls=":")
ax.text(60, 31, f"레이저 pan\n약 {pan_r:.0f}° ~ +{pan_l:.0f}°", color=C_LASER, fontsize=8)
servo_tag(ax, (pan_cm[0], LASER_Y), "ch0 pan", (-10, 22))
servo_tag(ax, (tilt_cm[1], (tilt_cm[2] + tilt_cm[3]) / 2), "ch1 tilt", (8, 24))
servo_tag(ax, ((sh_cm[0] + sh_cm[1]) / 2, sh_cm[3]), "어깨 (Pi)", (D_BOARD - 6, 24))
servo_tag(ax, ((el_cm[0] + el_cm[1]) / 2, el_cm[2]), "팔꿈치 (Pi)", (D_BOARD - 22, -22))
dim(ax, (6, CAM_Y), (6, LASER_Y), "기선 6", (4, 0), fs=8)
dim(ax, (95, -BOARD_W / 2), (95, BOARD_W / 2), f"판 폭 {BOARD_W:.0f}", (0, 20), fs=8)
ax.text(-12, -24, "arm 스위치 (레이저)\n+ 서보 전원 차단\n(손 닿는 곳)", fontsize=7.5, ha="center",
        bbox=dict(fc=C_STOP, ec="k", boxstyle="round"))
ax.annotate("", xy=(-19, 0), xytext=(-27, 0), arrowprops=dict(arrowstyle="->", lw=1.5))
ax.text(-23, 3, "작업자", fontsize=8, ha="center")
ax.text(ball_x - 3, -wa_h - 4, f"공 평면 (판 앞 {BALL_GAP:.1f})", color=C_TARGET, fontsize=7, ha="right")
ax.set_xlim(-28, 100); ax.set_ylim(-52, 52); ax.set_aspect("equal")
ax.set_xlabel("x (cm)"); ax.set_ylabel("y (cm, 카메라에서 볼 때 왼쪽 +)"); ax.grid(alpha=0.25)

# ---------------- ④ camera view ----------------
ax = fig.add_subplot(gs[1, 1])
ax.set_title("④ 카메라 시점 (판 거리 기준, 카메라에서 본 그대로) — 팔은 서보 중앙 자세", fontsize=12)
cam_h = -CAM_Y
fw, fh = fr_n[0] / 2, fr_n[1] / 2
ax.add_patch(Rectangle((cam_h - fw, AXIS_H - fh), 2 * fw, 2 * fh, fc="#e9f7f5", ec=C_CAM, lw=1.2,
                       hatch="//", alpha=0.6))
ax.text(cam_h - fw + 1, AXIS_H + fh - 3.5,
        f"좁은 경우 화면 {fr_n[0]:.0f}×{fr_n[1]:.0f} (넓은 경우 {fr_w[0]:.0f}×{fr_w[1]:.0f}, 그림 밖)",
        color=C_CAM, fontsize=8)
ax.text(cam_h - fw + 1, AXIS_H - fh + 1.5, "빗금 = 판 밖 → 마스킹", color=C_CAM, fontsize=8)
ax.add_patch(Rectangle((-BOARD_W / 2, 0), BOARD_W, BOARD_H, fc=C_BOARD, ec="k", zorder=2))
ax.add_patch(Rectangle((-wa_h, wa_z0), 2 * wa_h, wa_z1 - wa_z0, fc="none", ec=C_TARGET, ls="--",
                       lw=1.2, zorder=3))
ax.text(-wa_h, wa_z1 + 1, f"작업 영역 {2 * wa_h:.0f}×{wa_z1 - wa_z0:.0f} (레이저 허용 범위)",
        color=C_TARGET, fontsize=7.5, ha="left", zorder=3)
ax.contourf(GH, GZ, REACH.astype(float), levels=[0.5, 1.5], colors=[C_REACH], alpha=0.35, zorder=3)
ax.text(-22.5, 33, "공이 갈 수 있는 영역", color=C_REACH, fontsize=7.5, zorder=4)
ax.plot(circ_h, circ_z, color=C_TARGET, ls=":", lw=1.4, zorder=4)
ax.plot(f8_h, f8_z, color="#b8f0a0", ls=":", lw=1.4, zorder=4)
ax.text(CIRC_C[0] + CIRC_R + 0.5, CIRC_C[1] + 5, f"원 r={CIRC_R:.0f}", color=C_TARGET, fontsize=7, zorder=4)
draw_front_mm(ax, scale=0.1, origin=(SH_H, SH_Z), zbase=5)
servo_tag(ax, (SH_H - 1.2, SH_Z), "어깨 (Pi)", (-14, -6))
servo_tag(ax, (SH_H, SH_Z + L1 - 1.0), "팔꿈치 (Pi)", (-14, 13))
ax.plot([-LASER_Y], [AXIS_H], "o", color=C_LASER, ms=5, zorder=8)
ax.text(-LASER_Y - 1, AXIS_H + 1.5, "레이저", color=C_LASER, fontsize=7, ha="right", zorder=8)
ax.plot([cam_h], [AXIS_H], "+", color=C_CAM, ms=12, mew=2, zorder=8)
ax.plot([BOARD_W / 2 - 2], [BOARD_H - 2], "o", color="#ffd400", ms=6, zorder=6)
ax.text(BOARD_W / 2 + 1.5, BOARD_H - 2, "(선택) 동기 LED (Pi)", color="#8a6d00", fontsize=7,
        ha="left", va="center", zorder=6)
ax.plot([-72, 76], [wa_z1, wa_z1], color=C_LASER, lw=0.6, ls="-.", zorder=3)
ax.text(-58, wa_z1 + 1, "레이저 최고 높이", color=C_LASER, fontsize=7)
ax.set_xlim(-72, 76); ax.set_ylim(-16, 56); ax.set_aspect("equal")
ax.set_xlabel("가로 (cm, 카메라에서 볼 때 오른쪽 +)"); ax.set_ylabel("높이 z (cm)"); ax.grid(alpha=0.25)

# ---------------- ⑤ arm detail (mm) ----------------
sub = gs[1, 2].subgridspec(1, 2, width_ratios=[1.35, 1], wspace=0.25)
ax = fig.add_subplot(sub[0, 0])
ax.set_title("⑤-a 표적기 정면 (카메라 쪽), mm\n서보 중앙 (1500 µs) 자세 = 혼 붙이는 자세", fontsize=11)
ax.add_patch(Rectangle((-60, -30), 240, 230, fc=C_BOARD, ec="none", alpha=0.15))
ax.plot([-60, 180], [-30, -30], color="k", lw=1.5)
ax.text(175, -27, "판 아래 끝", fontsize=7, ha="right", va="bottom")
draw_front_mm(ax, zbase=3)
ax.add_patch(Arc((0, 0), 90, 90, theta1=Q1_LIM[0], theta2=Q1_LIM[1], color=C_SERVO, lw=1.2, ls="--", zorder=8))
ax.add_patch(Arc((0, L1_MM), 70, 70, theta1=90 + Q2_LIM[0], theta2=90 + Q2_LIM[1], color=C_SERVO, lw=1.2,
                 ls="--", zorder=8))
ax.text(-40, 52, f"어깨 {Q1_LIM[0]:.0f}°~{Q1_LIM[1]:.0f}°", color=C_SERVO, fontsize=7.5, ha="center")
ax.text(42, L1_MM - 40, f"팔꿈치\n{Q2_LIM[0]:.0f}°~{Q2_LIM[1]:.0f}°", color=C_SERVO, fontsize=7.5)
servo_tag(ax, (-12, 0), "어깨 MG90S · Pi", (-30, -18), fs=7)
servo_tag(ax, (0, L1_MM - 10), "팔꿈치 MG90S · Pi", (-38, 112), fs=7)
ax.add_patch(Circle(CABLE_HOLE_MM[:2], CABLE_HOLE_MM[2], fc="none", ec=C_EXT, lw=1.4, ls="--", zorder=9))
ax.annotate("케이블 구멍 Ø10\n(블록 · 판 관통 → 판 뒤 Pi)", xy=CABLE_HOLE_MM[:2], xytext=(75, 12), fontsize=7,
            color=C_EXT, arrowprops=dict(arrowstyle="->", color=C_EXT, lw=0.8), zorder=9)
dim(ax, (-22, 0), (-22, L1_MM), f"L1 {L1_MM:.0f}", fs=7.5)
dim(ax, (0, L1_MM + 32), (L2_MM, L1_MM + 32), f"L2 {L2_MM:.0f}", fs=7.5)
dim(ax, (-STICK_W / 2, 70), (STICK_W / 2, 70), f"{STICK_W:.0f}", (0, 6), fs=7)
ax.text(28, 60, f"막대 1: {BACK:.0f} + {L1_MM:.0f} + {FRONT:.0f}\n= {stick_need:.0f} mm",
        fontsize=7.5, color="#7a5a20")
ax.text(60, L1_MM - 22, f"막대 2 → 공", fontsize=7.5, color="#7a5a20")
ax.set_xlim(-60, 180); ax.set_ylim(-35, 200); ax.set_aspect("equal")
ax.set_xlabel("가로 (mm, 어깨 축 기준)"); ax.set_ylabel("높이 (mm, 어깨 축 기준)"); ax.grid(alpha=0.2)

ax = fig.add_subplot(sub[0, 1])
ax.set_title("⑤-b 옆 단면 (적층), mm\n판 → 공 중심 " f"{D_BALL:.0f}", fontsize=11)
ax.add_patch(Rectangle((-18, -30), 18, 230, fc=C_BOARD, ec="k"))
ax.text(-9, 185, "판", color="white", ha="center", fontsize=8)
for n, d, h, z, k in ARM_PARTS:
    ax.add_patch(Rectangle((d[0], z[0]), d[1] - d[0], z[1] - z[0], fc=KIND_COLOR[k], ec="k", lw=0.6,
                           zorder=4 if k != "tab" else 3))
ax.add_patch(Circle((D_BALL, BALL_HZ_MM[1]), BALL_R_MM, fc="white", ec="k", zorder=5))
ax.plot([D_STICK2[1], D_BALL], [L1_MM, L1_MM], color="#7a5a20", lw=1.5, zorder=6)
servo_tag(ax, ((D_SH_BODY[0] + D_SH_BODY[1]) / 2, 0), "어깨", (60, -18), fs=7)
servo_tag(ax, ((D_EL_BODY[0] + D_EL_BODY[1]) / 2, L1_MM - 8), "팔꿈치", (30, 105), fs=7)
_hz = CABLE_HOLE_MM[1]
ax.add_patch(Rectangle((-18, _hz - 5), 18 + BLOCK_T, 10, fc="white", ec=C_EXT, lw=0.8, ls="--", zorder=6))
ax.plot([D_SH_BODY[0] + 2, BLOCK_T + 0.5, -27], [-SV_W / 2, _hz, _hz], color=C_EXT, lw=1.6, zorder=7)
ax.text(-27, _hz + 6, "← Pi", color=C_EXT, fontsize=7, zorder=7)
layers = [("블록", BLOCK_T), ("테이프", TAPE), ("어깨 서보", SV_H), ("혼", HORN_TOP), ("막대 1", STICK_T),
          ("테이프", TAPE), ("팔꿈치 서보", SV_H), ("혼", HORN_TOP), ("막대 2", STICK_T),
          ("꼬치 여유", BALL_STANDOFF), ("공 반지름", BALL_R_MM)]
ax.text(60, 108, "\n".join(f"{n} {v:g}" for n, v in layers) + f"\n= {D_BALL:.1f}", fontsize=7, va="top",
        bbox=dict(fc="white", ec="#bbbbbb", alpha=0.9))
dim(ax, (0, -24), (D_BALL, -24), f"{D_BALL:.0f}", fs=7.5)
ax.annotate("카메라 쪽 →", xy=(128, 192), fontsize=7.5, ha="right")
ax.set_xlim(-30, 130); ax.set_ylim(-35, 200); ax.set_aspect("equal")
ax.set_xlabel("판에서 거리 (mm)"); ax.grid(alpha=0.2)

notes = (
    "가정 · 확인 필요 (치수는 모두 이 파일 맨 위 변수)\n"
    f"• 막대: 점보 아이스크림 · 공예 막대 판매 표기 150~153 × 18~19 × 1.5~2 mm → 실물을 재서 STICK_* 수정. 서보 크기는 cad/arm_cad.py 의 MG90S 근사값 → 실물 실측\n"
    f"• 렌즈: 130° 를 대각 화각 · 등거리 투영으로 가정. 720p60 모드가 가운데 크롭인지 전폭 축소인지에 따라 {FOV_N[0]:.0f}° 또는 {FOV_W[0]:.0f}° → 체커보드 실측 후 D 확정\n"
    f"• 공 평면(판 앞 {BALL_GAP:.1f})에서 1 px ≈ {mpp_n:.1f}~{mpp_w:.1f} mm, 서보 한 단계 {STEP_DEG}° ≈ {step_mm:.1f} mm (서보 매핑 측정으로 확정). 명중 반지름 r = 20 mm\n"
    f"• 관절 한계 (어깨 {Q1_LIM[0]:.0f}~{Q1_LIM[1]:.0f}°, 팔꿈치 {Q2_LIM[0]:.0f}~{Q2_LIM[1]:.0f}°) 는 가정, hw/limits.py 에만 두고 바꿀 때 계획 승인 (§3-2). "
    f"처짐 계산은 자작나무 E = 10 GPa · 끝 질량 {M_TIP:.0f} g 가정\n"
    "• Pi: Raspberry Pi 3B (학생 11-08). PCA9685 #2 는 Pi I2C 버스 1 (핀 1 3.3V · 3 SDA · 5 SCL · 6 GND, 0x40), V+ 는 서보 5V 모듈. 팔꿈치 서보선 약 25 cm 필요\n"
    "• 표적기 명령 로그는 평가 전용 · 막대 · 서보 · 블록은 무광 검정 · 레이저는 판 위 끝 − 5 아래, 판이 빛을 막음 · 서보 4 개 → 5V 모듈 3A 이상 권장"
)
fig.text(0.5, 0.006, notes, ha="center", va="bottom", fontsize=9.5,
         bbox=dict(fc="#fffbe6", ec="#c9a227", boxstyle="round,pad=0.6"))

out = Path(__file__).resolve().parent.parent / "images" / "rig_sketch_v3.png"
fig.savefig(out, dpi=110)
print(out)
