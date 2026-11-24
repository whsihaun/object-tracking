"""Rig layout sketch v4: v3 with the electronics of 2026-11-21 / 22 placed on the rig.

Changes from v3 (v3 file and image are kept unchanged):
- power: no shared 5 V module, single kill switch or 1 m servo power run. Each side has its own
  9 V 1 A adapter + YwRobot 545043 breadboard power module (student 2026-11-22); the module's ON/OFF
  switch cuts that side's servo power (mover side: operator stands beside the rig, recommended, not decided)
- each side: one full-size breadboard with the module at one end and a T-type GPIO board + 40-pin ribbon
  (student 2026-11-22); Jetson side also carries Q1 2N7000, R1-R3 and the arm switch S1 (circuit v1.1)
- Jetson side: breadboard, S1 and module behind the camera stand (within reach); PCA9685 #1 on the plank
  in front of the stand (servo leads stay short, below the camera view); cable hole in the stand (proposal)
- sync LED (time alignment A + B, student 2026-11-22): bottom margin of the board, right of centre and
  between the braces, legs through a small hole to the Pi breadboard
- breadboard, T-board, module sizes are common product sizes (assumptions) until measured

Changes from v2 (kept from v3):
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
Run: python3 docs/design/cad/rig_sketch_v4.py   (matplotlib, numpy) -> docs/design/images/rig_sketch_v4.png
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
STAND_X0, STAND_X1, STAND_HW = -4.0, -2.2, 10.0   # camera stand (front face at x = -2.2)

# --- electronics footprints (cm, assumptions: common product sizes until measured) ---
BB_L, BB_W = 16.5, 5.5                     # full-size breadboard (830 tie points)
YW_L, YW_W = 3.5, 5.3                      # YwRobot 545043 along the breadboard / across it
TB_L, TB_W = 6.5, 5.0                      # T-type GPIO board on the breadboard
JET_L, JET_W = 8.0, 10.0                   # Orin Nano devkit 100 x 79 mm, turned (8 along x)
PCA_L, PCA_W = 6.2, 2.5                    # PCA9685 board (Adafruit 62.5 x 25.4 mm)
RIBBON_LEN = 20.0                          # 40-pin ribbon (assumption)
SERVO_LEAD = 25.0                          # MG90S lead (assumption)
JUMPER_LEN = 20.0                          # one jumper wire (assumption)
STAND_HOLE = (6.0, 2.0)                    # proposal: cable hole through the camera stand (y, z), dia 10 mm
LED_H, LED_Z = 11.0, 2.5                   # sync LED on the board face: camera's right of centre, bottom margin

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
CABLE_HOLE_MM = (-20.0, -15.0, 5.0)        # h, z rel. shoulder, radius: through block + board
BRACE_IN = BRACE_Y - BRACE_T / 2           # inner face of the braces
assert BRACE_Y + BRACE_T / 2 <= PLANK_W / 2, "brace hangs off the plank"

# ---------------- electronics layout (rig cm boxes: x0, x1, y0, y1, z0, z1) ----------------
# Jetson side, behind the camera stand (operator side, within reach)
JET_BOX = (-15.5, -15.5 + JET_L, -15.0, -15.0 + JET_W, 0.0, 2.5)
BBJ_BOX = (-10.0, -10.0 + BB_W, -4.0, -4.0 + BB_L, 0.0, 1.0)
YWJ_BOX = (BBJ_BOX[0] + 0.1, BBJ_BOX[1] - 0.1, BBJ_BOX[3] - YW_L, BBJ_BOX[3], 1.0, 2.6)   # switch end = operator side
TBJ_BOX = (BBJ_BOX[0] + 0.25, BBJ_BOX[1] - 0.25, -3.5, -3.5 + TB_L, 1.0, 1.8)
S1_BOX = (-15.5, -12.5, 3.0, 6.0, 0.0, 2.5)                                             # arm switch S1
# in front of the stand, on the plank below the camera view: short servo leads to the pan-tilt
PCA1_BOX = (-1.9, -1.9 + PCA_L, 5.5, 5.5 + PCA_W, 0.0, 1.2)
# mover side, behind the board between the braces
_bb = D_BOARD + BOARD_T
BBP_BOX = (_bb + 1.2, _bb + 1.2 + BB_W, -12.5, -12.5 + BB_L, 0.0, 1.0)
YWP_BOX = (BBP_BOX[0] + 0.1, BBP_BOX[1] - 0.1, BBP_BOX[2], BBP_BOX[2] + YW_L, 1.0, 2.6)   # switch toward the right edge
TBP_BOX = (BBP_BOX[0] + 0.25, BBP_BOX[1] - 0.25, -5.5, -5.5 + TB_L, 1.0, 1.8)
PI_BOX = (89.5, 89.5 + 5.6, 3.5, 3.5 + 8.5, 0.3, 1.9)                                   # Raspberry Pi 3B, turned
PCA2_BOX = (89.5, 89.5 + PCA_W, -6.5, -6.5 + PCA_L, 0.3, 1.5)                          # PCA9685 #2 (Pi I2C bus 1)
LAYOUT = dict(JET=JET_BOX, BBJ=BBJ_BOX, YWJ=YWJ_BOX, TBJ=TBJ_BOX, S1=S1_BOX, PCA1=PCA1_BOX,
              BBP=BBP_BOX, YWP=YWP_BOX, TBP=TBP_BOX, PI=PI_BOX, PCA2=PCA2_BOX)
ON_PLANK = ("JET", "BBJ", "S1", "PCA1", "BBP", "PI", "PCA2")
ON_BOARD = (("YWJ", "BBJ"), ("TBJ", "BBJ"), ("YWP", "BBP"), ("TBP", "BBP"))


def overlap(a, b):
    return a[0] < b[1] and b[0] < a[1] and a[2] < b[3] and b[2] < a[3]


def path_len(*pts):
    return sum(math.dist(p, q) for p, q in zip(pts, pts[1:]))


def check_layout(lay):
    stand = (STAND_X0, STAND_X1, -STAND_HW, STAND_HW)
    for i, a in enumerate(ON_PLANK):
        x0, x1, y0, y1 = lay[a][:4]
        assert PLANK_X0 <= x0 and x1 <= PLANK_X1 and -PLANK_W / 2 <= y0 and y1 <= PLANK_W / 2, f"{a} off the plank"
        assert not overlap(lay[a], stand), f"{a} hits the camera stand"
        for b in ON_PLANK[i + 1:]:
            assert not overlap(lay[a], lay[b]), f"{a} overlaps {b}"
    for part, base in ON_BOARD:
        p, q = lay[part], lay[base]
        assert q[0] <= p[0] and p[1] <= q[1] and q[2] <= p[2] and p[3] <= q[3], f"{part} not on {base}"
    assert not overlap(lay["YWJ"], lay["TBJ"]) and not overlap(lay["YWP"], lay["TBP"]), "module overlaps T-board"
    for k in ("JET", "BBJ", "S1"):
        assert lay[k][1] <= STAND_X0, f"{k} must sit behind the camera stand (operator side)"
    for k in ("BBP", "PI", "PCA2"):
        assert lay[k][0] >= D_BOARD + BOARD_T and -BRACE_IN <= lay[k][2] and lay[k][3] <= BRACE_IN, \
            f"{k} must sit behind the board between the braces"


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

# ---------------- electronics checks and cable runs ----------------
check_layout(LAYOUT)
_bad = dict(LAYOUT, PCA2=(PI_BOX[0], PI_BOX[0] + PCA_W, 4.0, 4.0 + PCA_L, 0.3, 1.5))   # PCA9685 #2 on the Pi
try:
    check_layout(_bad)
except AssertionError as _e:
    print(f"positive control caught: {_e}")
else:
    raise SystemExit("positive control NOT caught: overlapping parts passed the layout check")
_z_view = AXIS_H - PCA1_BOX[1] * math.tan(math.radians(FOV_W[1] / 2))   # lowest visible z above PCA9685 #1
assert PCA1_BOX[5] < _z_view, "PCA9685 #1 would be visible to the camera"
assert LED_Z < wa_z0 and abs(LED_H) + 1.0 < BRACE_IN and abs(LED_H - SH_H) > 5.0, \
    "sync LED must sit below the work area, between the braces, clear of the shoulder block"
_pca1_ch = (PCA1_BOX[0] + 3.1, PCA1_BOX[2], 1.2)
_hole = (STAND_X1, STAND_HOLE[0], STAND_HOLE[1])
CABLES = {
    "리본 (젯슨 → T형 보드)": (path_len(((JET_BOX[0] + JET_BOX[1]) / 2, JET_BOX[3], 2.5),
                                    ((TBJ_BOX[0] + TBJ_BOX[1]) / 2, JET_BOX[3], 2.0),
                                    ((TBJ_BOX[0] + TBJ_BOX[1]) / 2, TBJ_BOX[2], 1.8)), RIBBON_LEN),
    "리본 (Pi → T형 보드)": (path_len((PI_BOX[0] + 0.3, (PI_BOX[2] + PI_BOX[3]) / 2, 1.9),
                                   ((TBP_BOX[0] + TBP_BOX[1]) / 2, (PI_BOX[2] + PI_BOX[3]) / 2, 1.8),
                                   ((TBP_BOX[0] + TBP_BOX[1]) / 2, TBP_BOX[3], 1.8)), RIBBON_LEN),
    "pan 서보선 → PCA9685 #1": (path_len((STAND_X1 + 0.2, LASER_Y, 15.9), (STAND_X1 + 0.2, LASER_Y, 1.2), _pca1_ch),
                               SERVO_LEAD),
    "tilt 서보선 → PCA9685 #1": (path_len((STAND_X1 + 0.2, LASER_Y + 2.0, AXIS_H - 0.6),
                                        (STAND_X1 + 0.2, LASER_Y + 2.0, 1.2), _pca1_ch), SERVO_LEAD),
    "I2C 4 가닥 (브레드보드 → 받침 구멍 → PCA9685 #1)": (path_len((BBJ_BOX[1], STAND_HOLE[0] + 1, 1.0), _hole,
                                                          (PCA1_BOX[0], PCA1_BOX[2] + 1.2, 1.2)), JUMPER_LEN),
    "서보 전원 (YwRobot → 받침 구멍 → PCA9685 #1 단자대)": (path_len(((YWJ_BOX[0] + YWJ_BOX[1]) / 2, YWJ_BOX[2], 2.6),
                                                            _hole, (PCA1_BOX[0] + 1.5, PCA1_BOX[3], 1.2)), JUMPER_LEN),
    "레이저 선 (브레드보드 → 받침 구멍 → 레이저)": (path_len((BBJ_BOX[1], STAND_HOLE[0] + 1, 1.0), _hole,
                                                    (STAND_X1, LASER_Y, 15.4), (1.0, LASER_Y, AXIS_H)), 2 * JUMPER_LEN),
    "동기 LED 선 (Pi 브레드보드 → 판 구멍)": (path_len((BBP_BOX[0], 2.5, 1.0), (_bb + 0.5, 2.5, 1.0),
                                                 (_bb + 0.5, -LED_H, LED_Z), (_bb, -LED_H, LED_Z)), JUMPER_LEN),
}
for _name, (_len, _avail) in CABLES.items():
    assert _len <= _avail, f"{_name}: needs {_len:.0f} cm > {_avail:.0f} cm"
    print(f"cable {_name}: {_len:.0f} cm of {_avail:.0f}")

print(f"FOV narrow {FOV_N[0]:.0f}x{FOV_N[1]:.0f}  wide {FOV_W[0]:.0f}x{FOV_W[1]:.0f} deg")
print(f"frame at board narrow {fr_n[0]:.0f}x{fr_n[1]:.0f}  wide {fr_w[0]:.0f}x{fr_w[1]:.0f} cm")
print(f"board -> ball centre {D_BALL:.1f} mm; stick needed {stick_need:.0f} of {STICK_LEN:.0f} mm")
print(f"stick 1 out-of-plane deflection: t=1.5 {DEFL[1.5]:.2f} mm, t=2.0 {DEFL[2.0]:.2f} mm")
print(f"mm/px at ball plane {mpp_n:.2f} .. {mpp_w:.2f}; servo step {step_mm:.1f} mm; D_min {d_min:.1f} cm")
print(f"workspace {AREA:.0f} cm2")

# ---------------- drawing helpers ----------------
C_WOOD, C_BOARD, C_CAM, C_LASER = "#d8b98a", "#f2f2f2", "#12a39a", "#d62828"   # board: matte white (2026-11-25)
C_BALL = "#f28c28"                                                            # orange ball (2026-11-25)
C_ELEC, C_TARGET, C_SERVO, C_TAB = "#3a9d5d", "#f2a541", "#1f5fd6", "#9db8ee"
C_ARM_STICK, C_HUB = "#c9a46a", "#e8e8e8"
C_EXT, C_STOP, C_REACH, C_PWR = "#8e44ad", "#ffe9a8", "#7fd1ae", "#b9770e"
KIND_COLOR = {"wood": C_WOOD, "tab": C_TAB, "servo": C_SERVO, "hub": C_HUB, "stick": C_ARM_STICK,
              "laser": C_LASER}
C_BB, C_YW, C_TB, C_PCA = "#f4f1ea", "#23262f", "#1f4fa0", "#2f62c9"
ELEC_COLOR = dict(JET=C_ELEC, BBJ=C_BB, YWJ=C_YW, TBJ=C_TB, S1=C_STOP, PCA1=C_PCA,
                  BBP=C_BB, YWP=C_YW, TBP=C_TB, PI=C_ELEC, PCA2=C_PCA)
ELEC_DRAW_ORDER = ("JET", "BBJ", "S1", "PCA1", "BBP", "PI", "PCA2", "YWJ", "TBJ", "YWP", "TBP")


def draw_elec_top(ax):
    for k in ELEC_DRAW_ORDER:
        x0, x1, y0, y1 = LAYOUT[k][:4]
        ax.add_patch(Rectangle((x0, y0), x1 - x0, y1 - y0, fc=ELEC_COLOR[k], ec="k", lw=0.6, zorder=5))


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
                        BALL_R_MM * scale, fc=C_BALL, ec="k", zorder=zbase + 1))


fig = plt.figure(figsize=(25, 22.5))
gs = fig.add_gridspec(3, 3, left=0.03, right=0.99, top=0.95, bottom=0.085, hspace=0.18, wspace=0.12,
                      height_ratios=[1, 1, 0.9])
fig.suptitle("Object Tracking 리그 스케치 v4 — v3 + 전자부품 배치 (쪽마다 9V 1A · YwRobot · 브레드보드 · T형 보드, 동기 LED)   "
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
box3d(ax3, STAND_X0, STAND_X1, -STAND_HW, STAND_HW, 0, AXIS_H + 6, C_WOOD, 0.9, 3)
for _k in ("JET", "BBJ", "S1", "YWJ", "TBJ", "PCA1"):
    box3d(ax3, *LAYOUT[_k], ELEC_COLOR[_k], 0.95, 3)
box3d(ax3, *cam_box, C_CAM, 0.9, 4)
for i, (n, b, c) in enumerate(sorted(PARTS, key=lambda p: -p[1][0])):
    box3d(ax3, *b, c, 0.95, 5 + i)
ax3.scatter([ball_x], [ball_y], [ball_z], s=140, color=C_BALL, edgecolor="k", zorder=40)
ax3.plot([1.5, ball_x], [LASER_Y, ball_y], [AXIS_H, ball_z], color=C_LASER, lw=1, ls="--", zorder=41)
for _k in ("BBP", "YWP", "TBP", "PI", "PCA2"):
    box3d(ax3, *LAYOUT[_k], ELEC_COLOR[_k], 0.9, 1)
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
ax.add_patch(Rectangle((STAND_X0, 0), STAND_X1 - STAND_X0, AXIS_H + 6, fc=C_WOOD, ec="k"))
for _k in sorted(LAYOUT, key=lambda k: LAYOUT[k][4]):
    _b = LAYOUT[_k]
    ax.add_patch(Rectangle((_b[0], _b[4]), _b[1] - _b[0], _b[5] - _b[4], fc=ELEC_COLOR[_k], ec="k", lw=0.5, zorder=5))
ax.add_patch(Circle((STAND_X0 + 0.9, STAND_HOLE[1]), 0.5, fc="white", ec=C_EXT, lw=1.0, zorder=6))
ax.text(-10, 4.0, "Jetson · 브레드보드\n· S1 (받침 뒤)", ha="center", fontsize=7)
ax.annotate("PCA9685 #1 (받침 앞 바닥)", xy=((PCA1_BOX[0] + PCA1_BOX[1]) / 2, PCA1_BOX[5]), xytext=(14, 2.2),
            fontsize=7, ha="left", arrowprops=dict(arrowstyle="->", lw=0.6), zorder=7)
ax.add_patch(Rectangle((bx0, 0), BOARD_T, BOARD_H, fc=C_BOARD, ec="k"))
ax.add_patch(Polygon([(bx1, 0), (PLANK_X1, 0), (bx1, BRACE_H)], fc=C_WOOD, ec="k"))
ax.add_patch(Rectangle((cam_box[0], cam_box[4]), 2.2, 3, fc=C_CAM, ec="k", zorder=3))
draw_side(ax, PARTS)
ax.add_patch(Circle((ball_x, ball_z), BALL_R_MM / 10, fc=C_BALL, ec="k", zorder=6))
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
ax.annotate("Raspberry Pi 3B\n+ PCA9685 #2\n+ 브레드보드 · YwRobot\n(판 뒤, 표적기 전용)",
            xy=((PI_BOX[0] + PI_BOX[1]) / 2, PI_BOX[5]), xytext=(91, 24),
            fontsize=7, ha="center", arrowprops=dict(arrowstyle="->", lw=0.6), zorder=7)
ax.plot([bx0 - 0.3], [LED_Z], "o", color="#ffd400", mec="k", ms=5, zorder=8)
ax.annotate("동기 LED", xy=(bx0 - 0.3, LED_Z), xytext=(66, 3.5), fontsize=7, color="#8a6d00",
            arrowprops=dict(arrowstyle="->", lw=0.6, color="#8a6d00"), zorder=8)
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
ax.set_title("v3 → v4 바뀐 점 (기구 · 광학은 v3 그대로)", fontsize=12)
changes = [
    ("서보 전원", "공용 5V 모듈 · 차단 스위치 하나 · 판 뒤로 가는 1 m 전원선 → 쪽마다 9V 1A 어댑터 + YwRobot 545043 "
                "(학생 11-22). 모듈 ON/OFF 가 그쪽 서보 전원 차단 (§3-3). 레이저 5 V 도 젯슨 쪽 모듈에서 받아 함께 끊김"),
    ("표적기 차단", "표적기 쪽 모듈 스위치는 판 뒤 오른쪽 → 표적기를 돌릴 때 작업자가 리그 옆에 섬 (추천, 확정 전)"),
    ("연결", "쪽마다 풀사이즈 브레드보드 1 개 (한쪽 끝 YwRobot, 가운데 T형 확장 보드 + 40핀 리본, 학생 11-22). "
           "젯슨에서 T형 인쇄 「GPIO5」 = 핀 29 (레이저), 「GPIO6」 = 핀 31 (arm)"),
    ("젯슨 쪽 배치", "Jetson · 브레드보드 · S1 · YwRobot 은 받침 뒤 (손 닿는 곳). PCA9685 #1 은 받침 앞 바닥판 "
                   "(서보선이 짧고 카메라 시야 아래). 받침 아래 배선 구멍 Ø10 (제안)"),
    ("레이저 구동", "2N7000 + 100 kΩ, arm 감지 핀 31 + 1 kΩ · 100 kΩ (회로도 v1.1). arm 스위치 S1 의 종류는 확인 중"),
    ("동기 LED", f"판 위 오른쪽 → 판 아래 여백, 가운데에서 오른쪽 {LED_H:.0f} cm (보강재 안쪽, 작업 영역 밖). "
               "판에 작은 구멍 → LED 다리 → 점퍼 1 개로 Pi 브레드보드 (330 Ω). 시각 맞춤 A + B (학생 11-22)"),
    ("크기", f"브레드보드 {BB_L}×{BB_W}, T형 보드 {TB_L}×{TB_W}, YwRobot {YW_W}×{YW_L}, 리본 {RIBBON_LEN:.0f}, "
           f"서보선 {SERVO_LEAD:.0f}, 점퍼 {JUMPER_LEN:.0f} cm 는 흔한 제품 치수 가정 → 실측"),
    ("모터 = 파랑", "MG90S 4 개: pan · tilt (Jetson 의 PCA9685 #1), 어깨 · 팔꿈치 (Pi 의 PCA9685 #2). 실제 크기, 가려진 부분은 점선"),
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
draw_elec_top(ax)
ax.plot([bx0 - 0.4], [-LED_H], "o", color="#ffd400", mec="k", ms=5, zorder=8)
ax.text(-22, 12, "⑦ 확대", fontsize=7.5, ha="center", fontweight="bold")
ax.text(88.5, -18.5, "⑧ 확대", fontsize=7.5, ha="center", fontweight="bold")
ax.text(40, -26, "Jetson ↔ Pi: LAN 만 (실시간 통신 없음)", fontsize=7, color=C_ELEC, ha="center")
ax.add_patch(Rectangle((bx0, -BOARD_W / 2), BOARD_T, BOARD_W, fc=C_BOARD, ec="k"))
for yb in (-BRACE_Y, BRACE_Y):
    ax.add_patch(Rectangle((bx1, yb - BRACE_T / 2), PLANK_X1 - bx1, BRACE_T, fc=C_WOOD, ec="k", zorder=4))
ax.plot([ball_x, ball_x], [-wa_h, wa_h], color=C_TARGET, ls="--", lw=1.2)
draw_top(ax, PARTS)
ax.add_patch(Circle((ball_x, ball_y), BALL_R_MM / 10, fc=C_BALL, ec="k", zorder=6))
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
ax.text(-12, -24, "S1 arm 스위치 · YwRobot 스위치\n(서보 · 레이저 전원 차단, 손 닿는 곳)", fontsize=7.5, ha="center",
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
ax.plot([LED_H], [LED_Z], "o", color="#ffd400", mec="k", ms=6, zorder=9)
ax.annotate("동기 LED (Pi, A안)\n작업 영역 밖 · 레이저 검출에서 가림", xy=(LED_H, LED_Z), xytext=(BOARD_W / 2 + 1.5, -6),
            color="#8a6d00", fontsize=7, ha="left", va="center", zorder=9,
            arrowprops=dict(arrowstyle="->", color="#8a6d00", lw=0.8))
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
ax.text(-9, 185, "판", color="k", ha="center", fontsize=8)
for n, d, h, z, k in ARM_PARTS:
    ax.add_patch(Rectangle((d[0], z[0]), d[1] - d[0], z[1] - z[0], fc=KIND_COLOR[k], ec="k", lw=0.6,
                           zorder=4 if k != "tab" else 3))
ax.add_patch(Circle((D_BALL, BALL_HZ_MM[1]), BALL_R_MM, fc=C_BALL, ec="k", zorder=5))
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

# ---------------- ⑦ ⑧ electronics close-ups, ⑨ cable runs ----------------
C_RIB, C_I2C, C_P5, C_LASW, C_LEDW = "#7f7f7f", "#1f5fd6", "#d62828", "#e4572e", "#c9a200"


def zoom_base(ax, xlim, ylim, title):
    ax.set_title(title, fontsize=12)
    ax.add_patch(Rectangle((PLANK_X0, -PLANK_W / 2), PLANK_X1 - PLANK_X0, PLANK_W, fc=C_WOOD, ec="k", alpha=0.45))
    ax.set_xlim(*xlim); ax.set_ylim(*ylim); ax.set_aspect("equal")
    ax.set_xlabel("x (cm)"); ax.set_ylabel("y (cm, 카메라에서 볼 때 왼쪽 +)"); ax.grid(alpha=0.2)


def label(ax, key, text, color="k", dx=0.0, dy=0.0, fs=7.5, **kw):
    x0, x1, y0, y1 = LAYOUT[key][:4]
    ax.text((x0 + x1) / 2 + dx, (y0 + y1) / 2 + dy, text, ha="center", va="center", fontsize=fs, color=color,
            zorder=9, linespacing=1.25, **kw)


def run(ax, pts, color, lw=1.8, ls="-", z=7):
    xs, ys = zip(*pts)
    ax.plot(xs, ys, color=color, lw=lw, ls=ls, zorder=z, solid_capstyle="round")


# ⑦ Jetson side
ax = fig.add_subplot(gs[2, 0])
zoom_base(ax, (-19, 9), (-17, 17), "⑦ 젯슨 쪽 전자부품 (위에서, 확대) — 크기는 가정")
ax.add_patch(Rectangle((STAND_X0, -STAND_HW), STAND_X1 - STAND_X0, 2 * STAND_HW, fc=C_WOOD, ec="k", zorder=4))
ax.add_patch(Rectangle((cam_box[0], cam_box[2]), 2.2, 3, fc=C_CAM, ec="k", zorder=6))
draw_top(ax, [(n, b, KIND_COLOR[k]) for n, b, k in PT_PARTS])
draw_elec_top(ax)
ax.add_patch(Circle((STAND_X0 + 0.9, STAND_HOLE[0]), 0.5, fc="white", ec=C_EXT, lw=1.2, zorder=8))
_bbx = (BBJ_BOX[0] + BBJ_BOX[1]) / 2
label(ax, "JET", "Jetson Orin Nano\n개발자 키트", "white", fs=8, fontweight="bold")
label(ax, "TBJ", "T형 보드\n「GPIO5」= 핀 29\n「GPIO6」= 핀 31", "white", fs=6.8)
label(ax, "YWJ", "YwRobot\nON/OFF", "white", fs=6.8)
ax.text(_bbx, 6.3, "Q1 2N7000\nR1 · R2 · R3", ha="center", va="center", fontsize=6.8, zorder=9)
label(ax, "S1", "S1\narm", fs=7, fontweight="bold")
label(ax, "PCA1", "PCA9685 #1", "white", fs=6.8)
run(ax, [((JET_BOX[0] + JET_BOX[1]) / 2, JET_BOX[3]), (_bbx, JET_BOX[3]), (_bbx, TBJ_BOX[2])], C_RIB, lw=4, z=6)
run(ax, [(BBJ_BOX[1], 7.0), (STAND_X0 + 0.9, STAND_HOLE[0]), (PCA1_BOX[0], 6.6)], C_I2C)
run(ax, [(_bbx, YWJ_BOX[2]), (STAND_X0 + 0.9, STAND_HOLE[0] + 0.3), (PCA1_BOX[0] + 1.5, PCA1_BOX[3])], C_P5)
run(ax, [(BBJ_BOX[1], 7.6), (STAND_X0 + 0.9, STAND_HOLE[0]), (STAND_X1 + 0.3, LASER_Y), (1.0, LASER_Y)], C_LASW, ls="--")
run(ax, [(S1_BOX[1], 4.5), (BBJ_BOX[0], 4.5)], "#444444", lw=1.4)
run(ax, [(_bbx, YWJ_BOX[3]), (_bbx, PLANK_W / 2 + 1.0)], "#555555", lw=2.5)
ax.text(_bbx + 0.5, PLANK_W / 2 + 1.3, "9V 1A 어댑터 → YwRobot DC 잭", fontsize=7, va="bottom")
run(ax, [((JET_BOX[0] + JET_BOX[1]) / 2 + 2, JET_BOX[3] - 1), (STAND_X0 - 0.5, -9.5), (STAND_X0 - 0.5, CAM_Y),
         (cam_box[0], CAM_Y)], C_CAM, lw=1.6, ls=":")
ax.annotate("받침 아래 배선 구멍 Ø10 (제안)", xy=(STAND_X0 + 0.9, STAND_HOLE[0]), xytext=(-1.5, 13.0), fontsize=7,
            color=C_EXT, arrowprops=dict(arrowstyle="->", color=C_EXT, lw=0.8), zorder=9)
ax.text(1.2, 0.2, "팬틸트 (선반 위,\nz = 15~22)", fontsize=6.5, ha="left", va="top")
ax.text(-18.6, -16.3, "작업자 →", fontsize=8, fontweight="bold")
for i, (c, t) in enumerate(((C_RIB, "40핀 리본"), (C_I2C, "I2C 4 가닥"), (C_P5, "서보 5 V · GND"),
                            (C_LASW, "레이저 + · − (받침 앞면 따라)"),
                            (C_CAM, "CSI (받침 위로, 길이 미확인)"))):
    ax.plot([-1.5, -0.3], [-8.5 - i * 1.5] * 2, color=c, lw=2.5 if i == 0 else 1.8, ls=":" if c == C_CAM else "-")
    ax.text(0.0, -8.5 - i * 1.5, t, fontsize=6.5, va="center")

# ⑧ mover side
ax = fig.add_subplot(gs[2, 1])
zoom_base(ax, (72, 99), (-17, 17), "⑧ 표적기 쪽 전자부품 (판 뒤, 위에서, 확대) — 크기는 가정")
ax.add_patch(Rectangle((bx0, -17), BOARD_T, 34, fc=C_BOARD, ec="k", zorder=4))
ax.text(bx0 + 0.9, 15.8, "판", color="white", ha="center", fontsize=7, zorder=5)
for yb in (-BRACE_Y, BRACE_Y):
    ax.add_patch(Rectangle((bx1, yb - BRACE_T / 2), PLANK_X1 - bx1, BRACE_T, fc=C_WOOD, ec="k", zorder=4))
draw_elec_top(ax)
_bpx = (BBP_BOX[0] + BBP_BOX[1]) / 2
label(ax, "PI", "Raspberry\nPi 3B", "white", fs=8, fontweight="bold")
label(ax, "TBP", "T형 보드\n(인쇄 = Pi 핀)", "white", fs=6.8)
label(ax, "YWP", "YwRobot\nON/OFF", "white", fs=6.8)
ax.text(_bpx, 2.6, "330 Ω", ha="center", va="center", fontsize=6.8, zorder=9)
label(ax, "PCA2", "PCA9685\n#2", "white", fs=6.5)
_hole_y = -(SH_H + CABLE_HOLE_MM[0] / 10)
run(ax, [(PI_BOX[0] + 0.3, (PI_BOX[2] + PI_BOX[3]) / 2), (_bpx, (PI_BOX[2] + PI_BOX[3]) / 2), (_bpx, TBP_BOX[3])], C_RIB, lw=4, z=6)
run(ax, [(BBP_BOX[1], -2.0), (PCA2_BOX[0], -2.0)], C_I2C)
run(ax, [(_bpx + 1.0, YWP_BOX[3]), (_bpx + 1.0, -8.0), (PCA2_BOX[0] + 1.2, -8.0), (PCA2_BOX[0] + 1.2, PCA2_BOX[2])], C_P5)
run(ax, [(bx1, _hole_y), (93.5, _hole_y), (93.5, -3.0), (PCA2_BOX[1], -3.0)], C_EXT)
run(ax, [(BBP_BOX[0], 2.6), (bx1 + 0.5, 2.6), (bx1 + 0.5, -LED_H), (bx1, -LED_H)], C_LEDW)
ax.plot([bx0 - 0.35], [-LED_H], "o", color="#ffd400", mec="k", ms=6, zorder=9)
ax.annotate("동기 LED (판 앞면)\n다리는 판 구멍으로", xy=(bx0 - 0.35, -LED_H), xytext=(72.4, -6.0), fontsize=6.8,
            color="#8a6d00", arrowprops=dict(arrowstyle="->", color="#8a6d00", lw=0.8), zorder=9)
ax.annotate("서보선 구멍 Ø10\n(블록 · 판, 어깨 · 팔꿈치)", xy=(bx1, _hole_y), xytext=(72.4, 7.0), fontsize=6.8,
            color=C_EXT, arrowprops=dict(arrowstyle="->", color=C_EXT, lw=0.8), zorder=9)
run(ax, [(_bpx, YWP_BOX[2]), (_bpx, -PLANK_W / 2 - 1.0)], "#555555", lw=2.5)
ax.text(_bpx + 0.4, -PLANK_W / 2 - 1.4, "9V 1A 어댑터 (보강재 낮은 끝 쪽으로)", fontsize=6.8, va="top")
run(ax, [((PI_BOX[0] + PI_BOX[1]) / 2, PI_BOX[3]), ((PI_BOX[0] + PI_BOX[1]) / 2, PLANK_W / 2 + 1.0)], "#555555", lw=2.0)
ax.text((PI_BOX[0] + PI_BOX[1]) / 2 + 0.4, PLANK_W / 2 + 1.2, "Pi micro-USB 5V 2.5A", fontsize=6.8, va="bottom")
ax.text(97.8, -12.6, "YwRobot 스위치 = 표적기 서보 차단\n→ 표적기 시험 때 작업자가 이쪽 옆에 섬\n(추천, 확정 전)",
        fontsize=6.8, ha="right", va="top", bbox=dict(fc=C_STOP, ec="k", boxstyle="round", lw=0.6), zorder=10)

# ⑨ cable runs
ax = fig.add_subplot(gs[2, 2])
ax.axis("off")
ax.set_title("⑨ 선 길이 계산 (꺾인 경로 합, 가정 치수 기준)", fontsize=12)
ax.text(0.0, 0.97, "선", fontsize=10, fontweight="bold", transform=ax.transAxes, va="top")
ax.text(0.70, 0.97, "필요 / 가진 길이", fontsize=10, fontweight="bold", transform=ax.transAxes, va="top")
for i, (name, (need, avail)) in enumerate(CABLES.items()):
    yy = 0.89 - i * 0.075
    ax.text(0.0, yy, name, fontsize=9, transform=ax.transAxes, va="top")
    ax.text(0.70, yy, f"{need:.0f} / {avail:.0f} cm  ✓", fontsize=9, transform=ax.transAxes, va="top",
            color="#2a7d3c")
ax.text(0.0, 0.89 - len(CABLES) * 0.075 - 0.02,
        "• 레이저 선은 점퍼 2 개를 이음 (레이저 모듈 선 길이 미확인)\n"
        "• 팔꿈치 서보선은 팔을 따라 약 25 cm + 판 뒤 약 15 cm → 연장선 1 개 필요할 것 (`04`)\n"
        "• 모든 길이는 계산이며 측정 아님. 실물을 놓고 다시 잼",
        fontsize=8.5, transform=ax.transAxes, va="top", linespacing=1.6)

notes = (
    "가정 · 확인 필요 (치수는 모두 이 파일 맨 위 변수)\n"
    f"• 막대: 점보 아이스크림 · 공예 막대 판매 표기 150~153 × 18~19 × 1.5~2 mm → 실물을 재서 STICK_* 수정. 서보 크기는 cad/arm_cad.py 의 MG90S 근사값 → 실물 실측\n"
    f"• 렌즈: 130° 를 대각 화각 · 등거리 투영으로 가정. 720p60 모드가 가운데 크롭인지 전폭 축소인지에 따라 {FOV_N[0]:.0f}° 또는 {FOV_W[0]:.0f}° → 체커보드 실측 후 D 확정\n"
    f"• 공 평면(판 앞 {BALL_GAP:.1f})에서 1 px ≈ {mpp_n:.1f}~{mpp_w:.1f} mm, 서보 한 단계 {STEP_DEG}° ≈ {step_mm:.1f} mm (서보 매핑 측정으로 확정). 명중 반지름 r = 20 mm\n"
    f"• 관절 한계 (어깨 {Q1_LIM[0]:.0f}~{Q1_LIM[1]:.0f}°, 팔꿈치 {Q2_LIM[0]:.0f}~{Q2_LIM[1]:.0f}°) 는 가정, hw/limits.py 에만 두고 바꿀 때 계획 승인 (§3-2). "
    f"처짐 계산은 자작나무 E = 10 GPa · 끝 질량 {M_TIP:.0f} g 가정\n"
    "• Pi: Raspberry Pi 3B (학생 11-08). PCA9685 #2 는 Pi I2C 버스 1 (핀 1 3.3V · 3 SDA · 5 SCL · 6 GND, 0x40), V+ 는 표적기 쪽 YwRobot. 동기 LED = 핀 11 (GPIO17) · 핀 9 GND (추천, 표적기 배선도에서 확정)\n"
    "• 서보 전원: 쪽마다 9V 1A + YwRobot (오래 쓸 때 약 500 mA 권장). 표적기 첫 구동 때 PCA9685 #2 V+ ≥ 4.8 V 인지 측정, 모자라면 표적기 쪽만 「5V 3A 스텝다운」 (학교 목록)\n"
    "• 표적기 명령 로그는 평가 전용 · 주황 공 · 흰 판, 막대 · 서보 · 블록은 칠하지 않음 (학생 11-25) · 레이저는 판 위 끝 − 5 아래, 판이 빛을 막음 · 동기 LED 영역은 레이저 검출에서 가림"
)
fig.text(0.5, 0.004, notes, ha="center", va="bottom", fontsize=9.5,
         bbox=dict(fc="#fffbe6", ec="#c9a227", boxstyle="round,pad=0.6"))

out = Path(__file__).resolve().parent.parent / "images" / "rig_sketch_v4.png"
fig.savefig(out, dpi=110)
print(out)
