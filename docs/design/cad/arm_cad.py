"""Target-mover arm CAD (v1): 2-link planar arm on two MG90S servos.

Frame (mm): arm plane = XY (Y up), Z points toward the camera, shoulder axis at origin.
Outputs STEP/STL for printable parts and a drawing sheet PNG.
MG90S dimensions are typical datasheet values -- measure the real servo before printing.
Run: uv run --python 3.11 --with cadquery --with matplotlib python hardware/arm/arm_cad.py
"""
import math
from pathlib import Path

import cadquery as cq
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import PolyCollection
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

plt.rcParams["font.family"] = "AppleGothic"
plt.rcParams["axes.unicode_minus"] = False
OUT = Path(__file__).parent

# ---------------- parameters (mm) ----------------
# MG90S (approximate): shaft axis at local origin, top of body at z=0, body toward +x
SV_L, SV_W, SV_H = 22.8, 12.2, 22.7
SV_SHAFT_OFF = 5.9            # shaft axis to near end of body
SV_TAB_L, SV_TAB_T, SV_TAB_Z = 32.5, 2.5, -7.0   # tab length, thickness, tab underside z
SV_HOLE_SP = 27.8             # tab hole spacing
SV_BOSS_R, SV_BOSS_H, SV_SPLINE_R, SV_SPLINE_H = 5.9, 4.0, 2.4, 3.0
HORN_Z0, HORN_Z1 = 4.5, 10.0  # horn hub span above body top; horn arm top = link seat
L1 = L2 = 140.0
T = 4.0                        # link / plate thickness
W1A, W1B = 20.0, 28.0          # link1 width at shoulder / elbow
W2A, W2B = 18.0, 12.0          # link2 width at elbow / tip
POCKET_CLR = 0.2
HORN_HOLES = (10.0, 14.0)      # horn screw holes along link (drill to match real horn)
STANDOFF = 15.0                # bracket wall depth (plate back -> board)
BALL_R = 20.0
PEG_L, CUP_H, CUP_DEPTH = 8.0, 4.0, 3.0
Q1, Q2 = 60.0, -75.0           # display pose (deg)

body_cx = -SV_SHAFT_OFF + SV_L / 2
hole_x = (body_cx - SV_HOLE_SP / 2, body_cx + SV_HOLE_SP / 2)

# derived Z stack (global, shoulder servo top = 0)
Z_PLATE_FRONT = SV_TAB_Z
Z_PLATE_BACK = SV_TAB_Z - T
Z_BOARD = Z_PLATE_BACK - STANDOFF
Z_L1 = HORN_Z1
Z_ELB_TOP = Z_L1 + T - SV_TAB_Z
Z_L2 = Z_ELB_TOP + HORN_Z1
Z_PEG = Z_L2 + T
Z_BALL = Z_PEG + PEG_L + CUP_H + BALL_R - CUP_DEPTH


def box(x0, x1, y0, y1, z0, z1):
    return cq.Workplane("XY").box(x1 - x0, y1 - y0, z1 - z0, centered=False).translate((x0, y0, z0))


def cyl(x, y, r, z0, z1):
    return cq.Workplane("XY").center(x, y).circle(r).extrude(z1 - z0).translate((0, 0, z0))


def servo():
    s = box(-SV_SHAFT_OFF, SV_L - SV_SHAFT_OFF, -SV_W / 2, SV_W / 2, -SV_H, 0)
    tab_x0 = body_cx - SV_TAB_L / 2
    s = s.union(box(tab_x0, tab_x0 + SV_TAB_L, -SV_W / 2, SV_W / 2, SV_TAB_Z, SV_TAB_Z + SV_TAB_T))
    s = s.union(cyl(0, 0, SV_BOSS_R, 0, SV_BOSS_H)).union(cyl(7.5, 0, 2.8, 0, SV_BOSS_H))
    s = s.union(cyl(0, 0, SV_SPLINE_R, SV_BOSS_H, SV_BOSS_H + SV_SPLINE_H))
    for hx in hole_x:
        s = s.cut(cyl(hx, 0, 1.0, SV_TAB_Z - 1, SV_TAB_Z + SV_TAB_T + 1))
    return s


def horn():
    h = cyl(0, 0, 3.6, HORN_Z0, HORN_Z1)
    return h.union(box(0, 18, -2.5, 2.5, HORN_Z1 - 2, HORN_Z1))


def link(length, wa, wb, pocket=False, tip_hole=False):
    poly = (cq.Workplane("XY").polyline([(0, -wa / 2), (length, -wb / 2), (length, wb / 2), (0, wa / 2)])
            .close().extrude(T))
    lk = poly.union(cyl(0, 0, wa / 2, 0, T)).union(cyl(length, 0, wb / 2, 0, T))
    lk = lk.cut(cyl(0, 0, 1.6, -1, T + 1))
    for hx in HORN_HOLES:
        lk = lk.cut(cyl(hx, 0, 0.9, -1, T + 1))
    if pocket:  # elbow servo drops in, body toward the shoulder
        lk = lk.cut(box(length - (SV_L - SV_SHAFT_OFF) - POCKET_CLR, length + SV_SHAFT_OFF + POCKET_CLR,
                        -SV_W / 2 - POCKET_CLR, SV_W / 2 + POCKET_CLR, -1, T + 1))
        for hx in hole_x:
            lk = lk.cut(cyl(length - hx, 0, 1.1, -1, T + 1))
    if tip_hole:
        lk = lk.cut(cyl(length, 0, 1.6, -1, T + 1))
    return lk


def ball_mount():
    m = cyl(0, 0, 4.0, 0, PEG_L).union(cyl(0, 0, 9.0, PEG_L, PEG_L + CUP_H))
    m = m.cut(cq.Workplane("XY").sphere(BALL_R).translate((0, 0, PEG_L + CUP_H + BALL_R - CUP_DEPTH)))
    return m.cut(cyl(0, 0, 1.25, -1, PEG_L - 2))   # M3 tap hole from the link side


def bracket():
    """U cradle: front plate holds shoulder servo (body pointing down), walls + flanges to board."""
    px, y_top, y_bot = 18.0, 16.0, -32.0
    plate = box(-px, px, y_bot, y_top, Z_PLATE_BACK, Z_PLATE_FRONT)
    plate = plate.cut(box(-SV_W / 2 - POCKET_CLR, SV_W / 2 + POCKET_CLR,
                          -(SV_L - SV_SHAFT_OFF) - POCKET_CLR, SV_SHAFT_OFF + POCKET_CLR,
                          Z_PLATE_BACK - 1, Z_PLATE_FRONT + 1))
    for hx in hole_x:
        plate = plate.cut(cyl(0, -hx, 1.1, Z_PLATE_BACK - 1, Z_PLATE_FRONT + 1))
    for s in (-1, 1):
        wall = box(min(s * (px - T), s * px), max(s * (px - T), s * px), y_bot, y_top, Z_BOARD, Z_PLATE_BACK)
        fl = box(min(s * px, s * (px + 12)), max(s * px, s * (px + 12)), y_bot, y_top, Z_BOARD, Z_BOARD + 3)
        for fy in (y_top - 8, y_bot + 8):
            fl = fl.cut(cyl(s * (px + 6), fy, 1.75, Z_BOARD - 1, Z_BOARD + 4))
        plate = plate.union(wall).union(fl)
    return plate


def place(wp, deg, x=0.0, y=0.0, z=0.0):
    return wp.rotate((0, 0, 0), (0, 0, 1), deg).translate((x, y, z))


def assembly(q1, q2):
    ex, ey = L1 * math.cos(math.radians(q1)), L1 * math.sin(math.radians(q1))
    tx = ex + L2 * math.cos(math.radians(q1 + q2))
    ty = ey + L2 * math.sin(math.radians(q1 + q2))
    return [
        ("bracket", place(bracket(), 0), "#d8b98a"),
        ("servo_sh", place(servo(), -90), "#4a6fd8"),
        ("horn_sh", place(horn(), q1), "#bdbdbd"),
        ("link1", place(link(L1, W1A, W1B, pocket=True), q1, 0, 0, Z_L1), "#2b2b2b"),
        ("servo_el", place(servo(), q1 + 180, ex, ey, Z_ELB_TOP), "#4a6fd8"),
        ("horn_el", place(horn(), q1 + q2, ex, ey, Z_ELB_TOP), "#bdbdbd"),
        ("link2", place(link(L2, W2A, W2B, tip_hole=True), q1 + q2, ex, ey, Z_L2), "#2b2b2b"),
        ("ball_mount", place(ball_mount(), 0, tx, ty, Z_PEG), "#e07a2f"),
        ("ball", cq.Workplane("XY").sphere(BALL_R).translate((tx, ty, Z_BALL)), "#d9d9d9"),
    ]


def mesh(wp, tol=0.25):
    v, t = wp.val().tessellate(tol, 0.3)
    v = np.array([(p.x, p.y, p.z) for p in v])
    return v, np.array(t)


def shaded_polys(parts, to_plot, light=(0.3, -0.6, 0.75)):
    light = np.array(light) / np.linalg.norm(light)
    polys, cols = [], []
    for _, wp, color in parts:
        v, t = mesh(wp)
        tri = to_plot(v)[t]
        n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        n /= np.linalg.norm(n, axis=1, keepdims=True) + 1e-12
        shade = 0.35 + 0.65 * np.abs(n @ light)
        rgb = np.array(matplotlib.colors.to_rgb(color))
        polys.extend(tri)
        cols.extend(np.clip(rgb[None, :] * shade[:, None], 0, 1))
    return polys, cols


def top_edges(ax, wp, color="k", lw=1.0):
    """Plan view: edges of every upward-facing planar face (top plate, flanges)."""
    for f in wp.faces().vals():
        if f.geomType() == "PLANE" and f.normalAt().z > 0.99:
            for e in f.Edges():
                pts = np.array([e.positionAt(s).toTuple() for s in np.linspace(0, 1, 40)])
                ax.plot(pts[:, 0], pts[:, 1], color=color, lw=lw)


def dim(ax, p0, p1, text, off=(0, 0), fs=8, color="#b03030"):
    ax.annotate("", xy=p1, xytext=p0, arrowprops=dict(arrowstyle="<->", color=color, lw=0.8))
    ax.text((p0[0] + p1[0]) / 2 + off[0], (p0[1] + p1[1]) / 2 + off[1], text, ha="center", va="center",
            fontsize=fs, color=color, bbox=dict(fc="white", ec="none", pad=0.4))


# ---------------- export printable parts ----------------
parts_out = {"bracket": bracket(), "link1": link(L1, W1A, W1B, pocket=True),
             "link2": link(L2, W2A, W2B, tip_hole=True), "ball_mount": ball_mount()}
for name, wp in parts_out.items():
    cq.exporters.export(wp, str(OUT / f"{name}.step"))
    cq.exporters.export(wp, str(OUT / f"{name}.stl"))

# ---------------- drawing sheet ----------------
fig = plt.figure(figsize=(18, 16.5))
fig.suptitle("표적기 팔 CAD v1 — 2링크 평면 팔 (MG90S × 2)   단위 mm", fontsize=16, fontweight="bold")
gs = fig.add_gridspec(3, 2, height_ratios=[1.35, 0.72, 0.95], hspace=0.22, wspace=0.12,
                      left=0.04, right=0.98, top=0.95, bottom=0.03)

# (A) 3D assembly
ax = fig.add_subplot(gs[0, 0], projection="3d")
ax.set_title("① 조립 모습 (카메라 쪽에서 본 등각, 배경판은 반투명)", fontsize=12)
asm = assembly(Q1, Q2)
to3 = lambda v: np.c_[v[:, 0], -v[:, 2], v[:, 1]]
polys, cols = shaded_polys(asm, to3)
board_v = np.array([[-90, -60, Z_BOARD], [190, -60, Z_BOARD], [190, 260, Z_BOARD], [-90, 260, Z_BOARD]])
ax.add_collection3d(Poly3DCollection([to3(board_v)], facecolor=(0.25, 0.25, 0.25, 0.25), edgecolor="k", lw=0.5))
ax.add_collection3d(Poly3DCollection(polys, facecolors=cols, edgecolor="none"))
ax.set_xlim(-90, 190); ax.set_ylim(-110, 60); ax.set_zlim(-60, 260)
ax.set_box_aspect((280, 170, 320))
ax.view_init(elev=14, azim=-62)
ax.set_xlabel("X"); ax.set_ylabel("깊이"); ax.set_zlabel("Y (위)"); ax.set_yticklabels([])

# (B) side stack (straight pose, viewed from the side)
ax = fig.add_subplot(gs[0, 1])
ax.set_title("② 옆에서 본 적층 (팔을 수평으로 편 자세)", fontsize=12)
straight = assembly(0.0, 0.0)
for name, wp, color in straight:
    v, t = mesh(wp)
    tri = np.c_[v[:, 0], v[:, 2]][t]
    ax.add_collection(PolyCollection(tri, facecolors=color, edgecolors=color, lw=0.2))
ax.axhspan(Z_BOARD - 18, Z_BOARD, color="#555555", alpha=0.6)
ax.text(150, Z_BOARD - 9, "배경판", color="white", ha="center", va="center")
for z, label in [(Z_L1, "링크1"), (Z_L2, "링크2")]:
    ax.text(-40, z + T / 2, f"{label}  Z {z:.0f}~{z + T:.0f}", fontsize=8, va="center", ha="right")
dim(ax, (305, Z_BOARD), (305, Z_BALL), f"판 → 공 중심 {Z_BALL - Z_BOARD:.0f}", (0, 0))
dim(ax, (0, -45), (L1, -45), f"L1 = {L1:.0f}", (0, -6))
dim(ax, (L1, -45), (L1 + L2, -45), f"L2 = {L2:.0f}", (0, -6))
ax.annotate("어깨 서보 + U 받침", xy=(0, Z_PLATE_BACK - 5), xytext=(40, Z_BOARD - 35),
            fontsize=8, arrowprops=dict(arrowstyle="->", lw=0.7))
ax.annotate("팔꿈치 서보 (링크1 홈에 끼움)", xy=(L1 - 5, Z_ELB_TOP - 12), xytext=(150, Z_BOARD - 35),
            fontsize=8, arrowprops=dict(arrowstyle="->", lw=0.7))
ax.annotate("공 받침 + 탁구공", xy=(L1 + L2, Z_BALL), xytext=(200, Z_BALL + 22),
            fontsize=8, arrowprops=dict(arrowstyle="->", lw=0.7))
ax.text(-80, Z_BALL + 30, "↑ 카메라 쪽", fontsize=9)
ax.set_xlim(-90, 330); ax.set_ylim(Z_BOARD - 50, Z_BALL + 40); ax.set_aspect("equal")
ax.set_xlabel("X (mm)"); ax.set_ylabel("Z: 깊이 (mm)"); ax.grid(alpha=0.25)

# (C) link1
ax = fig.add_subplot(gs[1, 0])
ax.set_title(f"③ 링크1 (두께 {T:.0f}, 1개) — 어깨 혼 + 팔꿈치 서보 홈", fontsize=12)
top_edges(ax, link(L1, W1A, W1B, pocket=True))
dim(ax, (0, -26), (L1, -26), f"축간 {L1:.0f}", (0, -5))
dim(ax, (-W1A / 2 - 6, -W1A / 2), (-W1A / 2 - 6, W1A / 2), f"{W1A:.0f}", (-6, 0))
dim(ax, (L1 + W1B / 2 + 6, -W1B / 2), (L1 + W1B / 2 + 6, W1B / 2), f"{W1B:.0f}", (7, 0))
p0, p1 = L1 - (SV_L - SV_SHAFT_OFF) - POCKET_CLR, L1 + SV_SHAFT_OFF + POCKET_CLR
dim(ax, (p0, 22), (p1, 22), f"홈 {p1 - p0:.1f} × {SV_W + 2 * POCKET_CLR:.1f}", (0, 5))
dim(ax, (L1 - hole_x[1], -16), (L1 - hole_x[0], -16), f"귀 구멍 Ø2.2 간격 {SV_HOLE_SP}", (0, -5))
ax.text(12, 14, f"Ø3.2 (혼 중앙 나사)\nØ1.8 × 2 @ {HORN_HOLES[0]:.0f}, {HORN_HOLES[1]:.0f}\n(실물 혼 구멍에 맞춰 드릴)",
        fontsize=8, va="bottom")
ax.set_xlim(-30, 180); ax.set_ylim(-40, 45); ax.set_aspect("equal"); ax.grid(alpha=0.2)

# (D) link2
ax = fig.add_subplot(gs[1, 1])
ax.set_title(f"④ 링크2 (두께 {T:.0f}, 1개) — 팔꿈치 혼 + 끝단 공 받침", fontsize=12)
top_edges(ax, link(L2, W2A, W2B, tip_hole=True))
dim(ax, (0, -20), (L2, -20), f"축간 {L2:.0f}", (0, -5))
dim(ax, (-W2A / 2 - 6, -W2A / 2), (-W2A / 2 - 6, W2A / 2), f"{W2A:.0f}", (-6, 0))
dim(ax, (L2 + W2B / 2 + 6, -W2B / 2), (L2 + W2B / 2 + 6, W2B / 2), f"{W2B:.0f}", (7, 0))
ax.text(L2, 12, "Ø3.2 — M3 나사로\n공 받침 고정", fontsize=8, ha="center", va="bottom")
ax.text(12, 12, "혼 구멍: 링크1과 동일", fontsize=8, va="bottom")
ax.set_xlim(-30, 180); ax.set_ylim(-40, 45); ax.set_aspect("equal"); ax.grid(alpha=0.2)

# (E) bracket
ax = fig.add_subplot(gs[2, 0])
ax.set_title(f"⑤ 어깨 U 받침 (1개) — 앞판 {T:.0f}t, 벽 깊이 {STANDOFF:.0f}, 판에 나사 4개", fontsize=12)
top_edges(ax, bracket())
dim(ax, (-18, 22), (18, 22), "앞판 36", (0, 5))
dim(ax, (-36, -32), (-36, 16), "48", (-5, 0))
dim(ax, (-30, -40), (30, -40), "날개 포함 60", (0, -5))
dim(ax, (-14, -hole_x[1]), (-14, -hole_x[0]), f"귀 구멍 간격 {SV_HOLE_SP}", (-14, 0))
ax.text(0, -6, "서보 홈\n(몸통 아래로)", fontsize=8, ha="center", va="center")
ax.text(24, 18, "Ø3.5 목재 나사", fontsize=8)
ax.set_xlim(-60, 60); ax.set_ylim(-50, 35); ax.set_aspect("equal"); ax.grid(alpha=0.2)

# (F) ball mount + BOM
ax = fig.add_subplot(gs[2, 1])
ax.set_title("⑥ 공 받침 (단면) · 부품표 · 주의", fontsize=12)
v, t = mesh(ball_mount())
ax.add_collection(PolyCollection(np.c_[v[:, 0], v[:, 2]][t], facecolors="#e07a2f", edgecolors="#e07a2f", lw=0.2))
th = np.linspace(0, 2 * math.pi, 200)
bz = PEG_L + CUP_H + BALL_R - CUP_DEPTH
ax.plot(BALL_R * np.cos(th), bz + BALL_R * np.sin(th), color="#777777", lw=1)
ax.text(0, bz, "탁구공 Ø40", ha="center", fontsize=8)
dim(ax, (14, 0), (14, PEG_L), f"기둥 Ø8 × {PEG_L:.0f}", (16, 0))
dim(ax, (-14, PEG_L), (-14, PEG_L + CUP_H), f"오목 받침 Ø18", (-17, 0))
ax.text(0, -6, "M3 탭 (링크2 뒤에서 나사)", ha="center", fontsize=8)
bom = ("부품표\n"
       "• MG90S × 2 (어깨·팔꿈치) + 기본 단일 팔 혼 × 2\n"
       "• 출력/가공: U 받침, 링크1, 링크2, 공 받침 (같은 폴더 STEP·STL)\n"
       "• M2 × 8 나사 4개 (서보 귀), 혼 고정 나사 4개, M3 × 10 1개, 목재 나사 4개\n"
       "• 탁구공, 에폭시(공↔받침), 케이블타이\n"
       "주의\n"
       "• MG90S 치수는 데이터시트 근사값 → 실물 실측 후 SV_* 값 수정\n"
       "• 링크 4mm 기준. 3mm 아크릴로 자르면 T=3으로 바꿔 다시 생성\n"
       "• 팔·서보 무광 검정 처리, 팔꿈치 선은 링크1 따라 묶고 어깨에 여유 고리\n"
       f"• 공은 판 앞 약 {Z_BALL - Z_BOARD:.0f}mm 평면에서 움직임 (깊이 일정)")
ax.text(42, 40, bom, fontsize=9, va="top", bbox=dict(fc="#fffbe6", ec="#c9a227", boxstyle="round,pad=0.5"))
ax.set_xlim(-40, 200); ax.set_ylim(-15, 45); ax.set_aspect("equal"); ax.axis("off")

out = OUT / "arm_cad_v1.png"
fig.savefig(out, dpi=110)
print(out, f"ball_center_from_board={Z_BALL - Z_BOARD:.1f}")
