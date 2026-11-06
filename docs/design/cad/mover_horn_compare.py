"""Target-mover trajectory comparison: elbow horn A (04 sec.3 assumption) vs B (adopted 2026-11-07 01:57).

Same arm geometry as rig_sketch_v3.py (camera-view coords, cm). Assumptions only.
Run: python3 docs/design/cad/mover_horn_compare.py -> docs/design/images/mover_horn_compare.png (about 1 min)
"""
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager
from matplotlib.patches import Rectangle, Circle

for _fam in ("AppleGothic", "NanumGothic", "Noto Sans CJK KR", "Noto Sans CJK JP"):
    if any(f.name == _fam for f in font_manager.fontManager.ttflist):
        plt.rcParams["font.family"] = _fam
        break
plt.rcParams["axes.unicode_minus"] = False

L1 = L2 = 14.0
SH_H, SH_Z = 0.0, 3.0
BOARD_W, BOARD_H, MARGIN, WA_EDGE, R_MIN = 60.0, 45.0, 5.0, 2.0, 8.0
Q1_LIM = (20.0, 160.0)
Q2_A = (-90.0, 90.0)
Q2_B = (-165.0, -15.0)
wa_h, wa_z0, wa_z1 = BOARD_W / 2 - MARGIN, MARGIN, BOARD_H - MARGIN
al_h, al_z0, al_z1 = wa_h - WA_EDGE, wa_z0 + WA_EDGE, wa_z1 - WA_EDGE

GRID = 0.25
GH, GZ = np.meshgrid(np.arange(-32, 32 + GRID, GRID), np.arange(-2, 46 + GRID, GRID))


def ik(h, z):
    h, z = np.asarray(h, float), np.asarray(z, float)
    dh, dz = h - SH_H, z - SH_Z
    c = (dh ** 2 + dz ** 2 - L1 ** 2 - L2 ** 2) / (2 * L1 * L2)
    q2 = -np.arccos(np.clip(c, -1, 1))            # single branch, as in 04 sec.3
    q1 = np.arctan2(dz, dh) - np.arctan2(L2 * np.sin(q2), L1 + L2 * np.cos(q2))
    q1 = np.degrees(q1)
    return np.where(q1 < -90, q1 + 360, q1), np.degrees(q2)


def fk(q1, q2):
    a1, a12 = math.radians(q1), math.radians(q1 + q2)
    e = (SH_H + L1 * math.cos(a1), SH_Z + L1 * math.sin(a1))
    return e, (e[0] + L2 * math.cos(a12), e[1] + L2 * math.sin(a12))


def ok(h, z, q2_lim):
    h, z = np.asarray(h, float), np.asarray(z, float)
    r = np.hypot(h - SH_H, z - SH_Z)
    q1, q2 = ik(h, z)
    return ((r <= L1 + L2) & (r > R_MIN) & (np.abs(h) <= al_h) & (z >= al_z0) & (z <= al_z1)
            & (q1 >= Q1_LIM[0]) & (q1 <= Q1_LIM[1]) & (q2 >= q2_lim[0]) & (q2 <= q2_lim[1]))


REACH_A, REACH_B = ok(GH, GZ, Q2_A), ok(GH, GZ, Q2_B)
T = np.linspace(0, 1, 400)


def circle(c, r):
    return c[0] + r * np.cos(2 * np.pi * T), c[1] + r * np.sin(2 * np.pi * T)


def fig8(c, a):
    return c[0] + a * np.sin(2 * np.pi * T), c[1] + (5 / 9) * a * np.sin(4 * np.pi * T)


def largest(shape_fn, q2_lim, sizes):
    """Largest size (and centre) for which the whole shape stays reachable."""
    cands = [(h, z) for h in np.arange(-22, 22.1, 0.5) for z in np.arange(8, 37.1, 0.5)]
    for s in sizes:
        for c in cands:
            if ok(*shape_fn(c, s), q2_lim).all():
                return s, c
    return 0.0, None


SIZES = np.arange(14, 0.4, -0.5)
cA = largest(circle, Q2_A, SIZES)
fA = largest(fig8, Q2_A, SIZES)
cB = largest(circle, Q2_B, SIZES)
fB = largest(fig8, Q2_B, SIZES)
print("A circle", cA, " A fig8", fA)
print("B circle", cB, " B fig8", fB)

# the B demo trajectories (the ones drawn in rig sketch v3 panel 4)
DEMO_C = circle((8.0, 19.0), 9.0)
DEMO_8 = fig8((8.0, 20.0), 9.0)
assert ok(*DEMO_C, Q2_B).all() and ok(*DEMO_8, Q2_B).all()
outA_c = ~ok(*DEMO_C, Q2_A)
outA_8 = ~ok(*DEMO_8, Q2_A)
print(f"demo circle outside A: {outA_c.mean() * 100:.0f}%   demo fig8 outside A: {outA_8.mean() * 100:.0f}%")

C_A, C_B, C_BAD, C_T, C_8 = "#8a8a8a", "#4aa3df", "#d62828", "#e08a00", "#2e9e4f"


def base(ax, title):
    ax.add_patch(Rectangle((-BOARD_W / 2, 0), BOARD_W, BOARD_H, fc="#f4f4f4", ec="k", lw=0.8))
    ax.add_patch(Rectangle((-wa_h, wa_z0), 2 * wa_h, wa_z1 - wa_z0, fc="none", ec="#f2a541", ls="--", lw=1))
    ax.add_patch(Rectangle((SH_H - 1.2, SH_Z - 1.2), 2.4, 2.4, fc="#5a7bd8", ec="k", zorder=6))
    ax.set_title(title, fontsize=13, fontweight="bold")
    ax.set_xlim(-31, 31); ax.set_ylim(-1, 46); ax.set_aspect("equal")
    ax.set_xlabel("가로 (cm, 카메라에서 볼 때 오른쪽 +)"); ax.grid(alpha=0.25)


def ghost_arms(ax, hs, zs, idx, color):
    for i in idx:
        q1, q2 = ik(hs[i], zs[i])
        (eh, ez), (bh, bz) = fk(float(q1), float(q2))
        ax.plot([SH_H, eh, bh], [SH_Z, ez, bz], color=color, lw=1.6, alpha=0.55, zorder=4)
        ax.plot([eh], [ez], "s", color="#5a7bd8", ms=4, alpha=0.7, zorder=4)


fig, axs = plt.subplots(1, 3, figsize=(24, 8.6), gridspec_kw=dict(width_ratios=[1, 1, 1.15]))
fig.suptitle("표적기 궤적 비교 — 팔꿈치 혼 A (04 3절 가정) vs B (채택, 학생 2026-11-07 01:57)   같은 팔 · 같은 어깨 위치, 혼 붙이는 방향만 다름 (가정값)",
             fontsize=15, fontweight="bold")

# ---- A ----
ax = axs[0]
base(ax, "A: 혼을 막대 1 과 일직선 (팔꿈치 ±90°)")
ax.contourf(GH, GZ, REACH_A.astype(float), levels=[0.5, 1.5], colors=[C_A], alpha=0.35)
for (hs, zs), bad, col in ((DEMO_C, outA_c, C_T), (DEMO_8, outA_8, C_8)):
    ax.plot(np.where(bad, np.nan, hs), np.where(bad, np.nan, zs), color=col, lw=2.2, zorder=5)
    ax.plot(np.where(bad, hs, np.nan), np.where(bad, zs, np.nan), color=C_BAD, lw=2.2, ls=":", zorder=5)
hs, zs = circle(cA[1], cA[0])
ax.plot(hs, zs, color="k", lw=2.4, zorder=6)
hs, zs = fig8(fA[1], fA[0])
ax.plot(hs, zs, color="k", lw=2.4, ls="--", zorder=6)
ghost_arms(ax, *circle(cA[1], cA[0]), [0, 100, 200, 300], "#555555")
ax.text(-29.5, 44.5,
        f"회색 = 공이 갈 수 있는 곳 (어깨에서 {math.hypot(L1, L2):.1f}~{L1 + L2:.0f} cm 고리)\n"
        f"검정 실선 = A 로 가능한 가장 큰 원: 반지름 {cA[0]:.1f} cm\n"
        f"검정 점선 = A 로 가능한 가장 큰 8자: 폭 {2 * fA[0]:.0f} × 높이 {2 * fA[0] * 5 / 9:.1f} cm\n"
        f"빨간 점선 = B 의 궤적 중 A 로는 못 가는 부분\n"
        f"   (원 {outA_c.mean() * 100:.0f}%, 8자 {outA_8.mean() * 100:.0f}%)",
        fontsize=9.5, va="top", bbox=dict(fc="white", ec="#bbbbbb", alpha=0.9))
ax.set_ylabel("높이 z (cm)")

# ---- B ----
ax = axs[1]
base(ax, "B (채택): 혼을 시계 방향 90° 꺾어 붙임 (팔꿈치 −165°~−15°)")
ax.contourf(GH, GZ, REACH_B.astype(float), levels=[0.5, 1.5], colors=[C_B], alpha=0.35)
ax.plot(*DEMO_C, color=C_T, lw=2.4, zorder=5)
ax.plot(*DEMO_8, color=C_8, lw=2.4, zorder=5)
ghost_arms(ax, *DEMO_C, [0, 100, 200, 300], "#555555")
ax.text(-29.5, 44.5,
        f"파랑 = 공이 갈 수 있는 곳 (팔이 접혀 안쪽까지 들어옴)\n"
        f"주황 = 원 반지름 9 cm (최대 {cB[0]:.1f})\n"
        f"초록 = 8자 폭 18 × 높이 10 cm (최대 폭 {2 * fB[0]:.0f})\n"
        f"회색 팔 = 원을 그릴 때 자세 4개",
        fontsize=9.5, va="top", bbox=dict(fc="white", ec="#bbbbbb", alpha=0.9))

# ---- joint angles along the B circle ----
ax = axs[2]
ax.set_title("왜 A 로는 안 되나 — B 의 원 · 8자를 따라갈 때 관절 각도", fontsize=13, fontweight="bold")
q1c, q2c = ik(*DEMO_C)
q18, q28 = ik(*DEMO_8)
ax.axhspan(Q2_A[0], Q2_A[1], color=C_A, alpha=0.18)
ax.axhspan(Q2_B[0], Q2_B[1], fc="none", ec=C_B, hatch="///", lw=0, alpha=0.5)
ax.axhline(Q2_A[0], color=C_A, lw=1.2)
ax.text(1.01, Q2_A[0], " A 팔꿈치 한계 −90°", color="#555555", fontsize=9, va="center", transform=ax.get_yaxis_transform())
ax.axhline(Q2_B[0], color=C_B, lw=1.2)
ax.text(1.01, Q2_B[0], " B 팔꿈치 한계 −165°", color=C_B, fontsize=9, va="center", transform=ax.get_yaxis_transform())
ax.text(1.01, Q2_B[1], " B 한계 −15°", color=C_B, fontsize=9, va="center", transform=ax.get_yaxis_transform())
ax.text(1.01, 60, " A 범위\n (−90°~+90°)", color="#555555", fontsize=9, va="center", transform=ax.get_yaxis_transform())
ax.plot(T, q1c, color=C_T, lw=2, ls="--", label="어깨 q1 (원)")
ax.plot(T, q2c, color=C_T, lw=2.4, label="팔꿈치 q2 (원)")
ax.plot(T, q28, color=C_8, lw=2.4, label="팔꿈치 q2 (8자)")
ax.fill_between(T, q2c, Q2_A[0], where=q2c < Q2_A[0], color=C_BAD, alpha=0.25, label="A 한계 밖 → A 로는 불가")
ax.fill_between(T, q28, Q2_A[0], where=q28 < Q2_A[0], color=C_BAD, alpha=0.25)
ax.set_xlim(0, 1); ax.set_ylim(-180, 180)
ax.set_xlabel("궤적 한 바퀴 (0 → 1)"); ax.set_ylabel("관절 각도 (°)")
ax.legend(loc="upper left", fontsize=9)
ax.grid(alpha=0.25)

fig.text(0.5, 0.01,
         "공통 가정: 막대 14 + 14 cm, 어깨 축 = 판 아래 여백 중앙 (높이 3), 어깨 20°~160°, 역기구학 해 한쪽 고정, 어깨 8 cm 안 금지, 작업 영역 − 2 cm 여유. "
         "MG90S 는 180° 만 돌기 때문에, A 는 그 180° 를 ±90° 로 양쪽에 나눠 쓰고 B 는 팔이 접히는 쪽에 몰아 씀.",
         ha="center", fontsize=9.5, bbox=dict(fc="#fffbe6", ec="#c9a227", boxstyle="round,pad=0.5"))
plt.subplots_adjust(left=0.04, right=0.93, top=0.88, bottom=0.12, wspace=0.18)
out = Path(__file__).resolve().parent.parent / "images" / "mover_horn_compare.png"
fig.savefig(out, dpi=110)
print(out)
