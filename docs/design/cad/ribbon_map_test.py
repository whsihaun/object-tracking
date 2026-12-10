#!/usr/bin/env python3
"""Temporary test drawing: which T-board pin does the ribbon's brown-end hole reach? (no Jetson involved)

Why (2026-12-10): with the ribbon + T-board on the Jetson, the PCA9685 gets no 3.3 V and I2C bus 1 (header
27 / 28) stops; with the ribbon off, bus 1 comes back at once. Removing every jumper from the T-board breadboard
did not help (18:19), and several ribbons / T-boards fail the same way. So either the Jetson end is placed
differently than believed, or every set maps the brown edge to a different T-board pin than pin 1. This test
checks the second without the Jetson: 5 V from the servo YwRobot (J7) into one brown-end hole of the free
ribbon connector, an LED + 220 Ohm probe on the T-board strips by their silk names.

Checks (exit 1 on failure):
- every hole used exists and holds one lead; nothing under the YwRobot; probe holes are free T-board strip holes
- the probe circuit's nets: probe - R - LED anode, LED cathode on the YwRobot GND rail, supply wire and the
  positive-control hole on the 5 V rail; the LED is not on the supply net
- each marked probe hole shares its strip with the T-board pin whose silk the figure names
- LED current with VF 1.8 - 2.2 V and the rail at 4.75 - 5.25 V stays under LED_I_MAX_MA
Run: python3 docs/design/cad/ribbon_map_test.py -> docs/design/images/ribbon_map_test.png
"""
import importlib.util
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyBboxPatch, Rectangle

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("circuit_breadboard_ref", HERE / "circuit_breadboard.py")
cb = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(cb)
OUT_NAME = "ribbon_map_test.png"

R_OHM = 220.0
VF = (1.8, 2.2)                 # same LED range as the 12-09 LED test (assumption, not measured)
V_RAIL = (4.75, 5.25)           # YwRobot 5 V output, +-5 % (assumption)

LAYOUT = dict(
    boards={"J8": dict(cb.JETSON["boards"]["J8"], at=(18.0, 0.0), title="J8 · 400 구멍 (서보 YwRobot J7)"),
            "J15": dict(cb.JETSON["boards"]["J15"], at=(38.4, 0.0), title="J15 · 400 구멍 (T형 보드)")},
    tboard=cb.JETSON["tboard"],
)
PARTS = {"R": {"a": "J8:d22", "b": "J8:d26"}, "LED": {"A": "J8:b26", "K": "J8:L-26"}}
PROBE_FROM = "J8:a22"           # male-male jumper, its free end is the probe tip
SUPPLY_FROM = "J8:L+20"         # male-male jumper from the 5 V rail to the free connector's brown-end hole
CONTROL = "J8:L+24"             # positive control: probe tip here -> LED must light
# probe holes: (marker, hole, T-board position whose strip it shares)
PROBES = [("①", "J15:a1", 1), ("②", "J15:j1", 2), ("③", "J15:a20", 39), ("④", "J15:j20", 40),
          ("⑤", "J15:a9", 17), ("⑥", "J15:j2", 4)]


def check():
    boards = cb.boards_of(LAYOUT)
    tb = LAYOUT["tboard"]
    occ = {}
    for k, (loc, term, pin) in cb.tboard_pins(tb).items():
        occ[loc] = f"T형 {k}"
    for pid, legs in PARTS.items():
        for t, loc in legs.items():
            occ.setdefault(loc, None)
            assert occ[loc] is None, f"{loc}: two leads ({occ[loc]} and {pid}.{t})"
            occ[loc] = f"{pid}.{t}"
    for loc, what in ((PROBE_FROM, "probe"), (SUPPLY_FROM, "supply")):
        assert loc not in occ, f"{loc}: taken by {occ[loc]}"
        occ[loc] = what
    for loc in occ:
        bid, hole = loc.split(":")
        assert boards[bid].valid(hole), f"{loc}: no such hole"
        kind, a, r = cb.Board.parse(hole)
        if bid == "J8":
            cover = cb.YW_STRIP_COVER if kind == "term" else cb.YW_RAIL_COVER
            assert r > cover, f"{loc} is under the J7 YwRobot"
    node = {loc: boards[loc.split(":")[0]].node(loc.split(":")[1]) for loc in
            list(occ) + [CONTROL] + [h for _, h, _ in PROBES]}
    rails = LAYOUT["boards"]["J8"]["rails"]
    assert node[PROBE_FROM] == node[PARTS["R"]["a"]], "probe and R are not on one strip"
    assert node[PARTS["R"]["b"]] == node[PARTS["LED"]["A"]], "R and the LED anode are not on one strip"
    assert node[PARTS["LED"]["K"]] == rails["L-"], "LED cathode is not on the GND rail"
    assert node[SUPPLY_FROM] == node[CONTROL] == rails["L+"], "supply / control holes are not on the 5 V rail"
    assert node[PARTS["LED"]["A"]] not in (rails["L+"], rails["L-"]), "LED anode on a rail"
    assert CONTROL not in occ, "control hole is taken"
    tb_strip = {boards["J15"].node(loc.split(":")[1]): k for k, (loc, _, _) in cb.tboard_pins(tb).items()}
    for mark, hole, k in PROBES:
        assert hole not in occ, f"{hole}: probe hole taken by {occ[hole]}"
        assert tb_strip.get(node[hole]) == k, f"{mark} {hole} is on T-board position {tb_strip.get(node[hole])}, not {k}"
    i_ma = [(v - vf) / R_OHM * 1e3 for v, vf in ((V_RAIL[0], VF[1]), (V_RAIL[1], VF[0]))]
    assert max(i_ma) < cb.LED_I_MAX_MA, f"LED current up to {max(i_ma):.1f} mA"
    return dict(holes=len(occ), probes=len(PROBES), i_ma=i_ma)


def marker(ax, p, s, fc="#ffd60a"):
    ax.add_patch(Circle(p, 0.62, fc=fc, ec="#7a5c00", lw=1.0, zorder=14, alpha=0.95))
    cb.T(ax, p[0], p[1] - 0.02, s, fs=7.6, ha="center", fontweight="bold", z=15)


def draw(stats):
    fig, ax = cb.frame(0, 116, -39, 26)
    cb.POS.clear()
    cb.DRAWN.clear()
    boards = cb.boards_of(LAYOUT)
    b8, b15 = boards["J8"], boards["J15"]
    cb.heading(ax, 1, 24.2, "리본 · T형 보드 연결 확인 시험 (임시) — 젯슨 없이 LED 로 갈색 끝 구멍이 T형 몇 번 핀으로 가는지 봄",
               "젯슨에는 아무것도 꽂지 않음 · 5 V 는 서보 YwRobot (J7) 에서만 · J15 의 점퍼선 · PCA 선은 모두 뺀 상태 그대로")
    for bid, b in boards.items():
        cb.draw_board(ax, b, LAYOUT["boards"][bid]["title"], {})
    cb.draw_yw(ax, "J7", cb.JETSON["yw"]["J7"], b8)
    cb.draw_plug(ax, "J6", "J7.IN", (8.8, 5.4, 9.6, 3.6), "J6 9 V 1 A 어댑터")
    cb.draw_tboard(ax, LAYOUT["tboard"], b15, {k for _, _, k in PROBES})
    xa, xb = b15.x0 - 4.8, b15.x0 + 16.4          # same ribbon as circuit_breadboard.draw_ribbon, without
    w = (xb - xa) / 40                              # its "brown = pin 1" label: that is what this test checks
    for i in range(40):
        ax.add_patch(Rectangle((xa + i * w, b15.y0 + 6.2), w * 0.92, 15.0 - b15.y0 - 6.2, fc=cb.RIBBON[i % 10],
                               ec="none", zorder=5.5))
    cb.T(ax, (xa + xb) / 2, 10.6, "리본 (T형 쪽은 그대로 꽂아 둠)", fs=6.0, ha="center", fontweight="bold",
         bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="#888888", lw=0.6, alpha=0.95))
    cb.T(ax, xa - 0.3, 10.6, "갈색 선 ▶", fs=6.2, ha="right", color="#8b5a2b", fontweight="bold")
    # free connector (the end that went on the Jetson), seen from its hole side
    yc = 15.0
    ax.add_patch(FancyBboxPatch((xa - 0.7, yc), xb - xa + 1.4, 3.4, boxstyle="round,pad=0,rounding_size=0.3",
                                fc="#d9d9d9", ec="#777777", lw=1.2, zorder=6))
    holes = {}
    for i in range(20):
        for j in range(2):
            p = (xa + 0.53 + i * (xb - xa - 1.06) / 19, yc + 1.0 + j * 1.3)
            holes[(i, j)] = p
            ax.add_patch(Rectangle((p[0] - 0.22, p[1] - 0.22), 0.44, 0.44, fc="#2b2b2b", ec="none", zorder=6.2))
    hA, hB = holes[(0, 0)], holes[(0, 1)]
    for p, s in ((hA, "ⓐ"), (hB, "ⓑ")):
        ax.add_patch(Circle(p, 0.42, fc="none", ec="#ffb000", lw=1.8, zorder=6.4))
    cb.T(ax, xa + 3.0, yc + 4.3, "젯슨에 꽂던 쪽 커넥터 (구멍 면) — 갈색 끝 구멍 ⓐ (아래 줄) · ⓑ (위 줄)", fs=6.6,
         fontweight="bold", z=12)
    cb.T(ax, xa - 1.0, yc - 0.3, "ⓐ", fs=8, ha="right", fontweight="bold", color="#b07800")
    cb.T(ax, xa - 1.0, yc + 2.9, "ⓑ", fs=8, ha="right", fontweight="bold", color="#b07800")
    # probe circuit on J8
    P = {pid: {t: cb.hole_xy(boards, l) for t, l in legs.items()} for pid, legs in PARTS.items()}
    cb.draw_res(ax, "R", P["R"]["a"], P["R"]["b"], "220 Ω (빨 빨 갈 금)", (b8.x0 + 3.2, -24.0), value=R_OHM,
                to=(b8.x0 + 3.45, -24.0))
    cb.draw_led_top(ax, "LED", P["LED"]["A"], P["LED"]["K"])
    cb.label(ax, b8.x0 - 7.0, -28.4, "LED 긴 다리 (+) = b26\n짧은 다리 (−) = 왼쪽 − 레일 26", fs=6.0, ha="center",
             to=(b8.x0 - 0.8, -26.6))
    p_from = cb.hole_xy(boards, PROBE_FROM)
    tip = (30.2, -35.6)
    cb.draw_wire(ax, cb.rounded([p_from, (b8.x0 - 1.2, p_from[1]), (b8.x0 - 1.2, -35.6), tip]), "green", "탐침",
                 ends=("pin", "pin"), lw=3.6, tags_at=(0.55,))
    ax.annotate("", xy=cb.hole_xy(boards, "J15:a1"), xytext=(tip[0] + 0.4, tip[1] + 0.4),
                arrowprops=dict(arrowstyle="->", color="#2b9348", lw=1.2, ls="--", connectionstyle="arc3,rad=-0.25"),
                zorder=13)
    cb.T(ax, tip[0] + 1.0, tip[1] - 0.9, "탐침 끝 → ⓞ 다음 ①~⑥ 에 하나씩 꽂음", fs=6.6, fontweight="bold",
         color="#1b6b33")
    p_sup = cb.hole_xy(boards, SUPPLY_FROM)
    cb.draw_wire(ax, cb.rounded([p_sup, (6.0, p_sup[1]), (6.0, hA[1]), hA]), "red", "5V",
                 ends=("pin", "pin"), lw=3.6, tags_at=(0.12, 0.62))
    marker(ax, cb.hole_xy(boards, CONTROL), "ⓞ", fc="#b7e4c7")
    cb.label(ax, b8.x0 - 7.0, -21.2, "ⓞ 양성 대조\n(5 V 레일)", fs=6.0, ha="center", to=(b8.x0 - 4.1, -23.6))
    names = {1: "+3.3V", 2: "+5V", 39: "GND (맨 아래)", 40: "P21 (맨 아래)", 17: "3.3V (17 번 자리)", 4: "+5V (4 번 자리)"}
    for mark, hole, k in PROBES:
        p = cb.hole_xy(boards, hole)
        marker(ax, p, mark)
        side = "left" if hole.split(":")[1][0] == "j" else "right"
        dx = 0.9 if side == "left" else -0.9
        up = -1.0 if k == 4 else 1.0  # the pin-4 label goes below so it does not cover marker ②
        cb.T(ax, p[0] + dx, p[1] + up, names[k], fs=5.8, ha=side, fontweight="bold", color="#7a5c00", z=15,
             bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="#d9b44a", lw=0.5, alpha=0.95))
    # right column: steps and how to read the result
    x = 60.0
    yb = cb.text_block(ax, x, 20.5, "순서 (젯슨은 꺼 두고 리본은 젯슨에서 뺀 상태)", [
        "① 220 Ω 을 J8 d22–d26 에, LED 긴 다리 (+) 를 b26 · 짧은 다리 (−) 를 왼쪽 − 레일 26 에 꽂음",
        "② 탐침용 수-수 선 한쪽을 J8 a22 에 꽂음 (다른 끝이 탐침)",
        "③ 5 V 선 (수-수): J8 왼쪽 + 레일 20 → 리본 젯슨 쪽 커넥터의 갈색 끝 구멍 ⓐ",
        "④ J7 버튼 켬 (J7 왼쪽 점퍼 = 5V)",
        "⑤ 양성 대조: 탐침을 ⓞ (J8 왼쪽 + 레일 24) 에 꽂음 → LED 가 켜져야 함\n"
        "    안 켜지면 LED 를 뒤집어 다시 (그래도 안 되면 J7 점퍼 · 버튼 확인) — 켜지기 전엔 다음으로 안 감",
        "⑥ 탐침을 ① +3.3V · ② +5V · ③ 맨 아래 GND · ④ 맨 아래 P21 줄에 차례로 꽂고 켜지는 곳을 적음",
        "    구멍은 그림 좌표가 아니라 T형 보드 인쇄 이름과 같은 줄의 빈 구멍 (보드가 한 줄 밀려 있어도 맞게)",
        "⑦ 5 V 선을 갈색 끝 다른 구멍 ⓑ 로 옮겨 ⑥ 을 다시",
        "⑧ (선택) 켜진 줄과 이름이 같은 다른 줄도 대 봄: ⑤ 3.3V (17 번 자리) · ⑥ +5V (4 번 자리)",
        "⑨ 끝나면 J7 버튼 끔. 결과 (ⓐ · ⓑ 마다 켜진 번호) 를 알려 주세요",
    ], fs=6.8, dy=1.36)
    rows = [("ⓐ · ⓑ 가 ① · ② 에서 하나씩 켜짐", "세트 정상 (갈색 → T형 1 · 2 번)", "젯슨 쪽 꽂는 자리가 원인"),
            ("ⓐ · ⓑ 가 ③ · ④ 에서 켜짐", "세트가 뒤집혀 이어짐 (갈색 → 39 · 40 번)", "젯슨 1 번에 갈색 = T형엔 40 번"),
            ("한 구멍에 여러 줄이 같이 켜짐", "T형 보드 안에서 핀이 묶임", "뒤집히면 5 V 가 여러 핀으로"),
            ("ⓞ 은 켜지는데 ①~④ 어디도 안 켜짐", "구멍에 선이 덜 들어감 · 다른 구멍", "5 V 선을 다시 꽂음")]
    yy = cb.table(ax, x, yb - 1.6, "결과 읽는 법", ["결과", "뜻", "다음"], rows, [0, 17.5, 37.0], fs=6.5, dy=1.5,
                  width=54.0)
    i0, i1 = stats["i_ma"]
    cb.text_block(ax, x, yy - 2.4, "안전 · 가정", [
        "• 젯슨은 이 시험과 전기적으로 분리 (리본을 젯슨에서 뺌). 5 V 는 J7 에서만 나옴",
        f"• LED 전류 = (5 V − VF) / 220 Ω ≈ {i0:.0f} ~ {i1:.0f} mA (VF 1.8 ~ 2.2 V · 레일 4.75 ~ 5.25 V 가정, 한계 "
        f"{cb.LED_I_MAX_MA:.0f} mA 미만)",
        "• 5 V 선의 커넥터 쪽 끝이 다른 금속 · GND 레일에 닿지 않게 (닿으면 YwRobot 5 V 단락)",
        "• 구멍 ⓐ · ⓑ 중 어느 쪽이 갈색 선인지는 커넥터마다 달라서 둘 다 봄",
        f"• 그림 점검: 구멍 {stats['holes']} 개 겹침 없음 · 탐침 자리 {stats['probes']} 개가 이름 붙인 T형 핀과 같은 줄",
    ], fs=6.4, dy=1.3)
    return fig


def main():
    stats = check()
    print(f"holes {stats['holes']} (no overlaps), {stats['probes']} probe holes on the named T-board strips, "
          f"LED {stats['i_ma'][0]:.1f}-{stats['i_ma'][1]:.1f} mA")
    fig = draw(stats)
    fig.savefig(cb.OUT / OUT_NAME, dpi=110)
    plt.close(fig)
    print(f"{OUT_NAME}: ok")


if __name__ == "__main__":
    sys.exit(main())
