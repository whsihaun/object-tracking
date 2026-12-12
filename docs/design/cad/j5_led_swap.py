#!/usr/bin/env python3
"""J5 close-up: a red LED + 220 ohm in place of the laser module, for the LED gate test (AGENTS.md §8: LED first).

Student request 2026-12-12 (LED stayed dark while ch15 read back full ON): draw where the LED goes.
The agent's earlier text instruction (220 ohm L+13 - a13, LED b13 / b15) put both parts under the J10 YwRobot by
this drawing set's own cover rows (strips 1-13, rail holes 1-15; rail hole 13 does not exist, the rail groups are
2-6 / 8-12 / 14-18 / 20-24 / 26-30), so it is replaced here by free rows 22 / 23 and
one jumper to the collector row 15.

Layout = breadboard_integrated.INTEGRATED with the laser leads L+ / L- removed and
  R6  220 ohm      J5:L+22 - J5:a22
  LED red 5 mm     + (long leg) J5:c22, - (short leg, flat rim) J5:c23
  W15 black jumper J5:b23 -> J5:b15 (Q1 collector row, where the laser's black lead was: a15)

Checks (exit 1 on failure): R6 on the 5V_L (arm) rail, R6 in series with the LED + leg, the LED - leg on Q1's
collector, neither LED node shorted to a supply, ground, base or emitter, nothing else on the two LED nets, and
breadboard_integrated.check_physical (nothing under a YwRobot, resistor lead spans, TO-92 legs).
Positive controls (each must be caught): LED reversed, jumper on the base row, R6 on the ground rail, the earlier
row-13 placement, LED leg in an occupied hole.

Run: python3 docs/design/cad/j5_led_swap.py -> docs/design/images/breadboard_j5_led.png
"""
import copy
import importlib.util
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("breadboard_integrated_ref", HERE / "breadboard_integrated.py")
bi = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(bi)
cb = bi.cb
OUT_NAME = "breadboard_j5_led.png"

LED_PARTS = [("R6", "res", {"a": "J5:L+22", "b": "J5:a22"}),
             ("LED", "led", {"A": "J5:c22", "K": "J5:c23"})]
LED_WIRES = [("W15", "black", "mm", "J5:b23", "J5:b15", "LED 짧은 다리 줄 → Q1 컬렉터 줄 (15 행)")]
R6_OHM = 220.0
VF_RED, VCE_SAT, V_RAIL = 2.0, 0.1, 5.0         # assumptions: red LED forward drop, saturated MPS2222A, 5V_L


def led_layout(parts=None, wires=None):
    lay = copy.deepcopy(bi.INTEGRATED)
    lay["wires"] = [w for w in lay["wires"] if w[0] not in ("L+", "L−")] + copy.deepcopy(wires or LED_WIRES)
    lay["parts"] = list(lay["parts"]) + copy.deepcopy(parts or LED_PARTS)
    return lay


def check(lay):
    uf, terms, _, occ, _ = cb.build(lay)
    f = uf.find
    assert f("R6.a") == f("J5.B5V"), "R6 is not on the 5V_L (arm) rail"
    assert f("R6.b") == f("LED.A"), "R6 is not in series with the LED + leg"
    assert f("LED.K") == f("Q1.C"), "the LED - leg is not on the Q1 collector"
    for n in ("R6.b", "LED.K"):
        for o in ("J5.B5V", "J5.BGND", "J5.T3V3", "J5.TGND", "Q1.B", "Q1.E"):
            assert f(n) != f(o), f"{n} is shorted to {o}"
    for n, allowed in (("R6.b", {"R6.b", "LED.A"}), ("LED.K", {"LED.K", "Q1.C"})):
        extra = {t for t in terms if f(t) == f(n)} - allowed
        assert not extra, f"the {n} net also has {sorted(extra)}"
    bi.check_physical(lay)
    return len(occ)


def positive_controls():
    swap = lambda d: {"A": d["K"], "K": d["A"]}
    cases = [
        ("LED reversed", led_layout(parts=[LED_PARTS[0], ("LED", "led", swap(LED_PARTS[1][2]))])),
        ("jumper on the base row", led_layout(wires=[("W15", "black", "mm", "J5:b23", "J5:b16", "")])),
        ("R6 on the ground rail", led_layout(parts=[("R6", "res", {"a": "J5:L-22", "b": "J5:a22"}), LED_PARTS[1]])),
        ("earlier row-13 placement", led_layout(parts=[("R6", "res", {"a": "J5:L+11", "b": "J5:a13"}),
                                                       ("LED", "led", {"A": "J5:b13", "K": "J5:b15"})], wires=[])),
        ("LED leg in Q1's hole", led_layout(parts=[LED_PARTS[0], ("LED", "led", {"A": "J5:c22", "K": "J5:c17"})])),
    ]
    caught = []
    for name, lay in cases:
        if name == "earlier row-13 placement":
            lay["wires"] = [w for w in lay["wires"] if w[0] != "W15"]
        try:
            check(lay)
        except AssertionError as e:
            caught.append((name, str(e)))
            continue
        raise SystemExit(f"FAIL: positive control not caught: {name}")
    return caught


W15_ROUTE = {"via": [(0.5, -22.6), (0.5, -15.4)], "tags": (0.45,)}     # x relative to J5's column a
STUBS = (("W8", "purple", "J5:j19", "W8 → J11 ch15 PWM 핀 (그대로)", -19),
         ("W6", "green", "J5:j23", "W6 → T형 31 번 (arm 감지, 그대로)", -23),
         ("W7", "black", "J5:R-24", "W7 → T형 30 번 GND (그대로)", -24.9))


def draw_j5_base(lay, title, sub, j5_wires=("W1", "W2", "W3", "W4", "W5", "W15"), routes=None, stubs=STUBS,
                 q1_label_y=-17.6, before_wires=None):
    """J5 with its parts, the J10 YwRobot, the wires inside J5 and stubs of the wires that leave it.
    The LED parts (R6, LED) are drawn when the layout has them; before_wires(ax, x5) draws extra parts (e.g. the
    laser module) before the wires are placed, so leads can end on their registered terminals."""
    boards = cb.boards_of(lay)
    uf = cb.build(lay)[0]
    b5 = boards["J5"]
    x5 = b5.x0
    fig, ax = cb.frame(x5 - 13.0, x5 + 60.0, -35.5, 9.5, unit_in=0.26)
    cb.POS.clear()
    cb.DRAWN.clear()
    cb.LENGTHS.clear()
    cb.heading(ax, x5 - 12.0, 7.6, title, sub)
    palette = [("J5.B5V", "#d62828"), ("J5.T3V3", "#f08c00"), ("J5.TGND", "#555555"), ("J4.p31", "#2b9348"),
               ("R5a.b", "#95d5b2"), ("Q1.B", "#c77dff"), ("Q1.C", "#7b2cbf"), ("R1a.b", "#dcc6f5"),
               ("R1b.b", "#9d4edd"), ("R3a.b", "#ffd6a5"), ("R6.b", "#ffd43b")]
    tints = cb.tints_for(lay, uf, boards, palette)
    cb.draw_board(ax, b5, lay["boards"]["J5"]["title"],
                  {k: v for k, v in tints.items() if k.startswith("J5:") or k in b5.rails.values()})
    P = cb.legs_xy(lay, boards)
    gx = x5 + 15.9
    cb.draw_res(ax, "R4", P["R4"]["a"], P["R4"]["b"], "R4 220", (gx, -20.4), to=(x5 + 10.45, -20.0))
    cb.draw_res(ax, "R3a", P["R3a"]["a"], P["R3a"]["b"], "R3a 220", (x5 + 7.5, -18.5), ha="right")
    cb.draw_res(ax, "R3b", P["R3b"]["a"], P["R3b"]["b"], "R3b 220", (x5 + 7.5, -22.2), ha="right", to=(x5 + 8.6, -21.9))
    cb.draw_res(ax, "R5a", P["R5a"]["a"], P["R5a"]["b"], "R5a 39k", (gx, -25.7), to=(x5 + 10.45, -25.0))
    cb.draw_res(ax, "R5b", P["R5b"]["a"], P["R5b"]["b"], "R5b 30k", (gx, -28.4), to=(x5 + 9.45, -28.5))
    cb.draw_res(ax, "R1a", P["R1a"]["a"], P["R1a"]["b"], "R1a 220", (x5 + 6.0, -14.55), ha="center")
    cb.draw_res(ax, "R1b", P["R1b"]["a"], P["R1b"]["b"], "R1b 220", (x5 + 9.9, -14.55), ha="left", to=(x5 + 9.3, -16.3))
    cb.draw_res(ax, "R2", P["R2"]["a"], P["R2"]["b"], "R2 39k", (x5 + 2.4, -18.6), ha="right")
    cb.draw_to92(ax, "Q1", P["Q1"], "Q1 MPS2222A\n평평한 면 → d 열\nC 15 · B 16 · E 17 행", (x5 - 5.6, q1_label_y),
                 ha="right", to=(x5 + 1.1, -16.3))
    if "R6" in P:                     # the LED parts, on a yellow halo so they read as "added for this test"
        _draw_led_parts(ax, P, x5)
    cb.draw_yw(ax, "J10", lay["yw"]["J10"], b5)
    cb.label(ax, x5 + 5.6, 2.1, "J10 점퍼: 왼쪽 5V · 오른쪽 3.3V · 버튼 = arm", fs=6.4, ha="center")
    if before_wires:
        before_wires(ax, x5)
    r = {"W1": dict(tags=(0.5,)), "W2": dict(tags=(0.5,)), "W3": dict(tags=(0.5,)), "W4": dict(tags=(0.5,)),
         "W5": dict(tags=(0.5,)),
         "W15": dict(via=[(x5 + x, y) for x, y in W15_ROUTE["via"]], tags=W15_ROUTE["tags"])}
    r.update(routes or {})
    cb.place_wires(ax, dict(lay, wires=[w for w in lay["wires"] if w[0] in j5_wires]), boards, r)
    for tag, col, hole, text, y in stubs:                    # wires that leave J5
        p = cb.hole_xy(boards, hole)
        cb.draw_wire(ax, [p, (x5 + 18.2, y)], col, tag, ends=("pin", "none"), lw=3.2, tags_at=(0.55,))
        cb.T(ax, x5 + 18.6, y, text, fs=6.4, va="center")
    return fig, ax, boards, x5


def _draw_led_parts(ax, P, x5):
    ax.add_patch(cb.FancyBboxPatch((x5 - 4.1, -23.75), 7.0, 2.5, boxstyle="round,pad=0,rounding_size=0.4",
                                   fc="#fff3b0", ec="#e0a800", lw=1.6, ls="--", alpha=0.6, zorder=1.3))
    cb.draw_res(ax, "R6", P["R6"]["a"], P["R6"]["b"], "R6 220 Ω (새로)\n빨 빨 갈 금", (x5 - 5.6, -21.2), ha="right",
                to=(x5 - 1.7, -22.0), value=R6_OHM)
    cb.draw_led_top(ax, "LED", P["LED"]["A"], P["LED"]["K"])
    cb.label(ax, x5 - 5.6, -25.0, "빨강 LED (새로)\n긴 다리 + → c22\n짧은 다리 − → c23\n(테두리 평평한 쪽 = −)", ha="right",
             to=(x5 + 1.3, -22.9))


def draw(lay, n_holes):
    fig, ax, boards, x5 = draw_j5_base(
        lay, "J5 확대 — 레이저 대신 LED 시험 배선 (빨강 LED + 220 Ω)",
        f"breadboard_jetson_integrated.png 의 J5 에서 레이저 두 선만 빼고 LED · R6 · W15 를 더함 · "
        f"배선 검사 통과: 꽂는 구멍 {n_holes} 개 · LED 두 줄에 다른 부품 없음 · YwRobot 밑 없음")
    # instructions
    tx = x5 + 27.0
    cb.text_block(ax, tx, 3.6, "바꾸는 순서 (arm OFF 에서)", [
        "① J10 버튼 (arm) 을 OFF 함",
        "② 레이저 빨간 선 (왼쪽 + 레일 26) · 검정 선 (a15) 을 뺌",
        "③ 전에 꽂은 220 Ω · LED 를 모두 뺌",
        "     — 전 안내의 13 행 (L+13 · a13 · b13) 은 YwRobot 몸체 밑이라 틀린 자리였음",
        "④ R6 220 Ω: 왼쪽 + 레일 22 행 ↔ a22 (방향 무관)",
        "⑤ LED: 긴 다리 (+) → c22, 짧은 다리 (−) → c23",
        "⑥ W15 검정 점퍼: b23 → b15 (Q1 컬렉터 줄, 레이저 검정 선과 같은 15 행)",
        "⑦ 나머지 (Q1 · R1a · R1b · R2 · W1 · W2 · W8) 는 그대로 둠",
    ], fs=9.0, dy=1.75)
    i_ma = (V_RAIL - VF_RED - VCE_SAT) / R6_OHM * 1e3
    cb.text_block(ax, tx, -12.6, "전류 경로", [
        "5V_L (왼쪽 + 레일, arm ON 일 때만 5 V)",
        "  → R6 220 Ω → 22 행 → LED + ▶|  − → 23 행",
        "  → W15 → 15 행 → Q1 C → (ch15 ON 이면 도통) → E 17 행 → W1 → GND",
        f"켜졌을 때 ≈ ({V_RAIL:.0f} − {VF_RED:.1f} − {VCE_SAT:.1f}) V / {R6_OHM:.0f} Ω ≈ {i_ma:.0f} mA",
        "  (빨강 LED 2.0 V · 포화 0.1 V 는 가정, LED 정격 20 mA 안)",
    ], fs=9.0, dy=1.75)
    cb.text_block(ax, tx, -24.2, "꽂은 뒤 바로 확인 (프로그램 없이)", [
        "• arm ON 해도 LED 는 꺼져 있어야 정상 (ch15 = OFF 상태)",
        "  → 켜지면 arm OFF 하고 알려 줌 (Q1 방향 · W15 자리 확인)",
        "• 시험 A: arm OFF → W15 의 b15 쪽 끝을 왼쪽 − 레일 23 행으로 옮김 → arm ON",
        "  → LED 켜짐 = LED · R6 · 5 V 정상. 확인 뒤 W15 를 b15 로 되돌림",
    ], fs=9.0, dy=1.75)
    out = cb.OUT / OUT_NAME
    fig.savefig(out, dpi=150)
    return out


def main():
    lay = led_layout()
    n = check(lay)
    caught = positive_controls()
    print(f"layout checks PASS: {n} holes, LED nets clean, nothing under a YwRobot")
    print(f"positive controls caught {len(caught)}/5:")
    for name, why in caught:
        print(f"  - {name}: {why}")
    print(draw(lay, n))
    return 0


if __name__ == "__main__":
    sys.exit(main())
