#!/usr/bin/env python3
"""J5 close-up: back from the LED test to the laser module (breadboard_jetson_integrated.png's J5 wiring).

Student decision 2026-12-12 16:34: after the LED gate run 1627 (every step right by eye and log; gate log VOID by
one 16.2 ms gap) go straight to the laser without the agreed LED re-run.

Remove R6 (L+22 - a22), the LED (c22 / c23) and W15 (b23 - b15); plug the laser's red lead into the left + rail
row 26 (5V_L) and its black lead into a15 (Q1 collector row) - the leads of breadboard_integrated.INTEGRATED.

Checks (exit 1 on failure): laser + on 5V_L, laser - on Q1's collector and nothing else on that net, laser + and -
not on ground / 3.3V_ARM / base / emitter, no LED-test part or wire left, breadboard_integrated.check_physical.
Checker self-tests (each must be caught): laser leads swapped, LED parts left in, black lead on the base row.

Run: python3 docs/design/cad/j5_laser_restore.py -> docs/design/images/breadboard_j5_laser.png
"""
import copy
import importlib.util
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("j5_led_swap_ref", HERE / "j5_led_swap.py")
ls = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ls)
cb, bi = ls.cb, ls.bi
OUT_NAME = "breadboard_j5_laser.png"
LASER_X = -12.2                           # laser body left edge, relative to J5's column a


def laser_layout():
    return copy.deepcopy(bi.INTEGRATED)


def with_leads(lay, plus, minus):
    lay["wires"] = [w for w in lay["wires"] if w[0] not in ("L+", "L−")] + [
        ("L+", "red", "lead", "J14.+", plus, "레이저 +"), ("L−", "black", "lead", "J14.-", minus, "레이저 −")]
    return lay


def check(lay):
    uf, terms, _, occ, _ = cb.build(lay)
    f = uf.find
    assert f("J14.+") == f("J5.B5V"), "laser + is not on 5V_L"
    assert f("J14.-") == f("Q1.C"), "laser - is not on the Q1 collector"
    extra = {t for t in terms if f(t) == f("Q1.C")} - {"Q1.C", "J14.-"}
    assert not extra, f"the collector net also has {sorted(extra)}"
    for n in ("J14.+", "J14.-"):
        for o in ("J5.BGND", "J5.T3V3", "J5.TGND", "Q1.B", "Q1.E"):
            assert f(n) != f(o), f"{n} is on {o}"
    left = {p for p, _, _ in lay["parts"]} & {"R6", "LED"} | {w[0] for w in lay["wires"]} & {"W15"}
    assert not left, f"LED-test parts / wires left in: {sorted(left)}"
    bi.check_physical(lay)
    return len(occ)


def self_tests():
    led_left = laser_layout()
    led_left["parts"] = list(led_left["parts"]) + copy.deepcopy(ls.LED_PARTS)
    led_left["wires"] = list(led_left["wires"]) + copy.deepcopy(ls.LED_WIRES)
    cases = [("laser leads swapped", with_leads(laser_layout(), "J5:a15", "J5:L+26")),
             ("LED parts left in", led_left),
             ("black lead on the base row", with_leads(laser_layout(), "J5:L+26", "J5:a16"))]
    caught = []
    for name, lay in cases:
        try:
            check(lay)
        except AssertionError as e:
            caught.append((name, str(e)))
            continue
        raise SystemExit(f"FAIL: checker self-test not caught: {name}")
    return caught


def ring(ax, p, col="#e63946", r=0.75):
    ax.add_patch(cb.Circle(p, r, fc="none", ec=col, lw=3.0, zorder=14))


def draw(lay, n_holes):
    x5 = cb.boards_of(lay)["J5"].x0
    lx = x5 + LASER_X
    fig, ax, boards, x5 = ls.draw_j5_base(
        lay, "J5 확대 — LED 시험에서 레이저로 되돌리기",
        f"breadboard_jetson_integrated.png 의 J5 와 같음 · 배선 검사 통과: 꽂는 구멍 {n_holes} 개 · 레이저 − 줄에 다른 부품 없음 · "
        f"LED 시험 부품 남지 않음 · YwRobot 밑 없음",
        j5_wires=("W1", "W2", "W3", "W4", "W5", "L+", "L−"),
        routes={"L+": dict(via=[(lx + 2.1, -26.0)], lw=3.0, tags=(0.6,)),
                "L−": dict(via=[(lx + 0.9, -15.6), (x5 - 1.0, -15.6)], lw=3.0, tags=(0.35,))},
        q1_label_y=-11.6,
        before_wires=lambda ax, x5: cb.draw_laser(ax, "J14", lx, -20.6))
    for hole in ("J5:L+26", "J5:a15"):
        ring(ax, cb.hole_xy(boards, hole))
    for hole in ("J5:L+22", "J5:a22", "J5:c22", "J5:c23", "J5:b23", "J5:b15"):
        ring(ax, cb.hole_xy(boards, hole), col="#8d99ae", r=0.6)
    cb.label(ax, x5 + 4.2, -31.6, "빨간 원 = 레이저 두 선 자리 · 회색 원 = LED 시험 부품을 뺀 자리 (비움)", ha="center")
    cb.T(ax, lx + 1.5, -29.9, "팬틸트 위 · 렌즈는\n배경판 가운데를 향함", fs=6.0, ha="center", va="top", color=cb.GRAY)
    tx = x5 + 27.0
    cb.text_block(ax, tx, 3.6, "순서 (arm OFF 에서)", [
        "① J10 버튼 (arm) OFF — 레이저 + 레일에 전원 없음",
        "② 뺌 (회색 원): R6 220 Ω (L+22 · a22) · LED (c22 · c23) · W15 점퍼 (b23 · b15)",
        "③ 레이저 빨간 선 (+) → 왼쪽 + 레일 26 행 (빨간 원)",
        "④ 레이저 검정 선 (−) → a15 (Q1 컬렉터 줄, 빨간 원)",
        "⑤ 나머지 (Q1 · R1a · R1b · R2 · W1 · W2 · W8) 는 그대로",
    ], fs=9.0, dy=1.75)
    cb.text_block(ax, tx, -9.4, "꽂은 뒤 확인 (프로그램 없이)", [
        "• 레이저가 배경판 가운데를 향하는지, 빛 경로에 사람 · 눈높이 없음, 배경판 뒤 막는 판 있음",
        "• arm ON → 레이저는 꺼져 있어야 정상 (ch15 = OFF)",
        "   → 켜지면 즉시 arm OFF 하고 알려 줌 (선이 바뀌었거나 Q1 문제)",
        "• 확인 뒤 arm OFF 로 두고 런 시작",
    ], fs=9.0, dy=1.75)
    cb.text_block(ax, tx, -20.8, "전류 경로", [
        "5V_L (왼쪽 + 레일, arm ON 일 때만 5 V) → 레이저 빨간 선 → 레이저 → 검정 선",
        "  → a15 → 15 행 → Q1 C → (ch15 ON 이면 도통) → E 17 행 → W1 → GND",
        "레이저 전류 ≤ 40 mA (가정, 라벨 확인 전) · MPS2222A 정격 안",
    ], fs=9.0, dy=1.75)
    out = cb.OUT / OUT_NAME
    fig.savefig(out, dpi=150)
    return out


def main():
    lay = laser_layout()
    n = check(lay)
    caught = self_tests()
    print(f"layout checks PASS: {n} holes, laser on 5V_L and the collector, no LED-test part left")
    print(f"checker self-tests caught {len(caught)}/3:")
    for name, why in caught:
        print(f"  - {name}: {why}")
    print(draw(lay, n))
    return 0


if __name__ == "__main__":
    sys.exit(main())
