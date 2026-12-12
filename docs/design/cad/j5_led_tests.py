#!/usr/bin/env python3
"""Drawings for finding why the J5 test LED stays dark while ch15 reads back full ON (2026-12-12 runs 1557, 1611).

Student request 2026-12-12: every rewiring instruction comes as a drawing. Three drawings:
  breadboard_j11_ch15_w8.png  W8's female end on J11 ch15, PWM row (the row next to the chip)
  breadboard_j5_led_testA.png test A: W15's b15 end moved to the left - rail row 23 -> LED, R6, 5V_L alone
  breadboard_j5_led_testB.png test B: W8 unplugged from J11, jumper TB f19 -> right + rail row 18 (3.3V_ARM)
                              drives Q1's base through R1b + R1a -> Q1, R1, W15, W1 without the PCA9685

Checks (exit 1 on failure), on j5_led_swap.led_layout() changed per test:
  test A: R6 on 5V_L, R6 -> LED +, LED - on ground, nothing else on the LED nets, physical checks
  test B: R1b's row on 3.3V_ARM, Q1's base reached only through R1b + R1a (not on 3.3V_ARM itself), LED - on the
          collector, W8 gone (no 3.3 V back into ch15), physical checks
  J11: W8's J11 end is the ch15 PWM pin of the drawn header
Checker self-tests (each must be caught): test A with W15 still on b15; test B with TB on the base row; test B
with W8 still on J11; J11 with W8 on ch15's V+ pin.

Run: python3 docs/design/cad/j5_led_tests.py
"""
import copy
import importlib.util
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("j5_led_swap_ref", HERE / "j5_led_swap.py")
ls = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ls)
cb = ls.cb

V_ARM, VBE, R1_OHM = 3.3, 0.7, 440.0                 # 3.3V_ARM rail, base-emitter drop (assumption), R1a + R1b


def wire(lay, tag):
    return next(w for w in lay["wires"] if w[0] == tag)


def test_a_layout(w15_to="J5:L-23"):
    lay = ls.led_layout()
    lay["wires"] = [w if w[0] != "W15" else ("W15", "black", "mm", "J5:b23", w15_to, "시험 A") for w in lay["wires"]]
    return lay


def test_b_layout(tb_to="J5:f19", keep_w8=False):
    lay = ls.led_layout()
    if not keep_w8:
        lay["wires"] = [w for w in lay["wires"] if w[0] != "W8"]
    lay["wires"].append(("TB", "orange", "mm", tb_to, "J5:R+18", "시험 B: 3.3V_ARM → R1b 줄"))
    return lay


def nets(lay):
    uf, terms = cb.build(lay)[:2]
    return uf.find, terms


def check_a(lay):
    f, terms = nets(lay)
    assert f("R6.a") == f("J5.B5V"), "R6 not on 5V_L"
    assert f("R6.b") == f("LED.A"), "R6 not in series with LED +"
    assert f("LED.K") == f("J5.BGND"), "test A: LED - not on ground"
    extra = {t for t in terms if f(t) == f("R6.b")} - {"R6.b", "LED.A"}
    assert not extra, f"LED + net also has {sorted(extra)}"
    ls.bi.check_physical(lay)


def check_b(lay):
    f, terms = nets(lay)
    assert f("R1b.b") == f("J5.T3V3"), "test B: R1b's row not on 3.3V_ARM"
    assert f("Q1.B") != f("J5.T3V3"), "test B: Q1 base straight on 3.3V_ARM (no R1 in between)"
    assert f("Q1.B") == f("R1a.a") and f("R1a.b") == f("R1b.a"), "test B: base path is not R1a + R1b"
    assert f("LED.K") == f("Q1.C") and f("R6.b") == f("LED.A") and f("R6.a") == f("J5.B5V"), "LED path changed"
    for t in ("J11.c15", "J11.c15P"):
        assert t not in terms or f(t) != f("J5.T3V3"), "test B: 3.3 V would drive back into ch15 (W8 still on J11)"
    ls.bi.check_physical(lay)


def check_j11(w8_end="J11.c15"):
    assert w8_end in ("J11.c15", "J11.c15P"), f"W8 on {w8_end}, not the ch15 PWM pin"
    return True


def self_tests():
    cases = [("test A with W15 still on b15", lambda: check_a(test_a_layout("J5:b15"))),
             ("test B with TB on the base row", lambda: check_b(test_b_layout("J5:a16"))),
             ("test B with W8 still on J11", lambda: check_b(test_b_layout(keep_w8=True))),
             ("J11 with W8 on ch15 V+", lambda: check_j11("J11.c15V"))]
    caught = []
    for name, fn in cases:
        try:
            fn()
        except AssertionError as e:
            caught.append((name, str(e)))
            continue
        raise SystemExit(f"FAIL: checker self-test not caught: {name}")
    return caught


def ring(ax, p, r=0.75, col="#e63946"):
    ax.add_patch(cb.Circle(p, r, fc="none", ec=col, lw=3.0, zorder=14))


def draw_test_a(lay):
    fig, ax, boards, x5 = ls.draw_j5_base(
        lay, "시험 A — LED · 220 Ω · 5 V 만 확인 (Q1 을 건너뜀, 프로그램 없이)",
        "W15 의 b15 쪽 끝만 왼쪽 − 레일 23 행으로 옮김 · 나머지는 breadboard_j5_led.png 그대로 · 배선 검사 통과",
        routes={"W15": dict(bulge=-0.8, tags=(0.5,))})
    ring(ax, cb.hole_xy(boards, "J5:L-23"))
    ring(ax, cb.hole_xy(boards, "J5:b15"), col="#8d99ae")
    cb.label(ax, x5 - 5.6, -29.5, "빨간 원 = W15 새 자리\n(왼쪽 − 레일 23 행, 파란 선 쪽)\n회색 원 = 원래 자리 b15 (비움)",
             ha="right", to=(x5 - 2.6, -23.3))
    tx = x5 + 27.0
    cb.text_block(ax, tx, 3.6, "순서", [
        "① arm (J10 버튼) OFF",
        "② W15 검정 점퍼의 b15 쪽 끝을 뽑음 (b23 쪽 끝은 그대로)",
        "③ 뽑은 끝을 왼쪽 − 레일 23 행에 꽂음 (빨간 원)",
        "④ arm ON — 프로그램은 돌리지 않음",
    ], fs=9.0, dy=1.75)
    cb.text_block(ax, tx, -8.8, "결과 읽기", [
        "• LED 켜짐 → LED · R6 · 5 V 는 정상",
        "   → arm OFF, W15 를 b15 로 되돌린 뒤 시험 B",
        "• LED 꺼짐 → 문제는 LED 쪽",
        "   → LED 긴 다리가 c22 인지 (거꾸로면 안 켜짐)",
        "   → R6 이 빨간 선 쪽 (+) 레일 22 행인지",
        "   → J10 왼쪽 점퍼가 5V 인지",
    ], fs=9.0, dy=1.75)
    cb.text_block(ax, tx, -23.0, "전류 경로 (이 시험)", [
        "5V_L → R6 220 Ω → LED → W15 → − 레일 (GND)",
        "Q1 · ch15 · 프로그램과 무관하게 arm ON 이면 켜져야 함",
    ], fs=9.0, dy=1.75)
    out = cb.OUT / "breadboard_j5_led_testA.png"
    fig.savefig(out, dpi=150)
    return out


def draw_test_b(lay):
    stubs = (("W6", "green", "J5:j23", "W6 → T형 31 번 (arm 감지, 그대로)", -23),
             ("W7", "black", "J5:R-24", "W7 → T형 30 번 GND (그대로)", -24.9))
    fig, ax, boards, x5 = ls.draw_j5_base(
        lay, "시험 B — Q1 · R1 · W15 확인 (PCA9685 대신 3.3 V 로 베이스를 켬, 프로그램 없이)",
        "시험 A 에서 LED 가 켜졌을 때만 · W15 는 b15 로 되돌린 상태 · W8 은 J11 에서 뽑음 · 배선 검사 통과",
        j5_wires=("W1", "W2", "W3", "W4", "W5", "W15", "TB"),
        routes={"TB": dict(bulge=1.2, tags=(0.5,))}, stubs=stubs)
    p = cb.hole_xy(boards, "J5:j19")
    cb.draw_wire(ax, [p, (x5 + 15.6, -19.6), (x5 + 17.2, -17.2)], "purple", "W8", ends=("pin", "female"), lw=3.2,
                 tags_at=(0.35,))
    cb.T(ax, x5 + 17.6, -17.0, "W8 — J11 쪽 암 끝을 뽑아 둠\n(빵판 j19 쪽은 그대로)", fs=6.6, va="center",
         color="#6a1b9a", fontweight="bold")
    ring(ax, cb.hole_xy(boards, "J5:f19"))
    ring(ax, cb.hole_xy(boards, "J5:R+18"))
    cb.label(ax, x5 + 4.2, -31.6, "빨간 원 두 개 = 새 점퍼 TB 의 두 끝\nf19 ↔ 오른쪽 + 레일 18 행 (주황 = 3.3 V 쪽)",
             ha="center")
    tx = x5 + 27.0
    i_b = (V_ARM - VBE) / R1_OHM * 1e3
    cb.text_block(ax, tx, 3.6, "순서", [
        "① arm OFF",
        "② W15 가 b15 에 꽂혀 있는지 확인 (시험 A 에서 되돌림)",
        "③ W8 의 암 끝을 J11 (PCA9685) 에서 뽑음 — 빵판 j19 쪽은 그대로",
        "④ 수-수 점퍼 TB: f19 ↔ 오른쪽 + 레일 18 행 (빨간 원 두 개)",
        "⑤ arm ON — 프로그램은 돌리지 않음",
        "⑥ 끝나면 arm OFF → TB 뽑음 → W8 을 J11 ch15 PWM 핀에 다시 꽂음",
        "     (breadboard_j11_ch15_w8.png)",
    ], fs=9.0, dy=1.75)
    cb.text_block(ax, tx, -12.6, "결과 읽기", [
        "• LED 켜짐 → Q1 · R1a · R1b · W15 · W1 정상",
        "   → 문제는 W8 (ch15 PWM 핀이 아닌 곳에 꽂힘, 또는 선 불량)",
        "• LED 꺼짐 → Q1 방향 (평평한 면 → d 열, C 15 · B 16 · E 17),",
        "   R1a (e16–g16) · R1b (h16–h19) · W1 (a17 → − 레일) 확인",
    ], fs=9.0, dy=1.75)
    cb.text_block(ax, tx, -23.6, "전류 (이 시험)", [
        f"베이스: 3.3V_ARM → TB → R1b → R1a → B ≈ ({V_ARM} − {VBE}) V / {R1_OHM:.0f} Ω ≈ {i_b:.1f} mA",
        "  (0.7 V 는 가정) · W8 을 뽑아 두므로 3.3 V 가 ch15 로 거꾸로 들어가지 않음",
    ], fs=9.0, dy=1.75)
    out = cb.OUT / "breadboard_j5_led_testB.png"
    fig.savefig(out, dpi=150)
    return out


def draw_j11():
    X, Y = 14.0, 10.5
    fig, ax = cb.frame(X - 14.0, X + 52.0, Y - 9.0, Y + 17.5, unit_in=0.30)
    cb.POS.clear()
    cb.DRAWN.clear()
    cb.heading(ax, X - 13.0, Y + 16.0, "J11 (PCA9685) — W8 의 암 끝은 ch15 의 PWM 핀에",
               "그림의 보드 방향은 breadboard_jetson_integrated.png 와 같음 (서보 헤더가 위, ch0 이 오른쪽 끝) · "
               "실물은 보드 위 흰 글씨 「15」 와 「PWM」 으로 확인")
    cb.draw_pca180(ax, "J11", X, Y, "J11", {0, 1, 12, 13, 15})
    pos = cb.POS
    for ch, name in ((0, "pan"), (1, "tilt"), (12, "표적기\n어깨"), (13, "표적기\n팔꿈치")):
        x = pos[f"J11.c{ch}P"][0]
        ax.add_patch(cb.Rectangle((x - 0.42, Y + 7.15), 0.84, 2.9, fc="#262626", ec="#000000", alpha=0.85, zorder=5))
        cb.T(ax, x, Y + 11.0, name, fs=5.6, ha="center", va="bottom", linespacing=1.0)
    pw = pos["J11.c15P"]
    cb.draw_wire(ax, [pw, (X - 2.6, pw[1]), (X - 2.6, Y - 6.0)], "purple", "W8",
                 ends=("female", "none"), lw=3.6, tags_at=(0.55,))
    cb.T(ax, X - 2.2, Y - 6.6, "→ 빵판 J5 j19 (보라 점퍼 W8)", fs=7.0, va="center")
    ring(ax, pw, r=0.6)
    cb.label(ax, X - 4.0, Y + 4.4, "여기: ch15 줄 · PWM 핀\n(세 핀 중 칩 쪽 안쪽, 노란 칸)", ha="right",
             to=(pw[0] - 0.5, pw[1] - 0.4))
    cb.label(ax, X - 4.0, Y + 10.6, "같은 ch15 줄의 V+ (가운데, 빨강)\n· GND (바깥, 검정) 에는 꽂지 않음", ha="right",
             to=(pos["J11.c15V"][0] - 0.3, pos["J11.c15V"][1] + 0.2))
    tx = X + 29.0
    cb.text_block(ax, tx, Y + 11.0, "순서", [
        "① arm OFF",
        "② 보드 위 흰 글씨 「15」 가 적힌 세로 줄을 찾음",
        "     (0 번은 pan 서보, 1 번은 tilt 서보가 꽂힌 쪽 반대 끝)",
        "③ 그 줄 세 핀 중 「PWM」 줄 (칩 쪽 안쪽) 에 W8 암 끝을 꽂음",
        "④ W8 의 다른 끝 (수) 은 빵판 J5 j19",
    ], fs=9.0, dy=1.75)
    cb.text_block(ax, tx, Y - 1.0, "왜", [
        "PWM 핀 = PCA9685 가 ch15 를 켜고 끄는 신호 (3.3 V)",
        "→ W8 → R1b → R1a → Q1 베이스 → Q1 이 켜져 LED (레이저) 에 전류",
        "이 핀이 비어 있으면 칩이 ON 이어도 LED 는 꺼져 있음",
    ], fs=9.0, dy=1.75)
    out = cb.OUT / "breadboard_j11_ch15_w8.png"
    fig.savefig(out, dpi=150)
    return out


def main():
    la, lb = test_a_layout(), test_b_layout()
    check_a(la)
    check_b(lb)
    check_j11(wire(ls.bi.INTEGRATED, "W8")[4])
    caught = self_tests()
    print("layout checks PASS: test A, test B, J11 W8 end")
    print(f"checker self-tests caught {len(caught)}/4:")
    for name, why in caught:
        print(f"  - {name}: {why}")
    for out in (draw_j11(), draw_test_a(la), draw_test_b(lb)):
        print(out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
