"""Resistor color-band chart for the resistors the student has to buy.

Values follow the Jetson-side circuit v1.1 (jetson_circuit.py CFG: R1, R2 = 100 k, R3 = 1 k) and the
mover-side sync LED (A, student decision 2026-11-22 04:42; 220 Ohm held, student decision 2026-12-01 18:18,
replacing the 330 Ohm first chosen). Each band set is decoded back to
a value and checked; a corrupted band set must fail the check (positive control), otherwise exit 1.

Run: python3 docs/design/cad/resistor_bands.py -> docs/design/images/resistor_bands.png
"""
import sys
from collections import Counter
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import FancyBboxPatch, Rectangle

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from jetson_circuit import CFG  # noqa: E402  (constants only; drawing runs under __main__)

for _fam in ("AppleGothic", "NanumGothic", "Noto Sans CJK KR", "Noto Sans CJK JP"):
    if any(f.name == _fam for f in font_manager.fontManager.ttflist):
        plt.rcParams["font.family"] = _fam
        break
OUT = HERE.parent / "images"

# standard EIA color code
DIGIT = {"black": 0, "brown": 1, "red": 2, "orange": 3, "yellow": 4,
         "green": 5, "blue": 6, "violet": 7, "gray": 8, "white": 9}
MULT = {**{k: 10 ** v for k, v in DIGIT.items()}, "gold": 0.1, "silver": 0.01}
TOL = {"brown": 1, "red": 2, "gold": 5, "silver": 10}
HEX = {"black": "#111111", "brown": "#8b4513", "red": "#d62828", "orange": "#f77f00", "yellow": "#ffd60a",
       "green": "#2a9d4b", "blue": "#1f5fd6", "violet": "#7b2cbf", "gray": "#8d8d8d", "white": "#ffffff",
       "gold": "#d4af37", "silver": "#c0c0c0"}
KO = {"black": "검정", "brown": "갈색", "red": "빨강", "orange": "주황", "yellow": "노랑", "green": "초록",
      "blue": "파랑", "violet": "보라", "gray": "회색", "white": "흰색", "gold": "금색", "silver": "은색"}

RESISTORS = [
    dict(value=100e3, count=2, side="젯슨 쪽", use="R1 Q1 게이트 풀다운\nR2 핀 31 풀다운",
         b4=["brown", "black", "yellow", "gold"], b5=["brown", "black", "black", "orange", "brown"]),
    dict(value=1e3, count=1, side="젯슨 쪽", use="R3 arm 스위치 → 핀 31 직렬",
         b4=["brown", "black", "red", "gold"], b5=["brown", "black", "black", "brown", "brown"]),
    dict(value=220, count=1, side="표적기 (Pi) 쪽", use="동기 LED 전류 제한 (A안, 보유)",
         b4=["red", "red", "brown", "gold"], b5=["red", "red", "black", "black", "brown"]),
]


def decode(bands):
    *digits, mult, tol = bands
    value = int("".join(str(DIGIT[b]) for b in digits)) * MULT[mult]
    return value, TOL[tol]


def check(rows):
    for r in rows:
        for key, tol in (("b4", 5), ("b5", 1)):
            value, t = decode(r[key])
            assert abs(value - r["value"]) < 1e-9 and t == tol, \
                f"{fmt(r['value'])} {key} decodes to {value:g} Ohm +-{t}%"
    jetson = Counter(v for k, v in CFG.items() if k.startswith("r"))
    listed = Counter({r["value"]: r["count"] for r in rows if r["side"] == "젯슨 쪽"})
    assert jetson == listed, f"Jetson-side counts {dict(listed)} differ from circuit CFG {dict(jetson)}"


def positive_control():
    bad = [dict(r) for r in RESISTORS]
    bad[0] = {**bad[0], "b4": ["brown", "black", "orange", "gold"]}     # 10 k instead of 100 k
    try:
        check(bad)
    except AssertionError as e:
        print(f"positive control caught: {e}")
    else:
        print("positive control NOT caught")
        sys.exit(1)


def fmt(v):
    return f"{v / 1e3:g} kΩ" if v >= 1e3 else f"{v:g} Ω"


def meaning(bands):
    *digits, mult, tol = bands
    out = [str(DIGIT[b]) for b in digits]
    m = MULT[mult]
    out.append(f"×{m / 1e3:g}k" if m >= 1e3 else f"×{m:g}")
    out.append(f"±{TOL[tol]}%")
    return out


def draw_resistor(ax, cx, cy, bands, body):
    w, h = 3.0, 0.8
    x0 = cx - w / 2
    ax.plot([x0 - 0.8, x0 + w + 0.8], [cy, cy], color="#9a9a9a", lw=3, zorder=1, solid_capstyle="round")
    ax.add_patch(FancyBboxPatch((x0, cy - h / 2), w, h, boxstyle="round,pad=0.02,rounding_size=0.3",
                                fc=body, ec="#555555", lw=1.2, zorder=2))
    n = len(bands)
    step = 0.45 if n == 4 else 0.4
    xs = [x0 + 0.45 + i * step for i in range(n - 1)] + [x0 + w - 0.42]
    labels = meaning(bands)
    for x, b, m in zip(xs, bands, labels):
        ax.add_patch(Rectangle((x - 0.1, cy - h / 2 + 0.02), 0.2, h - 0.04, fc=HEX[b], ec="#333333", lw=0.6, zorder=3))
        ax.text(x, cy - 0.62, KO[b], ha="center", va="top", fontsize=8.5)
        ax.text(x, cy - 0.95, m, ha="center", va="top", fontsize=7.5, color="#555555")


def main():
    check(RESISTORS)
    positive_control()
    for r in RESISTORS:
        print(f"{fmt(r['value'])} x{r['count']}: 4-band {r['b4']} / 5-band {r['b5']} ok")

    fig = plt.figure(figsize=(14, 9))
    ax = fig.add_axes([0, 0, 1, 1])
    ax.set_xlim(0, 14)
    ax.set_ylim(0, 9)
    ax.axis("off")
    ax.text(0.4, 8.65, "구해야 할 저항 — 띠 색과 개수 (합계 4 개)", fontsize=17, fontweight="bold", va="top")
    ax.text(0.4, 8.12, "1/4 W. 4띠 (탄소피막 ±5 %) 와 5띠 (금속피막 ±1 %) 중 어느 쪽을 사도 됨. "
                       "왼쪽부터 읽고, 오차 띠 (금색 · 갈색) 가 오른쪽 끝", fontsize=10, va="top", color="#444444")
    for x, t in ((0.4, "값 · 개수 · 용도"), (6.3, "4띠 (±5 %)"), (10.9, "5띠 (±1 %)")):
        ax.text(x, 7.45, t, fontsize=11, fontweight="bold", ha="left" if x < 1 else "center", va="center")
    ax.plot([0.4, 13.6], [7.15, 7.15], color="#cccccc", lw=1)
    for i, r in enumerate(RESISTORS):
        cy = 6.2 - i * 2.05
        ax.text(0.4, cy + 0.35, fmt(r["value"]), fontsize=20, fontweight="bold", va="center")
        ax.text(2.55, cy + 0.35, f"× {r['count']} 개", fontsize=16, fontweight="bold", va="center", color="#d62828")
        ax.text(0.4, cy - 0.35, r["side"], fontsize=9.5, va="center", color="#2a6f97", fontweight="bold")
        ax.text(1.85, cy - 0.35, r["use"], fontsize=9, va="top" if "\n" in r["use"] else "center",
                color="#333333", linespacing=1.3)
        draw_resistor(ax, 6.3, cy + 0.2, r["b4"], "#e9d7a5")
        draw_resistor(ax, 10.9, cy + 0.2, r["b5"], "#8ec5e8")
        if i < len(RESISTORS) - 1:
            ax.plot([0.4, 13.6], [cy - 1.15, cy - 1.15], color="#eeeeee", lw=1)
    # color code legend
    ax.text(0.4, 0.95, "색 코드", fontsize=10, fontweight="bold", va="center")
    for j, name in enumerate(list(DIGIT) + ["gold"]):
        x = 1.6 + j * 1.0
        ax.add_patch(Rectangle((x, 0.8), 0.3, 0.3, fc=HEX[name], ec="#333333", lw=0.6))
        val = str(DIGIT[name]) if name in DIGIT else "±5%"
        ax.text(x + 0.38, 0.95, f"{KO[name]} {val}", fontsize=8, va="center")
    ax.text(0.4, 0.35, "⚠ 5띠 1 kΩ (갈 · 검 · 검 · 갈 · 갈) 은 거꾸로 읽어도 그럴듯해 보임 → 꽂기 전에 멀티미터로 저항값을 잼",
            fontsize=9.5, color="#d62828", va="center")
    OUT.mkdir(exist_ok=True)
    fig.savefig(OUT / "resistor_bands.png", dpi=110)
    print("ok")


if __name__ == "__main__":
    main()
