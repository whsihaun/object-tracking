#!/usr/bin/env python3
"""Breadboard assembly drawings for the no-purchase build, one figure per side (same circuit as circuit_full.py).

v2 (2026-12-09): drawn after the student's photo of the real parts -- 400-hole breadboards standing upright
(row 1 at the top; photo: docs/design/images/breadboard_parts_photo.jpg), an MB102-type YwRobot plugged across the top of a board, a T-Cobbler Plus V2.2 straddling
the centre gap with its box header beyond row 1, and a rainbow 40-way ribbon (brown edge = pin 1). On each
side the servo YwRobot board and the T-board board are joined edge to edge as in the photo; the Jetson side
adds a third 400-hole board for the laser / arm network.

2026-12-09: R1, R3 and the bleeder follow circuit_full.py's 220 Ohm option X (R1a + R1b, R3a + R3b in series,
one R4); the J5 arm network moved down a few rows to make room for the two series pairs.

Every lead and wire end sits in a named breadboard hole (column letter + row number, or a rail hole), so the
circuit can be built hole by hole. The circuit is not restated here: the reference nets come from
circuit_full.py's netlist and the breadboard placement below is checked against it.

Checks (exit 1 on failure):
- the nets computed from the breadboard (the a-e and f-j strips of each row, the rails, leads, wires, cables
  and the header behind the T-board) answer "same net?" exactly as circuit_full.py does, for every pair of its
  terminals (the pair count is printed)
- YwRobot jumper settings name the same supplies as circuit_full.py; a side not used there is OFF
- one supply per net, no supply on the ground net
- one lead per hole; nothing under the YwRobot (strip rows 1-13, rail holes 1-15) or under the T-board body
  (columns c to one past its J2 column, rows 1-22); nothing else in a strip that holds an unused T-board pin
- resistor bands decode to the values in circuit_full.CFG; resistor lead spans fit a 1/4 W resistor;
  the TO-92 legs sit in three neighbouring rows of one column
- the T-board silk copied from the photo (circuit_full.TB_SILK) names the same pins as circuit_full.PI_HEADER
  (40 fields)
- robustness: the layouts still pass with the T-board's J2 pins in column h instead of g
Positive controls (each must fail the checks, otherwise exit 1): see positive_controls().

Assumptions (marked in the figure): rail holes in rows 2-6, 8-12, 14-18, 20-24, 26-30; on the a side the +
line is outermost, on the j side the - line is outermost (from the photo); MB102 pins in rail rows 9 and 12;
T-board J1 pins in column c and J2 pins in column g; Adafruit PCA9685 layout, turned 180 deg (servo headers
up, terminal block down).

LED test (2026-12-09, temporary): breadboard_jetson_ledtest.png = the Jetson drawing plus a 220 Ohm + LED from
T-board pin 1 (3.3 V) to pin 6 (GND) on the strips W9 / W12 use; checked by check_led_test() with its own
positive controls (led_test_controls()).

Run: python3 docs/design/cad/circuit_breadboard.py
  -> docs/design/images/breadboard_jetson.png, docs/design/images/breadboard_mover.png,
     docs/design/images/breadboard_jetson_ledtest.png
"""
import copy
import importlib.util
import itertools
import math
import re
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
from matplotlib.collections import PatchCollection
from matplotlib.patches import Circle, FancyBboxPatch, Polygon, Rectangle

HERE = Path(__file__).resolve().parent


def _load(name, filename):
    spec = importlib.util.spec_from_file_location(name, HERE / filename)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)          # main() of both modules is behind __main__
    return mod


cf = _load("circuit_full_ref", "circuit_full.py")
rb = _load("resistor_bands_ref", "resistor_bands.py")
jc = cf.jc
OUT = cf.OUT

# ---------------- breadboard geometry (unit = one hole pitch, 2.54 mm; row r at y = y0 - r) ----------------
COLS = "abcdefghij"
COL_X = {c: (i if i < 5 else i + 2) for i, c in enumerate(COLS)}      # a..e = 0..4, centre gap, f..j = 7..11
RAIL_X = {"L+": -3.4, "L-": -2.4, "R+": 13.4, "R-": 14.4}              # photo: a side + outer, j side - outer
N_ROWS = 30
RAIL_ROWS = [2 + 6 * g + i for g in range(5) for i in range(5)]        # 2-6, 8-12, 14-18, 20-24, 26-30
YW_PIN_ROWS = (9, 12)        # assumption: MB102 pins in these rail rows
YW_STRIP_COVER = 13          # the MB102 body covers strip rows 1-13 ...
YW_RAIL_COVER = 15           # ... and rail holes 1-15 (its corner tabs)
TB_BODY_ROWS = 22            # the T-board stem covers rows 1-22
SPAN_RES = (3.0, 6.0)        # lead spacing a 1/4 W resistor takes without strain [pitch]
MM = 2.54
FLIP = {"L+": "R-", "L-": "R+", "R+": "L-", "R-": "L+"}                # module turned 180 deg

# resistor colour bands (4-band, 5 %) and the circuit values they must decode to
BANDS = {39e3: ("orange", "white", "orange", "gold"), 30e3: ("orange", "black", "orange", "gold"),
         220.0: ("red", "red", "brown", "gold")}
C = cf.CFG
RES_VALUE = {"R1a": C["r1_base"][0], "R1b": C["r1_base"][1], "R2": C["r2_base_pd"],
             "R3a": C["r3_arm_series"][0], "R3b": C["r3_arm_series"][1], "R4": C["r4_bleed"][0],
             "R5a": C["r5_arm_pd"][0], "R5b": C["r5_arm_pd"][1], "P10": C["r_led"][0]}

TB_SILK = cf.TB_SILK      # T-Cobbler Plus V2.2 silk from the student's photo (one copy, in circuit_full.py)
RIBBON = ["#8b5a2b", "#d62828", "#f08c00", "#f2d22e", "#2b9348", "#1f5fd6", "#7b2cbf", "#b8b8b8", "#f4f4f4",
          "#1a1a1a"]                      # photo: brown, red, orange, yellow, green, blue, purple, grey, white, black

WIRE_COL = {"red": ("#d62828", "빨강"), "orange": ("#f08c00", "주황"), "yellow": ("#f2c12e", "노랑"),
            "green": ("#2b9348", "초록"), "blue": ("#1f5fd6", "파랑"), "purple": ("#7b2cbf", "보라"),
            "black": ("#262626", "검정"), "white": ("#fbfbfb", "흰색")}
KIND_KO = {"mm": "수-수 점퍼", "fm": "암-수 점퍼", "screw": "수-수 → 단자대 나사", "lead": "부품 자체 선",
           "servo": "서보 커넥터", "dc": "배럴 플러그"}

# ---------------- side layouts ----------------
JETSON = dict(
    side="jetson", header="jetson",
    boards={"J5": dict(at=(18.0, 0.0), title="J5 · 400 구멍 (레이저 · arm)",
                       rails={"L+": "J5.B5V", "L-": "J5.BGND", "R+": "J5.T3V3", "R-": "J5.TGND"}),
            "J8": dict(at=(44.0, 0.0), title="J8 · 400 구멍 (서보 전원)",
                       rails={"L+": "J8.S5V", "L-": "J8.SGND", "R+": "J8.R+", "R-": "J8.R-"}),
            "J15": dict(at=(64.4, 0.0), title="J15 · 400 구멍 (T형 보드)",
                        rails={"L+": "J15.L+", "L-": "J15.L-", "R+": "J15.R+", "R-": "J15.R-"})},
    yw={"J10": dict(board="J5", label="레이저 · arm", setting={"L": "5 V", "R": "3.3 V"}, src="레이저 YwRobot",
                    pins={"L+": "J10.B+", "L-": "J10.B-", "R+": "J10.T+", "R-": "J10.T-"}, dc="J10.IN",
                    button="버튼 = arm\n(사람이 켬)"),
        "J7": dict(board="J8", label="서보", setting={"L": "5 V", "R": "OFF"}, src="서보 YwRobot",
                   pins={"L+": "J7.P", "L-": "J7.N", "R+": "J7.R+", "R-": "J7.R-"}, dc="J7.IN",
                   button="버튼 =\n서보 차단")},
    tboard=dict(pid="J4", board="J15", rotated=False, even_col="g"),
    parts=[
        ("R4", "res", {"a": "J5:i17", "b": "J5:i21"}),
        ("R3a", "res", {"a": "J5:g17", "b": "J5:g20"}),
        ("R3b", "res", {"a": "J5:h20", "b": "J5:h23"}),
        ("R5a", "res", {"a": "J5:i23", "b": "J5:i27"}),
        ("R5b", "res", {"a": "J5:h27", "b": "J5:h30"}),
        ("Q1", "to92", {"C": "J5:c15", "B": "J5:c16", "E": "J5:c17"}),
        ("R1a", "res", {"a": "J5:e16", "b": "J5:g16"}),
        ("R1b", "res", {"a": "J5:h16", "b": "J5:h19"}),
        ("R2", "res", {"a": "J5:d16", "b": "J5:d20"}),
    ],
    # (tag, colour, kind, from, to, role)
    wires=[
        ("W1", "black", "mm", "J5:a17", "J5:L-17", "Q1 이미터 → GND 레일"),
        ("W2", "black", "mm", "J5:a20", "J5:L-20", "R2 (베이스 풀다운) → GND 레일"),
        ("W3", "orange", "mm", "J5:j17", "J5:R+17", "3.3V_ARM 레일 → R4 · R3a"),
        ("W4", "black", "mm", "J5:j21", "J5:R-21", "R4 끝 → GND 레일"),
        ("W5", "black", "mm", "J5:j30", "J5:R-30", "R5b 끝 → GND 레일"),
        ("W6", "green", "mm", "J15:a16", "J5:j23", "T형 31 번 (실크 P06 = 젯슨 GPIO11) → arm 감지 줄"),
        ("W7", "black", "mm", "J15:j15", "J5:R-24", "T형 30 번 GND → J5 GND 레일 (공통 GND)"),
        ("W8", "purple", "fm", "J5:j19", "J11.c15", "R1b → PCA9685 ch15 PWM 핀 (레이저 켜기)"),
        ("W9", "orange", "fm", "J15:a1", "J11.VCC", "T형 1 번 +3.3V → PCA9685 VCC (로직)"),
        ("W10", "blue", "fm", "J15:a2", "J11.SDA", "T형 3 번 SDA (I2C 버스 7)"),
        ("W11", "yellow", "fm", "J15:a3", "J11.SCL", "T형 5 번 SCL (I2C 버스 7)"),
        ("W12", "black", "fm", "J15:j3", "J11.GND", "T형 6 번 GND → PCA9685 GND"),
        ("W13", "red", "screw", "J8:L+17", "J11.TV+", "서보 5 V → PCA9685 단자대 V+"),
        ("W14", "black", "screw", "J8:L-18", "J11.TGND", "GND → PCA9685 단자대 GND"),
        ("L+", "red", "lead", "J14.+", "J5:L+26", "레이저 + (빨간 선) → 5V_L 레일"),
        ("L−", "black", "lead", "J14.-", "J5:a15", "레이저 − (검정 선) → Q1 컬렉터 줄"),
        ("S1", None, "servo", "J12", "J11.c0", "MG90S pan → ch0"),
        ("S2", None, "servo", "J13", "J11.c1", "MG90S tilt → ch1"),
        ("D1", None, "dc", "J6.OUT", "J7.IN", "9 V 어댑터 → 서보 YwRobot DC 잭"),
        ("D2", None, "dc", "J9.OUT", "J10.IN", "9 V 어댑터 → 레이저 YwRobot DC 잭"),
    ],
)

MOVER = dict(
    side="mover", header="pi",
    boards={"P3": dict(at=(26.0, 0.0), title="P3 · 400 구멍 (서보 전원)",
                       rails={"L+": "P3.T5V", "L-": "P3.TGND", "R+": "P3.R+", "R-": "P3.R-"}),
            "P11": dict(at=(46.4, 0.0), title="P11 · 400 구멍 (T형 보드)",
                        rails={"L+": "P11.L+", "L-": "P11.L-", "R+": "P11.R+", "R-": "P11.R-"})},
    yw={"P5": dict(board="P3", label="서보", setting={"L": "5 V", "R": "OFF"}, src="표적기 YwRobot",
                   pins={"L+": "P5.P", "L-": "P5.N", "R+": "P5.R+", "R-": "P5.R-"}, dc="P5.IN",
                   button="버튼 = 서보\n차단 (비상)")},
    tboard=dict(pid="P2", board="P11", rotated=False, even_col="g"),
    parts=[("P10", "res", {"a": "P11:d25", "b": "P11:g25"})],
    wires=[
        ("W1", "green", "mm", "P11:a6", "P11:a25", "T형 11 번 (실크 P17 = GPIO17) → LED 저항"),
        ("W2", "red", "screw", "P3:L+17", "P6.TV+", "서보 5 V → PCA9685 단자대 V+"),
        ("W3", "black", "screw", "P3:L-18", "P6.TGND", "GND → PCA9685 단자대 GND"),
        ("W4", "orange", "fm", "P11:a1", "P6.VCC", "T형 1 번 +3.3V → PCA9685 VCC (로직)"),
        ("W5", "blue", "fm", "P11:a2", "P6.SDA", "T형 3 번 SDA (I2C 버스 1)"),
        ("W6", "yellow", "fm", "P11:a3", "P6.SCL", "T형 5 번 SCL (I2C 버스 1)"),
        ("W7", "black", "fm", "P11:j3", "P6.GND", "T형 6 번 GND → PCA9685 GND (공통 GND)"),
        ("W8", "white", "fm", "P11:j25", "P9.A", "저항 → LED 긴 다리 (+)"),
        ("W9", "black", "fm", "P11:a5", "P9.K", "LED 짧은 다리 (−) → T형 9 번 GND"),
        ("S1", None, "servo", "P7", "P6.c0", "MG90S 어깨 → ch0"),
        ("S2", None, "servo", "P8", "P6.c1", "MG90S 팔꿈치 → ch1"),
        ("D1", None, "dc", "P4.OUT", "P5.IN", "9 V 어댑터 → 표적기 YwRobot DC 잭"),
    ],
)
LAYOUTS = {"jetson": JETSON, "mover": MOVER}


class Board:
    def __init__(self, bid, x0, y0, rails):
        self.bid, self.x0, self.y0, self.rails = bid, x0, y0, rails

    @staticmethod
    def parse(hole):
        if hole[:2] in RAIL_X:
            return "rail", hole[:2], int(hole[2:])
        return "term", hole[0], int(hole[1:])

    def valid(self, hole):
        kind, a, r = self.parse(hole)
        return (r in RAIL_ROWS) if kind == "rail" else (a in COLS and 1 <= r <= N_ROWS)

    def xy(self, hole):
        assert self.valid(hole), f"{self.bid}:{hole} is not a hole"
        kind, a, r = self.parse(hole)
        return self.x0 + (RAIL_X[a] if kind == "rail" else COL_X[a]), self.y0 - r

    def node(self, hole):
        kind, a, r = self.parse(hole)
        return self.rails[a] if kind == "rail" else f"{self.bid}:{r}{'L' if a in 'abcde' else 'R'}"


def boards_of(layout):
    return {bid: Board(bid, *d["at"], d["rails"]) for bid, d in layout["boards"].items()}


def hole_xy(boards, loc):
    bid, hole = loc.split(":")
    return boards[bid].xy(hole)


def header_table(kind):
    return jc.HEADER if kind == "jetson" else cf.PI_HEADER


def tboard_pins(tb):
    """T-board position k (1..40) -> (hole, terminal, header pin). J1 (odd) in column c, J2 (even) in even_col,
    positions 1-2 in row 1 next to the bar. A ribbon turned 180 deg brings header pin 41-k to position k."""
    out = {}
    for k in range(1, 41):
        row = (k + 1) // 2
        col = "c" if k % 2 else tb.get("even_col", "g")
        pin = 41 - k if tb.get("rotated") else k
        out[k] = (f"{tb['board']}:{col}{row}", f"{tb['pid']}.p{pin}", pin)
    return out


def tboard_body_cols(tb):
    return COLS[2:COLS.index(tb.get("even_col", "g")) + 2]       # c .. one past the J2 column


def check_silk(silk=None):
    """Photo silk vs circuit_full.PI_HEADER: power / ground names, P<nn> = GPIO<nn>, ID pins. Returns fields."""
    silk = TB_SILK if silk is None else silk
    n = 0
    for k in range(1, 41):
        name, kind = cf.PI_HEADER[k]
        s = silk[k]
        if kind == "3v3":
            ok = s in ("+3.3V", "3.3V")
        elif kind == "5v":
            ok = s == "+5V"
        elif kind == "gnd":
            ok = s == "GND"
        elif kind == "id":
            ok = name.replace("_", "") in s
        else:
            m, g = re.search(r"P(\d\d)", s), re.match(r"GPIO(\d+)", name)
            ok = bool(m and g and int(m.group(1)) == int(g.group(1)))
        assert ok, f"T-board silk at pin {k} reads {s!r}, PI_HEADER says {name!r} ({kind})"
        n += 1
    return n


# ---------------- netlist of the breadboard ----------------
class UF:
    def __init__(self):
        self.p = {}

    def find(self, a):
        self.p.setdefault(a, a)
        while self.p[a] != a:
            self.p[a] = self.p[self.p[a]]
            a = self.p[a]
        return a

    def union(self, a, b):
        self.p[self.find(a)] = self.find(b)


def build(layout):
    """Breadboard -> union-find over terminals and holes; returns (uf, terms, sources, occupancy, boards)."""
    boards = boards_of(layout)
    uf, terms, sources, occ = UF(), set(), {}, {}
    for b in boards.values():
        terms.update(b.rails.values())

    def place(loc, what, term=None):
        if ":" in loc:
            bid, hole = loc.split(":")
            assert boards[bid].valid(hole), f"{loc}: no such hole"
            assert loc not in occ, f"{loc}: two leads in one hole ({occ[loc]} and {what})"
            occ[loc] = what
            node = boards[bid].node(hole)
        else:
            node = loc
            terms.add(loc)
        if term:
            terms.add(term)
            uf.union(term, node)
        return node

    for yid, y in layout["yw"].items():
        b = boards[y["board"]]
        for line, term in y["pins"].items():                        # line = the pin's role on the module
            into = FLIP[line] if y.get("flip") else line
            for r in YW_PIN_ROWS:
                place(f"{b.bid}:{into}{r}", f"{yid} {line} 핀", term)
            if line[1] == "+" and y["setting"][line[0]] != "OFF":
                sources[term] = f"{y['src']} {y['setting'][line[0]]}"
        uf.union(y["pins"]["L-"], y["pins"]["R-"])                  # one module ground for both sides
    tb = layout["tboard"]
    hdr = header_table(layout["header"])
    groups = {}
    for k, (loc, term, pin) in tboard_pins(tb).items():
        place(loc, f"{tb['pid']} 핀 {k}", term)
        kind = hdr[pin][1]
        if kind in ("gnd", "3v3", "5v"):
            groups.setdefault(kind, []).append(term)
    for members in groups.values():                                 # same pins of the board behind the header
        for t in members[1:]:
            uf.union(members[0], t)
    owner = "Jetson" if layout["header"] == "jetson" else "Pi"
    sources[groups["3v3"][0]] = f"{owner} 3.3 V"
    sources[groups["5v"][0]] = f"{owner} 5 V"
    for pid, _, legs in layout["parts"]:
        for t, loc in legs.items():
            place(loc, f"{pid}.{t}", f"{pid}.{t}")
    for tag, _, kind, a, b, _ in layout["wires"]:
        if kind == "servo":
            for s, p in (("S", "P"), ("V", "V"), ("G", "G")):
                terms.update((f"{a}.{s}", f"{b}{p}"))
                uf.union(f"{a}.{s}", f"{b}{p}")
        else:
            uf.union(place(a, tag), place(b, tag))
    for a, b in cf.INTERNAL[layout["side"]]:                        # inside the PCA9685 / YwRobot / board
        terms.update((a, b))
        uf.union(a, b)
    sources.update({k: v for k, v in cf.SOURCES[layout["side"]].items() if k.endswith(".OUT")})   # adapters
    return uf, terms, sources, occ, boards


def check_layout(layout):
    side = layout["side"]
    uf, terms, sources, occ, boards = build(layout)
    # 1. same-net answers vs circuit_full.py for every pair of its terminals
    find_s, nets_s = cf.build_nets(side)
    ref = sorted(set().union(*nets_s.values()))
    missing = [t for t in ref if t not in terms]
    assert not missing, f"{side}: terminals of circuit_full.py missing on the breadboard: {missing}"
    diff = [(a, b) for a, b in itertools.combinations(ref, 2)
            if (find_s(a) == find_s(b)) != (uf.find(a) == uf.find(b))]
    assert not diff, f"{side}: {len(diff)} terminal pairs differ from circuit_full.py, e.g. {diff[:3]}"
    n_pairs = len(ref) * (len(ref) - 1) // 2
    # 2. supplies: YwRobot settings name the reference supplies; one supply per net; ground net clean
    ref_src = cf.SOURCES[side]
    for yid, y in layout["yw"].items():
        for line, term in y["pins"].items():
            if line[1] != "+":
                continue
            if term in ref_src:
                assert sources.get(term) == ref_src[term], \
                    f"{yid} {line[0]} jumper gives {sources.get(term)}, circuit_full.py wants {ref_src[term]}"
            else:
                assert y["setting"][line[0]] == "OFF", f"{yid} {line[0]} side is not used and must be OFF"
    by_net = {}
    for t, s in sources.items():
        by_net.setdefault(uf.find(t), set()).add(s)
    for root, s in by_net.items():
        assert len(s) == 1, f"{side}: two supplies on one net: {sorted(s)}"
    g0 = uf.find(cf.GROUND[side][0])
    assert g0 not in by_net, f"{side}: a supply is on the ground net: {by_net.get(g0)}"
    # 3. physical placement
    tb = layout["tboard"]
    body_cols = tboard_body_cols(tb)
    yw_boards = {y["board"]: yid for yid, y in layout["yw"].items()}
    for loc, what in occ.items():
        bid, hole = loc.split(":")
        kind, a, r = Board.parse(hole)
        if bid in yw_boards and not what.startswith(yw_boards[bid] + " "):
            cover = YW_STRIP_COVER if kind == "term" else YW_RAIL_COVER
            assert r > cover, f"{loc} ({what}) is under the {yw_boards[bid]} YwRobot (rows 1-{cover})"
        if bid == tb["board"] and kind == "term" and r <= TB_BODY_ROWS and a in body_cols:
            assert what.startswith(f"{tb['pid']} 핀"), f"{loc} ({what}) is under the T-board body"
    used_terms = set(ref)
    for k, (loc, term, pin) in tboard_pins(tb).items():
        if term in used_terms:
            continue
        strip = boards[tb["board"]].node(loc.split(":")[1])
        others = [w for l, w in occ.items() if l != loc and boards[l.split(":")[0]].node(l.split(":")[1]) == strip]
        assert not others, f"T-board pin {k} (unused) shares its strip with {others}"
    for pid, kind, legs in layout["parts"]:
        pts = {t: hole_xy(boards, l) for t, l in legs.items()}
        if kind == "res":
            span = math.dist(pts["a"], pts["b"])
            assert SPAN_RES[0] <= span <= SPAN_RES[1], f"{pid}: lead span {span:.1f} pitch outside {SPAN_RES}"
        if kind == "to92":
            (xe, ye), (xb, yb), (xc, yc) = pts["E"], pts["B"], pts["C"]
            assert xe == xb == xc and abs(yb - ye) == 1 and (yc - yb) == (yb - ye), \
                f"{pid}: TO-92 legs must sit in three neighbouring rows of one column"
    return dict(terms=len(ref), pairs=n_pairs, holes=len(occ), nets=len({uf.find(t) for t in ref}))


def check_bands(bands=None):
    bands = BANDS if bands is None else bands
    for pid, value in RES_VALUE.items():
        got, tol = rb.decode(list(bands[value]))
        assert abs(got - value) < 1e-9 and tol == 5, f"{pid}: bands {bands[value]} read {got:g} Ohm, need {value:g}"
    return len(RES_VALUE)


def check_even_col_h():
    """The T-board's J2 row may land in column h (the photo is ambiguous): every layout must still pass."""
    for name, lay in LAYOUTS.items():
        alt = copy.deepcopy(lay)
        alt["tboard"]["even_col"] = "h"
        check_layout(alt)
    return len(LAYOUTS)


def wire_counts(layout):
    n = {"mm": 0, "fm": 0, "screw": 0}
    for w in layout["wires"]:
        if w[2] in n:
            n[w[2]] += 1
    return n


def positive_controls():
    def mut(name, fn):
        lay = copy.deepcopy(LAYOUTS[name])
        fn(lay)
        return lambda: check_layout(lay)

    def leg(lay, pid, t, loc):
        for p in lay["parts"]:
            if p[0] == pid:
                p[2][t] = loc

    def wire_end(lay, tag, i, loc):
        for j, w in enumerate(lay["wires"]):
            if w[0] == tag:
                w = list(w)
                w[3 + i] = loc
                lay["wires"][j] = tuple(w)

    def swap_q1(lay):
        legs = [p for p in lay["parts"] if p[0] == "Q1"][0][2]
        legs["E"], legs["C"] = legs["C"], legs["E"]

    controls = [
        ("R5a lead one row off (i27 -> i28)", mut("jetson", lambda L: leg(L, "R5a", "b", "J5:i28"))),
        ("R1b lead one row off (h19 -> h18)", mut("jetson", lambda L: leg(L, "R1b", "b", "J5:h18"))),
        ("Q1 turned around (E and C swapped)", mut("jetson", swap_q1)),
        ("arm-side YwRobot right jumper on 5 V", mut("jetson", lambda L: L["yw"]["J10"]["setting"].update(R="5 V"))),
        ("ribbon turned 180 deg", mut("jetson", lambda L: L["tboard"].update(rotated=True))),
        ("laser YwRobot turned 180 deg", mut("jetson", lambda L: L["yw"]["J10"].update(flip=True))),
        ("pin-30 ground wire one row off (j15 -> j16)", mut("jetson", lambda L: wire_end(L, "W7", 0, "J15:j16"))),
        ("two leads in one hole (R2 into a20)", mut("jetson", lambda L: leg(L, "R2", "b", "J5:a20"))),
        ("wire under the YwRobot (W3 from j12)", mut("jetson", lambda L: wire_end(L, "W3", 0, "J5:j12"))),
        ("ground wire on the j-side + line (W7 -> R+24)", mut("jetson", lambda L: wire_end(L, "W7", 1, "J5:R+24"))),
        # same nets, placement rule only
        ("W3 rail end under the YwRobot (R+17 -> R+15)", mut("jetson", lambda L: wire_end(L, "W3", 1, "J5:R+15"))),
        ("W6 end under the T-board body (a16 -> d16)", mut("jetson", lambda L: wire_end(L, "W6", 0, "J15:d16"))),
        ("mover servo power wires on swapped rails",
         mut("mover", lambda L: (wire_end(L, "W2", 0, "P3:L-17"), wire_end(L, "W3", 0, "P3:L+18")))),
        ("sync LED reversed", mut("mover", lambda L: (wire_end(L, "W8", 1, "P9.K"), wire_end(L, "W9", 1, "P9.A")))),
        ("mover YwRobot spare side on 5 V", mut("mover", lambda L: L["yw"]["P5"]["setting"].update(R="5 V"))),
        ("220 Ohm band entry holds 39 kOhm colours", lambda: check_bands({**BANDS, 220.0: BANDS[39e3]})),
        ("T-board silk with pins 29 and 31 swapped", lambda: check_silk({**TB_SILK, 29: TB_SILK[31], 31: TB_SILK[29]})),
    ]
    for label, fn in controls:
        try:
            fn()
        except AssertionError as e:
            print(f"positive control caught: {label} -> {str(e)[:150]}")
        else:
            print(f"positive control NOT caught: {label}")
            sys.exit(1)
    return len(controls)


# ---------------- LED test on the Jetson T-board (temporary parts, not in the build) ----------------
# 2026-12-09: PCA9685 #1 is not seen on I2C bus 7 and its POWER LED stays dark. Before looking at the PCA9685
# side, check that the ribbon and the T-board bring the Jetson's 3.3 V (pin 1) and GND (pin 6) to the strips
# that W9 and W12 use. Drawn as a separate figure; the build layout and its checks stay as they are.
LED_TEST = dict(
    res="T2", led="T3", r_ohm=220.0,
    vf=(1.8, 2.2),                 # assumption: red 5 mm LED forward voltage range
    parts=[("T2", "res", {"a": "J15:d25", "b": "J15:g25"}),
           ("T3", "led", {"A": "J15:i25", "K": "J15:i26"})],
    wires=[("T1", "orange", "mm", "J15:b1", "J15:b25", "T형 1 번 +3.3V 줄 → T2 줄 (시험)"),
           ("T4", "black", "mm", "J15:j26", "J15:i3", "LED 짧은 다리 줄 → T형 6 번 GND 줄 (시험)")],
)
LED_I_MAX_MA = 20.0                # 5 mm indicator LED continuous rating (typical datasheet value)


def ledtest_layout(test):
    lay = copy.deepcopy(JETSON)
    lay["parts"] += copy.deepcopy(test["parts"])
    lay["wires"] += copy.deepcopy(test["wires"])
    return lay


def check_led_test(test=None):
    """Build + test parts: circuit_full nets unchanged (no short, placement rules), the resistor starts on the
    strip W9 uses (T pin 1, 3.3 V), the LED short leg ends on the strip W12 uses (T pin 6, GND), nothing else
    on the resistor-LED node, LED legs one pitch apart, current below the LED rating."""
    test = LED_TEST if test is None else test
    lay = ledtest_layout(test)
    s = check_layout(lay)
    uf, terms, _, _, boards = build(lay)
    f = uf.find
    R, D = test["res"], test["led"]
    assert f(f"{R}.a") == f("J11.VCC") == f("J4.p1"), "test resistor is not on the 3.3 V strip of W9 (T-board pin 1)"
    assert f(f"{D}.K") == f("J11.GND") == f("J4.p6"), "LED short leg is not on the GND strip of W12 (T-board pin 6)"
    assert f(f"{R}.b") == f(f"{D}.A"), "LED long leg is not on the resistor's far end"
    mid = {t for t in terms if f(t) == f(f"{R}.b")}
    assert mid == {f"{R}.b", f"{D}.A"}, f"resistor-LED node holds more than the two leads: {sorted(mid)}"
    legs = {pid: l for pid, _, l in test["parts"]}
    pa, pk = (hole_xy(boards, legs[D][t]) for t in "AK")
    assert math.dist(pa, pk) == 1.0, f"{D}: LED legs must sit one pitch apart"
    i_ma = [(3.3 - v) / test["r_ohm"] * 1e3 for v in test["vf"]]
    assert max(i_ma) < LED_I_MAX_MA, f"LED current up to {max(i_ma):.1f} mA"
    return dict(s, i_ma=(min(i_ma), max(i_ma)), wires=len(test["wires"]), parts=len(test["parts"]))


def led_test_controls():
    def mut(fn):
        t = copy.deepcopy(LED_TEST)
        fn(t)
        return lambda: check_led_test(t)

    def wire_end(t, tag, i, loc):
        for j, w in enumerate(t["wires"]):
            if w[0] == tag:
                w = list(w)
                w[3 + i] = loc
                t["wires"][j] = tuple(w)

    def flip_led(t):
        legs = t["parts"][1][2]
        legs["A"], legs["K"] = legs["K"], legs["A"]

    controls = [
        ("LED turned around (i25 / i26 swapped)", mut(flip_led)),
        ("3.3 V jumper from the 5 V half of row 1 (b1 -> i1)", mut(lambda t: wire_end(t, "T1", 0, "J15:i1"))),
        ("3.3 V jumper into the LED row, resistor bypassed (d25 -> h25)", mut(lambda t: wire_end(t, "T1", 1, "J15:h25"))),
        ("GND jumper one row off (i3 -> i4)", mut(lambda t: wire_end(t, "T4", 1, "J15:i4"))),
        ("resistor lead under the T-board body (d25 -> d22)",
         mut(lambda t: (t["parts"][0][2].update(a="J15:d22"), wire_end(t, "T1", 1, "J15:a22")))),
        ("GND jumper into W12's hole (i3 -> j3)", mut(lambda t: wire_end(t, "T4", 1, "J15:j3"))),
        ("extra jumper across the gap in row 25 (a25 -> j25, resistor shorted)",
         mut(lambda t: t["wires"].append(("TX", "orange", "mm", "J15:a25", "J15:j25", "mistake")))),
    ]
    for label, fn in controls:
        try:
            fn()
        except AssertionError as e:
            print(f"LED test control caught: {label} -> {str(e)[:150]}")
        else:
            print(f"LED test control NOT caught: {label}")
            sys.exit(1)
    return len(controls)


# ---------------- drawing primitives ----------------
INK, GRAY = "#222222", "#6b6b6b"
POS, DRAWN, LENGTHS = {}, set(), {}


def reg(name, p):
    POS[name] = p


def T(ax, x, y, s, fs=7.0, color=INK, z=12, **kw):
    kw.setdefault("va", "center")
    kw.setdefault("ha", "left")
    return ax.text(x, y, s, fontsize=fs, color=color, zorder=z, **kw)


def label(ax, x, y, s, fs=6.4, ha="left", z=12, to=None, **kw):
    if to:
        ax.plot([x, to[0]], [y, to[1]], color="#555555", lw=0.8, zorder=7, solid_capstyle="round")
        ax.add_patch(Circle(to, 0.12, fc="#555555", ec="none", zorder=7))
    return T(ax, x, y, s, fs=fs, ha=ha, z=z, fontweight="bold",
             bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="#999999", lw=0.5, alpha=0.93), **kw)


def tag_box(ax, x, y, s, fc, fs=6.6, z=13):
    dark = fc not in (WIRE_COL["white"][0], WIRE_COL["yellow"][0], WIRE_COL["orange"][0])
    ax.text(x, y, s, fontsize=fs, fontweight="bold", color="white" if dark else INK, ha="center", va="center",
            zorder=z, bbox=dict(boxstyle="round,pad=0.18", fc=fc, ec="#111111", lw=0.7))


def darker(hexc, f=0.55):
    r, g, b = (int(hexc[i:i + 2], 16) for i in (1, 3, 5))
    return "#%02x%02x%02x" % (int(r * f), int(g * f), int(b * f))


def rounded(pts, r=0.9):
    """Polyline with each corner replaced by a short quadratic arc (radius about r)."""
    pts = [np.array(p, float) for p in pts]
    out = [tuple(pts[0])]
    for p0, p1, p2 in zip(pts[:-2], pts[1:-1], pts[2:]):
        d1, d2 = np.linalg.norm(p1 - p0), np.linalg.norm(p2 - p1)
        rr = min(r, d1 / 2, d2 / 2)
        a, b = p1 + (p0 - p1) / max(d1, 1e-9) * rr, p1 + (p2 - p1) / max(d2, 1e-9) * rr
        for t in np.linspace(0, 1, 9):
            out.append(tuple((1 - t) ** 2 * a + 2 * (1 - t) * t * p1 + t ** 2 * b))
    out.append(tuple(pts[-1]))
    return out


def curve(p0, p1, bulge=None, via=None):
    if via:
        return rounded([p0, *via, p1])
    (x0, y0), (x1, y1) = p0, p1
    L = math.hypot(x1 - x0, y1 - y0) or 1.0
    k = min(0.14 * L, 4.0) if bulge is None else bulge
    cx, cy = (x0 + x1) / 2 - (y1 - y0) / L * k, (y0 + y1) / 2 + (x1 - x0) / L * k
    t = np.linspace(0, 1, 50)
    return list(zip((1 - t) ** 2 * x0 + 2 * (1 - t) * t * cx + t ** 2 * x1,
                    (1 - t) ** 2 * y0 + 2 * (1 - t) * t * cy + t ** 2 * y1))


def path_len(pts):
    return sum(math.dist(a, b) for a, b in zip(pts[:-1], pts[1:]))


def point_at(pts, frac):
    d = np.r_[0, np.cumsum([math.dist(a, b) for a, b in zip(pts[:-1], pts[1:])])]
    s = frac * d[-1]
    i = min(int(np.searchsorted(d, s)), len(pts) - 1)
    if i == 0:
        return pts[0]
    a, b = pts[i - 1], pts[i]
    u = (s - d[i - 1]) / max(d[i] - d[i - 1], 1e-9)
    return a[0] + u * (b[0] - a[0]), a[1] + u * (b[1] - a[1])


def draw_wire(ax, pts, colour, tag=None, ends=("pin", "pin"), lw=4.0, tags_at=None, z=8):
    fc = WIRE_COL[colour][0]
    edge = "#3a3a3a" if colour in ("white", "yellow") else darker(fc)
    xs, ys = zip(*pts)
    ax.plot(xs, ys, color=fc, lw=lw, zorder=z, solid_capstyle="round", solid_joinstyle="round",
            path_effects=[pe.Stroke(linewidth=lw + 1.8, foreground=edge), pe.Normal()])
    for end, p in zip(ends, (pts[0], pts[-1])):
        if end == "pin":
            ax.add_patch(Rectangle((p[0] - 0.2, p[1] - 0.2), 0.4, 0.4, fc="#3c3c3c", ec="#111111", lw=0.6,
                                   zorder=z + 0.5))
        elif end == "female":
            ax.add_patch(Rectangle((p[0] - 0.42, p[1] - 0.45), 0.84, 0.9, fc="#141414", ec="#000000", lw=0.6,
                                   zorder=z + 0.5))
    if tag:
        L = path_len(pts)
        fracs = tags_at if tags_at is not None else ((0.5,) if L < 7 else (0.2, 0.8))
        for f in fracs:
            tag_box(ax, *point_at(pts, f), tag, fc)


def gold_pin(ax, p, s=0.42, z=6, fc="#d4af37"):
    ax.add_patch(Rectangle((p[0] - s / 2, p[1] - s / 2), s, s, fc=fc, ec="#6b5a1e", lw=0.7, zorder=z))


def draw_board(ax, b, title, tints):
    """400-hole board standing upright: rail strips at both edges, rows 1-30 top to bottom."""
    x0, y0 = b.x0, b.y0
    top, bot = y0 + 1.5, y0 - 31.6
    for xa, w in ((x0 - 4.6, 3.3), (x0 - 1.2, 13.4), (x0 + 12.3, 3.3)):
        ax.add_patch(FancyBboxPatch((xa, bot), w, top - bot, boxstyle="round,pad=0,rounding_size=0.4",
                                    fc="#f4f2ea", ec="#b3ad9c", lw=1.2, zorder=1))
    ax.add_patch(Rectangle((x0 + 5.0, bot + 0.5), 1.0, top - bot - 1.0, fc="#e2ddcf", ec="none", zorder=1.1))
    for key, dx, col in (("L+", -0.6, "#d62828"), ("L-", 0.6, "#1f5fd6"), ("R+", -0.6, "#d62828"),
                         ("R-", 0.6, "#1f5fd6")):
        xx = x0 + RAIL_X[key] + dx
        ax.plot([xx, xx], [y0 - 1.6, y0 - 30.4], color=col, lw=1.3, zorder=1.2)
        for yy in (y0 + 0.7, y0 - 30.9):
            T(ax, x0 + RAIL_X[key], yy, "+" if key[1] == "+" else "−", fs=8, color=col, z=1.3, ha="center",
              fontweight="bold")
    for node, col in tints.items():
        if ":" in node:
            r, half = int(node.split(":")[1][:-1]), node[-1]
            ax.add_patch(Rectangle((x0 + (0 if half == "L" else 7) - 0.5, y0 - r - 0.48), 5.0, 0.96, fc=col,
                                   alpha=0.30, ec="none", zorder=1.2))
        else:
            key = [k for k, v in b.rails.items() if v == node][0]
            ax.add_patch(Rectangle((x0 + RAIL_X[key] - 0.45, y0 - 30.4), 0.9, 28.8, fc=col, alpha=0.22,
                                   ec="none", zorder=1.2))
    holes = [Rectangle((x0 + COL_X[c] - 0.19, y0 - r - 0.19), 0.38, 0.38) for r in range(1, N_ROWS + 1)
             for c in COLS]
    holes += [Rectangle((x0 + RAIL_X[k] - 0.19, y0 - r - 0.19), 0.38, 0.38) for k in RAIL_X for r in RAIL_ROWS]
    ax.add_collection(PatchCollection(holes, fc="#4f4b44", ec="none", zorder=1.4))
    for r in range(1, N_ROWS + 1):
        bold = r == 1 or r % 5 == 0
        for xx in (x0 - 0.75, x0 + 11.75):
            T(ax, xx, y0 - r, str(r), fs=5.4 if bold else 4.7, color="#222222" if bold else "#8a8577", z=1.5,
              ha="center", fontweight="bold" if bold else "normal")
    for c in COLS:
        for yy in (y0 + 0.45, y0 - 30.95):
            T(ax, x0 + COL_X[c], yy, c, fs=5.8, color="#555555", z=1.5, ha="center", fontweight="bold")
    T(ax, x0 + 5.5, y0 - 32.7, title, fs=8.6, fontweight="bold", ha="center")
    DRAWN.add(b.bid)


def draw_res(ax, pid, p0, p1, text=None, lpos=None, ha="left", z=6, to=None, value=None):
    (x0, y0), (x1, y1) = p0, p1
    L = math.hypot(x1 - x0, y1 - y0)
    ux, uy = (x1 - x0) / L, (y1 - y0) / L
    nx, ny = -uy, ux
    ax.plot([x0, x1], [y0, y1], color="#a2a2a2", lw=1.8, zorder=z, solid_capstyle="round")
    for p in (p0, p1):
        ax.add_patch(Circle(p, 0.16, fc="#c8c8c8", ec="#666666", lw=0.6, zorder=z + 0.1))
    body, w = min(2.4, L - 0.9), 0.42
    cx, cy = (x0 + x1) / 2, (y0 + y1) / 2

    def q(s, t):
        return cx + ux * s + nx * t, cy + uy * s + ny * t

    ax.add_patch(Polygon([q(-body / 2, -w), q(body / 2, -w), q(body / 2, w), q(-body / 2, w)], closed=True,
                         fc="#e7d3a6", ec="#8a7650", lw=0.8, zorder=z + 0.2, joinstyle="round"))
    for frac, colname in zip((-0.32, -0.16, 0.0, 0.33), BANDS[RES_VALUE[pid] if value is None else value]):
        s = frac * body
        ax.add_patch(Polygon([q(s - 0.1, -w), q(s + 0.1, -w), q(s + 0.1, w), q(s - 0.1, w)], closed=True,
                             fc=rb.HEX[colname], ec="#444444", lw=0.3, zorder=z + 0.3))
    if text:
        label(ax, *lpos, text, ha=ha, to=to)
    DRAWN.add(pid)


def band_ko(value):
    return " ".join(rb.KO[c][0] if c != "black" else "검" for c in BANDS[value])


def draw_to92(ax, pid, legs, text, lpos, ha="left", to=None):
    """TO-92 with its legs in one column (rows C, B, E top to bottom); flat (lettered) face toward column d."""
    x = legs["E"][0]
    ys = [legs[k][1] for k in "CBE"]
    ym = sum(ys) / 3
    th = np.linspace(np.pi / 2, 3 * np.pi / 2, 40)
    dome = [(x + 0.5 + 1.35 * math.cos(t), ym + 1.45 * math.sin(t)) for t in th]
    ax.add_patch(Polygon([(x + 0.5, ym + 1.45), *dome, (x + 0.5, ym - 1.45)], closed=True, fc="#1b1b1b",
                         ec="#000000", lw=0.8, zorder=6))
    ax.plot([x + 0.5, x + 0.5], [ym - 1.45, ym + 1.45], color="#bdbdbd", lw=1.8, zorder=6.1)
    for k in "CBE":
        ax.add_patch(Circle(legs[k], 0.14, fc="#c8c8c8", ec="#666666", lw=0.5, zorder=6.2))
        T(ax, x - 0.55, legs[k][1], k, fs=6.4, color="white", ha="center", fontweight="bold", z=6.3)
    label(ax, *lpos, text, ha=ha, to=to)
    DRAWN.add(pid)


def draw_yw(ax, yid, y, b):
    """MB102-type YwRobot across the top of an upright board (DC jack top left, opening up; USB top right)."""
    x0, y0 = b.x0, b.y0
    L, R = x0 - 4.9, x0 + 15.9
    poly = [(L, y0 - 0.5), (R, y0 - 0.5), (R, y0 - 15.3), (x0 + 12.5, y0 - 15.3), (x0 + 11.8, y0 - 13.6),
            (x0 - 0.8, y0 - 13.6), (x0 - 1.5, y0 - 15.3), (L, y0 - 15.3)]
    ax.add_patch(Polygon(poly, closed=True, fc="#171717", ec="#000000", lw=1.2, zorder=4, joinstyle="round"))
    # DC jack (opening faces up, beyond the board end) and the plug in it
    ax.add_patch(Rectangle((x0 - 6.1, y0 - 6.4), 4.6, 7.0, fc="#0b0b0b", ec="#555555", lw=1.0, zorder=4.2))
    ax.add_patch(Rectangle((x0 - 5.4, y0 - 0.2), 3.2, 0.5, fc="#333333", ec="none", zorder=4.25))
    T(ax, x0 - 3.8, y0 - 3.6, "DC\n잭", fs=5.6, color="white", ha="center", z=4.3, linespacing=1.1)
    reg(y["dc"], (x0 - 3.8, y0 + 0.6))
    # power button, LED, USB, output header, regulators
    ax.add_patch(Rectangle((x0 - 1.2, y0 - 4.9), 3.8, 3.9, fc="#9e9e9e", ec="#555555", zorder=4.2))
    ax.add_patch(Rectangle((x0 - 0.2, y0 - 3.7), 1.8, 1.6, fc="#f4f4f4", ec="#888888", zorder=4.3))
    T(ax, x0 + 0.7, y0 - 5.15, y["button"], fs=5.6, color="#ffb3b3", ha="center", va="top", z=4.4,
      fontweight="bold", linespacing=1.15)
    ax.add_patch(Circle((x0 + 4.4, y0 - 3.3), 0.85, fc="#7ad66b", ec="#2e6b25", lw=0.8, zorder=4.3))
    ax.add_patch(Rectangle((x0 + 7.9, y0 - 7.9), 5.4, 6.6, fc="#c9c9c9", ec="#777777", zorder=4.2))
    T(ax, x0 + 10.6, y0 - 4.6, "USB", fs=5.6, ha="center", z=4.3)
    for i in range(4):
        for j in range(2):
            gold_pin(ax, (x0 + 0.3 + j * 1.0, y0 - 8.7 - i * 1.0), s=0.34, z=4.3, fc="#f2c12e")
    T(ax, x0 - 0.35, y0 - 9.2, "5V", fs=4.4, color="white", ha="right", z=4.4)
    T(ax, x0 - 0.35, y0 - 11.2, "3.3V", fs=4.4, color="white", ha="right", z=4.4)
    T(ax, x0 + 1.75, y0 - 10.2, "GND", fs=4.2, color="white", ha="left", z=4.4, rotation=90)
    for xr in (x0 + 3.6, x0 + 7.0):
        ax.add_patch(Rectangle((xr, y0 - 11.6), 2.6, 2.4, fc="#2a2a2a", ec="#666666", lw=0.6, zorder=4.25))
        ax.add_patch(Rectangle((xr + 0.6, y0 - 9.2), 1.4, 0.7, fc="#bdbdbd", ec="none", zorder=4.25))
    T(ax, x0 + 5.5, y0 - 6.6, f"{yid} YwRobot ({y['label']})", fs=6.4, color="white", ha="center",
      fontweight="bold", z=4.5)
    # rail pins
    for line in RAIL_X:
        for r in YW_PIN_ROWS:
            gold_pin(ax, b.xy(f"{line}{r}"), s=0.44, z=4.6)
    # jumper headers: 4 pins, left to right "5V  OFF  3.3V"; cap on pins 1-2 = 5V, 2-3 = OFF, 3-4 = 3.3V
    for side, xs in (("L", [x0 - 4.4 + i * 1.1 for i in range(4)]), ("R", [x0 + 11.4 + i * 1.1 for i in range(4)])):
        jy = y0 - 10.55
        for xx in xs:
            gold_pin(ax, (xx, jy), s=0.34, z=4.6)
        setting = y["setting"][side]
        i0 = {"5 V": 0, "OFF": 1, "3.3 V": 2}[setting]
        col = {"3.3 V": "#f08c00", "5 V": "#d62828", "OFF": "#9e9e9e"}[setting]
        ax.add_patch(Rectangle((xs[i0] - 0.35, jy - 0.35), xs[i0 + 1] - xs[i0] + 0.7, 0.7, fc=col, ec="#ffd60a",
                               lw=1.4, zorder=4.7))
        for xx, t in zip((xs[0], (xs[1] + xs[2]) / 2, xs[3]), ("5V", "OFF", "3.3V")):
            T(ax, xx, jy + 0.62, t, fs=3.9, color="#ffe9a8", ha="center", z=4.8)
        T(ax, (xs[0] + xs[3]) / 2, jy - 0.75, f"점퍼 {setting}", fs=5.4, color="white", ha="center", va="top",
          fontweight="bold", z=4.8)
    DRAWN.add(yid)


def draw_plug(ax, pid, jack, box, text):
    """Barrel plug into a jack from above, with its cable going to the adapter box (x0, y0, w, h)."""
    jx, jy = POS[jack]
    ax.add_patch(FancyBboxPatch((jx - 1.4, jy), 2.8, 2.6, boxstyle="round,pad=0,rounding_size=0.3", fc="#2b2b2b",
                                ec="#000000", lw=0.9, zorder=4.4))
    ax.add_patch(Rectangle((jx - 0.7, jy + 2.6), 1.4, 1.0, fc="#2b2b2b", ec="#000000", lw=0.8, zorder=4.4))
    bx, by, bw, bh = box
    pts = curve((jx, jy + 3.6), (bx + bw / 2, by), via=[(jx, (jy + 3.6 + by) / 2), (bx + bw / 2, (jy + 3.6 + by) / 2)])
    ax.plot(*zip(*pts), color="#111111", lw=2.6, zorder=4.3, solid_capstyle="round")
    ax.add_patch(FancyBboxPatch((bx, by), bw, bh, boxstyle="round,pad=0,rounding_size=0.4", fc="#1e1e1e",
                                ec="#000000", zorder=4.5))
    T(ax, bx + bw / 2, by + bh / 2, text, fs=5.8, color="white", ha="center", z=4.6, fontweight="bold",
      linespacing=1.2)
    reg(f"{pid}.OUT", (bx + bw / 2, by))
    DRAWN.add(pid)


def draw_tboard(ax, tb, b, used):
    """T-Cobbler Plus V2.2: bar + box header beyond row 1, stem over rows 1-22, silk as in the photo."""
    x0, y0 = b.x0, b.y0
    xc, xe = x0 + COL_X["c"], x0 + COL_X[tb.get("even_col", "g")]
    blue, edge = "#1d4fa0", "#0c2a5c"
    ax.add_patch(FancyBboxPatch((xc - 0.9, y0 - 22.8), xe - xc + 2.35, 23.0, boxstyle="round,pad=0,rounding_size=0.6",
                                fc=blue, ec=edge, lw=1.2, zorder=5))
    ax.add_patch(FancyBboxPatch((x0 - 6.0, y0 - 0.3), 22.2, 2.9, boxstyle="round,pad=0,rounding_size=0.5", fc=blue,
                                ec=edge, lw=1.2, zorder=5.05))
    for hx, hy in ((x0 - 5.0, y0 + 1.1), (x0 + 15.2, y0 + 1.1), (xc + 0.05, y0 - 22.0), (xe + 0.2, y0 - 22.0)):
        ax.add_patch(Circle((hx, hy), 0.55, fc="#c9c9c9", ec="#888888", lw=0.6, zorder=5.1))
        ax.add_patch(Circle((hx, hy), 0.3, fc="#444444", ec="none", zorder=5.15))
    T(ax, x0 + 5.2, y0 + 1.15, "T-Cobbler Plus V2.2", fs=6.6, ha="center", z=5.2, style="italic",
      fontweight="bold", bbox=dict(boxstyle="square,pad=0.15", fc="white", ec="none"))
    T(ax, x0 + 13.3, y0 + 1.15, "SCL1 GND\nSDA1 +5V", fs=3.6, color="white", ha="center", z=5.2, linespacing=1.0)
    for xx, nm in ((xc, "J1"), (xe, "J2")):
        ax.add_patch(Rectangle((xx - 0.45, y0 - 20.5), 0.9, 20.0, fc="none", ec="white", lw=0.7, zorder=5.2))
        T(ax, xx, y0 + 0.0, nm, fs=4.6, color="white", ha="center", z=5.2)
    for k, (loc, term, pin) in tboard_pins(tb).items():
        p = b.xy(loc.split(":")[1])
        on = k in used
        gold_pin(ax, p, s=0.46, z=5.3, fc="#ffd166" if on else "#b08d2a")
        kw = dict(fs=5.2, color="#ffe066" if on else "white", z=5.4, fontweight="bold" if on else "normal")
        if k % 2:
            T(ax, p[0] + 0.45, p[1], TB_SILK[k], ha="left", **kw)
        else:
            T(ax, p[0] - 0.45, p[1], TB_SILK[k], ha="right", **kw)
    # box header (2 x 20) on the bar, latch slot at the left end; ribbon brown edge = pin 1 at the left
    ax.add_patch(Rectangle((x0 - 6.0, y0 + 2.6), 23.4, 3.6, fc="#1c1c1c", ec="#000000", lw=1.0, zorder=5.3))
    ax.add_patch(Rectangle((x0 - 5.7, y0 + 3.3), 0.7, 2.2, fc="#000000", ec="#555555", lw=0.6, zorder=5.35))
    ax.add_patch(Rectangle((x0 + 2.0, y0 + 5.7), 6.6, 0.5, fc="#2e2e2e", ec="none", zorder=5.35))
    for i in range(40):
        ax.add_patch(Rectangle((x0 - 4.6 + i * 0.53, y0 + 3.15), 0.42, 0.55, fc=RIBBON[i % 10], ec="none",
                               zorder=5.36))
    DRAWN.add(tb["pid"])


def draw_ribbon(ax, b, y_top, note):
    """Flat 40-way rainbow ribbon from the box header straight up to the host header (brown edge = pin 1)."""
    x0, y0 = b.x0, b.y0
    xa, xb = x0 - 4.8, x0 + 16.4
    y_lo = y0 + 6.2
    w = (xb - xa) / 40
    for i in range(40):
        ax.add_patch(Rectangle((xa + i * w, y_lo), w * 0.92, y_top - y_lo, fc=RIBBON[i % 10], ec="none", zorder=5.5))
    T(ax, xa - 0.3, (y_lo + y_top) / 2, "갈색 = 1 번 ▶", fs=6.2, color="#8b5a2b", ha="right", fontweight="bold", z=12)
    T(ax, (xa + xb) / 2, (y_lo + y_top) / 2, note, fs=6.0, ha="center", z=12, fontweight="bold",
      bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="#888888", lw=0.6, alpha=0.95))
    return xa, xb


def draw_host(ax, pid, x, y, w, h, hx0, hx1, title, body, fc="#1d6b45"):
    """Host board (Jetson / Pi) with its 40-pin header along the bottom edge, pin 1 at the left end."""
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.8", fc=fc, ec="#0f3d24",
                                lw=1.5, zorder=3))
    ax.add_patch(Rectangle((hx0, y + 0.2), hx1 - hx0, 2.4, fc="#1c1c1c", ec="#000000", lw=0.9, zorder=6))
    for i in range(20):
        for j in range(2):
            gold_pin(ax, (hx0 + 0.6 + i * (hx1 - hx0 - 1.2) / 19, y + 0.8 + j * 1.2), s=0.3, z=6.1)
    T(ax, hx0 + 0.6, y + 3.4, "▼ 1 번 (보드 인쇄 「1」)", fs=6.4, color="#ffd166", fontweight="bold", z=6.5)
    T(ax, x + 1.2, y + h - 1.4, title, fs=8.4, color="white", fontweight="bold", z=6.5)
    T(ax, x + 1.2, y + h - 2.8, body, fs=6.6, color="white", va="top", z=6.5, linespacing=1.4)
    DRAWN.add(pid)


def draw_pca180(ax, pid, X, Y, title, used_ch, ctrl="R"):
    """Adafruit-layout PCA9685 turned 180 deg: servo headers on the top edge (G row outermost, ch0 at the right),
    terminal block on the bottom edge (V+ right), the used control header on the `ctrl` edge (R or L; the two
    headers of the Adafruit board carry the same six lines)."""
    w, h = 24.4, 10.0
    ax.add_patch(FancyBboxPatch((X, Y), w, h, boxstyle="round,pad=0,rounding_size=0.5", fc="#1f4aa8",
                                ec="#0f2a66", lw=1.5, zorder=3))
    ax.add_patch(Rectangle((X + w / 2 - 2.0, Y + 3.0), 4.0, 2.4, fc="#111111", ec="#000000", zorder=3.2))
    T(ax, X + w / 2, Y + 4.2, "PCA9685", fs=5.4, color="white", ha="center", z=3.3)
    names = ["GND", "OE", "SCL", "SDA", "VCC", "V+"]
    for side, hx in (("R", X + w - 0.8), ("L", X + 0.8)):
        for i, nm in enumerate(names):
            py = Y + 1.6 + i * 1.0
            gold_pin(ax, (hx, py), s=0.4, z=3.4)
            if side == ctrl:
                T(ax, hx + (-0.55 if side == "R" else 0.55), py, nm, fs=5.6, color="white",
                  ha="right" if side == "R" else "left", z=3.5, fontweight="bold")
                reg(f"{pid}.{nm}", (hx, py))
    T(ax, X + 1.4 if ctrl == "R" else X + w - 1.4, Y + 3.6, "(이쪽 헤더 비움)", fs=4.8, color="#c9d6f2", z=3.5,
      rotation=90, ha="center")
    tbx, tby = X + w / 2 - 1.7, Y - 1.6
    ax.add_patch(Rectangle((tbx, tby), 3.4, 1.9, fc="#2a8f4a", ec="#145c2b", lw=1.0, zorder=3.4))
    for i, nm in enumerate(("GND", "V+")):
        cx = tbx + 0.85 + i * 1.7
        ax.add_patch(Circle((cx, tby + 0.95), 0.55, fc="#c0c0c0", ec="#555555", zorder=3.5))
        ax.plot([cx - 0.35, cx + 0.35], [tby + 0.95, tby + 0.95], color="#555555", lw=1.0, zorder=3.6)
        T(ax, cx, Y + 0.85, nm, fs=5.8, ha="center", color="white", fontweight="bold", z=3.6)
        reg(f"{pid}.T{nm}", (cx, tby + 0.95))
    T(ax, tbx + 3.7, tby + 0.4, "단자대 (서보 전원 · 나사)", fs=5.8, color="#145c2b", z=3.6, fontweight="bold")
    for ch in range(16):
        cx = X + w - 3.2 - ch - (ch // 4) * 0.9
        for ry, nm, col in ((7.6, "P", "#f2c12e"), (8.6, "V", "#d62828"), (9.6, "G", "#262626")):
            ax.add_patch(Rectangle((cx - 0.3, Y + ry - 0.3), 0.6, 0.6, fc=col, alpha=0.45, ec="none", zorder=3.35))
            gold_pin(ax, (cx, Y + ry), s=0.32, z=3.4)
            reg(f"{pid}.c{ch}{nm}", (cx, Y + ry))
        T(ax, cx, Y + 6.85, str(ch), fs=5.0, color="#ffd166" if ch in used_ch else "white", ha="center", z=3.5,
          fontweight="bold" if ch in used_ch else "normal")
    reg(f"{pid}.c15", POS[f"{pid}.c15P"])
    for ry, nm in ((7.6, "PWM"), (8.6, "V+"), (9.6, "GND")):
        T(ax, X + w - 2.4, Y + ry, nm, fs=4.6, color="white", ha="left", z=3.5)
    T(ax, X + w / 2 + 2.4, Y + 4.2, title, fs=7.0, color="white", fontweight="bold", z=3.6)
    DRAWN.add(pid)


def draw_servo(ax, pid, x, y, title, plug, tag):
    """MG90S body at (x, y) (9 x 4.6, cable out of its bottom edge) to a female plug on PCA channel `plug`."""
    ax.add_patch(Rectangle((x - 1.2, y + 1.5), 11.4, 1.6, fc="#3c74d9", ec="#173b80", lw=0.8, zorder=3))
    ax.add_patch(Rectangle((x, y), 9.0, 4.6, fc="#3c74d9", ec="#173b80", lw=1.0, zorder=3.1))
    ax.add_patch(Circle((x + 2.3, y + 2.3), 1.2, fc="#e8e8e8", ec="#777777", zorder=3.2))
    ax.add_patch(Rectangle((x + 2.0, y + 0.6), 0.6, 3.4, fc="white", ec="#999999", zorder=3.3))
    T(ax, x + 6.0, y + 3.0, f"{pid} MG90S", fs=6.4, color="white", ha="center", fontweight="bold", z=3.4)
    T(ax, x + 6.0, y + 1.6, title, fs=5.8, color="white", ha="center", z=3.4)
    ys = [POS[f"{plug}{n}"][1] for n in "PVG"]
    px = POS[f"{plug}P"][0]
    lo, hi = min(ys) - 0.5, max(ys) + 0.5
    ax.add_patch(Rectangle((px - 0.45, lo), 0.9, hi - lo, fc="#151515", ec="#000000", lw=0.6, zorder=8))
    for nm, col in (("P", "#f08c00"), ("V", "#d62828"), ("G", "#7a4b2a")):      # wire colour seen on the plug
        ppx, ppy = POS[f"{plug}{nm}"]
        ax.add_patch(Rectangle((ppx - 0.32, ppy - 0.15), 0.64, 0.3, fc=col, ec="none", zorder=8.2))
    for dx, col in ((-0.28, "#7a4b2a"), (0.0, "#d62828"), (0.28, "#f08c00")):
        pts = curve((px + dx, hi), (x + 6.5 + dx, y), via=[(px + dx, hi + 1.2), (x + 6.5 + dx, y - 1.2)])
        ax.plot(*zip(*pts), color=col, lw=1.7, zorder=7.8, solid_capstyle="round")
    tag_box(ax, px + 1.3, hi + 0.2, tag, "#444444", fs=6.0)
    DRAWN.add(pid)


def draw_laser(ax, pid, x, y):
    """Laser module drawn upright: leads out of the top (black left, red right), lens at the bottom."""
    ax.add_patch(FancyBboxPatch((x, y - 8.0), 3.0, 8.0, boxstyle="round,pad=0,rounding_size=0.5", fc="#c9a227",
                                ec="#7a6214", lw=1.0, zorder=4))
    ax.add_patch(Circle((x + 1.5, y - 8.0), 0.6, fc="#ff3b3b", ec="#7a1d24", zorder=4.1))
    T(ax, x + 1.5, y - 4.0, f"{pid}\n레이저", fs=6.2, ha="center", fontweight="bold", z=4.2, linespacing=1.1)
    reg(f"{pid}.-", (x + 0.9, y))
    reg(f"{pid}.+", (x + 2.1, y))
    DRAWN.add(pid)


def draw_led(ax, pid, x, y):
    """5 mm red LED seen from the side, legs up: short leg (-, cathode) left, long leg (+, anode) right."""
    ax.add_patch(Circle((x, y - 1.6), 1.0, fc="#ff4d4d", ec="#8b1a1a", lw=1.0, zorder=4))
    ax.add_patch(Rectangle((x - 1.2, y - 0.85), 2.4, 0.45, fc="#ff4d4d", ec="#8b1a1a", lw=0.8, zorder=4))
    ax.plot([x - 0.5, x - 0.5], [y - 0.4, y + 1.8], color="#a2a2a2", lw=1.8, zorder=3.9)
    ax.plot([x + 0.5, x + 0.5], [y - 0.4, y + 2.8], color="#a2a2a2", lw=1.8, zorder=3.9)
    T(ax, x - 1.0, y + 1.0, "짧은 다리 −", fs=6.0, ha="right", color=INK, fontweight="bold")
    T(ax, x + 1.0, y + 1.6, "긴 다리 +", fs=6.0, color="#b00000", fontweight="bold")
    reg(f"{pid}.K", (x - 0.5, y + 1.8))
    reg(f"{pid}.A", (x + 0.5, y + 2.8))
    DRAWN.add(pid)


def draw_led_top(ax, pid, pa, pk, z=6.5):
    """5 mm LED seen from above, standing in two holes one pitch apart: flat rim on the cathode (-) side."""
    cx, cy = (pa[0] + pk[0]) / 2, (pa[1] + pk[1]) / 2
    ux, uy = pk[0] - pa[0], pk[1] - pa[1]                     # unit vector anode -> cathode
    th = np.linspace(0, 2 * np.pi, 80)
    rim = [(cx + 1.05 * math.cos(t), cy + 1.05 * math.sin(t)) for t in th]
    rim = [(x, y) for x, y in rim if (x - cx) * ux + (y - cy) * uy < 0.78]      # flat on the cathode side
    ax.add_patch(Polygon(rim, closed=True, fc="#ff4d4d", ec="#8b1a1a", lw=1.0, alpha=0.62, zorder=z))
    for p, s in ((pa, "+"), (pk, "−")):
        ax.add_patch(Circle(p, 0.17, fc="#c8c8c8", ec="#555555", lw=0.6, zorder=z + 0.1))
        T(ax, p[0] - 0.42, p[1], s, fs=7.0, color="#7a0000" if s == "+" else INK, ha="right", fontweight="bold",
          z=z + 0.2)
    DRAWN.add(pid)


def draw_led_test(ax, boards, test, ts):
    """Overlay of the temporary LED test on the Jetson figure: parts, wires, markers and the how-to box."""
    b = boards["J15"]
    x0, y0 = b.x0, b.y0
    legs = {pid: {t: hole_xy(boards, l) for t, l in lg.items()} for pid, _, lg in test["parts"]}
    R, D = test["res"], test["led"]
    # yellow halo behind the test area so it reads as "added for the test"
    ax.add_patch(FancyBboxPatch((x0 - 0.8, y0 - 26.8), 12.6, 2.6, boxstyle="round,pad=0,rounding_size=0.5",
                                fc="#fff3b0", ec="#e0a800", lw=1.6, ls="--", alpha=0.55, zorder=1.3))
    draw_res(ax, R, legs[R]["a"], legs[R]["b"], value=test["r_ohm"])
    draw_led_top(ax, D, legs[D]["A"], legs[D]["K"])
    routes = {"T1": dict(via=[(x0 - 1.4, y0 - 2.0), (x0 - 1.4, y0 - 24.0)], tags=(0.55,), lw=3.4),
              "T4": dict(via=[(x0 + 12.5, y0 - 26.0), (x0 + 12.5, y0 - 2.4), (x0 + 10.0, y0 - 2.4)], tags=(0.45,),
                         lw=3.4)}
    for tag, col, kind, a, bb, role in test["wires"]:
        pa, pb = hole_xy(boards, a), hole_xy(boards, bb)
        pts = curve(pa, pb, via=routes[tag]["via"])
        xs, ys = zip(*pts)
        ax.plot(xs, ys, color="#ffd60a", lw=routes[tag]["lw"] + 6.0, alpha=0.55, zorder=7.9, solid_capstyle="round")
        draw_wire(ax, pts, col, tag, lw=routes[tag]["lw"], tags_at=routes[tag]["tags"], z=8.6)
        LENGTHS[tag] = path_len(pts)
    # the two strips under test: rings on the free holes next to W9 and W12, numbered; names on the right
    for loc, num, dxy in (("J15:b1", "①", (-0.05, 0.75)), ("J15:i3", "②", (0.95, 0.75))):
        p = hole_xy(boards, loc)
        ax.add_patch(Circle(p, 0.62, fc="none", ec="#e00000", lw=1.8, zorder=9.5))
        T(ax, p[0] + dxy[0], p[1] + dxy[1], num, fs=7.6, color="#c00000", ha="center", fontweight="bold", z=13,
          bbox=dict(boxstyle="round,pad=0.12", fc="white", ec="#e00000", lw=0.8))
    label(ax, x0 + 18.6, y0 + 0.9, "① b1 = 3.3 V 줄 (T형 1 번, W9 와 같은 줄)", fs=6.2, z=13, color="#b00000")
    label(ax, x0 + 17.0, y0 - 1.2, "② i3 = GND 줄 (T형 6 번, W12 와 같은 줄)", fs=6.2, z=13, color="#b00000",
          to=hole_xy(boards, "J15:i3"))
    label(ax, x0 + 17.0, y0 - 24.0, f"T2 220 Ω (빨 빨 갈 금) d25–g25", fs=6.2,
          to=((legs[R]["a"][0] + legs[R]["b"][0]) / 2 + 0.6, legs[R]["a"][1]), z=13)
    label(ax, x0 + 17.0, y0 - 27.3, "T3 빨간 LED: 긴 다리 (+) i25 · 짧은 다리 (−) i26", fs=6.2,
          to=(legs[D]["A"][0] + 0.9, legs[D]["A"][1] - 0.5), z=13)
    label(ax, x0 + 17.0, y0 - 29.4, "  (테두리가 납작한 쪽 = 짧은 다리 = i26)", fs=5.8, z=13)
    # how-to box in the free space right of the assembly text
    bx, by = 121.4, 11.6
    lo, hi = ts["i_ma"]
    kw = dict(fs=8.8, dy=1.78)
    yb = text_block(ax, bx, by, "LED 시험 (임시) — PCA9685 #1 이 버스 7 에 안 보일 때 첫 확인", [
        "목적: 젯슨 3.3 V (1 번 핀) · GND (6 번 핀) 가 리본 · T형 보드를\n    지나 W9 · W12 가 꽂힌 줄까지 오는지 LED 로 봄",
        "부품: 220 Ω 1 개 (남는 것) · 빨간 LED 1 개 · 수-수 점퍼 2 개",
    ], **kw)
    yb = text_block(ax, bx, yb - 1.0, "꽂는 순서 (젯슨 전원 끈 상태 권장)", [
        "① T2 220 Ω: J15 d25 – g25 (가운데 홈 건넘)",
        "② T3 LED: 긴 다리 (+) = i25, 짧은 다리 (−) = i26",
        "③ T4 검정 점퍼: J15 j26 → i3 (T형 6 번 GND 줄, W12 옆)",
        "④ T1 주황 점퍼: J15 b1 → b25 (T형 1 번 +3.3V 줄, W9 옆)",
        "⑤ J7 · J10 버튼은 OFF 그대로 → 젯슨 켬 → LED 를 봄",
    ], **kw)
    yb = text_block(ax, bx, yb - 1.0, "판정", [
        "• 켜짐 → 리본 · T형 보드 · 1 · 6 번 줄은 정상\n    → 다음은 W9 · W12 의 PCA9685 쪽 끝 (VCC · GND 핀) 사진",
        "• 꺼짐 → 먼저 LED 방향 (긴 다리 = i25) · 다리가 구멍에 들어갔는지\n"
        "    → 그래도 꺼지면 리본 방향 (갈색 = 1 번) · T형 위치 (+3.3V 실크 = c1)",
    ], **kw)
    yb = text_block(ax, bx, yb - 1.0, "주의", [
        "• 1 번 줄 오른쪽 절반 (f1 ~ j1) = 젯슨 5 V → 아무것도 꽂지 않음",
        "• T1 을 25 번 줄 오른쪽에 꽂으면 저항을 건너뜀 → LED · 핀 과전류",
        f"• 전류 ≈ (3.3 − 1.8~2.2 V) / 220 Ω = {lo:.1f}~{hi:.1f} mA (LED Vf 는 가정)",
        "• 끝나면 T1 ~ T4 를 뺌 — 조립도 (breadboard_jetson.png) 에 없는 부품",
    ], **kw)
    yb = text_block(ax, bx, yb - 1.0, "검사 (circuit_breadboard.py)", [
        f"시험 부품을 더해도 circuit_full 단자 쌍 {ts['pairs']} 개의 「같은 넷인가」 가 그대로\n"
        f"    (단락 없음) · 구멍 {ts['holes']} 개 · 양성 대조 {ts['controls']} 개 모두 잡힘",
    ], **kw)
    ax.add_patch(FancyBboxPatch((bx - 1.4, yb - 0.6), 45.0, by + 1.4 - (yb - 0.6),
                                boxstyle="round,pad=0,rounding_size=0.6", fc="#fffbe6", ec="#e0a800", lw=1.6,
                                zorder=0.9))


def draw_inset(ax, x, y):
    """How an upright 400-hole board connects: a row strip of five, the centre gap, a rail line."""
    ax.add_patch(FancyBboxPatch((x - 1.0, y - 14.5), 56.0, 18.0, boxstyle="round,pad=0,rounding_size=0.6",
                                fc="#fbfaf5", ec="#aaaaaa", lw=1.0, zorder=1))
    T(ax, x, y + 2.2, "빵판 읽는 법 (세워 놓은 400 구멍, 1 번 줄이 위)", fs=9.0, fontweight="bold")
    s = 0.9
    bx, by = x + 3.0, y - 0.5
    for r in range(12):
        for c in range(10):
            xx = bx + (c if c < 5 else c + 2) * s
            ax.add_patch(Rectangle((xx - 0.14, by - r * s - 0.14), 0.28, 0.28, fc="#4f4b44", zorder=2))
        for xr in (bx - 3.0 * s, bx - 2.0 * s, bx + 13.0 * s, bx + 14.0 * s):
            if r % 6 != 5:
                ax.add_patch(Rectangle((xr - 0.14, by - r * s - 0.14), 0.28, 0.28, fc="#4f4b44", zorder=2))
    ax.add_patch(Rectangle((bx - 0.4, by - 3 * s - 0.35), 4 * s + 0.8, 0.7, fc="#2b9348", alpha=0.35, zorder=1.5))
    ax.add_patch(Rectangle((bx + 7 * s - 0.4, by - 3 * s - 0.35), 4 * s + 0.8, 0.7, fc="#f08c00", alpha=0.35,
                           zorder=1.5))
    ax.add_patch(Rectangle((bx - 3.0 * s - 0.35, by - 11 * s - 0.4), 0.7, 11 * s + 0.8, fc="#d62828", alpha=0.3,
                           zorder=1.5))
    ax.add_patch(Rectangle((bx + 14.0 * s - 0.35, by - 11 * s - 0.4), 0.7, 11 * s + 0.8, fc="#1f5fd6", alpha=0.3,
                           zorder=1.5))
    for c, xx in (("a", 0), ("e", 4), ("f", 7), ("j", 11)):
        T(ax, bx + xx * s, by + 0.8, c, fs=5.6, ha="center", fontweight="bold", color="#555555")
    tx = bx + 17.0 * s
    T(ax, tx, by - 1.0, "같은 번호 줄의 a~e 다섯 구멍 = 한 덩어리 (초록)", fs=6.6)
    T(ax, tx, by - 3.2, "f~j 다섯 구멍도 따로 한 덩어리 (주황) — 가운데 홈을 건너서는 안 이어짐", fs=6.6)
    T(ax, tx, by - 5.4, "세로 레일 한 줄 = 1~30 줄 전체가 한 덩어리 (빨강 · 파랑, 5 개씩 묶음)", fs=6.6)
    T(ax, tx, by - 7.6, "왼쪽 레일: 바깥 + (빨강) · 안쪽 − (파랑)", fs=6.6, fontweight="bold")
    T(ax, tx, by - 9.4, "오른쪽 레일: 안쪽 + (빨강) · 바깥 − (파랑)  ← 왼쪽과 반대 (사진)", fs=6.6,
      fontweight="bold", color="#b00000")
    T(ax, x, y - 13.3, "구멍 이름 = 열 글자 + 줄 번호 (예: j22 = 22 번 줄 j 열). 「J5 왼쪽 + 26」 = J5 왼쪽 + 레일의 "
      "26 번 줄 높이 구멍", fs=6.0, color=GRAY)


def table(ax, x, y, title, header, rows, colx, fs=6.8, dy=1.42, width=78.0):
    T(ax, x, y, title, fs=9.5, fontweight="bold")
    yy = y - 1.5
    for cx, h in zip(colx, header):
        T(ax, x + cx, yy, h, fs=fs, fontweight="bold", color="#333333")
    ax.plot([x, x + width], [yy - 0.7, yy - 0.7], color="#999999", lw=0.8)
    for i, row in enumerate(rows):
        yy -= dy
        if i % 2 == 0:
            ax.add_patch(Rectangle((x - 0.3, yy - dy / 2), width + 0.3, dy, fc="#f3f3f3", ec="none", zorder=0.5))
        for cx, cell in zip(colx, row):
            T(ax, x + cx, yy, cell, fs=fs)
    return yy


def text_block(ax, x, y, title, lines, fs=7.0, dy=1.32):
    T(ax, x, y, title, fs=9.5, fontweight="bold")
    yy = y - 1.6
    for ln in lines:
        T(ax, x, yy, ln, fs=fs, va="top", linespacing=1.3)
        yy -= dy * (ln.count("\n") + 1)
    return yy


RAIL_NAME = {"B5V": "5V_L", "BGND": "GND", "T3V3": "3.3V_ARM", "TGND": "GND", "S5V": "서보 5 V", "SGND": "GND",
             "T5V": "서보 5 V"}


def loc_ko(loc, layout, tb_used=None):
    if ":" in loc:
        bid, hole = loc.split(":")
        kind, a, r = Board.parse(hole)
        if kind == "rail":
            net = layout["boards"][bid]["rails"][a].split(".")[1]
            side = "왼쪽" if a[0] == "L" else "오른쪽"
            return f"{bid} {side} {a[1].replace('-', '−')} {r} ({RAIL_NAME.get(net, net)})"
        note = ""
        if tb_used and loc in tb_used:
            note = f" (T형 {tb_used[loc]} 번 줄)"
        return f"{bid} {hole}{note}"
    pid, t = loc.split(".", 1)
    names = {"VCC": "VCC 핀", "SDA": "SDA 핀", "SCL": "SCL 핀", "GND": "GND 핀", "c15": "ch15 PWM 핀 (안쪽 줄)",
             "TV+": "단자대 V+", "TGND": "단자대 GND", "+": "빨간 선", "-": "검정 선", "A": "긴 다리 (+)",
             "K": "짧은 다리 (−)", "OUT": "출력", "IN": "DC 잭"}
    return f"{pid} {names.get(t, t)}"


def tb_strip_notes(layout, boards):
    """Wire end hole -> T-board pin number whose strip it shares (for the wire table)."""
    out = {}
    tb = layout["tboard"]
    pin_strip = {boards[tb["board"]].node(loc.split(":")[1]): k for k, (loc, _, _) in tboard_pins(tb).items()}
    for w in layout["wires"]:
        for loc in w[3:5]:
            if ":" in loc and loc.startswith(tb["board"] + ":"):
                k = pin_strip.get(boards[tb["board"]].node(loc.split(":")[1]))
                if k:
                    out[loc] = k
    return out


def wire_rows(layout, boards):
    rows = []
    tb_used = tb_strip_notes(layout, boards)
    for tag, col, kind, a, b, role in layout["wires"]:
        if kind == "servo":
            rows.append((tag, "갈 · 빨 · 주", KIND_KO[kind], f"{a} 서보 선", f"{b.split('.')[0]} ch{b.split('.c')[1]} 3 핀",
                         "—", role + " (갈색 = 바깥 GND 줄)"))
            continue
        if kind == "dc":
            rows.append((tag, "—", KIND_KO[kind], loc_ko(a, layout), loc_ko(b, layout), "—", role))
            continue
        length = f"약 {LENGTHS[tag] * MM / 10 + 2:.0f} cm" if tag in LENGTHS else "—"
        rows.append((tag, WIRE_COL[col][1], KIND_KO[kind], loc_ko(a, layout, tb_used), loc_ko(b, layout, tb_used),
                     length, role))
    return rows


def tints_for(layout, uf, boards, palette):
    """Strip / rail node -> tint colour, by which reference terminal shares its net."""
    out = {}
    roots = [(uf.find(t), c) for t, c in palette]
    occ = build(layout)[3]
    nodes = {boards[l.split(":")[0]].node(l.split(":")[1]) for l in occ}
    rail_nodes = {v for b in boards.values() for v in b.rails.values()}
    for node in nodes:
        if ":" not in node and node not in rail_nodes:
            continue
        r = uf.find(node)
        for root, c in roots:
            if r == root:
                out[node] = c
                break
        else:
            if ":" in node:
                out[node] = "#b9c3d1"
    used_rails = {boards[l.split(":")[0]].node(l.split(":")[1]) for l in occ if Board.parse(l.split(":")[1])[0] == "rail"
                  and not occ[l].split(" ")[0] in layout["yw"]}
    return {k: v for k, v in out.items() if ":" in k or k in used_rails}


def frame(x_min, x_max, y_min, y_max, unit_in=0.2):
    fig = plt.figure(figsize=((x_max - x_min) * unit_in, (y_max - y_min) * unit_in))
    ax = fig.add_axes([0.004, 0.004, 0.992, 0.992])
    ax.set_xlim(x_min, x_max)
    ax.set_ylim(y_min, y_max)
    ax.set_aspect("equal")
    ax.axis("off")
    return fig, ax


def place_wires(ax, layout, boards, routes):
    for tag, col, kind, a, b, role in layout["wires"]:
        if kind in ("servo", "dc"):
            continue
        pa = hole_xy(boards, a) if ":" in a else POS[a]
        pb = hole_xy(boards, b) if ":" in b else POS[b]
        r = routes.get(tag, {})
        pts = curve(pa, pb, bulge=r.get("bulge"), via=r.get("via"))
        LENGTHS[tag] = path_len(pts)
        ends = ("pin" if ":" in a else ("none" if kind == "lead" else "female"),
                "pin" if ":" in b else ("pin" if kind == "screw" else "female"))
        draw_wire(ax, pts, col, tag, ends=ends, lw=r.get("lw", 4.0), tags_at=r.get("tags"))


def check_drawn(side):
    ids = [pid for pid, (f, _, _) in cf.PARTS.items() if f == side]
    missing = [pid for pid in ids if pid not in DRAWN]
    assert not missing, f"{side}: parts not drawn: {missing}"
    return len(ids)


def t_routes(boards, tb, pca, risers, top):
    """T-board pins 1 / 3 / 5 (column a) and 6 (column j, crossing the stem between rows 3 and 4) -> the PCA9685
    control header: left along the row, up a riser, left into the pin. Lower start = riser further left."""
    bid = tb["board"]
    xa, xj = boards[bid].x0, boards[bid].x0 + COL_X["j"]
    y1 = boards[bid].y0
    r_gnd, r_scl, r_sda, r_vcc = risers
    return {
        "VCC": [(r_vcc, y1 - 1), (r_vcc, POS[f"{pca}.VCC"][1])],
        "SDA": [(r_sda, y1 - 2), (r_sda, POS[f"{pca}.SDA"][1])],
        "SCL": [(r_scl, y1 - 3), (r_scl, POS[f"{pca}.SCL"][1])],
        "GND": [(xj - 0.6, y1 - 3.5), (r_gnd, y1 - 3.5), (r_gnd, POS[f"{pca}.GND"][1])],
    }


# ---------------- figures ----------------
def heading(ax, x, y, title, sub):
    ax.text(x, y, title, fontsize=15, fontweight="bold", va="center")
    ax.text(x, y - 2.0, sub, fontsize=8.2, color="#333333", va="center")


def legs_xy(lay, boards):
    return {pid: {t: hole_xy(boards, l) for t, l in legs.items()} for pid, _, legs in lay["parts"]}


def draw_jetson(stats, test=None, tstats=None):
    """Build drawing; with `test` (LED_TEST) the same drawing plus the temporary LED test parts."""
    lay = JETSON
    boards = boards_of(lay)
    tlay = ledtest_layout(test) if test else lay
    uf = build(tlay)[0]
    fig, ax = frame(0, 166, -70, 39.5)
    POS.clear()
    DRAWN.clear()
    LENGTHS.clear()
    title = ("젯슨 쪽 빵판 조립도 v2 — 실물 부품 (400 구멍 빵판 · MB102 YwRobot · T-Cobbler Plus V2.2 · 무지개 리본) 기준"
             if not test else "젯슨 쪽 빵판 + LED 시험 (임시) — 조립도 v2 그대로에 시험 부품 T1 ~ T4 만 더함 (노란 표시)")
    heading(ax, 1, 37.8, title,
            f"circuit_full_jetson.png 와 같은 회로 · 넷리스트 대조: circuit_full.py 단자 {stats['terms']} 개 · 단자 쌍 "
            f"{stats['pairs']} 개 모두 「같은 넷인가」 가 같음 · 꽂는 구멍 {stats['holes']} 개 · J8 + J15 = 학생 사진 "
            f"배치 그대로, J5 = 레이저 · arm 용 세 번째 판")
    palette = [("J5.T3V3", "#f08c00"), ("J5.TGND", "#555555"), ("J4.p31", "#2b9348"), ("R5a.b", "#95d5b2"),
               ("Q1.B", "#c77dff"), ("Q1.C", "#7b2cbf"), ("R1a.b", "#dcc6f5"), ("R1b.b", "#9d4edd"),
               ("R3a.b", "#ffd6a5"), ("J5.B5V", "#d62828"),
               ("J11.VCC", "#f08c00"), ("J11.SDA", "#1f5fd6"), ("J11.SCL", "#f2c12e"), ("J8.S5V", "#d62828"),
               ("J8.SGND", "#555555"), ("T2.b", "#ff8fa3")]
    tints = tints_for(tlay, uf, boards, palette)
    for bid, b in boards.items():
        draw_board(ax, b, lay["boards"][bid]["title"],
                   {k: v for k, v in tints.items() if k.startswith(f"{bid}:") or k in b.rails.values()})
    b5, b8, b15 = boards["J5"], boards["J8"], boards["J15"]
    P = legs_xy(lay, boards)
    x5 = b5.x0
    gx = x5 + 15.9                                   # labels in the J5 / J8 gap, with leaders
    draw_res(ax, "R4", P["R4"]["a"], P["R4"]["b"], "R4 220", (gx, -20.4), to=(x5 + 10.45, -20.0))
    draw_res(ax, "R3a", P["R3a"]["a"], P["R3a"]["b"], "R3a 220", (x5 + 7.5, -18.5), ha="right")
    draw_res(ax, "R3b", P["R3b"]["a"], P["R3b"]["b"], "R3b 220", (x5 + 7.5, -22.2), ha="right",
             to=(x5 + 8.6, -21.9))
    draw_res(ax, "R5a", P["R5a"]["a"], P["R5a"]["b"], "R5a 39k", (gx, -25.7), to=(x5 + 10.45, -25.0))
    draw_res(ax, "R5b", P["R5b"]["a"], P["R5b"]["b"], "R5b 30k", (gx, -28.4), to=(x5 + 9.45, -28.5))
    draw_res(ax, "R1a", P["R1a"]["a"], P["R1a"]["b"], "R1a 220 (홈 건넘)", (x5 + 6.0, -14.55), ha="center")
    draw_res(ax, "R1b", P["R1b"]["a"], P["R1b"]["b"], "R1b 220", (x5 + 9.9, -14.55), ha="left",
             to=(x5 + 9.3, -16.3))
    draw_res(ax, "R2", P["R2"]["a"], P["R2"]["b"], "R2 39k", (x5 + 2.4, -18.6), ha="right")
    draw_to92(ax, "Q1", P["Q1"], "Q1 MPS2222A\n평평한 면 → d 열", (x5 - 5.4, -17.9), ha="right", to=(x5 + 1.1, -16.3))
    draw_yw(ax, "J10", lay["yw"]["J10"], b5)
    draw_yw(ax, "J7", lay["yw"]["J7"], b8)
    draw_tboard(ax, lay["tboard"], b15, {1, 3, 5, 6, 30, 31})
    xa, xb = draw_ribbon(ax, b15, 13.0, "J4 40 핀 리본 (젯슨 전원 끄고 꽂음)")
    draw_host(ax, "J1", xa - 2.6, 13.0, 36.0, 15.0, xa - 0.2, xb + 0.2, "J1 Jetson Orin Nano 개발자 키트",
              "40 핀 헤더 ← J4 리본 (갈색 = 1 번 핀) — 그림의 보드 방향은 임의,\n갈색 선을 보드에 「1」 이 인쇄된 핀에 맞춤\n"
              "CAM0 ← J3 FFC ← J2 IMX219 · DC 잭 ← 19 V 어댑터 (키트 동봉)\nI2C 버스 7 = 핀 3 · 5 · "
              "핀 31 = GPIO11 = T형 실크 「P06」")
    DRAWN.update({"J2", "J3"})
    draw_pca180(ax, "J11", 14.0, 10.5, "J11", {0, 1, 15})
    T(ax, 14.0, 21.6, "J11 PCA9685 #1 (Adafruit 배치 가정, 180° 돌려 놓음 — 서보 헤더 위 · 단자대 아래)",
      fs=6.8, fontweight="bold")
    draw_servo(ax, "J12", 30.0, 25.0, "pan (팬틸트)", "J11.c0", "S1")
    draw_servo(ax, "J13", 16.0, 25.0, "tilt (팬틸트)", "J11.c1", "S2")
    draw_plug(ax, "J9", "J10.IN", (8.6, 5.4, 9.6, 3.6), "J9 9 V 1 A 어댑터\n(레이저 · arm)")
    draw_plug(ax, "J6", "J7.IN", (37.4, 5.4, 9.6, 3.6), "J6 9 V 1 A 어댑터\n(서보)")
    draw_laser(ax, "J14", 4.8, -20.6)
    T(ax, 1.0, -30.8, "팬틸트 위 · 2 선 · 5 V · ≤ 40 mA\n(가정, 라벨 확인 전) — 첫 시험은\n레이저 대신 LED (§8)", fs=5.8,
      va="top", color=GRAY)
    label(ax, x5 + 5.6, 2.1, "J10 점퍼: 왼쪽 5V · 오른쪽 3.3V", fs=6.2, ha="center")
    label(ax, b8.x0 + 1.6, 2.1, "J7 점퍼: 왼 5V · 오른 OFF", fs=6.0, ha="center")
    tr = t_routes(boards, lay["tboard"], "J11", (49.2, 50.0, 50.8, 51.6), None)
    x8l, x8m = b8.x0 + RAIL_X["L+"], b8.x0 + RAIL_X["L-"]
    place_wires(ax, lay, boards, {
        "W1": dict(tags=(0.5,)), "W2": dict(tags=(0.5,)), "W3": dict(tags=(0.5,)),
        "W4": dict(tags=(0.5,)), "W5": dict(tags=(0.5,)),
        "W6": dict(via=[(b15.x0 - 2.1, -16), (b15.x0 - 2.1, -20.5), (36.8, -20.5), (36.8, -23)], tags=(0.1, 0.62)),
        "W7": dict(via=[(b15.x0 + 11.8, -15), (b15.x0 + 11.8, -23.6), (34.2, -23.6)], tags=(0.12, 0.6)),
        "W8": dict(via=[(34.4, -19), (34.4, 3.0), (19.6, 3.0), (19.6, 16.4), (POS["J11.c15"][0], 16.4)],
                   tags=(0.2, 0.62)),
        "W9": dict(via=tr["VCC"], tags=(0.1, 0.72)), "W10": dict(via=tr["SDA"], tags=(0.12, 0.74)),
        "W11": dict(via=tr["SCL"], tags=(0.14, 0.76)), "W12": dict(via=tr["GND"], tags=(0.16, 0.8)),
        "W13": dict(via=[(36.4, -17), (36.4, 7.3), (POS["J11.TV+"][0], 7.3)], tags=(0.25, 0.75)),
        "W14": dict(via=[(35.4, -18), (35.4, 6.0), (POS["J11.TGND"][0], 6.0)], tags=(0.3, 0.8)),
        "L+": dict(via=[(POS["J14.+"][0], -26.0)], lw=3.0, tags=(0.6,)),
        "L−": dict(via=[(POS["J14.-"][0], -15.6), (x5 - 1.0, -15.6)], lw=3.0, tags=(0.35,)),
    })
    draw_inset(ax, 96.0, 30.6)
    rows = wire_rows(lay, boards)
    yy = table(ax, 1.0, -36.5, "점퍼선 표 (번호 순서대로 꽂음 · 수 끝 = 빵판 구멍 · 암 끝 = 모듈 핀 · 길이 = 그림 배치 + 2 cm)",
               ["번호", "색 (권장)", "종류", "시작", "끝", "길이", "역할"], rows,
               [0, 3.6, 8.6, 18.6, 42.0, 62.0, 67.5], fs=6.6, width=92.0)
    prow = [("R4", "220 Ω", "빨 빨 갈 금", "J5 i17–i21", "3.3V_ARM ↔ GND 방전 (arm OFF → 핀 31 LOW)"),
            ("R3a · R3b", "220 Ω ×2", "빨 빨 갈 금", "J5 g17–g20 · h20–h23", "3.3V_ARM → 핀 31 직렬 (합 440 Ω)"),
            ("R5a", "39 kΩ", "주 흰 주 금", "J5 i23–i27", "핀 31 풀다운 (위 절반)"),
            ("R5b", "30 kΩ", "주 검 주 금", "J5 h27–h30", "핀 31 풀다운 (아래 절반) → GND"),
            ("R1a · R1b", "220 Ω ×2", "빨 빨 갈 금", "J5 e16–g16 (홈 건넘) · h16–h19", "ch15 → Q1 베이스 (합 440 Ω)"),
            ("R2", "39 kΩ", "주 흰 주 금", "J5 d16–d20", "베이스 풀다운 → GND"),
            ("Q1", "MPS2222A", "평평한 (글자) 면 → d 열", "J5 c15 C · c16 B · c17 E", "레이저 − 스위칭 (E·B·C 는 onsemi 기준)"),
            ("J4", "T-Cobbler", "가로대 = 1 번 줄 위 밖", "J15 c1~c20 · g1~g20", "+3.3V = c1, +5V = g1 (실크 그대로)"),
            ("J10", "YwRobot", "왼쪽 5V · 오른쪽 3.3V", "J5 위쪽 끝 (레일 9 · 12 줄)", "버튼 = arm"),
            ("J7", "YwRobot", "왼쪽 5V · 오른쪽 OFF", "J8 위쪽 끝 (레일 9 · 12 줄)", "버튼 = 젯슨 쪽 서보 차단")]
    table(ax, 97.0, -36.5, "부품 자리 표 (다리 → 구멍)", ["부품", "값", "띠 · 방향", "구멍", "역할"], prow,
          [0, 6.6, 12.6, 25.6, 41.6], fs=6.4, width=68.0)
    n = wire_counts(lay)
    yb = text_block(ax, 96.0, 13.0, "조립 순서 (어댑터 · 젯슨 전원 · 리본을 모두 뺀 상태에서)", [
        "① J8 · J15 를 사진처럼 붙임 (J8 오른쪽 레일 조각 ↔ J15 왼쪽 레일 조각). J5 는 J8 왼쪽에 약 15 mm 띄워 놓음\n"
        "    (그 틈에 J7 DC 잭이 나오고 W8 · W13 · W14 가 지나감)",
        "② YwRobot 점퍼를 먼저 끼움: J10 = 왼쪽 5V · 오른쪽 3.3V, J7 = 왼쪽 5V · 오른쪽 OFF\n"
        "    → J5 · J8 의 위쪽 끝에 꽂음 (모듈의 「+ −」 인쇄가 빵판 빨강 · 파랑 줄과 같은 쪽)",
        "③ J4 T형 보드를 J15 에: +3.3V 핀 = c1, +5V 핀 = g1 (가로대 · 리본 단자는 1 번 줄 위 밖)",
        "④ 부품 자리 표대로 J5 에 저항 8 개 (220 Ω 5 · 39 kΩ 2 · 30 kΩ 1) · Q1 (띠 색으로 값 확인, Q1 평평한 면 → d 열)",
        "⑤ 빵판 안 · 빵판 사이 수-수 점퍼 W1~W7 → W13 · W14 를 PCA9685 단자대에 넣고 나사 조임",
        "⑥ 암-수 점퍼 W8~W12: 수 끝 = 빵판 구멍, 암 끝 = PCA9685 오른쪽 헤더 · ch15 PWM 핀",
        "⑦ 서보 S1 (J12) → ch0, S2 (J13) → ch1 — 갈색 선이 바깥 (보드 가장자리) 줄",
        "⑧ 레이저 L+ · L− 는 LED 로 먼저 시험한 뒤에 꽂음 (§8, handoff 9 번)",
        "⑨ 리본: 젯슨 전원이 꺼진 상태에서 갈색 가장자리를 젯슨 1 번 핀 쪽에 (T형 쪽은 홈 방향으로만 들어감)",
        "⑩ 아래 확인 → 젯슨 19 V → i2cdetect -y 7 에 40 → 프로그램 실행 뒤에만 J10 버튼 (arm)",
    ], fs=6.9, dy=1.38)
    yb = text_block(ax, 96.0, yb - 1.4, "전원 넣기 전 확인 (하나라도 아니면 넣지 않음)", [
        "□ 리본 갈색 가장자리 = 젯슨 1 번 핀 (거꾸로면 젯슨 5 V 가 다른 핀으로 감 — 불꽃 사례)",
        "□ J10 오른쪽 점퍼 3.3V (5V 면 젯슨 핀 31 에 5 V) · J7 오른쪽 점퍼 OFF",
        "□ 오른쪽 레일은 안쪽이 + (빨강) — 왼쪽 레일과 순서가 반대. W7 은 J5 오른쪽 바깥 (파랑) 줄",
        "□ T형 c1 · g1 · g2 줄 (젯슨 3.3 V · 5 V) 에는 W9 말고 아무것도 없음, 레일과 잇지 않음",
        "□ PCA9685: W9 = VCC (3.3 V 로직), 단자대 = V+ (서보 5 V) — 바꾸면 보드 손상",
        "□ Q1 다리 C · B · E (위 → 아래), 서보 갈색 = 바깥 줄",
    ], fs=6.9, dy=1.38)
    text_block(ax, 96.0, yb - 1.4, "가정 · 제안 (실물이 다르면 실물 표시를 따르고 알려 주세요)", [
        "• J7 점퍼: 사진은 오른쪽 5V (지금 꽂힌 상태) → 이 그림은 왼쪽 5V · 오른쪽 OFF 로 바꿈 (에이전트 제안:\n"
        "   서보 전원 선이 J5 쪽 틈으로 나가 T형 쪽 선과 엇갈리지 않음)",
        "• J5 위치 (J8 왼쪽 약 15 mm) · PCA9685 위치 · 180° 방향은 에이전트 가정 — 구멍 번호만 맞으면 놓는 곳은 자유",
        f"• MB102 핀 = 레일 {YW_PIN_ROWS[0]} · {YW_PIN_ROWS[1]} 줄, 모듈이 1~{YW_STRIP_COVER} 줄 (레일 1~{YW_RAIL_COVER} 줄) 을 덮음 — 사진 추정",
        "• T형 J2 줄 = g 열 (사진은 g · h 사이로 보임) — h 열이어도 이 그림의 구멍 그대로 됨 (점퍼는 a · j 열만 씀)",
        "• PCA9685 = Adafruit 배치 (양쪽 헤더 같음), 레이저 2 선 · 40 mA, 저항은 4 띠 기준 (5 띠면 resistor_bands.png)",
        f"• 점퍼선: 수-수 {n['mm'] + n['screw']} 개 (단자대 2 개 포함) · 암-수 {n['fm']} 개",
    ], fs=6.6, dy=1.3)
    if test:
        draw_led_test(ax, boards, test, tstats)
    return fig


def draw_mover(stats):
    lay = MOVER
    boards = boards_of(lay)
    uf = build(lay)[0]
    fig, ax = frame(0, 148, -68.5, 39.5)
    POS.clear()
    DRAWN.clear()
    LENGTHS.clear()
    heading(ax, 1, 37.8, "표적기 쪽 빵판 조립도 v2 — 실물 부품 (400 구멍 빵판 · MB102 YwRobot · T-Cobbler Plus V2.2) 기준",
            f"circuit_full_mover.png 와 같은 회로 · 넷리스트 대조: circuit_full.py 단자 {stats['terms']} 개 · 단자 쌍 "
            f"{stats['pairs']} 개 모두 「같은 넷인가」 가 같음 · 꽂는 구멍 {stats['holes']} 개 · 젯슨 쪽과 전선 없음 (두 쪽 따로)")
    palette = [("P3.T5V", "#d62828"), ("P3.TGND", "#555555"), ("P2.p11", "#2b9348"), ("P10.b", "#bfbfbf"),
               ("P6.VCC", "#f08c00"), ("P6.SDA", "#1f5fd6"), ("P6.SCL", "#f2c12e"), ("P2.p6", "#555555")]
    tints = tints_for(lay, uf, boards, palette)
    for bid, b in boards.items():
        draw_board(ax, b, lay["boards"][bid]["title"],
                   {k: v for k, v in tints.items() if k.startswith(f"{bid}:") or k in b.rails.values()})
    b3, b11 = boards["P3"], boards["P11"]
    P = legs_xy(lay, boards)
    draw_res(ax, "P10", P["P10"]["a"], P["P10"]["b"], "P10 220", (b11.x0 + 5.5, -26.6), ha="center")
    draw_yw(ax, "P5", lay["yw"]["P5"], b3)
    draw_tboard(ax, lay["tboard"], b11, {1, 3, 5, 6, 9, 11})
    xa, xb = draw_ribbon(ax, b11, 13.0, "P2 40 핀 리본 (Pi 전원 끄고 꽂음)")
    draw_host(ax, "P1", xa - 2.6, 13.0, 30.0, 15.0, xa - 0.2, xb + 0.2, "P1 Raspberry Pi 3B",
              "40 핀 헤더 ← P2 리본 (갈색 = 1 번 핀)\n1 번 핀 = 뒷면 네모 패드 쪽\nmicro-USB 5 V 2.5 A ← 어댑터\n"
              "I2C 버스 1 = 핀 3 · 5 · 핀 11 = GPIO17\n표적기 코드: mover/target_mover.py")
    draw_pca180(ax, "P6", 2.0, 10.5, "P6", {0, 1})
    T(ax, 2.0, 21.6, "P6 PCA9685 #2 (Adafruit 배치 가정, 180° 돌려 놓음)", fs=6.8, fontweight="bold")
    draw_servo(ax, "P7", 16.0, 25.0, "어깨 (q1)", "P6.c0", "S1")
    draw_servo(ax, "P8", 3.0, 25.0, "팔꿈치 (q2)", "P6.c1", "S2")
    draw_plug(ax, "P4", "P5.IN", (19.6, 5.4, 9.2, 3.6), "P4 9 V 1 A 어댑터\n(표적기)")
    label(ax, b3.x0 + 5.5, -14.5, "P5 점퍼: 왼쪽 5V · 오른쪽 OFF", fs=6.2, ha="center")
    draw_led(ax, "P9", b11.x0 + 5.5, -38.0)
    T(ax, b11.x0 + 8.5, -40.6, "P9 동기 LED (빨강) — 배경판 오른쪽 아래, 카메라에 보이게.\n다리를 W8 · W9 의 암 끝에 꽂음 "
      "(길이가 모자라면 암-수를 이어 붙임)", fs=6.4, fontweight="bold", va="top")
    tr = t_routes(boards, lay["tboard"], "P6", (31.2, 32.0, 32.8, 33.6), None)
    place_wires(ax, lay, boards, {
        "W1": dict(via=[(b11.x0 - 0.8, -6.6), (b11.x0 - 0.8, -24.4)], tags=(0.5,)),
        "W2": dict(via=[(18.4, -17), (18.4, 7.3), (POS["P6.TV+"][0], 7.3)], tags=(0.25, 0.75)),
        "W3": dict(via=[(17.4, -18), (17.4, 6.0), (POS["P6.TGND"][0], 6.0)], tags=(0.3, 0.8)),
        "W4": dict(via=tr["VCC"], tags=(0.1, 0.72)), "W5": dict(via=tr["SDA"], tags=(0.12, 0.74)),
        "W6": dict(via=tr["SCL"], tags=(0.14, 0.76)), "W7": dict(via=tr["GND"], tags=(0.16, 0.8)),
        "W8": dict(via=[(b11.x0 + 11.8, -25.4), (b11.x0 + 11.8, -33.4), (POS["P9.A"][0], -33.4)], tags=(0.3, 0.75)),
        "W9": dict(via=[(b11.x0 - 1.9, -5), (b11.x0 - 1.9, -33.4), (POS["P9.K"][0], -33.4)], tags=(0.2, 0.8)),
    })
    draw_inset(ax, 80.0, 30.6)
    rows = wire_rows(lay, boards)
    yy = table(ax, 1.0, -46.0, "점퍼선 표 (번호 순서대로 꽂음 · 수 끝 = 빵판 구멍 · 암 끝 = 모듈 핀 · LED 다리 · 길이 = 그림 배치 + 2 cm)",
               ["번호", "색 (권장)", "종류", "시작", "끝", "길이", "역할"], rows,
               [0, 3.6, 8.6, 18.6, 38.0, 55.0, 60.0], fs=6.6, width=88.0)
    prow = [("P10", "220 Ω", "빨 빨 갈 금", "P11 d25–g25 (가운데 홈 건넘)",
             f"LED 전류 제한 (약 {cf.calc(cf.CFG)['led_ma'][0]:.1f} mA, 계산값)"),
            ("P2", "T-Cobbler", "가로대 = 1 번 줄 위 밖", "P11 c1~c20 · g1~g20", "+3.3V = c1, +5V = g1 (실크 그대로)"),
            ("P5", "YwRobot", "왼쪽 5V · 오른쪽 OFF", "P3 위쪽 끝 (레일 9 · 12 줄)", "버튼 = 표적기 서보 차단 (비상 정지)"),
            ("P9", "빨간 LED", "긴 다리 = +", "W8 · W9 암 끝", "배경판 오른쪽 아래")]
    table(ax, 92.0, -46.0, "부품 자리 표 (다리 → 구멍)", ["부품", "값", "띠 · 방향", "구멍", "역할"], prow,
          [0, 6.6, 12.6, 24.6, 40.0], fs=6.4, width=55.0)
    n = wire_counts(lay)
    yb = text_block(ax, 80.0, 13.0, "조립 순서 (어댑터 · Pi 전원 · 리본을 모두 뺀 상태에서)", [
        "① P3 · P11 을 사진처럼 붙임 (P3 오른쪽 레일 조각 ↔ P11 왼쪽 레일 조각)",
        "② P5 YwRobot 점퍼를 왼쪽 5V · 오른쪽 OFF 로 끼우고 P3 위쪽 끝에 꽂음\n"
        "    (모듈 「+ −」 인쇄가 빵판 빨강 · 파랑 줄과 같은 쪽)",
        "③ P2 T형 보드를 P11 에: +3.3V 핀 = c1, +5V 핀 = g1 (가로대는 1 번 줄 위 밖)",
        "④ P10 220 Ω 을 d25–g25 에 꽂고 W1 (a6 → a25)",
        "⑤ W2 · W3 를 PCA9685 단자대에 넣고 나사 조임",
        "⑥ 암-수 점퍼 W4~W7 (PCA9685 오른쪽 헤더), W8 · W9 (LED — 긴 다리 = W8)",
        "⑦ 서보 S1 (P7 어깨) → ch0, S2 (P8 팔꿈치) → ch1 — 갈색 선이 바깥 줄",
        "⑧ 리본: Pi 전원이 꺼진 상태에서 갈색 가장자리를 Pi 1 번 핀 쪽에",
        "⑨ 아래 확인 → Pi 전원 → i2cdetect -y 1 에 40 → handoff 3 번 순서 (sweep_first) 로 P5 버튼",
    ], fs=6.9, dy=1.38)
    yb = text_block(ax, 80.0, yb - 1.4, "전원 넣기 전 확인 (하나라도 아니면 넣지 않음)", [
        "□ 리본 갈색 가장자리 = Pi 1 번 핀 · T형 +3.3V 쪽",
        "□ P5 왼쪽 점퍼 5V · 오른쪽 점퍼 OFF, 「+」 핀이 빵판 빨간 줄",
        "□ W2 = 왼쪽 바깥 (빨강) 줄 17, W3 = 왼쪽 안쪽 (파랑) 줄 18",
        "□ T형 c1 · g1 · g2 줄 (Pi 3.3 V · 5 V) 에는 W4 말고 아무것도 없음",
        "□ PCA9685: W4 = VCC (3.3 V 로직), 단자대 = V+ (서보 5 V)",
        "□ LED 긴 다리 = W8 (저항 쪽), 서보 갈색 = 바깥 줄",
    ], fs=6.9, dy=1.38)
    text_block(ax, 80.0, yb - 1.4, "가정 · 제안 (실물이 다르면 실물 표시를 따르고 알려 주세요)", [
        f"• MB102 핀 = 레일 {YW_PIN_ROWS[0]} · {YW_PIN_ROWS[1]} 줄, 모듈이 1~{YW_STRIP_COVER} 줄을 덮음 — 사진 추정",
        "• T형 J2 줄 = g 열 (h 여도 그대로 됨), PCA9685 = Adafruit 배치 · 180° · 위치는 가정",
        "• LED 핀 11 · 9 는 에이전트 제안 (확정 전, handoff 5 ⑥)",
        f"• 점퍼선: 수-수 {n['mm'] + n['screw']} 개 (단자대 2 개 포함) · 암-수 {n['fm']} 개",
        "• Pi 를 판 앞으로 옮기면 (2026-12-09 논의, 미정) 서보 · LED 선 길이만 바뀌고 빵판 배치는 그대로",
    ], fs=6.6, dy=1.3)
    return fig


def main():
    n_bands = check_bands()
    n_silk = check_silk()
    stats = {side: check_layout(lay) for side, lay in LAYOUTS.items()}
    for side, s in stats.items():
        n = wire_counts(LAYOUTS[side])
        print(f"{side}: {s['terms']} circuit_full terminals, {s['pairs']} pairs same-net answers match, "
              f"{s['nets']} nets, {s['holes']} holes used; jumpers male-male {n['mm'] + n['screw']}, "
              f"female-male {n['fm']}")
    print(f"resistor bands: {n_bands} resistors decode to circuit_full.CFG values")
    print(f"T-board silk: {n_silk} fields match circuit_full.PI_HEADER")
    print(f"J2 row in column h: {check_even_col_h()} layouts still pass")
    n_pc = positive_controls()
    print(f"positive controls: {n_pc}/{n_pc} caught")
    ts = check_led_test()
    ts["controls"] = led_test_controls()
    print(f"LED test: {ts['pairs']} pairs same-net answers unchanged, {ts['holes']} holes used, "
          f"{ts['i_ma'][0]:.1f}-{ts['i_ma'][1]:.1f} mA; controls {ts['controls']}/{ts['controls']} caught")
    OUT.mkdir(exist_ok=True)
    figs = (("breadboard_jetson.png", lambda: draw_jetson(stats["jetson"]), "jetson"),
            ("breadboard_mover.png", lambda: draw_mover(stats["mover"]), "mover"),
            ("breadboard_jetson_ledtest.png", lambda: draw_jetson(stats["jetson"], LED_TEST, ts), "jetson"))
    for name, fn, side in figs:
        fig = fn()
        n_parts = check_drawn(side)
        fig.savefig(OUT / name, dpi=110)
        plt.close(fig)
        print(f"{name}: {n_parts} parts drawn")
    print("ok")


if __name__ == "__main__":
    main()
