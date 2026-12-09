#!/usr/bin/env python3
"""Breadboard assembly drawings for the no-purchase build, one figure per side (same circuit as circuit_full.py).

Every lead and wire end sits in a named breadboard hole (column letter + row number, or a rail hole), so the
circuit can be built hole by hole. The circuit is not restated here: the reference nets come from
circuit_full.py's netlist and the breadboard placement below is checked against it.

Checks (exit 1 on failure):
- the nets computed from the breadboard (the a-e and f-j strips of each row, the rails, leads, wires, cables
  and the header behind the T-board) answer "same net?" exactly as circuit_full.py does, for every pair of its
  terminals (the pair count is printed)
- YwRobot jumper settings name the same supplies as circuit_full.py; a side not used there is OFF
- one supply per net, no supply on the ground net
- one lead per hole; nothing under the YwRobot body or the T-board body; nothing else in a strip that holds an
  unused T-board pin; rail holes only on the YwRobot half (so a board whose rails split in the middle works)
- resistor bands decode to the values in circuit_full.CFG; resistor lead spans fit a 1/4 W resistor;
  the TO-92 legs sit in three neighbouring rows
Positive controls (each must fail the checks, otherwise exit 1): a resistor lead one row off, Q1 turned
around, the arm-side YwRobot jumper on 5 V, the ribbon turned 180 deg, the YwRobot plugged in reversed, the
pin-30 ground wire one row off, two leads in one hole, a wire under the YwRobot, the sync LED reversed, the
mover YwRobot's spare side on 5 V, a resistor band set from the wrong value.

Assumptions (marked in the figure): 830-hole board with 63 rows, 400-hole small board with 30 rows, on both
edges the + rail line outermost; T-board pins in columns c / h with header pin 1 nearest its bar and odd pins
on the f-j side, BCM-style silk; Adafruit PCA9685 layout (both control headers identical, servo GND row at the
board edge, terminal block V+ left); YwRobot pins in the first rail holes and its body over rows 1-8.

Run: python3 docs/design/cad/circuit_breadboard.py
  -> docs/design/images/breadboard_jetson.png, docs/design/images/breadboard_mover.png
"""
import copy
import importlib.util
import itertools
import math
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

# ---------------- breadboard geometry (unit = one hole pitch, 2.54 mm) ----------------
COLS = "abcdefghij"
COL_Y = {c: (i if i < 5 else i + 2) for i, c in enumerate(COLS)}      # a..e = 0..4, centre gap, f..j = 7..11
RAIL_Y = {"B+": -3.4, "B-": -2.4, "T-": 13.4, "T+": 14.4}              # assumption: + line outermost on both edges
YW_PIN_X = {63: (3, 4), 30: (2, 3)}   # assumption: YwRobot pins in the first two holes of each rail line
YW_COVER = 8                          # assumption: the YwRobot body covers rows 1-8 (and the rail holes there)
RAIL_HALF = 31                        # rail holes used only up to row 31 on a 63-row board
SPAN_RES = (3.0, 6.0)                 # lead spacing a 1/4 W resistor takes without strain [pitch]
MM = 2.54

# resistor colour bands (4-band, 5 %) and the circuit values they must decode to
BANDS = {1e3: ("brown", "black", "red", "gold"), 39e3: ("orange", "white", "orange", "gold"),
         30e3: ("orange", "black", "orange", "gold"), 220.0: ("red", "red", "brown", "gold")}
C = cf.CFG
RES_VALUE = {"R1": C["r1_base"], "R2": C["r2_base_pd"], "R3": C["r3_arm_series"], "R4a": C["r4_bleed"][0],
             "R4b": C["r4_bleed"][1], "R5a": C["r5_arm_pd"][0], "R5b": C["r5_arm_pd"][1], "P10": C["r_led"][0]}

WIRE_COL = {"red": ("#d62828", "빨강"), "orange": ("#f08c00", "주황"), "yellow": ("#f2c12e", "노랑"),
            "green": ("#2b9348", "초록"), "blue": ("#1f5fd6", "파랑"), "purple": ("#7b2cbf", "보라"),
            "black": ("#262626", "검정"), "white": ("#fbfbfb", "흰색")}
KIND_KO = {"mm": "수-수 점퍼", "fm": "암-수 점퍼", "screw": "수-수 점퍼 → 단자대 나사", "lead": "부품 자체 선",
           "servo": "서보 커넥터", "dc": "배럴 플러그"}

# ---------------- side layouts ----------------
JETSON = dict(
    side="jetson", header="jetson",
    boards={"J5": dict(rows=63, at=(22.0, 36.0), title="J5 메인 브레드보드 (830 구멍)",
                       rails={"T+": "J5.T3V3", "T-": "J5.TGND", "B-": "J5.BGND", "B+": "J5.B5V"}),
            "J8": dict(rows=30, at=(20.0, 82.0), title="J8 작은 브레드보드 (400 구멍) — 서보 전원 받침",
                       rails={"T+": "J8.T+", "T-": "J8.T-", "B-": "J8.SGND", "B+": "J8.S5V"})},
    yw={"J10": dict(board="J5", label="레이저 · arm", setting={"T": "3.3 V", "B": "5 V"}, src="레이저 YwRobot",
                    pins={"T+": "J10.T+", "T-": "J10.T-", "B+": "J10.B+", "B-": "J10.B-"}, dc="J10.IN",
                    button="전원 버튼 = arm\n(사람이 켬)"),
        "J7": dict(board="J8", label="서보", setting={"T": "OFF", "B": "5 V"}, src="서보 YwRobot",
                   pins={"T+": "J7.T+", "T-": "J7.T-", "B+": "J7.P", "B-": "J7.N"}, dc="J7.IN",
                   button="전원 버튼 =\n젯슨 쪽 서보 차단")},
    tboard=dict(pid="J4", board="J5", top_row=63, rotated=False),
    parts=[
        ("R4a", "res", {"a": "J5:i16", "b": "J5:i12"}),
        ("R4b", "res", {"a": "J5:h16", "b": "J5:h12"}),
        ("R3", "res", {"a": "J5:g16", "b": "J5:g20"}),
        ("R5a", "res", {"a": "J5:h20", "b": "J5:h24"}),
        ("R5b", "res", {"a": "J5:i24", "b": "J5:i28"}),
        ("Q1", "to92", {"E": "J5:c29", "B": "J5:c30", "C": "J5:c31"}),
        ("R1", "res", {"a": "J5:d30", "b": "J5:g30"}),
        ("R2", "res", {"a": "J5:b30", "b": "J5:b26"}),
    ],
    # (tag, colour, kind, from, to, role)
    wires=[
        ("W1", "black", "mm", "J5:j12", "J5:T-12", "R4a · R4b 끝 → GND 레일"),
        ("W2", "orange", "mm", "J5:j16", "J5:T+16", "3.3V_ARM 레일 → R4a · R4b · R3"),
        ("W3", "black", "mm", "J5:j28", "J5:T-28", "R5b 끝 → GND 레일"),
        ("W4", "black", "mm", "J5:a26", "J5:B-25", "R2 (베이스 풀다운) → GND 레일"),
        ("W5", "black", "mm", "J5:a29", "J5:B-29", "Q1 이미터 → GND 레일"),
        ("W6", "green", "mm", "J5:j48", "J5:j20", "T형 31 번 (젯슨 GPIO11) → arm 감지 줄"),
        ("W7", "black", "mm", "J5:a49", "J5:B-31", "T형 30 번 GND → GND 레일 (공통 GND)"),
        ("W8", "purple", "fm", "J5:j30", "J11.c15", "R1 → PCA9685 ch15 PWM 핀 (레이저 켜기)"),
        ("W9", "orange", "fm", "J5:j63", "J11.VCC", "T형 1 번 3.3 V → PCA9685 VCC (로직)"),
        ("W10", "blue", "fm", "J5:j62", "J11.SDA", "T형 3 번 SDA (I2C 버스 7)"),
        ("W11", "yellow", "fm", "J5:j61", "J11.SCL", "T형 5 번 SCL (I2C 버스 7)"),
        ("W12", "black", "fm", "J5:a61", "J11.GND", "T형 6 번 GND → PCA9685 GND"),
        ("W13", "red", "screw", "J8:B+14", "J11.TV+", "서보 5 V → PCA9685 단자대 V+"),
        ("W14", "black", "screw", "J8:B-15", "J11.TGND", "GND → PCA9685 단자대 GND"),
        ("L+", "red", "lead", "J14.+", "J5:B+30", "레이저 + (빨간 선) → 5V_L 레일"),
        ("L−", "black", "lead", "J14.-", "J5:a31", "레이저 − (검정 선) → Q1 컬렉터 줄"),
        ("S1", None, "servo", "J12", "J11.c0", "MG90S pan → ch0"),
        ("S2", None, "servo", "J13", "J11.c1", "MG90S tilt → ch1"),
        ("D1", None, "dc", "J6.OUT", "J7.IN", "9 V 어댑터 → 서보 YwRobot DC 잭"),
        ("D2", None, "dc", "J9.OUT", "J10.IN", "9 V 어댑터 → 레이저 YwRobot DC 잭"),
    ],
)

MOVER = dict(
    side="mover", header="pi",
    boards={"P3": dict(rows=63, at=(22.0, 36.0), title="P3 풀사이즈 브레드보드 (830 구멍)",
                       rails={"T+": "P3.T5V", "T-": "P3.TGND", "B-": "P3.B-", "B+": "P3.B+"})},
    yw={"P5": dict(board="P3", label="서보", setting={"T": "5 V", "B": "OFF"}, src="표적기 YwRobot",
                   pins={"T+": "P5.P", "T-": "P5.N", "B+": "P5.B+", "B-": "P5.B-"}, dc="P5.IN",
                   button="전원 버튼 = 표적기\n서보 차단 (비상 정지)")},
    tboard=dict(pid="P2", board="P3", top_row=63, rotated=False),
    parts=[("P10", "res", {"a": "P3:h40", "b": "P3:h36"})],
    wires=[
        ("W1", "green", "mm", "P3:j58", "P3:j40", "T형 11 번 GPIO17 → LED 저항"),
        ("W2", "red", "screw", "P3:T+15", "P6.TV+", "서보 5 V → PCA9685 단자대 V+"),
        ("W3", "black", "screw", "P3:T-16", "P6.TGND", "GND → PCA9685 단자대 GND"),
        ("W4", "orange", "fm", "P3:j63", "P6.VCC", "T형 1 번 3.3 V → PCA9685 VCC (로직)"),
        ("W5", "blue", "fm", "P3:j62", "P6.SDA", "T형 3 번 SDA (I2C 버스 1)"),
        ("W6", "yellow", "fm", "P3:j61", "P6.SCL", "T형 5 번 SCL (I2C 버스 1)"),
        ("W7", "black", "fm", "P3:a61", "P6.GND", "T형 6 번 GND → PCA9685 GND (공통 GND)"),
        ("W8", "white", "fm", "P3:j36", "P9.A", "저항 → LED 긴 다리 (+)"),
        ("W9", "black", "fm", "P3:j59", "P9.K", "LED 짧은 다리 (−) → T형 9 번 GND"),
        ("S1", None, "servo", "P7", "P6.c0", "MG90S 어깨 → ch0"),
        ("S2", None, "servo", "P8", "P6.c1", "MG90S 팔꿈치 → ch1"),
        ("D1", None, "dc", "P4.OUT", "P5.IN", "9 V 어댑터 → 표적기 YwRobot DC 잭"),
    ],
)
LAYOUTS = {"jetson": JETSON, "mover": MOVER}


def rail_holes(n_rows):
    start, groups = (3, 10) if n_rows == 63 else (2, 5)
    return [start + 6 * g + i for g in range(groups) for i in range(5)]


class Board:
    def __init__(self, bid, n_rows, x0, y0, rails):
        self.bid, self.n, self.x0, self.y0, self.rails = bid, n_rows, x0, y0, rails
        self.rail_x = rail_holes(n_rows)

    @staticmethod
    def parse(hole):
        if hole[:2] in RAIL_Y:
            return "rail", hole[:2], int(hole[2:])
        return "term", hole[0], int(hole[1:])

    def valid(self, hole):
        kind, a, r = self.parse(hole)
        return (r in self.rail_x) if kind == "rail" else (a in COLS and 1 <= r <= self.n)

    def xy(self, hole):
        assert self.valid(hole), f"{self.bid}:{hole} is not a hole"
        kind, a, r = self.parse(hole)
        return self.x0 + r, self.y0 + (RAIL_Y[a] if kind == "rail" else COL_Y[a])

    def node(self, hole):
        kind, a, r = self.parse(hole)
        return self.rails[a] if kind == "rail" else f"{self.bid}:{r}{'L' if a in 'abcde' else 'R'}"


def boards_of(layout):
    return {bid: Board(bid, d["rows"], *d["at"], d["rails"]) for bid, d in layout["boards"].items()}


def header_table(kind):
    return jc.HEADER if kind == "jetson" else cf.PI_HEADER


def tboard_pins(tb):
    """T-board position k (1..40) -> (hole, terminal, header pin). Pin 1 nearest the bar; odd pins on f-j."""
    out = {}
    for k in range(1, 41):
        row = tb["top_row"] - (k - 1) // 2
        pin = 41 - k if tb.get("rotated") else k        # a ribbon turned 180 deg brings header pin 41-k here
        out[k] = (f"{tb['board']}:{'h' if k % 2 else 'c'}{row}", f"{tb['pid']}.p{pin}", pin)
    return out


def tboard_silk(k):
    """Silk printed beside T-board position k (BCM style, assumption; products vary: GPIO6 / #6 / G6)."""
    special = {3: "SDA", 5: "SCL", 8: "TXD", 10: "RXD", 19: "MOSI", 21: "MISO", 23: "SCLK", 24: "CE0",
               26: "CE1", 27: "ID_SD", 28: "ID_SC"}
    name, kind = cf.PI_HEADER[k]
    if kind in ("3v3", "5v", "gnd"):
        return {"3v3": "3V3", "5v": "5V", "gnd": "GND"}[kind]
    return special.get(k, name.split(" ")[0])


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

    flip = {"T+": "T-", "T-": "T+", "B+": "B-", "B-": "B+"}
    for yid, y in layout["yw"].items():
        b = boards[y["board"]]
        for line, term in y["pins"].items():                        # line = the pin's role on the module
            into = flip[line] if y.get("flip") else line             # flip = module plugged in reversed
            for x in YW_PIN_X[b.n]:
                place(f"{b.bid}:{into}{x}", f"{yid} {line} 핀", term)
            if line[1] == "+" and y["setting"][line[0]] != "OFF":
                sources[term] = f"{y['src']} {y['setting'][line[0]]}"
        uf.union(y["pins"]["T-"], y["pins"]["B-"])                  # one module ground for both sides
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
    tb_rows = (tb["top_row"] - 19, tb["top_row"])
    yw_boards = {y["board"]: yid for yid, y in layout["yw"].items()}
    for loc, what in occ.items():
        bid, hole = loc.split(":")
        kind, a, r = Board.parse(hole)
        if bid in yw_boards and r <= YW_COVER:
            assert what.startswith(yw_boards[bid]), f"{loc} ({what}) is under the YwRobot body"
        if kind == "rail" and boards[bid].n == 63:
            assert r <= RAIL_HALF, f"{loc} ({what}): rail hole past row {RAIL_HALF} (split-rail boards)"
        if bid == tb["board"] and kind == "term" and tb_rows[0] <= r <= tb_rows[1]:
            assert a not in "defg", f"{loc} ({what}) is under the T-board body"
    used_terms = set(ref)
    for k, (loc, term, pin) in tboard_pins(tb).items():
        if term in used_terms:
            continue
        bid, hole = loc.split(":")
        strip = boards[bid].node(hole)
        others = [w for l, w in occ.items() if l != loc and boards[l.split(":")[0]].node(l.split(":")[1]) == strip]
        assert not others, f"T-board pin {k} (unused) shares its strip with {others}"
    for pid, kind, legs in layout["parts"]:
        pts = {t: boards[l.split(":")[0]].xy(l.split(":")[1]) for t, l in legs.items()}
        if kind == "res":
            span = math.dist(pts["a"], pts["b"])
            assert SPAN_RES[0] <= span <= SPAN_RES[1], f"{pid}: lead span {span:.1f} pitch outside {SPAN_RES}"
        if kind == "to92":
            (xe, ye), (xb, yb), (xc, yc) = pts["E"], pts["B"], pts["C"]
            assert ye == yb == yc and abs(xb - xe) == 1 and abs(xc - xb) == 1 and (xc - xb) == (xb - xe), \
                f"{pid}: TO-92 legs must sit in three neighbouring rows of one column"
    return dict(terms=len(ref), pairs=n_pairs, holes=len(occ), nets=len({uf.find(t) for t in ref}))


def check_bands(bands=None):
    bands = BANDS if bands is None else bands
    for pid, value in RES_VALUE.items():
        got, tol = rb.decode(list(bands[value]))
        assert abs(got - value) < 1e-9 and tol == 5, f"{pid}: bands {bands[value]} read {got:g} Ohm, need {value:g}"
    return len(RES_VALUE)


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
        legs = lay["parts"][5][2]
        legs["E"], legs["C"] = legs["C"], legs["E"]

    controls = [
        ("R5a lead one row off (h24 -> h25)", mut("jetson", lambda L: leg(L, "R5a", "b", "J5:h25"))),
        ("Q1 turned around (E and C swapped)", mut("jetson", swap_q1)),
        ("arm-side YwRobot top jumper on 5 V", mut("jetson", lambda L: L["yw"]["J10"]["setting"].update(T="5 V"))),
        ("ribbon turned 180 deg", mut("jetson", lambda L: L["tboard"].update(rotated=True))),
        ("laser YwRobot plugged in reversed", mut("jetson", lambda L: L["yw"]["J10"].update(flip=True))),
        ("pin-30 ground wire one row off (a49 -> a50)", mut("jetson", lambda L: wire_end(L, "W7", 0, "J5:a50"))),
        ("two leads in one hole (R2 into a26)", mut("jetson", lambda L: leg(L, "R2", "b", "J5:a26"))),
        ("wire under the YwRobot (W1 from j7)", mut("jetson", lambda L: wire_end(L, "W1", 0, "J5:j7"))),
        # same nets, placement rule only
        ("W2 rail end under the YwRobot (T+16 -> T+7)", mut("jetson", lambda L: wire_end(L, "W2", 1, "J5:T+7"))),
        ("W6 end under the T-board body (j48 -> f48)", mut("jetson", lambda L: wire_end(L, "W6", 0, "J5:f48"))),
        ("W7 rail end past row 31 (B-31 -> B-33)", mut("jetson", lambda L: wire_end(L, "W7", 1, "J5:B-33"))),
        ("sync LED reversed", mut("mover", lambda L: (wire_end(L, "W8", 1, "P9.K"), wire_end(L, "W9", 1, "P9.A")))),
        ("mover YwRobot spare side on 5 V", mut("mover", lambda L: L["yw"]["P5"]["setting"].update(B="5 V"))),
        ("1 kOhm band entry holds 39 kOhm colours", lambda: check_bands({**BANDS, 1e3: BANDS[39e3]})),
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


# ---------------- drawing primitives ----------------
INK, GRAY = "#222222", "#6b6b6b"
POS, DRAWN = {}, set()


def reg(name, p):
    POS[name] = p


def T(ax, x, y, s, fs=7.0, color=INK, z=12, **kw):
    kw.setdefault("va", "center")
    kw.setdefault("ha", "left")
    return ax.text(x, y, s, fontsize=fs, color=color, zorder=z, **kw)


def tag_box(ax, x, y, s, fc, fs=6.6, z=13):
    dark = fc not in (WIRE_COL["white"][0], WIRE_COL["yellow"][0], WIRE_COL["orange"][0])
    ax.text(x, y, s, fontsize=fs, fontweight="bold", color="white" if dark else INK, ha="center", va="center",
            zorder=z, bbox=dict(boxstyle="round,pad=0.18", fc=fc, ec="#111111", lw=0.7))


def darker(hexc, f=0.55):
    r, g, b = (int(hexc[i:i + 2], 16) for i in (1, 3, 5))
    return "#%02x%02x%02x" % (int(r * f), int(g * f), int(b * f))


def curve(p0, p1, bulge=None, via=None):
    if via:
        pts = [p0, *via, p1]
        for _ in range(3):                                   # Chaikin corner rounding
            new = [pts[0]]
            for a, b in zip(pts[:-1], pts[1:]):
                new += [(0.75 * a[0] + 0.25 * b[0], 0.75 * a[1] + 0.25 * b[1]),
                        (0.25 * a[0] + 0.75 * b[0], 0.25 * a[1] + 0.75 * b[1])]
            new.append(pts[-1])
            pts = new
        return pts
    (x0, y0), (x1, y1) = p0, p1
    L = math.hypot(x1 - x0, y1 - y0) or 1.0
    k = min(0.14 * L, 4.0) if bulge is None else bulge
    cx, cy = (x0 + x1) / 2 - (y1 - y0) / L * k, (y0 + y1) / 2 + (x1 - x0) / L * k
    t = np.linspace(0, 1, 50)
    return list(zip((1 - t) ** 2 * x0 + 2 * (1 - t) * t * cx + t ** 2 * x1,
                    (1 - t) ** 2 * y0 + 2 * (1 - t) * t * cy + t ** 2 * y1))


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
        L = sum(math.dist(a, b) for a, b in zip(pts[:-1], pts[1:]))
        fracs = tags_at if tags_at is not None else ((0.5,) if L < 7 else (0.2, 0.8))
        for f in fracs:
            tag_box(ax, *point_at(pts, f), tag, fc)


def gold_pin(ax, p, s=0.42, z=6, fc="#d4af37"):
    ax.add_patch(Rectangle((p[0] - s / 2, p[1] - s / 2), s, s, fc=fc, ec="#6b5a1e", lw=0.7, zorder=z))


def draw_board(ax, b, title, tints, title_x=9.5):
    x0, y0, n = b.x0, b.y0, b.n
    ax.add_patch(FancyBboxPatch((x0 - 0.9, y0 - 4.6), n + 1.8, 20.2, boxstyle="round,pad=0,rounding_size=0.6",
                                fc="#f4f2ea", ec="#b3ad9c", lw=1.4, zorder=1))
    ax.add_patch(Rectangle((x0 - 0.6, y0 + 5.0), n + 1.2, 1.0, fc="#dfdacb", ec="none", zorder=1.1))
    for yy in (y0 - 1.75, y0 + 12.75):
        ax.plot([x0 - 0.6, x0 + n + 0.6], [yy, yy], color="#d2ccbc", lw=0.8, zorder=1.1)
    for key, dy, col in (("T+", 0.55, "#d62828"), ("T-", -0.55, "#1f5fd6"), ("B+", -0.55, "#d62828"),
                         ("B-", 0.55, "#1f5fd6")):
        yy = y0 + RAIL_Y[key] + dy
        ax.plot([x0 + 1.4, x0 + n - 0.4], [yy, yy], color=col, lw=1.3, zorder=1.2)
        for xx in (x0 + 0.5, x0 + n + 0.2):
            T(ax, xx, y0 + RAIL_Y[key], "+" if key[1] == "+" else "−", fs=8, color=col, z=1.3, ha="center",
              fontweight="bold")
    for node, col in tints.items():
        if ":" in node:
            r, half = int(node.split(":")[1][:-1]), node[-1]
            ax.add_patch(Rectangle((x0 + r - 0.48, y0 + (0 if half == "L" else 7) - 0.5), 0.96, 5.0, fc=col,
                                   alpha=0.30, ec="none", zorder=1.2))
        else:
            key = [k for k, v in b.rails.items() if v == node][0]
            ax.add_patch(Rectangle((x0 + 1.4, y0 + RAIL_Y[key] - 0.45), n - 1.8, 0.9, fc=col, alpha=0.22,
                                   ec="none", zorder=1.2))
    holes = [Rectangle((x0 + r - 0.19, y0 + COL_Y[c] - 0.19), 0.38, 0.38) for r in range(1, n + 1) for c in COLS]
    holes += [Rectangle((x0 + r - 0.19, y0 + RAIL_Y[k] - 0.19), 0.38, 0.38) for k in RAIL_Y for r in b.rail_x]
    ax.add_collection(PatchCollection(holes, fc="#4f4b44", ec="none", zorder=1.4))
    for r in range(1, n + 1):
        bold = r == 1 or r % 5 == 0
        for yy in (y0 - 1.2, y0 + 12.2):
            T(ax, x0 + r, yy, str(r), fs=5.6 if bold else 4.9, color="#222222" if bold else "#8a8577", z=1.5,
              ha="center", fontweight="bold" if bold else "normal")
    for c in COLS:
        for xx in (x0 - 0.5, x0 + n + 0.5):
            T(ax, xx, y0 + COL_Y[c], c, fs=5.8, color="#555555", z=1.5, ha="center", fontweight="bold")
    T(ax, x0 + title_x, y0 + 17.3, title, fs=9.5, fontweight="bold")
    DRAWN.add(b.bid)


def draw_res(ax, pid, p0, p1, label, lpos, ha="left", z=6):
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
    bands = BANDS[RES_VALUE[pid]]
    for frac, colname in zip((-0.32, -0.16, 0.0, 0.33), bands):
        s = frac * body
        ax.add_patch(Polygon([q(s - 0.1, -w), q(s + 0.1, -w), q(s + 0.1, w), q(s - 0.1, w)], closed=True,
                             fc=rb.HEX[colname], ec="#444444", lw=0.3, zorder=z + 0.3))
    if label:
        T(ax, *lpos, label, fs=6.4, ha=ha, fontweight="bold", z=12,
          bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="#999999", lw=0.5, alpha=0.92))
    DRAWN.add(pid)


def band_ko(value):
    return " ".join(rb.KO[c][0] if c != "black" else "검" for c in BANDS[value])


def draw_to92(ax, pid, legs, label, lpos):
    xs = [legs[k][0] for k in "EBC"]
    y = legs["E"][1]
    xm = sum(xs) / 3
    th = np.linspace(0, np.pi, 40)
    dome = [(xm + 1.45 * math.cos(t), y - 0.5 + 1.35 * math.sin(t)) for t in th]
    ax.add_patch(Polygon([(xm + 1.45, y - 0.5), *dome, (xm - 1.45, y - 0.5)], closed=True, fc="#1b1b1b",
                         ec="#000000", lw=0.8, zorder=6))
    ax.plot([xm - 1.45, xm + 1.45], [y - 0.5, y - 0.5], color="#bdbdbd", lw=1.6, zorder=6.1)
    for k, x in zip("EBC", xs):
        ax.add_patch(Circle((x, y), 0.14, fc="#c8c8c8", ec="#666666", lw=0.5, zorder=6.2))
        T(ax, x, y + 0.45, k, fs=6.6, color="white", ha="center", fontweight="bold", z=6.3)
    T(ax, *lpos, label, fs=6.4, fontweight="bold", z=12,
      bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="#999999", lw=0.5, alpha=0.92))
    DRAWN.add(pid)


def draw_yw(ax, yid, y, b):
    x0, y0 = b.x0, b.y0
    left, right = x0 - 6.6, x0 + YW_COVER + 0.6
    ax.add_patch(FancyBboxPatch((left, y0 - 5.3), right - left, 21.6, boxstyle="round,pad=0,rounding_size=0.5",
                                fc="#2f3e4e", ec="#111111", lw=1.4, zorder=4))
    ax.add_patch(Rectangle((left - 0.6, y0 + 3.6), 4.6, 3.6, fc="#111111", ec="#000000", zorder=4.2))
    T(ax, left + 1.7, y0 + 5.4, "DC\n잭", fs=5.6, color="white", ha="center", z=4.3)
    reg(y["dc"], (left - 0.6, y0 + 5.4))
    ax.add_patch(Rectangle((left - 0.4, y0 + 8.4), 4.0, 2.6, fc="#c9c9c9", ec="#777777", zorder=4.2))
    T(ax, left + 1.6, y0 + 9.7, "USB", fs=5.4, ha="center", z=4.3)
    bx, by = x0 - 0.8, y0 + 1.2
    ax.add_patch(Rectangle((bx - 1.2, by - 1.2), 2.4, 2.4, fc="#dddddd", ec="#555555", zorder=4.2))
    ax.add_patch(Circle((bx, by), 0.75, fc="#e63946", ec="#7a1d24", lw=1.0, zorder=4.3))
    T(ax, bx, by - 1.75, y["button"], fs=5.8, color="#ffd6d6", ha="center", va="top", z=4.4, fontweight="bold")
    for side, jy in (("T", y0 + 11.3), ("B", y0 - 0.5)):
        for i in range(3):
            gold_pin(ax, (x0 + 2.2 + i * 0.9, jy), s=0.36, z=4.3)
        setting = y["setting"][side]
        col = {"3.3 V": "#f08c00", "5 V": "#d62828", "OFF": "#9e9e9e"}[setting]
        cap_x = {"OFF": x0 + 3.1, "3.3 V": x0 + 2.65, "5 V": x0 + 3.55}[setting]
        ax.add_patch(Rectangle((cap_x - 0.75, jy - 0.35), 1.5, 0.7, fc=col, ec="#111111", lw=0.8, zorder=4.4))
        T(ax, x0 + 3.1, jy + (0.95 if side == "T" else -0.95), f"점퍼 {setting}", fs=6.2, color="white",
          ha="center", fontweight="bold", z=4.5)
    T(ax, left + 0.3, y0 + 14.9, f"{yid} YwRobot", fs=7.2, color="white", fontweight="bold", z=4.5)
    T(ax, left + 0.3, y0 + 13.6, f"({y['label']})", fs=6.4, color="white", z=4.5)
    for line in ("T+", "T-", "B+", "B-"):
        for xh in YW_PIN_X[b.n]:
            gold_pin(ax, b.xy(f"{line}{xh}"), s=0.44, z=4.6)
    T(ax, x0 + 3.5, y0 + 6.0, "모듈 핀 = 레일\n맨 끝 구멍\n(+ 표시 = 빨간 줄)", fs=5.4, color="#ffe9a8", ha="center",
      z=4.5)
    DRAWN.add(yid)


def draw_adapter(ax, pid, x, y, target, label="9 V 1 A 어댑터"):
    ax.add_patch(FancyBboxPatch((x, y), 6.0, 3.6, boxstyle="round,pad=0,rounding_size=0.4", fc="#1e1e1e",
                                ec="#000000", zorder=4))
    T(ax, x + 3.0, y + 2.3, f"{pid}", fs=7, color="white", ha="center", fontweight="bold", z=4.2)
    T(ax, x + 3.0, y + 1.1, label, fs=5.6, color="white", ha="center", z=4.2)
    reg(f"{pid}.OUT", (x + 6.0, y + 1.8))
    tx, ty = POS[target]
    ax.plot([x + 6.0, (x + 6.0 + tx) / 2, tx - 1.2], [y + 1.8, (y + 1.8 + ty) / 2, ty], color="#111111", lw=2.6,
            zorder=4.1, solid_capstyle="round")
    ax.add_patch(Rectangle((tx - 1.6, ty - 0.45), 1.6, 0.9, fc="#444444", ec="#000000", zorder=4.3))
    DRAWN.add(pid)


def draw_tboard(ax, tb, b, used):
    """used: position k -> short note shown in a callout."""
    x0, y0, top = b.x0, b.y0, tb["top_row"]
    lo = top - 19
    ax.add_patch(Rectangle((x0 + lo - 0.6, y0 + 1.25), 20.2, 8.5, fc="#14325a", ec="#0b1c33", lw=1.2, zorder=5))
    ax.add_patch(Rectangle((x0 + top + 0.6, y0 - 6.2), 7.6, 23.4, fc="#14325a", ec="#0b1c33", lw=1.2, zorder=5))
    for k, (loc, term, pin) in tboard_pins(tb).items():
        p = b.xy(loc.split(":")[1])
        gold_pin(ax, p, s=0.46, z=5.3, fc="#ffd166" if k in used else "#b08d2a")
        s = f"{k} {tboard_silk(k)}"
        if k % 2:
            T(ax, p[0], y0 + 8.45, s, fs=5.0, color="white" if k in used else "#9fb3cc", rotation=90, ha="center",
              va="top", z=5.4, fontweight="bold" if k in used else "normal")
        else:
            T(ax, p[0], y0 + 2.55, s, fs=5.0, color="white" if k in used else "#9fb3cc", rotation=90, ha="center",
              va="bottom", z=5.4, fontweight="bold" if k in used else "normal")
    # box header on the bar: 2 x 20, pin 1 at the top end; key notch on the outer side
    hx = x0 + top + 2.4
    ax.add_patch(Rectangle((hx - 0.6, y0 - 4.9), 3.2, 20.8, fc="#2a2a2a", ec="#000000", zorder=5.2))
    ax.add_patch(Rectangle((hx + 2.3, y0 + 4.2), 0.4, 2.6, fc="#14325a", ec="none", zorder=5.3))
    for i in range(20):
        for j in range(2):
            gold_pin(ax, (hx + 0.4 + j * 1.0, y0 + 15.4 - i), s=0.3, z=5.3)
    ax.add_patch(Polygon([(hx - 1.3, y0 + 15.4), (hx - 0.75, y0 + 15.75), (hx - 0.75, y0 + 15.05)], closed=True,
                         fc="#ffd166", zorder=5.4))
    T(ax, hx - 0.3, y0 + 16.6, "▼ 1 번", fs=6.2, color="#ffd166", fontweight="bold", z=5.5)
    T(ax, x0 + lo + 9.5, y0 + 5.5, f"{tb['pid']} T형 GPIO 보드 (44~63 줄)", fs=6.6, color="white", ha="center",
      fontweight="bold", z=5.5)
    DRAWN.add(tb["pid"])
    reg(f"{tb['pid']}.RIB", (hx + 2.6, y0 + 5.5))


def draw_ribbon(ax, b, top_row, x_host, label):
    """Flat ribbon from the T-board box header to the host header (drawn flat, no twist); red stripe = pin 1."""
    x0, y0 = b.x0, b.y0
    xa = x0 + top_row + 5.3
    ylo, yhi = y0 - 4.3, y0 + 15.7
    ax.add_patch(Rectangle((xa - 0.8, ylo - 0.4), 2.0, yhi - ylo + 0.8, fc="#9a9a9a", ec="#555555", zorder=5.6))
    ax.add_patch(Polygon([(xa + 1.2, ylo), (x_host + 0.4, ylo), (x_host + 0.4, yhi), (xa + 1.2, yhi)], closed=True,
                         fc="#d9d9d9", ec="#8c8c8c", lw=0.8, zorder=5.5))
    for i in range(1, 40, 3):
        yy = ylo + (yhi - ylo) * i / 40
        ax.plot([xa + 1.2, x_host + 0.4], [yy, yy], color="#c2c2c2", lw=0.5, zorder=5.55)
    ax.plot([xa + 1.2, x_host + 0.4], [yhi - 0.3, yhi - 0.3], color="#d62828", lw=3.0, zorder=5.6)
    ax.add_patch(Rectangle((x_host + 0.4, ylo - 0.4), 3.0, yhi - ylo + 0.8, fc="#9a9a9a", ec="#555555", alpha=0.55,
                           zorder=6.6))
    T(ax, (xa + x_host) / 2, yhi + 1.0, "빨간 줄 = 1 번 핀 (양쪽 끝 모두)", fs=6.8, color="#b00000", ha="center",
      fontweight="bold", z=12)
    T(ax, (xa + x_host) / 2 + 0.6, y0 + 5.5, label, fs=6.4, ha="center", z=12, rotation=90)


def draw_board_header(ax, x, y_top, pid, title, body, w, h, fc, pin1_note):
    """Host board (Jetson / Pi) drawn with its 40-pin header vertical at its left edge, pin 1 at the top."""
    y_bot = y_top - 19
    ax.add_patch(FancyBboxPatch((x, y_top + 6.5 - h), w, h, boxstyle="round,pad=0,rounding_size=0.8",
                                fc=fc, ec="#0f3d24", lw=1.5, zorder=3))
    for i in range(20):
        for j in range(2):
            gold_pin(ax, (x + 1.6 + j * 1.0, y_top - i), s=0.34, z=6)
    T(ax, x + 3.6, y_top + 0.1, "◀ 1 번 (홀수 줄) · 2 번", fs=6.4, color="#ffd166", fontweight="bold", z=6.5)
    T(ax, x + 3.6, y_bot, "◀ 39 · 40 번", fs=6.0, color="#e8e8e8", z=6.5)
    T(ax, x + 4.0, y_top + 4.6, title, fs=8.4, color="white", fontweight="bold", z=6.5)
    T(ax, x + 4.0, y_top - 1.6, pin1_note, fs=6.4, color="#ffe9a8", va="top", z=6.5, linespacing=1.35)
    T(ax, x + 4.0, y_top - 7.8, body, fs=6.4, color="white", va="top", z=6.5, linespacing=1.45)
    DRAWN.add(pid)


def draw_pca(ax, pid, x, y, title, used_ch):
    w, h = 24.4, 10.0
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.5", fc="#1f4aa8",
                                ec="#0f2a66", lw=1.5, zorder=3))
    ax.add_patch(Rectangle((x + w / 2 - 2.0, y + 4.6), 4.0, 2.4, fc="#111111", ec="#000000", zorder=3.2))
    T(ax, x + w / 2, y + 5.8, "PCA9685", fs=5.4, color="white", ha="center", z=3.3)
    names = ["GND", "OE", "SCL", "SDA", "VCC", "V+"]
    for side, hx in (("L", x + 0.8), ("R", x + w - 0.8)):
        for i, nm in enumerate(names):
            py = y + h - 1.6 - i * 1.0
            gold_pin(ax, (hx, py), s=0.4, z=3.4)
            T(ax, hx + (0.5 if side == "L" else -0.5), py, nm, fs=5.6, color="white",
              ha="left" if side == "L" else "right", z=3.5, fontweight="bold")
            if side == "R":
                reg(f"{pid}.{nm}", (hx, py))
    tbx, tby = x + w / 2 - 1.7, y + h - 0.3
    ax.add_patch(Rectangle((tbx, tby), 3.4, 1.9, fc="#2a8f4a", ec="#145c2b", lw=1.0, zorder=3.4))
    for i, nm in enumerate(("V+", "GND")):
        cx = tbx + 0.85 + i * 1.7
        ax.add_patch(Circle((cx, tby + 0.95), 0.55, fc="#c0c0c0", ec="#555555", zorder=3.5))
        ax.plot([cx - 0.35, cx + 0.35], [tby + 0.95, tby + 0.95], color="#555555", lw=1.0, zorder=3.6)
        T(ax, cx, tby - 0.6, nm, fs=6.0, ha="center", color="white", fontweight="bold", z=3.6)
        reg(f"{pid}.T{nm}", (cx, tby + 0.95))
    T(ax, tbx - 0.4, tby + 1.0, "단자대 (서보 전원 · 나사)", fs=6.0, ha="right", color="#145c2b", z=3.6,
      fontweight="bold")
    for ch in range(16):
        cx = x + 3.2 + ch * 1.0 + (ch // 4) * 0.9
        for ry, nm, col in ((2.4, "P", "#f2c12e"), (1.4, "V", "#d62828"), (0.4, "G", "#262626")):
            ax.add_patch(Rectangle((cx - 0.3, y + ry - 0.3), 0.6, 0.6, fc=col, alpha=0.45, ec="none", zorder=3.35))
            gold_pin(ax, (cx, y + ry), s=0.32, z=3.4)
            reg(f"{pid}.c{ch}{nm}", (cx, y + ry))
        T(ax, cx, y + 3.15, str(ch), fs=5.0, color="#ffd166" if ch in used_ch else "white", ha="center", z=3.5,
          fontweight="bold" if ch in used_ch else "normal")
    reg(f"{pid}.c15", POS[f"{pid}.c15P"])
    for ry, nm in ((2.4, "PWM"), (1.4, "V+"), (0.4, "GND")):     # right of ch15: servo cables cover the left end
        T(ax, x + 21.6, y + ry, nm, fs=5.0, color="white", ha="left", z=3.5)
    T(ax, x + w / 2 + 2.4, y + h + 2.4, title, fs=8.0, fontweight="bold", z=6)
    T(ax, x + w + 0.4, y - 0.9, "갈색 GND = 보드 가장자리 줄", fs=5.8, color="#7a4b2a", ha="right", va="top", z=6,
      fontweight="bold")
    DRAWN.add(pid)


def draw_servo(ax, pid, x, y, title, plug, tag):
    """MG90S body at (x, y); 3-wire cable to a female plug on PCA channel `plug` (e.g. 'J11.c0')."""
    ax.add_patch(Rectangle((x - 1.2, y + 1.5), 11.4, 1.6, fc="#3c74d9", ec="#173b80", lw=0.8, zorder=3))
    ax.add_patch(Rectangle((x, y), 9.0, 4.6, fc="#3c74d9", ec="#173b80", lw=1.0, zorder=3.1))
    ax.add_patch(Circle((x + 2.3, y + 2.3), 1.2, fc="#e8e8e8", ec="#777777", zorder=3.2))
    ax.add_patch(Rectangle((x + 2.0, y + 0.6), 0.6, 3.4, fc="white", ec="#999999", zorder=3.3))
    T(ax, x + 6.0, y + 3.0, f"{pid} MG90S", fs=6.4, color="white", ha="center", fontweight="bold", z=3.4)
    T(ax, x + 6.0, y + 1.6, title, fs=5.8, color="white", ha="center", z=3.4)
    px, pyg = POS[f"{plug}G"]
    ax.add_patch(Rectangle((px - 0.45, pyg - 0.55), 0.9, 2.9, fc="#151515", ec="#000000", lw=0.6, zorder=8))
    for nm, col in (("P", "#f08c00"), ("V", "#d62828"), ("G", "#7a4b2a")):      # wire colour seen on the plug
        ppx, ppy = POS[f"{plug}{nm}"]
        ax.add_patch(Rectangle((ppx - 0.32, ppy - 0.15), 0.64, 0.3, fc=col, ec="none", zorder=8.2))
    for dx, col in ((-0.28, "#7a4b2a"), (0.0, "#d62828"), (0.28, "#f08c00")):
        pts = curve((px + dx, pyg - 0.55), (x + 9.0, y + 2.3 + dx * 1.6), bulge=-2.0)
        ax.plot(*zip(*pts), color=col, lw=1.7, zorder=7.8, solid_capstyle="round")
    tag_box(ax, px, pyg - 1.4, tag, "#444444", fs=6.0)
    DRAWN.add(pid)


def draw_laser(ax, pid, x, y):
    ax.add_patch(FancyBboxPatch((x, y), 7.0, 2.4, boxstyle="round,pad=0,rounding_size=0.5", fc="#c9a227",
                                ec="#7a6214", lw=1.0, zorder=4))
    ax.add_patch(Circle((x + 7.0, y + 1.2), 0.5, fc="#ff3b3b", ec="#7a1d24", zorder=4.1))
    T(ax, x + 3.5, y + 1.2, f"{pid} 레이저", fs=6.6, ha="center", fontweight="bold", z=4.2)
    T(ax, x - 0.3, y - 0.6, "팬틸트 위 · 2 선 · 5 V · ≤ 40 mA (가정, 라벨 확인 전)\n"
      "첫 시험은 레이저 대신 LED (§8) — 이 그림은 최종 배선", fs=5.8, va="top", z=4.2, color=GRAY)
    reg(f"{pid}.+", (x + 1.4, y + 2.4))
    reg(f"{pid}.-", (x + 2.6, y + 2.4))
    DRAWN.add(pid)


def draw_led(ax, pid, x, y):
    """5 mm red LED, legs down: long leg (+, anode) left, short leg (-, cathode) right."""
    ax.add_patch(Circle((x, y + 1.6), 1.0, fc="#ff4d4d", ec="#8b1a1a", lw=1.0, zorder=4))
    ax.add_patch(Rectangle((x - 1.2, y + 0.4), 2.4, 0.45, fc="#ff4d4d", ec="#8b1a1a", lw=0.8, zorder=4))
    ax.plot([x - 0.5, x - 0.5], [y + 0.4, y - 2.8], color="#a2a2a2", lw=1.8, zorder=3.9)
    ax.plot([x + 0.5, x + 0.5], [y + 0.4, y - 1.8], color="#a2a2a2", lw=1.8, zorder=3.9)
    T(ax, x - 1.0, y - 2.8, "긴 다리 +", fs=6.0, ha="right", color="#b00000", fontweight="bold")
    T(ax, x + 1.0, y - 1.8, "짧은 다리 −", fs=6.0, color=INK, fontweight="bold")
    reg(f"{pid}.A", (x - 0.5, y - 2.8))
    reg(f"{pid}.K", (x + 0.5, y - 1.8))
    DRAWN.add(pid)


def draw_inset(ax, x, y):
    """How a breadboard connects: one strip of five, the centre gap, a rail line."""
    ax.add_patch(FancyBboxPatch((x - 1.0, y - 13.5), 33.0, 17.5, boxstyle="round,pad=0,rounding_size=0.6",
                                fc="#fbfaf5", ec="#aaaaaa", lw=1.0, zorder=1))
    T(ax, x, y + 2.8, "빵판 읽는 법", fs=9.5, fontweight="bold")
    bx, by = x + 1.0, y - 11.5
    for r in range(8):
        for c in range(10):
            yy = by + (c if c < 5 else c + 2) * 0.9
            ax.add_patch(Rectangle((bx + r * 0.9 - 0.15, yy - 0.15), 0.3, 0.3, fc="#4f4b44", zorder=2))
    for r in range(8):
        ax.add_patch(Rectangle((bx + r * 0.9 - 0.15, by + 12.3 * 0.9 - 0.15), 0.3, 0.3, fc="#4f4b44", zorder=2))
    ax.add_patch(Rectangle((bx + 2 * 0.9 - 0.4, by - 0.4), 0.8, 4 * 0.9 + 0.8, fc="#2b9348", alpha=0.35, zorder=1.5))
    ax.add_patch(Rectangle((bx + 2 * 0.9 - 0.4, by + 7 * 0.9 - 0.4), 0.8, 4 * 0.9 + 0.8, fc="#f08c00", alpha=0.35,
                           zorder=1.5))
    ax.add_patch(Rectangle((bx - 0.4, by + 12.3 * 0.9 - 0.35), 7 * 0.9 + 0.8, 0.7, fc="#d62828", alpha=0.3, zorder=1.5))
    T(ax, bx + 8.2, by + 1.8, "같은 번호 줄의 a~e 다섯 구멍 = 한 덩어리 (초록)", fs=6.6)
    T(ax, bx + 8.2, by + 7.6, "f~j 다섯 구멍도 따로 한 덩어리 (주황)\n가운데 홈을 건너서는 안 이어짐", fs=6.6,
      linespacing=1.4)
    T(ax, bx + 8.2, by + 11.1, "레일 한 줄 = 가로로 길게 한 덩어리 (빨강)", fs=6.6)
    T(ax, x, y - 12.6, "구멍 이름 = 열 글자 + 줄 번호 (예: j20 = 20 번 줄 j 열). 레일 구멍 「위+16」 = 위쪽 + 레일의 16 번 줄 옆",
      fs=6.0, color=GRAY)


def table(ax, x, y, title, header, rows, colx, fs=6.8, dy=1.42, col_colours=None, width=78.0):
    T(ax, x, y, title, fs=9.5, fontweight="bold")
    yy = y - 1.5
    for cx, h in zip(colx, header):
        T(ax, x + cx, yy, h, fs=fs, fontweight="bold", color="#333333")
    ax.plot([x, x + width], [yy - 0.7, yy - 0.7], color="#999999", lw=0.8)
    for i, row in enumerate(rows):
        yy -= dy
        if i % 2 == 0:
            ax.add_patch(Rectangle((x - 0.3, yy - dy / 2), width + 0.3, dy, fc="#f3f3f3", ec="none", zorder=0.5))
        for j, (cx, cell) in enumerate(zip(colx, row)):
            kw = {}
            if col_colours and j == 1 and row[-1] in col_colours:
                kw["color"] = col_colours[row[-1]]
            T(ax, x + cx, yy, cell, fs=fs, **kw)
    return yy


def text_block(ax, x, y, title, lines, fs=7.0, dy=1.32, width=None):
    T(ax, x, y, title, fs=9.5, fontweight="bold")
    yy = y - 1.6
    for ln in lines:
        T(ax, x, yy, ln, fs=fs, va="top", linespacing=1.3)
        yy -= dy * (ln.count("\n") + 1)
    return yy


def loc_ko(loc, layout):
    if ":" in loc:
        bid, hole = loc.split(":")
        kind, a, r = Board.parse(hole)
        if kind == "rail":
            net = layout["boards"][bid]["rails"][a].split(".")[1]
            name = {"T3V3": "3.3V_ARM", "TGND": "GND", "BGND": "GND", "B5V": "5V_L", "SGND": "GND", "S5V": "서보 5 V",
                    "T5V": "서보 5 V"}.get(net, net)
            return f"{bid} {'위' if a[0] == 'T' else '아래'}{a[1].replace('-', '−')} 레일 {r} ({name})"
        return f"{bid} {hole}"
    pid, t = loc.split(".", 1)
    names = {"VCC": "VCC 핀", "SDA": "SDA 핀", "SCL": "SCL 핀", "GND": "GND 핀", "c15": "ch15 PWM 핀 (맨 위 줄)",
             "TV+": "단자대 V+", "TGND": "단자대 GND", "+": "빨간 선", "-": "검정 선", "A": "긴 다리 (+)",
             "K": "짧은 다리 (−)", "OUT": "출력", "IN": "DC 잭"}
    return f"{pid} {names.get(t, t)}"


def wire_rows(layout, boards):
    rows = []
    for tag, col, kind, a, b, role in layout["wires"]:
        if kind == "servo":
            rows.append((tag, "갈 · 빨 · 주", KIND_KO[kind], f"{a} 서보 선", f"{b.split('.')[0]} ch{b.split('.c')[1]} 3 핀",
                         "—", role + " (갈색 = 가장자리 GND 줄)"))
            continue
        if kind == "dc":
            rows.append((tag, "—", KIND_KO[kind], loc_ko(a, layout), loc_ko(b, layout), "—", role))
            continue
        if ":" in a and ":" in b:
            pa, pb = (boards[l.split(":")[0]].xy(l.split(":")[1]) for l in (a, b))
            length = f"약 {math.dist(pa, pb) * MM / 10 + 1.0:.0f} cm"
        else:
            length = "놓는 곳에 따라"
        rows.append((tag, WIRE_COL[col][1], KIND_KO[kind], loc_ko(a, layout), loc_ko(b, layout), length, role))
    return rows


def tints_for(layout, uf, boards, palette):
    """Strip / rail node -> tint colour, by which reference terminal shares its net."""
    out = {}
    roots = [(uf.find(t), c) for t, c in palette]
    tb = layout["tboard"]
    nodes = set()
    for loc in build(layout)[3]:
        bid, hole = loc.split(":")
        nodes.add(boards[bid].node(hole))
    for node in nodes:
        if not node.startswith(tuple(f"{bid}:" for bid in boards)) and node not in \
                {v for b in boards.values() for v in b.rails.values()}:
            continue
        r = uf.find(node)
        for root, c in roots:
            if r == root:
                out[node] = c
                break
        else:
            if ":" in node:
                out[node] = "#b9c3d1"
    used_rails = {boards[l.split(":")[0]].node(l.split(":")[1]) for l in build(layout)[3] if
                  Board.parse(l.split(":")[1])[0] == "rail"}
    return {k: v for k, v in out.items() if ":" in k or k in used_rails}


def frame(x_max, y_min, y_max, unit_in=0.2):
    fig = plt.figure(figsize=(x_max * unit_in, (y_max - y_min) * unit_in))
    ax = fig.add_axes([0.004, 0.004, 0.992, 0.992])
    ax.set_xlim(0, x_max)
    ax.set_ylim(y_min, y_max)
    ax.set_aspect("equal")
    ax.axis("off")
    return fig, ax


def place_wires(ax, layout, boards, routes):
    for tag, col, kind, a, b, role in layout["wires"]:
        if kind in ("servo", "dc"):
            continue
        pa = boards[a.split(":")[0]].xy(a.split(":")[1]) if ":" in a else POS[a]
        pb = boards[b.split(":")[0]].xy(b.split(":")[1]) if ":" in b else POS[b]
        r = routes.get(tag, {})
        pts = curve(pa, pb, bulge=r.get("bulge"), via=r.get("via"))
        ends = ("pin" if ":" in a else ("none" if kind == "lead" else "female"),
                "pin" if ":" in b else ("pin" if kind == "screw" else "female"))
        draw_wire(ax, pts, col, tag, ends=ends, lw=r.get("lw", 4.0), tags_at=r.get("tags"))


def check_drawn(side):
    ids = [pid for pid, (f, _, _) in cf.PARTS.items() if f == side]
    missing = [pid for pid in ids if pid not in DRAWN]
    assert not missing, f"{side}: parts not drawn: {missing}"
    return len(ids)


# ---------------- figures ----------------
def heading(ax, y, title, sub):
    ax.text(1, y, title, fontsize=15, fontweight="bold", va="center")
    ax.text(1, y - 2.0, sub, fontsize=8.2, color="#333333", va="center")


def rail_notes(ax, b, top, bottom, top_x=10.0):
    T(ax, b.x0 + top_x, b.y0 + 16.05, top, fs=6.4, color="#7a3e00", fontweight="bold", z=12)
    T(ax, b.x0 + 10.0, b.y0 - 5.25, bottom, fs=6.4, color="#7a3e00", fontweight="bold", z=12)


def legs_xy(lay, boards):
    return {pid: {t: boards[l.split(":")[0]].xy(l.split(":")[1]) for t, l in legs.items()}
            for pid, _, legs in lay["parts"]}


T_ROUTES = {   # T-board -> PCA9685 right header: up from the strip, then left (same on both sides)
    "VCC": [(85.0, 57.5), (72.0, 65.4)], "SDA": [(84.0, 56.5), (72.8, 66.4)], "SCL": [(83.0, 55.5), (73.6, 67.4)],
    # GND leaves a61 and crosses the T-board in the gap between the row-60 and row-61 silk labels
    "GND": [(82.5, 36.9), (82.5, 46.4), (81.6, 57.0), (74.4, 69.4)]}


def draw_jetson(stats):
    lay = JETSON
    boards = boards_of(lay)
    uf = build(lay)[0]
    fig, ax = frame(152, -41, 104.5)
    POS.clear()
    DRAWN.clear()
    heading(ax, 102.8, "젯슨 쪽 빵판 조립도 — circuit_full_jetson.png 와 같은 회로를 구멍 단위로 (부품 = docs/parts-list.md)",
            f"넷리스트 대조: circuit_full.py 의 단자 {stats['terms']} 개 · 단자 쌍 {stats['pairs']} 개 모두 「같은 넷인가」 가 "
            f"같음 · 꽂는 구멍 {stats['holes']} 개 · 레일은 1~31 줄 쪽만 씀 (레일이 가운데서 끊긴 빵판도 그대로 됨)")
    palette = [("J5.T3V3", "#f08c00"), ("J5.TGND", "#555555"), ("J4.p31", "#2b9348"), ("R5a.b", "#95d5b2"),
               ("Q1.B", "#c77dff"), ("Q1.C", "#7b2cbf"), ("R1.b", "#9d4edd"), ("J5.B5V", "#d62828"),
               ("J11.VCC", "#f08c00"), ("J11.SDA", "#1f5fd6"), ("J11.SCL", "#f2c12e"), ("J8.S5V", "#d62828"),
               ("J8.SGND", "#555555")]
    tints = tints_for(lay, uf, boards, palette)
    for bid, b in boards.items():
        draw_board(ax, b, lay["boards"][bid]["title"],
                   {k: v for k, v in tints.items() if k.startswith(f"{bid}:") or k in b.rails.values()})
    b5, b8 = boards["J5"], boards["J8"]
    x0, y0 = b5.x0, b5.y0
    P = legs_xy(lay, boards)
    draw_res(ax, "R4a", P["R4a"]["a"], P["R4a"]["b"], None, None)
    draw_res(ax, "R4b", P["R4b"]["a"], P["R4b"]["b"], "R4a·R4b 1k", (x0 + 14.0, y0 + 11.0), ha="center")
    draw_res(ax, "R3", P["R3"]["a"], P["R3"]["b"], "R3 1k", (x0 + 18.0, y0 + 7.0), ha="center")
    draw_res(ax, "R5a", P["R5a"]["a"], P["R5a"]["b"], "R5a 39k", (x0 + 22.0, y0 + 8.0), ha="center")
    draw_res(ax, "R5b", P["R5b"]["a"], P["R5b"]["b"], "R5b 30k", (x0 + 26.0, y0 + 9.0), ha="center")
    draw_res(ax, "R1", P["R1"]["a"], P["R1"]["b"], "R1 1k (홈 건넘)", (x0 + 30.6, y0 + 5.5))
    draw_res(ax, "R2", P["R2"]["a"], P["R2"]["b"], "R2 39k", (x0 + 27.5, y0 + 0.0), ha="center")
    draw_to92(ax, "Q1", P["Q1"], "Q1 평평한 면 = a 쪽", (x0 + 32.0, y0 + 3.0))
    rail_notes(ax, b5, "위 레일: + = 3.3V_ARM (J10 위 점퍼 3.3 V) · − = GND",
               "아래 레일: + = 5V_L (레이저 +, J10 아래 점퍼 5 V) · − = GND")
    rail_notes(ax, b8, "위 레일: 쓰지 않음 (J7 위 점퍼 OFF)", "아래 레일: + = 서보 5 V · − = GND")
    draw_yw(ax, "J10", lay["yw"]["J10"], b5)
    draw_yw(ax, "J7", lay["yw"]["J7"], b8)
    draw_tboard(ax, lay["tboard"], b5, {1: "", 3: "", 5: "", 6: "", 30: "", 31: ""})
    draw_ribbon(ax, b5, 63, 106.0, "J4 40 핀 리본")
    draw_board_header(ax, 106.0, y0 + 15.4, "J1", "J1 Jetson Orin Nano 개발자 키트",
                      "40 핀 헤더 ← J4 리본\nCAM0 ← J3 FFC ← J2 IMX219\n(카메라: circuit_full 그림)\n"
                      "DC 잭 ← 19 V 어댑터 (키트 동봉)\nI2C 버스 7 = 핀 3 · 5\n핀 31 = GPIO11 (T형 실크 GPIO6)",
                      30.0, 32.0, "#1d6b45",
                      "1 번 핀 = 보드에 인쇄된 「1」 · ▲ 쪽.\n그림의 보드 방향은 임의 —\n리본 빨간 줄을 그 핀에 맞춤")
    DRAWN.update({"J2", "J3"})
    draw_pca(ax, "J11", 46.0, 61.0, "J11 PCA9685 #1 (Adafruit 배치 가정) — 오른쪽 헤더에 꽂음 (왼쪽과 같은 핀)",
             {0, 1, 15})
    draw_servo(ax, "J12", 24.0, 63.6, "pan (팬틸트)", "J11.c0", "S1")
    draw_servo(ax, "J13", 24.0, 56.4, "tilt (팬틸트)", "J11.c1", "S2")
    draw_laser(ax, "J14", 40.0, 18.5)
    draw_adapter(ax, "J9", 1.0, y0 + 8.2, "J10.IN")
    draw_adapter(ax, "J6", 1.0, b8.y0 + 8.2, "J7.IN")
    place_wires(ax, lay, boards, {
        "W1": dict(tags=(0.5,)), "W2": dict(tags=(0.5,)), "W3": dict(tags=(0.5,)),
        "W4": dict(tags=(0.5,)), "W5": dict(tags=(0.5,)), "W7": dict(bulge=-2.5),
        "W6": dict(bulge=-3.0), "W8": dict(bulge=3.0, tags=(0.2, 0.62)),
        "W9": dict(via=T_ROUTES["VCC"]), "W10": dict(via=T_ROUTES["SDA"]), "W11": dict(via=T_ROUTES["SCL"]),
        "W12": dict(via=T_ROUTES["GND"], tags=(0.4, 0.8)),
        "W13": dict(bulge=1.5), "W14": dict(bulge=-1.5),
        "L+": dict(via=[(41.4, 26.0)], lw=3.0, tags=(0.55,)), "L−": dict(via=[(42.6, 27.5)], lw=3.0, tags=(0.55,)),
    })
    draw_inset(ax, 112.0, 82.0)
    rows = wire_rows(lay, boards)
    yy = table(ax, 1.0, 12.0, "점퍼선 표 (번호 순서대로 꽂음 · 수 끝 = 빵판 구멍 · 암 끝 = 모듈 핀)",
               ["번호", "색 (권장)", "종류", "시작", "끝", "길이", "역할"], rows,
               [0, 3.6, 8.6, 18.0, 38.5, 59.5, 65.0], fs=6.6, width=78.5)
    prow = [("R4a · R4b", "1 kΩ × 2", "갈 검 빨 금", "i12–i16 · h12–h16", "3.3V_ARM ↔ GND 방전 (arm OFF → 핀 31 LOW)"),
            ("R3", "1 kΩ", "갈 검 빨 금", "g16–g20", "3.3V_ARM → 핀 31 직렬"),
            ("R5a", "39 kΩ", "주 흰 주 금", "h20–h24", "핀 31 풀다운 (위 절반)"),
            ("R5b", "30 kΩ", "주 검 주 금", "i24–i28", "핀 31 풀다운 (아래 절반) → GND"),
            ("R1", "1 kΩ", "갈 검 빨 금", "d30–g30 (가운데 홈 건넘)", "ch15 → Q1 베이스"),
            ("R2", "39 kΩ", "주 흰 주 금", "b26–b30", "베이스 풀다운 → GND"),
            ("Q1", "MPS2222A", "평평한 (글자) 면 → a 쪽", "c29 E · c30 B · c31 C", "레이저 − 스위칭 (E·B·C 는 onsemi 기준)"),
            ("J4", "T형 보드", "가로대 = 63 줄 밖", "c44~c63 · h44~h63", "1 번 = h63 (실크 3V3)"),
            ("J10", "YwRobot", "위 3.3 V · 아래 5 V", "J5 1 번 줄 쪽 끝 레일", "버튼 = arm"),
            ("J7", "YwRobot", "위 OFF · 아래 5 V", "J8 1 번 줄 쪽 끝 레일", "버튼 = 젯슨 쪽 서보 차단")]
    table(ax, 1.0, yy - 2.4, "부품 자리 표 (다리 → 구멍)", ["부품", "값", "띠 · 방향", "구멍", "역할"], prow,
          [0, 7.0, 14.5, 28.5, 45.5], fs=6.6, width=78.5)
    n = wire_counts(lay)
    text_block(ax, 81.0, 12.0, "조립 순서 (어댑터 · 젯슨 전원 · 리본을 모두 뺀 상태에서)", [
        "① J10 YwRobot 점퍼를 위 3.3V · 아래 5V 로 끼우고, J5 의 1 번 줄 쪽 끝 레일에 꽂음 (모듈 「+」 핀 = 빨간 줄)",
        "② J4 T형 보드를 44~63 줄에 꽂음 — 리본 단자가 있는 가로대는 63 번 줄 밖, 실크 「3V3」 이 h63",
        "③ 부품 자리 표대로 저항 7 개 · Q1 을 꽂음 (띠 색으로 값 확인, Q1 평평한 면 = a 쪽)",
        "④ 빵판 안 점퍼 W1~W7 (레일에는 점퍼만 꽂음)",
        "⑤ J7 YwRobot 점퍼 위 OFF · 아래 5V → J8 의 1 번 줄 쪽 끝에 꽂음 → W13 · W14 를 PCA9685 단자대에 넣고 나사 조임",
        "⑥ 암-수 점퍼 W8~W12: 수 끝을 빵판 구멍에, 암 끝을 PCA9685 오른쪽 헤더 · ch15 PWM 핀에",
        "⑦ 서보 S1 (J12) → ch0, S2 (J13) → ch1 — 갈색 선이 보드 가장자리 GND 줄",
        "⑧ 레이저 L+ · L− 는 LED 로 먼저 시험한 뒤에 꽂음 (§8, handoff 9 번)",
        "⑨ 리본: 젯슨 전원이 꺼진 상태에서 빨간 줄을 젯슨 1 번 핀 쪽에 (T형 보드 쪽은 홈 방향으로만 들어감)",
        "⑩ 아래 확인 → 젯슨 19 V → i2cdetect -y 7 에 40 → 프로그램 실행 뒤에만 J10 arm 버튼",
    ], fs=6.9, dy=1.38)
    text_block(ax, 81.0, -4.4, "전원 넣기 전 확인 (하나라도 아니면 넣지 않음)", [
        "□ 리본 빨간 줄 = 젯슨 1 번 핀 · T형 「3V3」 쪽 (거꾸로면 젯슨 5 V 가 다른 핀으로 감 — 불꽃 사례)",
        "□ J10 위 점퍼 3.3 V (5 V 면 젯슨 핀 31 에 5 V) · J7 위 점퍼 OFF",
        "□ YwRobot 「+」 핀이 빵판 빨간 줄 — 그림의 레일 순서 (바깥 +) 는 가정, 빵판 인쇄가 우선",
        "□ T형 1 · 2 · 4 · 17 번 줄 (젯슨 3.3 V · 5 V) 에는 W9 말고 아무것도 없음, 레일과 잇지 않음",
        "□ PCA9685: W9 = VCC (3.3 V 로직), 단자대 = V+ (서보 5 V) — 바꾸면 보드 손상",
        "□ Q1 다리 E · B · C, 서보 갈색 = GND 줄, 두 YwRobot 이 서로 다른 빵판",
    ], fs=6.9, dy=1.38)
    text_block(ax, 81.0, -16.4, "가정 (실물이 다르면 실물 표시를 따르고 알려 주세요)", [
        f"• 빵판 830 구멍 (63 줄) · 작은 빵판 400 구멍 (30 줄), 레일 순서 · 구멍 위치는 대략, YwRobot 이 1~{YW_COVER} 줄을 덮음",
        "• T형 보드: 핀이 c · h 열, 가로대 쪽이 1 번, 홀수 핀이 f~j 쪽, 실크 = BCM 이름 (GPIO6 · #6 · G6 제품마다)",
        "  → 다르면 구멍 번호 대신 실크 이름으로 같은 핀을 찾고, 같은 줄 빈 구멍 (a · j 열) 에 꽂음",
        "• PCA9685 = Adafruit 배치 (양쪽 헤더 같음, 단자대 V+ 왼쪽), 레이저 2 선 · 40 mA",
        "• 저항은 4 띠 기준 (5 띠면 resistor_bands.png), 값은 띠 색으로만 읽음 (멀티미터 확인 전)",
        f"• 점퍼선: 수-수 {n['mm'] + n['screw']} 개 (단자대 2 개 포함) · 암-수 {n['fm']} 개 — 부품 목록 「20 이상」 안",
    ], fs=6.6, dy=1.3)
    return fig


def draw_mover(stats):
    lay = MOVER
    boards = boards_of(lay)
    uf = build(lay)[0]
    fig, ax = frame(152, -24, 93.5)
    POS.clear()
    DRAWN.clear()
    heading(ax, 91.8, "표적기 쪽 빵판 조립도 — circuit_full_mover.png 와 같은 회로를 구멍 단위로 (부품 = docs/parts-list.md)",
            f"넷리스트 대조: circuit_full.py 의 단자 {stats['terms']} 개 · 단자 쌍 {stats['pairs']} 개 모두 「같은 넷인가」 가 "
            f"같음 · 꽂는 구멍 {stats['holes']} 개 · 젯슨 쪽과 전선 없음 (두 쪽 따로, 2026-11-22)")
    palette = [("P3.T5V", "#d62828"), ("P3.TGND", "#555555"), ("P2.p11", "#2b9348"), ("P10.b", "#bfbfbf"),
               ("P6.VCC", "#f08c00"), ("P6.SDA", "#1f5fd6"), ("P6.SCL", "#f2c12e")]
    tints = tints_for(lay, uf, boards, palette)
    b = boards["P3"]
    draw_board(ax, b, lay["boards"]["P3"]["title"], tints, title_x=40.0)   # W2 · W3 rise at rows 15-16
    P = legs_xy(lay, boards)
    draw_res(ax, "P10", P["P10"]["a"], P["P10"]["b"], "P10 220", (b.x0 + 38.0, b.y0 + 8.0), ha="center")
    rail_notes(ax, b, "위 레일: + = 서보 5 V (P5 위 점퍼 5 V) · − = GND",
               "아래 레일: 쓰지 않음 (P5 아래 점퍼 OFF) — Pi 3.3 V · 5 V 핀을 레일에 잇지 않음", top_x=40.5)
    draw_yw(ax, "P5", lay["yw"]["P5"], b)
    draw_tboard(ax, lay["tboard"], b, {1: "", 3: "", 5: "", 6: "", 9: "", 11: ""})
    draw_ribbon(ax, b, 63, 106.0, "P2 40 핀 리본")
    draw_board_header(ax, 106.0, b.y0 + 15.4, "P1", "P1 Raspberry Pi 3B",
                      "40 핀 헤더 ← P2 리본\nmicro-USB 5 V 2.5 A ← 어댑터\nI2C 버스 1 = 핀 3 · 5\n"
                      "핀 11 = GPIO17 (LED, 제안)\n표적기 코드:\nmover/target_mover.py", 24.0, 34.0, "#1d6b45",
                      "1 번 핀 = 뒷면 네모 패드,\nUSB 포트 반대쪽 끝 · 안쪽 줄\n(일반 배치, 보드에서 확인)")
    draw_pca(ax, "P6", 46.0, 61.0, "P6 PCA9685 #2 (Adafruit 배치 가정) — 오른쪽 헤더에 꽂음 (왼쪽과 같은 핀)", {0, 1})
    draw_servo(ax, "P7", 24.0, 63.6, "어깨 (q1)", "P6.c0", "S1")
    draw_servo(ax, "P8", 24.0, 56.4, "팔꿈치 (q2)", "P6.c1", "S2")
    draw_led(ax, "P9", 100.0, 72.0)
    T(ax, 88.0, 77.2, "P9 동기 LED (빨강) — 배경판 오른쪽 아래, 카메라에 보이게\n다리를 W8 · W9 의 암 끝에 꽂음 "
      "(길이가 모자라면 암-수를 이어 붙임)", fs=6.6, fontweight="bold", va="bottom")
    draw_adapter(ax, "P4", 1.0, b.y0 + 8.2, "P5.IN")
    place_wires(ax, lay, boards, {
        "W1": dict(bulge=-2.4),
        "W2": dict(via=[(43.4, 53.5), (43.4, 75.0), (57.35, 75.0)], tags=(0.12, 0.6)),
        "W3": dict(via=[(44.2, 53.0), (44.2, 74.2), (59.05, 74.2)], tags=(0.12, 0.66)),
        "W4": dict(via=T_ROUTES["VCC"]), "W5": dict(via=T_ROUTES["SDA"]), "W6": dict(via=T_ROUTES["SCL"]),
        "W7": dict(via=T_ROUTES["GND"], tags=(0.4, 0.8)),
        "W8": dict(via=[(58.5, 55.5), (79.0, 58.6), (95.0, 65.0)]),
        "W9": dict(via=[(81.8, 55.0), (96.4, 63.6)]),
    })
    draw_inset(ax, 115.0, 84.0)
    rows = wire_rows(lay, boards)
    yy = table(ax, 1.0, 12.0, "점퍼선 표 (번호 순서대로 꽂음 · 수 끝 = 빵판 구멍 · 암 끝 = 모듈 핀 · LED 다리)",
               ["번호", "색 (권장)", "종류", "시작", "끝", "길이", "역할"], rows,
               [0, 3.6, 8.6, 18.0, 38.5, 59.5, 65.0], fs=6.6, width=78.5)
    prow = [("P10", "220 Ω", "빨 빨 갈 금", "h36–h40", f"LED 전류 제한 (약 {cf.calc(cf.CFG)['led_ma'][0]:.1f} mA, 계산값)"),
            ("P2", "T형 보드", "가로대 = 63 줄 밖", "c44~c63 · h44~h63", "1 번 = h63 (실크 3V3)"),
            ("P5", "YwRobot", "위 5 V · 아래 OFF", "P3 1 번 줄 쪽 끝 레일", "버튼 = 표적기 서보 차단 (비상 정지)"),
            ("P9", "빨간 LED", "긴 다리 = +", "W8 · W9 암 끝", "배경판 오른쪽 아래")]
    table(ax, 1.0, yy - 2.4, "부품 자리 표 (다리 → 구멍)", ["부품", "값", "띠 · 방향", "구멍", "역할"], prow,
          [0, 7.0, 14.5, 28.5, 45.5], fs=6.6, width=78.5)
    n = wire_counts(lay)
    text_block(ax, 81.0, 12.0, "조립 순서 (어댑터 · Pi 전원 · 리본을 모두 뺀 상태에서)", [
        "① P5 YwRobot 점퍼를 위 5V · 아래 OFF 로 끼우고, P3 의 1 번 줄 쪽 끝 레일에 꽂음 (모듈 「+」 핀 = 빨간 줄)",
        "② P2 T형 보드를 44~63 줄에 꽂음 — 리본 단자가 있는 가로대는 63 번 줄 밖, 실크 「3V3」 이 h63",
        "③ P10 220 Ω 을 h36–h40 에 꽂고 W1 (j58 → j40)",
        "④ W2 · W3 를 PCA9685 단자대에 넣고 나사 조임",
        "⑤ 암-수 점퍼 W4~W7 (PCA9685 오른쪽 헤더), W8 · W9 (LED — 긴 다리 = W8)",
        "⑥ 서보 S1 (P7 어깨) → ch0, S2 (P8 팔꿈치) → ch1 — 갈색 선이 보드 가장자리 GND 줄",
        "⑦ 리본: Pi 전원이 꺼진 상태에서 빨간 줄을 Pi 1 번 핀 쪽에",
        "⑧ 아래 확인 → Pi 전원 → i2cdetect -y 1 에 40 → handoff 3 번 순서 (sweep_first) 로 P5 버튼",
    ], fs=6.9, dy=1.38)
    text_block(ax, 81.0, -1.9, "전원 넣기 전 확인 (하나라도 아니면 넣지 않음)", [
        "□ 리본 빨간 줄 = Pi 1 번 핀 · T형 「3V3」 쪽",
        "□ P5 위 점퍼 5 V · 아래 점퍼 OFF, 「+」 핀이 빵판 빨간 줄 (레일 순서는 가정, 빵판 인쇄가 우선)",
        "□ T형 1 · 2 · 4 · 17 번 줄 (Pi 3.3 V · 5 V) 에는 W4 말고 아무것도 없음, 레일과 잇지 않음",
        "□ PCA9685: W4 = VCC (3.3 V 로직), 단자대 = V+ (서보 5 V)",
        "□ LED 긴 다리 = W8 (저항 쪽), 서보 갈색 = GND 줄",
    ], fs=6.9, dy=1.38)
    text_block(ax, 81.0, -12.4, "가정 (실물이 다르면 실물 표시를 따르고 알려 주세요)", [
        f"• 빵판 830 구멍 (63 줄), 레일 순서 · 구멍 위치는 대략, YwRobot 이 1~{YW_COVER} 줄을 덮음",
        "• T형 보드: 핀이 c · h 열, 가로대 쪽이 1 번, 홀수 핀이 f~j 쪽, 실크 = BCM 이름 → 다르면 실크 이름으로 찾음",
        "• PCA9685 = Adafruit 배치, LED 핀 11 · 9 는 에이전트 제안 (확정 전, handoff 5 ⑥)",
        f"• 점퍼선: 수-수 {n['mm'] + n['screw']} 개 (단자대 2 개 포함) · 암-수 {n['fm']} 개, LED 선은 배치에 따라 길게",
        "• Pi 를 판 앞으로 옮기면 (2026-12-09 논의, 미정) 서보 · LED 선 길이만 바뀌고 이 빵판 배치는 그대로",
    ], fs=6.6, dy=1.3)
    return fig


def main():
    n_bands = check_bands()
    stats = {side: check_layout(lay) for side, lay in LAYOUTS.items()}
    for side, s in stats.items():
        n = wire_counts(LAYOUTS[side])
        print(f"{side}: {s['terms']} circuit_full terminals, {s['pairs']} pairs same-net answers match, "
              f"{s['nets']} nets, {s['holes']} holes used; jumpers male-male {n['mm'] + n['screw']}, "
              f"female-male {n['fm']}")
    print(f"resistor bands: {n_bands} resistors decode to circuit_full.CFG values")
    n_pc = positive_controls()
    print(f"positive controls: {n_pc}/{n_pc} caught")
    OUT.mkdir(exist_ok=True)
    for name, fn, side in (("breadboard_jetson.png", draw_jetson, "jetson"), ("breadboard_mover.png", draw_mover, "mover")):
        fig = fn(stats[side])
        n_parts = check_drawn(side)
        fig.savefig(OUT / name, dpi=110)
        plt.close(fig)
        print(f"{name}: {n_parts} parts drawn")
    print("ok")


if __name__ == "__main__":
    main()
