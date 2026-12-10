#!/usr/bin/env python3
"""Integrated breadboard drawing, T-board version (proposal): one Jetson, ONE PCA9685 and ONE servo supply drive
all four servos.

Student requests 2026-12-10: the Jetson also drives the target mover's two servos instead of the Raspberry Pi 3B,
drawn with the T-board (no female-female jumpers). A second PCA9685 on the same bus would need its A0 pad
soldered (both boards answer at 0x40; measured 22:17 / 22:21, 0x41 absent) and the student cannot solder, so
PCA9685 #1 (J11) shares its channels: laser ch0 / ch1 / ch15, target mover ch12 / ch13 (the student's wiring
2026-12-11 03:26; before that ch8 / ch9 from 02:32, ch4 / ch5 from 2026-12-10 22:49, ch2 / ch3 in the agent's
22:32 drawing).
The agent's 22:32 version split each mover plug (signal to J11, V+ / GND to P3 rails fed by a second YwRobot P5).
On the rig the split mover servos stayed limp (runs 2026-12-11 01:58 / 01:59 / 02:01, 0 read-back mismatches)
while the laser servos turned on the same board (01:44), and the student decided (02:02 / 02:03) to plug the
mover servos whole onto J11 like the laser servos: all four servos then take V+ from the J11 terminal block, fed
by J7 (one supply, one cut button). Left out: Raspberry Pi 3B (P1), its T-board P2 and breadboard P11,
PCA9685 #2 (P6), the sync LED P9 / P10, and the mover supply P3 / P4 / P5.
The breadboard_jetson.png holes of J5 / J8 / J15 stay.
Ribbon: with this ribbon set the black edge goes on header pin 1 (LED continuity test 2026-12-10: black-end
holes -> T-board 1 / 2, brown-end holes -> 40 / 39). breadboard_jetson.png still says brown = pin 1.

Reference netlist: circuit_full.py's two approved netlists with a fixed substitution on the mover side
(P6 channel 0 / 1 plug -> J11 ch12 / ch13 plug; P6 terminal block -> J11 terminal block; the PCA9685 #2 logic side,
the Pi pins behind it, the LED and the mover supply P3 / P4 / P5 dropped), plus the Jetson's own planes and the
J11 board's own V+ / GND rails behind all 16 channel headers.

Checks (exit 1 on failure):
- reference: one supply per net, one common ground, every intended connection of circuit_full.MUST that survives
  the substitution present, and the mover servos on J7; inside each side every same-net answer kept, across the
  sides only the grounds and the servo 5 V join (on J11's own power terminals)
- breadboard nets vs the reference: same "same net?" answer for every pair of reference terminals
- YwRobot jumpers name the reference supplies, unused sides OFF; one supply per net; ground net clean
- I2C: J11's SDA / SCL reach one header pin each of the right name, on one bus; no address used twice on it
- J11 channels: each drives at most one load; laser loads only on 0 / 1 / 15, mover servos only on 12 / 13
- T-board strips: every wired strip's header pin has the kind its net needs; nothing on the 5 V strips
- servo power: all four servos on J7
- physical: nothing under a YwRobot or the T-board body, unused T-board strips empty, resistor lead spans,
  TO-92 legs; every expected part drawn; the T-board's second pin column in h instead of g still passes
Positive controls (each must be caught, otherwise exit 1): see positive_controls().

Run: python3 docs/design/cad/breadboard_integrated.py -> docs/design/images/breadboard_jetson_integrated.png
"""
import copy
import importlib.util
import itertools
import math
import re
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("circuit_breadboard_ref", HERE / "circuit_breadboard.py")
cb = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(cb)            # main() is behind __main__
cf, jc = cb.cf, cb.jc
OUT_NAME = "breadboard_jetson_integrated.png"

# ---------------- reference netlist from circuit_full.py ----------------
SUB_M = {"P6.c0P": "J11.c12P", "P6.c0V": "J11.c12V", "P6.c0G": "J11.c12G",
         "P6.c1P": "J11.c13P", "P6.c1V": "J11.c13V", "P6.c1G": "J11.c13G",
         "P6.TV+": "J11.TV+", "P6.TGND": "J11.TGND", "P6.GND": "J11.GND"}
DROPPED = {"P6.VCC", "P6.SDA", "P6.SCL", "P6.OE", "P6.V+", "P2.p1", "P2.p3", "P2.p5", "P2.p6",  # #2 logic, Pi pins
           "P3.T5V", "P3.TGND", "P4.OUT", "P5.IN", "P5.P", "P5.N"}                         # the mover supply
SHARED = {"J11.TV+", "J11.TGND", "J11.GND"}          # J11's own power terminals, used by both sides now
SERVO_MUST = [("P7.V", "J7.P"), ("P8.V", "J7.P")]   # the mover servos on the one servo supply (02:02 / 02:03)
LED_TERMS = {"P2.p9", "P2.p11"}                                    # the sync LED's Pi pins
J11_RAILS = [(a, f"J11.c{n}{s}") for n in range(16) for a, s in (("J11.TV+", "V"), ("J11.TGND", "G"))]
ADDR = {"J11": 0x40}
ONBOARD_I2C = {"1": {0x25: "fusb301 (USB-C)", 0x40: "INA3221 (전원 감시)"}, "7": {}}   # measured 2026-12-10
I2C_PINS = {n: name for n, (name, kind) in jc.HEADER.items() if kind == "i2c"}
LASER_CH, MOVER_CH = {0, 1, 15}, {12, 13}                          # student's wiring 2026-12-11 03:26
LOADS = {"J12.S": "laser", "J13.S": "laser", "R1b.b": "laser", "P7.S": "mover", "P8.S": "mover"}


def sub(spec, m):
    t, at, rest = spec.partition("@")
    return m.get(t, t) + at + rest


def is_led(t):
    t = cf.tname(t)
    return t in LED_TERMS or t.startswith(("P9.", "P10."))


def keep_m(*ts):
    return not any(is_led(t) or cf.tname(t) in DROPPED for t in ts)


def header_groups(pins):
    groups = {}
    for n in sorted(pins):
        kind = jc.HEADER[n][1]
        if kind in ("gnd", "3v3", "5v"):
            groups.setdefault(kind, []).append(f"J4.p{n}")
    return groups


def build_ref(sub_m=None, mover_edit=None):
    """(wires, internal) of the integrated reference; sub_m / mover_edit are for the positive controls."""
    sub_m = SUB_M if sub_m is None else sub_m
    wires = [w for w in cf.WIRES["jetson"] if w[0] not in cf.CABLE_KINDS]
    mw = [w for w in cf.WIRES["mover"] if w[0] not in cf.CABLE_KINDS and keep_m(w[1], w[2])]
    if mover_edit:
        mw = mover_edit(mw)
    for k, a, b, v in mw:
        a2, b2 = sub(a, sub_m), sub(b, sub_m)
        for t in (a2, b2):
            assert not cf.tname(t).startswith(("P1.", "P2.", "P6.")), f"{t} is left out but still wired"
        wires.append((k, a2, b2, v))
    internal = list(cf.INTERNAL["jetson"]) + J11_RAILS
    for a, b in cf.INTERNAL["mover"]:
        if keep_m(a, b):
            internal.append((sub(a, sub_m), sub(b, sub_m)))
    pins = {int(cf.tname(t)[4:]) for w in wires for t in w[1:3] if cf.tname(t).startswith("J4.p")}
    for members in header_groups(pins).values():                   # the Jetson's own planes
        internal += [(members[0], t) for t in members[1:]]
    return wires, internal


def ref_lists(sub_m=None):
    sub_m = SUB_M if sub_m is None else sub_m
    sources = dict(cf.SOURCES["jetson"])
    sources.update({sub(t, sub_m): s for t, s in cf.SOURCES["mover"].items() if keep_m(t)})
    ground = list(cf.GROUND["jetson"]) + [sub(t, sub_m) for t in cf.GROUND["mover"] if keep_m(t)]
    must = list(cf.MUST["jetson"])
    must += [(sub(a, sub_m), sub(b, sub_m)) for a, b in cf.MUST["mover"] if keep_m(a, b)] + SERVO_MUST
    return sources, ground, must


REF_SOURCES, GROUND_REF, MUST_REF = ref_lists()
INTERNAL_I = list(cf.INTERNAL["jetson"]) + J11_RAILS + [(a, b) for a, b in cf.INTERNAL["mover"] if keep_m(a, b)
                                                         and not a.startswith(("P2.", "P6."))]
cf.INTERNAL["integrated"] = INTERNAL_I                             # cb.build() looks these up by layout side
cf.SOURCES["integrated"] = REF_SOURCES


def check_ref(find, nets, sub_m=None):
    sources, ground, must = ref_lists(sub_m)
    for members in nets.values():
        s = sorted({sources[t] for t in members if t in sources})
        assert len(s) <= 1, f"reference: two supplies on one net: {s}"
    g0 = find(ground[0])
    for t in ground:
        assert find(t) == g0, f"reference: {t} is not on the common ground"
    assert not any(t in sources for t in nets[g0]), "reference: a supply is on the ground net"
    for a, b in must:
        assert find(a) == find(b), f"reference: {a} and {b} are not connected"
    return len(must)


def check_transform(find_i, sub_m=None):
    """Inside each side the substitution keeps every same-net answer; across the sides only the grounds and the
    servo 5 V join (mover servo supply = J7). Returns the number of pairs compared."""
    sub_m = SUB_M if sub_m is None else sub_m
    fj, nj = cf.build_nets("jetson")
    fm, nm = cf.build_nets("mover")
    tj = sorted(set().union(*nj.values()))
    tm = sorted(t for t in set().union(*nm.values()) if keep_m(t))
    mm = {t: sub_m.get(t, t) for t in tm}
    both = (set(tj) & set(mm.values())) - SHARED
    assert not both, f"mapped mover terminals land on Jetson-side terminals {sorted(both)}"
    n = 0
    for f, terms, m in ((fj, tj, {t: t for t in tj}), (fm, tm, mm)):
        for a, b in itertools.combinations(terms, 2):
            assert (f(a) == f(b)) == (find_i(m[a]) == find_i(m[b])), \
                f"substitution changed whether {a} and {b} share a net"
            n += 1
    gj = {t for t in tj if fj(t) == fj(cf.GROUND["jetson"][0])}
    gm = {t for t in tm if fm(t) == fm(cf.GROUND["mover"][0])}
    vj = {t for t in tj if fj(t) == fj("J7.P")}                     # laser servo 5 V
    vm = {t for t in tm if fm(t) == fm("P6.TV+")}                   # mover servo 5 V
    for a in tj:
        for b in tm:
            want = (a in gj and b in gm) or (a in vj and b in vm)
            assert (find_i(a) == find_i(mm[b])) == want, \
                f"across the sides {a} and {b}: same net {not want}, expected {want}"
            n += 1
    return n


# ---------------- the breadboard layout ----------------
J = cb.JETSON
MOVER_WIRES = [
    ("S3", None, "servo", "P7", "J11.c12", "MG90S 어깨 (표적기) → ch12"),
    ("S4", None, "servo", "P8", "J11.c13", "MG90S 팔꿈치 (표적기) → ch13"),
]
INTEGRATED = dict(
    side="integrated", header="jetson",
    boards=dict(J["boards"]),
    yw=dict(J["yw"]),
    tboard=dict(J["tboard"]),
    parts=J["parts"],
    wires=list(J["wires"]) + MOVER_WIRES,
    addr=dict(ADDR),
)
EXPECTED_PARTS = {p for p, (f, _, _) in cf.PARTS.items() if f == "jetson"} | {"P7", "P8"}
SERVO_X = {"P8": 8.0, "P7": 20.5, "J13": 35.0, "J12": 47.0}      # left to right = ch13, ch12, ch1, ch0


def check_same_nets(layout, sub_m=None, mover_edit=None):
    wires, internal = build_ref(sub_m, mover_edit)
    find_r, nets_r = cf.build_nets("jetson", wires, internal)
    uf, terms = cb.build(layout)[:2]
    ref = sorted(set().union(*nets_r.values()))
    missing = [t for t in ref if t not in terms]
    assert not missing, f"terminals of the reference missing on the breadboard: {missing}"
    diff = [(a, b) for a, b in itertools.combinations(ref, 2) if (find_r(a) == find_r(b)) != (uf.find(a) == uf.find(b))]
    assert not diff, f"{len(diff)} terminal pairs differ from the reference, e.g. {diff[:3]}"
    return len(ref), len(ref) * (len(ref) - 1) // 2


def check_supplies(layout):
    uf, _, sources = cb.build(layout)[:3]
    for yid, y in layout["yw"].items():
        for line, term in y["pins"].items():
            if line[1] != "+":
                continue
            if term in REF_SOURCES:
                assert sources.get(term) == REF_SOURCES[term], \
                    f"{yid} {line[0]} jumper gives {sources.get(term)}, the reference wants {REF_SOURCES[term]}"
            else:
                assert y["setting"][line[0]] == "OFF", f"{yid} {line[0]} side is not used and must be OFF"
    by_net = {}
    for t, s in sources.items():
        by_net.setdefault(uf.find(t), set()).add(s)
    for s in by_net.values():
        assert len(s) == 1, f"two supplies on one net: {sorted(s)}"
    assert uf.find(GROUND_REF[0]) not in by_net, "a supply is on the ground net"
    return len(by_net)


def check_ground(uf):
    g0 = uf.find(GROUND_REF[0])
    for t in GROUND_REF:
        assert uf.find(t) == g0, f"{t} is not on the common ground (Jetson, PCA9685, both servo supplies)"
    return len(GROUND_REF)


def check_buses(uf, addr):
    taken = {b: dict(d) for b, d in ONBOARD_I2C.items()}
    out = {}
    for pca, a in addr.items():
        buses = set()
        for line in ("SDA", "SCL"):
            hit = [n for n in I2C_PINS if uf.find(f"J4.p{n}") == uf.find(f"{pca}.{line}")]
            assert len(hit) == 1, f"{pca} {line} reaches header pins {hit}"
            assert line in I2C_PINS[hit[0]], f"{pca} {line} is on pin {hit[0]} ({I2C_PINS[hit[0]]})"
            buses.add(re.search(r"버스 (\d+)", I2C_PINS[hit[0]]).group(1))
        assert len(buses) == 1, f"{pca} SDA and SCL are on different buses {sorted(buses)}"
        bus = buses.pop()
        assert a not in taken[bus], f"PCA9685 {pca} at 0x{a:02x} on I2C bus {bus} collides with {taken[bus][a]}"
        taken[bus][a] = f"PCA9685 {pca}"
        out[pca] = (bus, a)
    return out


def check_channels(uf):
    """J11 channel -> the one load it drives; laser loads on LASER_CH only, mover servos on MOVER_CH only."""
    out = {}
    for n in range(16):
        pin = uf.find("J11.c15" if n == 15 else f"J11.c{n}P")
        users = [u for u in LOADS if uf.find(u) == pin]
        assert len(users) <= 1, f"J11 ch{n} drives {users}"
        if users:
            side = LOADS[users[0]]
            allowed = LASER_CH if side == "laser" else MOVER_CH
            assert n in allowed, f"{users[0]} ({side}) is on J11 ch{n}, outside the {side} channels {sorted(allowed)}"
            out[n] = users[0]
    missing = sorted(set(LOADS) - set(out.values()))
    assert not missing, f"loads on no J11 channel: {missing}"
    return out


def strip_users(layout, occ, boards):
    """T-board position k -> what else sits on its strip (wires, parts)."""
    node = lambda l: boards[l.split(":")[0]].node(l.split(":")[1])
    out = {}
    for k, (loc, term, pin) in cb.tboard_pins(layout["tboard"]).items():
        others = [w for l, w in occ.items() if l != loc and node(l) == node(loc)]
        if others:
            out[k] = (term, pin, others)
    return out


def check_tboard_strips(layout, uf):
    occ, boards = cb.build(layout)[3:5]
    g = uf.find(GROUND_REF[0])
    for k, (term, pin, others) in strip_users(layout, occ, boards).items():
        name, kind = jc.HEADER[pin]
        r = uf.find(term)
        assert kind != "5v", f"T-board {k} (header pin {pin}, {name}) carries {others}: nothing goes on the 5 V strips"
        if r == uf.find("J11.VCC"):
            assert kind == "3v3", f"the PCA9685 VCC is on T-board {k} (header pin {pin}, {name})"
        elif r == g:
            assert kind == "gnd", f"T-board {k} (header pin {pin}, {name}) is on the ground net"
        elif r in (uf.find("J11.SDA"), uf.find("J11.SCL")):
            assert kind == "i2c", f"an I2C line is on T-board {k} (header pin {pin}, {name})"
        elif r == uf.find("R3b.b"):
            assert kind == "gpio" and pin not in jc.PWM_PINS, f"arm sense on T-board {k} (header pin {pin}, {name})"
        else:
            raise AssertionError(f"T-board {k} (header pin {pin}, {name}) is on an unexpected net")
    return sorted(strip_users(layout, occ, boards))


def check_servo_supplies(uf):
    servo = uf.find("J7.P")
    for s in ("J12", "J13", "P7", "P8"):
        assert uf.find(f"{s}.V") == servo, f"{s} is not on the servo supply J7"
    return 4


def check_physical(layout):
    """As circuit_breadboard.check_layout() part 3, for this layout."""
    occ, boards = cb.build(layout)[3:5]
    tb = layout["tboard"]
    body_cols = cb.tboard_body_cols(tb)
    yw_boards = {y["board"]: yid for yid, y in layout["yw"].items()}
    for loc, what in occ.items():
        bid, hole = loc.split(":")
        kind, a, r = cb.Board.parse(hole)
        if bid in yw_boards and not what.startswith(yw_boards[bid] + " "):
            cover = cb.YW_STRIP_COVER if kind == "term" else cb.YW_RAIL_COVER
            assert r > cover, f"{loc} ({what}) is under the {yw_boards[bid]} YwRobot (rows 1-{cover})"
        if bid == tb["board"] and kind == "term" and r <= cb.TB_BODY_ROWS and a in body_cols:
            assert what.startswith(f"{tb['pid']} 핀"), f"{loc} ({what}) is under the T-board body"
    wires, internal = build_ref()
    ref_terms = set().union(*cf.build_nets("jetson", wires, internal)[1].values())
    for k, (term, pin, others) in strip_users(layout, occ, boards).items():
        assert term in ref_terms, f"T-board pin {k} (unused) shares its strip with {others}"
    for pid, kind, legs in layout["parts"]:
        pts = {t: cb.hole_xy(boards, l) for t, l in legs.items()}
        if kind == "res":
            span = math.dist(pts["a"], pts["b"])
            assert cb.SPAN_RES[0] <= span <= cb.SPAN_RES[1], f"{pid}: lead span {span:.1f} pitch outside {cb.SPAN_RES}"
        if kind == "to92":
            (xe, ye), (xb, yb), (xc, yc) = pts["E"], pts["B"], pts["C"]
            assert xe == xb == xc and abs(yb - ye) == 1 and (yc - yb) == (yb - ye), f"{pid}: TO-92 legs"
    return len(occ)


def check_all(layout=None):
    layout = INTEGRATED if layout is None else layout
    wires, internal = build_ref()
    find_r, nets_r = cf.build_nets("jetson", wires, internal)
    n_must = check_ref(find_r, nets_r)
    n_tr = check_transform(find_r)
    n_terms, n_pairs = check_same_nets(layout)
    n_sup = check_supplies(layout)
    uf = cb.build(layout)[0]
    n_gnd = check_ground(uf)
    buses = check_buses(uf, layout["addr"])
    channels = check_channels(uf)
    strips = check_tboard_strips(layout, uf)
    check_servo_supplies(uf)
    holes = check_physical(layout)
    return dict(terms=n_terms, pairs=n_pairs, must=n_must, transform=n_tr, supplies=n_sup, ground=n_gnd,
                buses=buses, channels=channels, strips=strips, holes=holes,
                nets=len({uf.find(t) for t in set().union(*nets_r.values())}))


def check_even_col_h():
    """The T-board's second pin column may land in column h (the photo is ambiguous): the layout must still pass."""
    alt = copy.deepcopy(INTEGRATED)
    alt["tboard"]["even_col"] = "h"
    check_all(alt)
    return 1


def wired(layout, tag, **change):
    lay = copy.deepcopy(layout)
    for i, w in enumerate(lay["wires"]):
        if w[0] == tag:
            w = list(w)
            for k, v in change.items():
                w[{"a": 3, "b": 4}[k]] = v
            lay["wires"][i] = tuple(w)
    return lay


def positive_controls():
    I = INTEGRATED
    on2 = wired(I, "S3", b="J11.c2")                                # mover shoulder plug on ch2
    sub2 = dict(SUB_M, **{"P6.c0P": "J11.c2P", "P6.c0V": "J11.c2V", "P6.c0G": "J11.c2G"})
    no13 = copy.deepcopy(I)
    no13["wires"] = [w for w in no13["wires"] if w[0] != "W13"]
    j7_33 = copy.deepcopy(I)
    j7_33["yw"]["J7"] = dict(j7_33["yw"]["J7"], setting=dict(j7_33["yw"]["J7"]["setting"], R="3.3 V"))
    rotated = copy.deepcopy(I)
    rotated["tboard"]["rotated"] = True
    on_5v = wired(I, "W12", a="J15:i1")
    sub_pan = dict(SUB_M, **{"P6.c0P": "J11.c0P"})
    sub_vcc = dict(SUB_M, **{"P6.TV+": "J11.VCC"})

    controls = [
        ("mover shoulder plug on J11 ch2 (outside the mover channels), reference changed the same way",
         lambda: (check_same_nets(on2, sub_m=sub2), check_channels(cb.build(on2)[0]))),
        ("no W13: J11's terminal block V+ gets no servo 5 V", lambda: check_servo_supplies(cb.build(no13)[0])),
        ("J7 right jumper 3.3 V (unused side on)", lambda: check_supplies(j7_33)),
        ("ribbon turned 180 deg: T-board k = header pin 41-k (the 2026-12-10 fault, breadboard only)",
         lambda: check_same_nets(rotated)),
        ("W12 (PCA9685 GND) from the +5V strip (T-board 2)",
         lambda: check_tboard_strips(on_5v, cb.build(on_5v)[0])),
        ("W12 end under the T-board body (J15:h3)", lambda: check_physical(wired(I, "W12", a="J15:h3"))),
        ("substitution puts the mover shoulder on the laser pan channel ch0 (reference only)",
         lambda: check_transform(cf.build_nets("jetson", *build_ref(sub_m=sub_pan))[0], sub_m=sub_pan)),
        ("substitution puts the mover servo 5 V on the PCA9685 VCC (3.3 V logic, reference only)",
         lambda: check_transform(cf.build_nets("jetson", *build_ref(sub_m=sub_vcc))[0], sub_m=sub_vcc)),
    ]
    for label, fn in controls:
        try:
            fn()
        except AssertionError as e:
            print(f"control caught: {label} -> {str(e)[:150]}")
        else:
            print(f"control NOT caught: {label}")
            sys.exit(1)
    return len(controls)


# ---------------- drawing ----------------
def ribbon_black_first(ax, b, y_top, note):
    """The 40-way ribbon as measured on 2026-12-10: black edge on pin 1 (left), brown edge on pins 39 / 40."""
    x0, y0 = b.x0, b.y0
    for i in range(40):                                  # repaint the box header contacts drawn by draw_tboard
        ax.add_patch(Rectangle((x0 - 4.6 + i * 0.53, y0 + 3.15), 0.42, 0.55, fc=cb.RIBBON[(39 - i) % 10], ec="none",
                               zorder=5.37))
    xa, xb = x0 - 4.8, x0 + 16.4
    y_lo = y0 + 6.2
    w = (xb - xa) / 40
    for i in range(40):
        ax.add_patch(Rectangle((xa + i * w, y_lo), w * 0.92, y_top - y_lo, fc=cb.RIBBON[(39 - i) % 10], ec="none",
                               zorder=5.5))
    ym = (y_lo + y_top) / 2
    cb.T(ax, xa - 0.3, ym + 0.7, "검은 선 = 1 번 ▶", fs=6.4, ha="right", fontweight="bold", z=12)
    cb.T(ax, xa - 0.3, ym - 0.7, "(12-10 LED 시험,\n갈색은 39 · 40 쪽)", fs=5.6, ha="right", color=cb.GRAY, z=12,
         va="top")
    cb.T(ax, (xa + xb) / 2, ym, note, fs=6.0, ha="center", z=12, fontweight="bold",
         bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="#888888", lw=0.6, alpha=0.95))
    return xa, xb


def wire_counts(layout):
    n = {"mm": 0, "fm": 0, "screw": 0}
    for w in layout["wires"]:
        if w[2] in n:
            n[w[2]] += 1
    return n


def draw(stats):
    lay = INTEGRATED
    boards = cb.boards_of(lay)
    uf = cb.build(lay)[0]
    fig, ax = cb.frame(0, 194, -85, 39.5)
    cb.POS.clear()
    cb.DRAWN.clear()
    cb.LENGTHS.clear()
    cb.heading(ax, 1, 37.8, "통합안 T형 보드판 (제안) — 젯슨 한 대 · PCA9685 하나 · 서보 전원 하나 (J7) 로 서보 4 개 "
               "(레이저 2 · 표적기 2) 를 맡는 빵판 조립도",
               f"circuit_full.py 의 두 넷리스트를 바꿔 만든 기준과 대조: 단자 {stats['terms']} 개 · 단자 쌍 {stats['pairs']} 개 "
               f"모두 「같은 넷인가」 가 같음 · 꽂는 구멍 {stats['holes']} 개 · PCA9685 = I2C 버스 7, 0x40 · "
               f"J5 · J8 · J15 의 기존 구멍은 breadboard_jetson.png 와 같음")
    palette = [("J5.T3V3", "#f08c00"), ("J5.TGND", "#555555"), ("J4.p31", "#2b9348"), ("R5a.b", "#95d5b2"),
               ("Q1.B", "#c77dff"), ("Q1.C", "#7b2cbf"), ("R1a.b", "#dcc6f5"), ("R1b.b", "#9d4edd"),
               ("R3a.b", "#ffd6a5"), ("J5.B5V", "#d62828"),
               ("J11.VCC", "#f08c00"), ("J11.SDA", "#1f5fd6"), ("J11.SCL", "#f2c12e"), ("J8.S5V", "#d62828"),
               ("J8.SGND", "#555555")]
    tints = cb.tints_for(lay, uf, boards, palette)
    for bid, b in boards.items():
        cb.draw_board(ax, b, lay["boards"][bid]["title"],
                      {k: v for k, v in tints.items() if k.startswith(f"{bid}:") or k in b.rails.values()})
    b5, b8, b15 = boards["J5"], boards["J8"], boards["J15"]
    P = cb.legs_xy(lay, boards)
    x5 = b5.x0
    gx = x5 + 15.9
    cb.draw_res(ax, "R4", P["R4"]["a"], P["R4"]["b"], "R4 220", (gx, -20.4), to=(x5 + 10.45, -20.0))
    cb.draw_res(ax, "R3a", P["R3a"]["a"], P["R3a"]["b"], "R3a 220", (x5 + 7.5, -18.5), ha="right")
    cb.draw_res(ax, "R3b", P["R3b"]["a"], P["R3b"]["b"], "R3b 220", (x5 + 7.5, -22.2), ha="right", to=(x5 + 8.6, -21.9))
    cb.draw_res(ax, "R5a", P["R5a"]["a"], P["R5a"]["b"], "R5a 39k", (gx, -25.7), to=(x5 + 10.45, -25.0))
    cb.draw_res(ax, "R5b", P["R5b"]["a"], P["R5b"]["b"], "R5b 30k", (gx, -28.4), to=(x5 + 9.45, -28.5))
    cb.draw_res(ax, "R1a", P["R1a"]["a"], P["R1a"]["b"], "R1a 220 (홈 건넘)", (x5 + 6.0, -14.55), ha="center")
    cb.draw_res(ax, "R1b", P["R1b"]["a"], P["R1b"]["b"], "R1b 220", (x5 + 9.9, -14.55), ha="left", to=(x5 + 9.3, -16.3))
    cb.draw_res(ax, "R2", P["R2"]["a"], P["R2"]["b"], "R2 39k", (x5 + 2.4, -18.6), ha="right")
    cb.draw_to92(ax, "Q1", P["Q1"], "Q1 MPS2222A\n평평한 면 → d 열", (x5 - 5.4, -17.9), ha="right", to=(x5 + 1.1, -16.3))
    for yid, b in (("J10", b5), ("J7", b8)):
        cb.draw_yw(ax, yid, lay["yw"][yid], b)
    cb.draw_tboard(ax, lay["tboard"], b15, {1, 3, 5, 6, 30, 31})
    xa, xb = ribbon_black_first(ax, b15, 13.0, "J4 40 핀 리본\n(젯슨 전원 끄고 꽂음)")
    cb.draw_host(ax, "J1", xa - 1.0, 13.0, 23.4, 15.0, xa - 0.2, xb + 0.2, "J1 Jetson Orin Nano 개발자 키트",
                 "40 핀 헤더 ← J4 리본, 검은 선 = 1 번 핀\n(이 리본 세트, 12-10 LED 시험으로 확인)\n"
                 "버스 7 = 핀 3 · 5 → J11 0x40\n핀 31 = GPIO11 = T형 실크 「P06」\n"
                 "CAM0 ← J3 FFC ← J2 IMX219 · DC ← 19 V")
    cb.DRAWN.update({"J2", "J3"})
    cb.draw_pca180(ax, "J11", 14.0, 10.5, "J11", {0, 1, 12, 13, 15})
    cb.T(ax, 13.4, 21.2, "J11 PCA9685 · 0x40\nch0 · 1 · 15 레이저\nch12 · 13 표적기", fs=6.4, fontweight="bold",
         ha="right", linespacing=1.15)                              # left of the board: servo cables cross above it
    cb.draw_servo(ax, "P8", SERVO_X["P8"], 25.0, "팔꿈치 (q2, 표적기)", "J11.c13", "S4")
    cb.draw_servo(ax, "P7", SERVO_X["P7"], 25.0, "어깨 (q1, 표적기)", "J11.c12", "S3")
    cb.draw_servo(ax, "J13", SERVO_X["J13"], 25.0, "tilt (팬틸트)", "J11.c1", "S2")
    cb.draw_servo(ax, "J12", SERVO_X["J12"], 25.0, "pan (팬틸트)", "J11.c0", "S1")
    cb.T(ax, SERVO_X["P8"] - 1.2, 31.4, "P7 · P8 는 실제로는 표적기에 달림 (선이 모자라면 서보 연장선)", fs=6.2,
         fontweight="bold")
    cb.draw_plug(ax, "J9", "J10.IN", (8.6, 5.4, 9.6, 3.6), "J9 9 V 1 A 어댑터\n(레이저 · arm)")
    cb.draw_plug(ax, "J6", "J7.IN", (37.4, 5.4, 9.6, 3.6), "J6 9 V 1 A 어댑터\n(서보 4 개)")
    cb.draw_laser(ax, "J14", 4.8, -20.6)
    cb.T(ax, 1.0, -30.8, "팬틸트 위 · 2 선 · 5 V · ≤ 40 mA\n(가정, 라벨 확인 전) — 첫 시험은\n레이저 대신 LED (§8)", fs=5.8,
         va="top", color=cb.GRAY)
    cb.label(ax, x5 + 5.6, 2.1, "J10 점퍼: 왼쪽 5V · 오른쪽 3.3V", fs=6.2, ha="center")
    cb.label(ax, b8.x0 + 1.6, 2.1, "J7 점퍼: 왼 5V · 오른 OFF", fs=6.0, ha="center")
    pos = cb.POS
    tr = cb.t_routes(boards, lay["tboard"], "J11", (49.2, 50.0, 50.8, 51.6), None)
    cb.place_wires(ax, lay, boards, {
        "W1": dict(tags=(0.5,)), "W2": dict(tags=(0.5,)), "W3": dict(tags=(0.5,)),
        "W4": dict(tags=(0.5,)), "W5": dict(tags=(0.5,)),
        "W6": dict(via=[(b15.x0 - 2.1, -16), (b15.x0 - 2.1, -20.5), (36.8, -20.5), (36.8, -23)], tags=(0.1, 0.62)),
        "W7": dict(via=[(b15.x0 + 11.8, -15), (b15.x0 + 11.8, -23.6), (34.2, -23.6)], tags=(0.12, 0.6)),
        "W8": dict(via=[(34.4, -19), (34.4, 3.0), (19.6, 3.0), (19.6, 16.4), (pos["J11.c15"][0], 16.4)], tags=(0.2, 0.62)),
        "W9": dict(via=tr["VCC"], tags=(0.1, 0.72)), "W10": dict(via=tr["SDA"], tags=(0.12, 0.74)),
        "W11": dict(via=tr["SCL"], tags=(0.14, 0.76)), "W12": dict(via=tr["GND"], tags=(0.16, 0.8)),
        "W13": dict(via=[(36.4, -17), (36.4, 7.3), (pos["J11.TV+"][0], 7.3)], tags=(0.25, 0.75)),
        "W14": dict(via=[(35.4, -18), (35.4, 6.0), (pos["J11.TGND"][0], 6.0)], tags=(0.3, 0.8)),
        "L+": dict(via=[(pos["J14.+"][0], -26.0)], lw=3.0, tags=(0.6,)),
        "L−": dict(via=[(pos["J14.-"][0], -15.6), (x5 - 1.0, -15.6)], lw=3.0, tags=(0.35,)),
    })
    cb.draw_inset(ax, 124.0, 30.6)
    rows = cb.wire_rows(lay, boards)
    cb.table(ax, 1.0, -37.0, "점퍼선 표 (번호 순서대로 꽂음 · 수 끝 = 빵판 구멍, 암 끝 = 모듈 핀 · 길이 = 그림 배치 + 2 cm)",
             ["번호", "색 (권장)", "종류", "시작", "끝", "길이", "역할"], rows,
             [0, 3.6, 8.6, 18.6, 44.0, 64.0, 69.5], fs=6.5, dy=1.4, width=117.0)
    prow = [("R4", "220 Ω", "빨 빨 갈 금", "J5 i17–i21", "3.3V_ARM ↔ GND 방전"),
            ("R3a · R3b", "220 Ω ×2", "빨 빨 갈 금", "J5 g17–g20 · h20–h23", "3.3V_ARM → 핀 31 직렬"),
            ("R5a", "39 kΩ", "주 흰 주 금", "J5 i23–i27", "핀 31 풀다운 (위 절반)"),
            ("R5b", "30 kΩ", "주 검 주 금", "J5 h27–h30", "핀 31 풀다운 (아래 절반)"),
            ("R1a · R1b", "220 Ω ×2", "빨 빨 갈 금", "J5 e16–g16 · h16–h19", "ch15 → Q1 베이스"),
            ("R2", "39 kΩ", "주 흰 주 금", "J5 d16–d20", "베이스 풀다운 → GND"),
            ("Q1", "MPS2222A", "평평한 면 → d 열", "J5 c15 C · c16 B · c17 E", "레이저 − 스위칭"),
            ("J4", "T-Cobbler", "가로대 = 1 번 줄 위 밖", "J15 c1~c20 · g1~g20", "+3.3V = c1, +5V = g1"),
            ("J10", "YwRobot", "왼 5V · 오른 3.3V", "J5 위쪽 끝", "버튼 = arm"),
            ("J7", "YwRobot", "왼 5V · 오른 OFF", "J8 위쪽 끝", "버튼 = 서보 4 개 차단"),
            ("P7 · P8", "MG90S", "플러그 통째로, 갈색 = 바깥 줄", "J11 ch12 · ch13", "표적기 어깨 · 팔꿈치 (J7 전원)")]
    cb.table(ax, 124.0, -37.0, "부품 자리 표 (다리 → 구멍)", ["부품", "값", "띠 · 방향", "구멍", "역할"], prow,
             [0, 6.6, 13.0, 27.4, 44.6], fs=6.3, width=68.0)
    n = wire_counts(lay)
    yb = cb.text_block(ax, 124.0, 13.0, "이 그림이 바꾸는 것 (제안 — 규칙 · 결정 기록 반영 전)", [
        "• 학생 요청 12-10: 표적기 서보 2 개도 젯슨이 맡음, 젯슨 헤더는 T형 보드 + 리본 (암-암 없음)",
        "• PCA9685 #2 없음 — 같은 버스에 두려면 A0 납땜이 필요한데 못 함 → PCA9685 하나가 채널을 나눔:\n"
        "   레이저 ch0 · ch1 · ch15, 표적기 ch12 · ch13 (학생 배선 12-11 03:26)",
        "• 서보 4 개 모두 플러그 통째로 J11 에, 서보 전원은 J7 하나 (학생 결정 12-11 02:02 · 02:03)\n"
        "   — 선을 나눠 P5 에 물린 표적기 서보는 12-11 01:58 ~ 02:01 시험에서 힘없이 안 움직였음",
        "• 빠짐: Pi 3B (P1) · 그 T형 P2 · 빵판 P11 · PCA9685 #2 (P6) · 동기 LED P9 · P10 ·\n"
        "   표적기 전원 P3 · P4 · P5 와 나눠 꽂던 점퍼 M1 ~ M7",
        "• 리본: 이 세트는 검은 선 = 1 번 (12-10 LED 시험). breadboard_jetson.png 의 「갈색 = 1 번」 은 틀림",
    ], fs=6.6, dy=1.3)
    yb = cb.text_block(ax, 124.0, yb - 1.2, "조립 순서 (어댑터 · 젯슨 전원 · 리본을 모두 뺀 상태에서)", [
        "① J5 · J8 · J15 는 breadboard_jetson.png 와 같은 구멍",
        "② 점퍼: J10 = 왼 5V · 오른 3.3V, J7 = 왼 5V · 오른 OFF → 각 빵판 위쪽 끝",
        "③ T형 J4 를 J15 에 (+3.3V = c1, +5V = g1) · J5 저항 · Q1 (부품 자리 표)",
        "④ 수-수 W1~W7, 단자대 W13 · W14 (나사 조임) · 암-수 W8~W12",
        "⑤ 서보 플러그 통째로: 레이저 S1 · S2 → ch0 · ch1, 표적기 S3 · S4 → ch12 · ch13\n"
        "    (네 개 모두 갈색 = 바깥 GND 줄)",
        "⑥ 리본: 젯슨이 꺼진 상태에서 검은 선 쪽을 젯슨 1 번 핀에, 40 핀이 다 덮였는지 확인",
        "⑦ 젯슨 켬 → i2cdetect -y -r 7 에 40 · 70 → 프로그램 실행 뒤에만 버튼",
    ], fs=6.6, dy=1.3)
    yb = cb.text_block(ax, 124.0, yb - 1.2, "전원 넣기 전 확인 (하나라도 아니면 넣지 않음)", [
        "□ 리본 검은 선 = 젯슨 1 번 (거꾸로면 젯슨 5 V 가 T형 GND 묶음을 거쳐 버스 1 SDA 등 7 핀으로)",
        "□ 서보 플러그 4 개 모두 갈색 = 바깥 줄 · ch15 (레이저 스위치) 엔 서보 없음",
        "□ T형 g1 · g2 (+5V) 엔 아무것도 없음",
        "□ PCA9685: VCC = 3.3 V 로직, 단자대 V+ = 서보 5 V (바꾸면 보드 손상)",
    ], fs=6.6, dy=1.3)
    cb.text_block(ax, 124.0, yb - 1.2, "가정 (실물이 다르면 실물을 따르고 알려 주세요)", [
        "• 레이저 · 표적기 프로그램이 PCA9685 하나를 같이 씀 → 코드 규칙이 필요 (채널을 나눠 가짐,\n"
        "   칩 재우기 · 초기화는 한쪽만) — 코드 수정은 따로 계획",
        "• J7 하나가 서보 4 개를 맡음 — 표적기 팔이 무거워 전류가 크면 전압이 처져 레이저 서보까지\n"
        "   떨 수 있음 (J7 전류 한계는 미측정) → 그런 증상이 보이면 전원 분리를 다시 봄",
        "• 서보 · 보드 위치와 선 길이는 그림 배치 — 표적기 서보 선은 실제 거리만큼 연장",
        f"• 점퍼선: 수-수 {n['mm'] + n['screw']} (단자대 2 포함) · 암-수 {n['fm']} (가진 것 10 개 남짓)",
    ], fs=6.6, dy=1.3)
    return fig


def main():
    n_bands = cb.check_bands()
    stats = check_all()
    print(f"reference: {stats['must']} intended connections present; substitution compared {stats['transform']} "
          f"terminal pairs: same-net answers kept inside each side, only the grounds and the servo 5 V joined across")
    print(f"breadboard: {stats['terms']} reference terminals, {stats['pairs']} pairs same-net answers match, "
          f"{stats['nets']} nets, {stats['holes']} holes used; {stats['supplies']} supplied nets")
    print(f"I2C: {', '.join(f'{p} bus {b} 0x{a:02x}' for p, (b, a) in stats['buses'].items())}; "
          f"J11 channels {stats['channels']}; wired T-board strips {stats['strips']}")
    print(f"T-board second column in h: {check_even_col_h()} layout still passes")
    print(f"resistor bands: {n_bands} resistors decode to circuit_full.CFG values")
    n_pc = positive_controls()
    print(f"positive controls: {n_pc}/{n_pc} caught")
    fig = draw(stats)
    missing = sorted(EXPECTED_PARTS - cb.DRAWN)
    assert not missing, f"parts not drawn: {missing}"
    fig.savefig(cb.OUT / OUT_NAME, dpi=110)
    plt.close(fig)
    n = wire_counts(INTEGRATED)
    print(f"{OUT_NAME}: {len(EXPECTED_PARTS)} parts drawn; jumpers male-male {n['mm'] + n['screw']}, "
          f"female-male {n['fm']}")
    print("ok")


if __name__ == "__main__":
    main()
