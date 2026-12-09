#!/usr/bin/env python3
"""Full wiring diagrams for the no-purchase build, one figure per side.

Jetson side: Orin + camera + T-board on the main breadboard, whose rails are fed by a laser-only YwRobot
  (its power button is the arm switch: one rail 5 V for the laser, one rail 3.3 V for the arm sense on pin 31),
  servo YwRobot on a small breadboard, PCA9685 #1 (ch0 pan, ch1 tilt, ch15 -> MPS2222A laser switch).
Mover side: Pi 3B + T-board + breadboard (YwRobot) + PCA9685 #2 (ch0 shoulder, ch1 elbow) + sync LED.

Basis: docs/parts-list.md (2026-12-01). Student requests 2026-12-01: build without buying the DPDT switch and
the 2N7000 (agent options A1 + L2), draw every part separately, draw the mover side as its own figure.
2026-12-09 (student approval 21:58, option X): the student holds no 1 kOhm resistor, so R1, R3 and the bleeder
are built from the held 220 Ohm parts (R1 = R3 = 220 + 220 in series, bleeder = one 220). The PCA9685 output HIGH
is now the NXP datasheet minimum (2.3 V), under which the old 1 kOhm base resistor no longer drives the base.
Solid outline = confirmed part, dashed = assumed part or pinout. A dot is a connection; a crossing drawn with
a white gap is not a connection.

The WIRES lists are both the drawing and the netlist the checks run on, so the two cannot drift apart.
Checks: header pins, one supply per net, one ground net per side, the intended connections, level-shifter
conditions on pin 31 (with and without the bleeder), MPS2222A base drive, LED current, every electrical row of
docs/parts-list.md drawn with its quantity, every drawn terminal wired or listed as unused.
Positive controls must fail the checks, otherwise exit 1.

Run: python3 docs/design/cad/circuit_full.py
  -> docs/design/images/circuit_full_jetson.png, docs/design/images/circuit_full_mover.png
"""
import copy
import importlib.util
import math
import re
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.patheffects as pe
import matplotlib.pyplot as plt
from matplotlib.patches import Circle, FancyBboxPatch, Polygon, Rectangle

HERE = Path(__file__).resolve().parent
_spec = importlib.util.spec_from_file_location("jetson_circuit_v11", HERE / "jetson_circuit.py")
jc = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(jc)          # main() is behind __main__: this loads the header table and helpers only
OUT = jc.OUT
PARTS_LIST = HERE.parents[1] / "parts-list.md"

# ---------------- design values ----------------
CFG = dict(
    # Jetson 40-pin header, BOARD numbers (pins 1 / 3 / 5 / 6 from 03 section 2, pin 31 = student 2026-11-21)
    j_pin_pca_vcc=1, j_pin_sda=3, j_pin_scl=5, j_pin_pca_gnd=6, j_pin_rail_gnd=30, j_pin_arm=31,
    # laser switch: PCA9685 #1 ch15 -> R1a + R1b (series) -> MPS2222A base, R2 base pull-down
    pca_ch_laser=15, r1_base=(220.0, 220.0), r2_base_pd=39e3,
    # arm sense: laser YwRobot 3.3 V rail -> R3a + R3b (series) -> pin 31; R5 = 39 k + 30 k to GND;
    # bleeder R4 = one 220 on the rail. Series tuples are summed, the bleeder tuple is taken in parallel.
    r3_arm_series=(220.0, 220.0), r4_bleed=(220.0,), r5_arm_pd=(39e3, 30e3),
    # Pi 40-pin header (sync LED pins 11 / 9 = agent proposal 2026-11-22, not decided)
    p_pin_pca_vcc=1, p_pin_sda=3, p_pin_scl=5, p_pin_pca_gnd=6, p_pin_led=11, p_pin_led_gnd=9,
    r_led=(220.0,),            # held, bands red-red-brown-gold read by the student, not measured (student 2026-12-01 18:18)
)

V33 = jc.V33
R_TXB_MAX = jc.R_TXB      # TXB0108 4 kOhm series, 4.5 kOhm incl. variation (v1.1 basis)
R_TXB_NOM = 4.0e3
R_TXB_MIN = 3.5e3         # assumption: 4 kOhm - 0.5 kOhm; the smallest value is the strongest hold, the worst case
# onsemi MPS2222/D Rev. 3 (Mar 2007), MPS2222A rows, read 2026-12-01 (same four values as P2N2222A Rev. 7 used before)
HFE_MIN = 50              # hFE min at IC 150 mA, VCE 1 V (the lowest-VCE row; 75 at 10 mA but VCE 10 V)
VBE_PESSIMISTIC = 1.2     # VBE(sat) max at IC 150 mA / IB 15 mA, used as a pessimistic VBE at 40 mA
VCE_SAT_MAX = 0.3         # VCE(sat) max at IC 150 mA / IB 15 mA
PD_MAX = 0.625            # total device dissipation at TA 25 C, TO-92
I_LASER = 40e-3           # assumption: laser module label not read yet
DRIVE_MARGIN = 1.5        # assumption: base current >= 1.5 x IC / hFE_min
# NXP PCA9685 product data sheet Rev. 4 (16 April 2015), read 2026-12-09:
#   Table 14 LED driver outputs: VOH min 2.3 V at IOH 10 mA, VDD 3.0 V (rows only for VDD 2.3 / 3.0 / 4.5 V)
#   page 1: "totem pole with a 25 mA sink, 10 mA source capability at 5 V"; Table 13: IO(LEDn) max 25 mA
#   Table 6: MODE2 default OUTDRV = 1 (totem pole), INVRT = 0 = Table 12 "optimum" for an external NPN driver
V_OH_PCA = 2.3            # worst case: our VDD 3.3 V > 3.0 V and our current < 10 mA (assumption: VOH falls as IOH rises)
V_OH_PCA_MAX = 3.3        # the output cannot rise above its VDD (Jetson 3.3 V pin)
VBE_LOW = 0.6             # assumption: smallest VBE at a few mA of base current, for the largest source current
R_PCA_SERIES = 220.0      # Adafruit guide: 220 Ohm in series with every PWM pin -> present in the base-current case
R_PCA_SERIES_MIN = 0.0    # the student's module is not checked for that resistor -> absent in the max-current case
I_PCA_SRC_MAX = 10e-3     # NXP page 1 (at 5 V) and Table 14 (VOH row at IOH 10 mA, VDD 3.0 V)
P_RES_MAX = 0.125         # assumption: 1/8 W, the smallest held resistors (1/4 W parts have twice this)
R3_MIN = 330.0            # parts-resistors section 4: keeps the current small if pin 31 is set as an output by mistake
VF_RED = 2.0              # red LED forward voltage, typical value (not measured)
I_PI_PIN_MAX = 16e-3      # Raspberry Pi per-pin figure commonly quoted (assumption, not checked)
I_LED_MIN = 1e-3          # assumption: dimmer than this is hard to see in a short exposure
YW_OUT_MAX = 0.7          # YwRobot 545043 output below 700 mA (2026-11-22 notes)

# Raspberry Pi 40-pin header (standard pinout), BOARD pin -> (name, kind)
PI_HEADER = {
    1: ("3V3", "3v3"), 2: ("5V", "5v"), 3: ("GPIO2 · SDA1", "i2c"), 4: ("5V", "5v"), 5: ("GPIO3 · SCL1", "i2c"),
    6: ("GND", "gnd"), 7: ("GPIO4", "gpio"), 8: ("GPIO14 · TXD", "uart"), 9: ("GND", "gnd"),
    10: ("GPIO15 · RXD", "uart"), 11: ("GPIO17", "gpio"), 12: ("GPIO18", "gpio"), 13: ("GPIO27", "gpio"),
    14: ("GND", "gnd"), 15: ("GPIO22", "gpio"), 16: ("GPIO23", "gpio"), 17: ("3V3", "3v3"), 18: ("GPIO24", "gpio"),
    19: ("GPIO10 · MOSI", "gpio"), 20: ("GND", "gnd"), 21: ("GPIO9 · MISO", "gpio"), 22: ("GPIO25", "gpio"),
    23: ("GPIO11 · SCLK", "gpio"), 24: ("GPIO8 · CE0", "gpio"), 25: ("GND", "gnd"), 26: ("GPIO7 · CE1", "gpio"),
    27: ("ID_SD", "id"), 28: ("ID_SC", "id"), 29: ("GPIO5", "gpio"), 30: ("GND", "gnd"), 31: ("GPIO6", "gpio"),
    32: ("GPIO12", "gpio"), 33: ("GPIO13", "gpio"), 34: ("GND", "gnd"), 35: ("GPIO19", "gpio"),
    36: ("GPIO16", "gpio"), 37: ("GPIO26", "gpio"), 38: ("GPIO20", "gpio"), 39: ("GND", "gnd"), 40: ("GPIO21", "gpio"),
}


def par(*rs):
    return 1.0 / sum(1.0 / r for r in rs)


def jetson_bcm():
    """BOARD pin -> BCM number from the installed Jetson.GPIO table (None if the library is missing)."""
    spec = importlib.util.find_spec("Jetson.GPIO") if importlib.util.find_spec("Jetson") else None
    if spec is None or not spec.submodule_search_locations:
        return None
    path = Path(spec.submodule_search_locations[0]) / "gpio_pin_data.py"
    mspec = importlib.util.spec_from_file_location("_gpio_pin_data", path)
    mod = importlib.util.module_from_spec(mspec)
    mspec.loader.exec_module(mod)
    return {t[3]: t[4] for t in mod.JETSON_ORIN_NX_PIN_DEFS}


# T-Cobbler Plus V2.2 silk by header pin, copied from the student's photo (2026-12-09); circuit_breadboard.py
# checks it against PI_HEADER
TB_SILK = {1: "+3.3V", 2: "+5V", 3: "P02(SDA1)", 4: "+5V", 5: "P03(SCL1)", 6: "GND", 7: "P04(CLK0)",
           8: "(TXD)P14", 9: "GND", 10: "(RXD)P15", 11: "P17", 12: "P18", 13: "P27", 14: "GND", 15: "P22",
           16: "P23", 17: "3.3V", 18: "P24", 19: "P10(MOSI)", 20: "GND", 21: "P09(MISO)", 22: "P25",
           23: "P11(SCLK)", 24: "(CE0)P08", 25: "GND", 26: "(CE1)P07", 27: "DAT(IDSD)", 28: "(IDSC)CLK",
           29: "P05", 30: "GND", 31: "P06", 32: "P12", 33: "P13", 34: "GND", 35: "P19", 36: "P16", 37: "P26",
           38: "P20", 39: "GND", 40: "P21"}


def tboard_silk(pin):
    """Name printed on the T-Cobbler Plus V2.2 next to a header pin (student's photo 2026-12-09)."""
    return TB_SILK[pin]


# ---------------- calculations ----------------
def calc(c):
    r1, r3, r5 = sum(c["r1_base"]), sum(c["r3_arm_series"]), sum(c["r5_arm_pd"])
    r4 = par(*c["r4_bleed"]) if c["r4_bleed"] else math.inf
    v = {}
    # arm ON: rail at 3.3 V drives pin 31 through R3 while the shifter (if there) holds LOW through R_TXB
    v["arm_hi"] = V33 * par(R_TXB_MIN, r5) / (r3 + par(R_TXB_MIN, r5))
    # arm OFF: rail pulled to 0 V by the bleeder; pin 31 sees R3 + R4 and R5 to GND against the shifter holding HIGH.
    # Without a bleeder the rail floats and only R5 pulls down.
    r_down = par(r3 + r4, r5) if math.isfinite(r4) else r5
    for tag, rt in (("min", R_TXB_MIN), ("nom", R_TXB_NOM), ("max", R_TXB_MAX)):
        v[f"arm_lo_{tag}"] = V33 * r_down / (r_down + rt)
    v["arm_lo_nobleed"] = V33 * r5 / (r5 + R_TXB_MIN)
    v["arm_drive"] = V33 / r3
    v["bleed_ma"] = V33 / r4 * 1e3 if math.isfinite(r4) else 0.0
    # laser switch: PCA9685 ch15 (VCC 3.3 V) -> 220 Ohm on board (if there) -> R1a + R1b -> base, R2 to GND.
    # Smallest base current: lowest VOH, highest VBE, board resistor present. Largest source current: VOH = VDD,
    # low VBE, board resistor absent.
    v["i_src"] = (V_OH_PCA - VBE_PESSIMISTIC) / (R_PCA_SERIES + r1)
    v["i_b"] = v["i_src"] - VBE_PESSIMISTIC / c["r2_base_pd"]
    v["i_b_need"] = DRIVE_MARGIN * I_LASER / HFE_MIN
    v["i_src_max"] = (V_OH_PCA_MAX - VBE_LOW) / (R_PCA_SERIES_MIN + r1)
    # largest power in one resistor of each group (series parts share the current, bleeder parts the voltage)
    v["p_r1"] = v["i_src_max"] ** 2 * max(c["r1_base"])
    v["p_r3"] = (V33 / r3) ** 2 * max(c["r3_arm_series"])
    v["p_r4"] = V33 ** 2 / min(c["r4_bleed"]) if c["r4_bleed"] else 0.0
    v["p_q"] = I_LASER * VCE_SAT_MAX
    v["led_ma"] = tuple((V33 - VF_RED) / r * 1e3 for r in c["r_led"])
    v["yw_l_ma"] = (I_LASER + V33 / r4 + V33 / r3) * 1e3 if math.isfinite(r4) else I_LASER * 1e3
    return v


def check_values(c):
    H = jc.HEADER
    name, kind = H[c["j_pin_arm"]]
    assert kind == "gpio" and name.startswith("GPIO") and c["j_pin_arm"] not in jc.PWM_PINS, \
        f"Jetson pin {c['j_pin_arm']} is not a plain GPIO"
    assert H[c["j_pin_pca_vcc"]][1] == "3v3", "PCA9685 #1 VCC must be a 3.3 V pin"
    for k in ("j_pin_pca_gnd", "j_pin_rail_gnd"):
        assert H[c[k]][1] == "gnd", f"{k}={c[k]} is not a GND pin"
    assert (c["j_pin_sda"], c["j_pin_scl"]) == (3, 5), "PCA9685 #1 must use I2C bus 7 (pins 3 / 5)"
    jp = [v for k, v in c.items() if k.startswith("j_pin_")]
    assert len(jp) == len(set(jp)), "a Jetson header pin is used twice"
    assert c["pca_ch_laser"] not in (0, 1) and 0 <= c["pca_ch_laser"] <= 15, "laser channel clashes with the servos"
    pname, pkind = PI_HEADER[c["p_pin_led"]]
    assert pkind == "gpio", f"Pi pin {c['p_pin_led']} is not a GPIO"
    assert PI_HEADER[c["p_pin_led_gnd"]][1] == "gnd" and PI_HEADER[c["p_pin_pca_gnd"]][1] == "gnd", "Pi GND pin"
    assert PI_HEADER[c["p_pin_pca_vcc"]][1] == "3v3", "PCA9685 #2 VCC must be a 3.3 V pin"
    assert (c["p_pin_sda"], c["p_pin_scl"]) == (3, 5), "PCA9685 #2 must use I2C bus 1 (pins 3 / 5)"
    pp = [v for k, v in c.items() if k.startswith("p_pin_")]
    assert len(pp) == len(set(pp)), "a Pi header pin is used twice"
    r5 = sum(c["r5_arm_pd"])
    assert r5 > jc.R_PULL_MIN, f"pin 31 pull-down {r5:.0f} Ohm must exceed 50 kOhm (TXB0108)"
    r3 = sum(c["r3_arm_series"])
    assert r3 >= R3_MIN, f"R3 {r3:.0f} Ohm below {R3_MIN:.0f} Ohm"
    v = calc(c)
    assert v["arm_drive"] >= jc.I_DRIVE_MIN, f"arm drive {v['arm_drive'] * 1e3:.2f} mA below 2 mA"
    assert v["arm_hi"] >= jc.VIH_FRAC * V33, f"arm ON pin 31 {v['arm_hi']:.2f} V below VIH"
    assert v["arm_lo_min"] <= jc.VIL_FRAC * V33, f"arm OFF pin 31 {v['arm_lo_min']:.2f} V above VIL"
    assert v["i_b"] >= v["i_b_need"], f"base {v['i_b'] * 1e3:.2f} mA below {v['i_b_need'] * 1e3:.2f} mA"
    assert v["i_src_max"] <= I_PCA_SRC_MAX, f"PCA9685 source up to {v['i_src_max'] * 1e3:.2f} mA above 10 mA"
    for k in ("p_r1", "p_r3", "p_r4"):
        assert v[k] <= P_RES_MAX, f"{k} {v[k] * 1e3:.0f} mW above {P_RES_MAX * 1e3:.0f} mW"
    assert v["p_q"] <= PD_MAX, "MPS2222A dissipation above rating"
    for ma in v["led_ma"]:
        assert I_LED_MIN * 1e3 <= ma <= I_PI_PIN_MAX * 1e3, f"LED {ma:.1f} mA outside {I_LED_MIN * 1e3:.0f}..16 mA"
    assert v["yw_l_ma"] < YW_OUT_MAX * 1e3, "laser YwRobot load above its output"
    return v


# ---------------- parts and netlist ----------------
# id -> (figure, short name, confirmed). Every id must be drawn and every electrical row of parts-list.md mapped.
PARTS = {
    "J1": ("jetson", "Jetson Orin Nano 개발자 키트", True), "J2": ("jetson", "IMX219 130°", True),
    "J3": ("jetson", "15↔22 핀 FFC", True), "J4": ("jetson", "T형 GPIO 확장 보드 + 리본", True),
    "J5": ("jetson", "400 구멍 브레드보드 (레이저 · arm)", True), "J6": ("jetson", "9 V 1 A 어댑터 (서보)", True),
    "J7": ("jetson", "YwRobot 545043 (서보)", True), "J8": ("jetson", "400 구멍 브레드보드 (서보 전원)", True),
    "J9": ("jetson", "9 V 1 A 어댑터 (레이저 · arm)", True), "J10": ("jetson", "YwRobot 545043 (레이저 · arm)", True),
    "J11": ("jetson", "PCA9685 #1", False), "J12": ("jetson", "MG90S pan", True), "J13": ("jetson", "MG90S tilt", True),
    "J14": ("jetson", "레이저 모듈", False), "Q1": ("jetson", "MPS2222A", True),
    "R1a": ("jetson", "220 Ω", True), "R1b": ("jetson", "220 Ω", True), "R2": ("jetson", "39 kΩ", True),
    "R3a": ("jetson", "220 Ω", True), "R3b": ("jetson", "220 Ω", True), "R4": ("jetson", "220 Ω", True),
    "R5a": ("jetson", "39 kΩ", True), "R5b": ("jetson", "30 kΩ", True),
    "P1": ("mover", "Raspberry Pi 3B", True), "P2": ("mover", "T형 GPIO 확장 보드 + 리본", True),
    "P3": ("mover", "400 구멍 브레드보드 (서보 전원)", True), "P4": ("mover", "9 V 1 A 어댑터", True),
    "P5": ("mover", "YwRobot 545043", True), "P6": ("mover", "PCA9685 #2", False),
    "P7": ("mover", "MG90S 어깨", True), "P8": ("mover", "MG90S 팔꿈치", True),
    "P9": ("mover", "빨간 LED (다리 2 개)", True), "P10": ("mover", "LED 저항 220 Ω", True),
    "J15": ("jetson", "400 구멍 브레드보드 (T형 보드)", True), "P11": ("mover", "400 구멍 브레드보드 (T형 보드)", True),
}
# parts-list.md row name -> groups of drawn ids (one group per counted unit). Rows not here must be NON_ELECTRICAL.
PARTS_MAP = {
    "IMX219 8 MP 130° 고정 초점 CSI 카메라": [("J2",)],
    "15 핀 ↔ 22 핀 CSI 케이블": [("J3",)],
    "MG90S 서보": [("J12",), ("J13",), ("P7",), ("P8",)],
    "PCA9685 16 채널 서보 드라이버 #1": [("J11",)],
    "PCA9685 #2": [("P6",)],
    "9 V 1 A 어댑터 + YwRobot 545043 브레드보드 전원 모듈": [("J6", "J7"), ("J9", "J10"), ("P4", "P5")],
    "레이저 모듈": [("J14",)],
    "MPS2222A": [("Q1",)],
    "220 Ω 저항 2 개 직렬 (440 Ω)": [("R1a", "R1b"), ("R3a", "R3b")],
    "220 Ω 방전 저항": [("R4",)],
    "39 kΩ 저항": [("R2",)],
    "39 kΩ + 30 kΩ 직렬 (약 70 kΩ)": [("R5a", "R5b")],
    "동기 LED (다리 2 개)": [("P9",)],
    "동기 LED 저항 220 Ω": [("P10",)],
    "T형 GPIO 확장 보드 + 리본 케이블": [("J4",), ("P2",)],
    "400 구멍 브레드보드": [("J5",), ("J8",), ("J15",), ("P3",), ("P11",)],
}
WIRE_ROW = "점퍼선 (수-수 · 암-수 등)"     # every drawn wire
NON_ELECTRICAL = {
    "체커보드 인쇄물", "팬틸트 브래킷 (MG90S 용)", "주황 탁구공 Ø40", "나무 막대", "나무 꼬치",
    "나무 블록 약 50 × 45 × 10 mm", "바닥판 약 113 × 30 cm", "배경판 무광 흰색", "삼각 보강재",
    "카메라 받침판 약 20 × 26 cm + 팬틸트 선반", "목재 나사 · 양면 폼테이프 · 케이블타이 · 글루건",
}

# Wires: (kind, a, b, via). a / b = "PART.TERM" or "PART.RAIL@x" (a point on a breadboard rail).
# kind "plug" = a lead pushed into the same breadboard strip: in the netlist, not drawn as a line.
# kind "ffc" / "ribbon" = multi-wire cables: drawn, not in the netlist (the T-board terminals are the header pins).
WIRES = {
    "jetson": [
        ("ffc", "J2.FFC", "J1.CSI", []),
        ("ribbon", "J1.HDR", "J4.RIB", [(8.4, 22.9), (8.4, 16.2), (15.3, 16.2)]),
        ("dc", "J6.OUT", "J7.IN", []),
        ("dc", "J9.OUT", "J10.IN", []),
        # rails of the main breadboard are fed by the laser YwRobot
        ("plug", "J10.T+", "J5.T3V3@6.6", []), ("plug", "J10.T-", "J5.TGND@6.6", []),
        ("plug", "J10.B-", "J5.BGND@6.6", []), ("plug", "J10.B+", "J5.B5V@6.6", []),
        ("plug", "J7.P", "J8.S5V@15.8", []), ("plug", "J7.N", "J8.SGND@15.8", []),
        # servo power to the PCA9685 #1 terminal block
        ("5v", "J8.S5V@23.2", "J11.TV+", [(25.0, 19.2)]),
        ("gnd", "J8.SGND@23.2", "J11.TGND", [(26.6, 22.4)]),
        # T-board -> PCA9685 #1 control header
        ("gnd", "J4.p6", "J11.GND", []), ("i2c", "J4.p5", "J11.SCL", []),
        ("i2c", "J4.p3", "J11.SDA", []), ("3v3", "J4.p1", "J11.VCC", []),
        # common ground: Jetson pin 30 -> lower GND rail
        ("gnd", "J4.p30", "J5.BGND@14.2", []),
        # arm sense: bleeder on the 3.3 V rail, R3a + R3b to pin 31, R5a + R5b to GND
        ("plug", "R4.a", "J5.T3V3@7.7", []), ("plug", "R4.b", "J5.TGND@7.7", []),
        ("plug", "R3a.a", "J5.T3V3@11.4", []), ("plug", "R3a.b", "R3b.a", []),
        ("sig", "J4.p31", "R3b.b", []),
        ("plug", "R3b.b", "R5a.a", []), ("plug", "R5a.b", "R5b.a", []), ("plug", "R5b.b", "J5.BGND@11.4", []),
        # laser switch
        ("sig", "J11.c15", "R1b.b", [(26.0, 6.8)]), ("plug", "R1a.b", "R1b.a", []),
        ("sig", "Q1.B", "R1a.a", []), ("plug", "R1a.a", "R2.a", []), ("plug", "R2.b", "J5.BGND@20.4", []),
        ("gnd", "Q1.E", "J5.BGND@18.7", []),
        ("5v", "J5.B5V@21.8", "J14.+", []),
        ("lsw", "J14.-", "Q1.C", [(23.4, 8.2), (18.7, 8.2)]),
        # servos
        ("s_sig", "J11.c0P", "J12.S", []), ("s_plus", "J11.c0V", "J12.V", []), ("s_gnd", "J11.c0G", "J12.G", []),
        ("s_sig", "J11.c1P", "J13.S", []), ("s_plus", "J11.c1V", "J13.V", []), ("s_gnd", "J11.c1G", "J13.G", []),
    ],
    "mover": [
        ("ribbon", "P1.HDR", "P2.RIB", [(8.4, 19.0), (8.4, 14.6), (14.3, 14.6)]),
        ("dc", "P4.OUT", "P5.IN", []),
        ("plug", "P5.P", "P3.T5V@6.6", []), ("plug", "P5.N", "P3.TGND@6.6", []),
        ("5v", "P3.T5V@21.8", "P6.TV+", [(24.6, 11.6)]),
        ("gnd", "P3.TGND@21.8", "P6.TGND", [(26.2, 12.6)]),
        ("gnd", "P2.p6", "P6.GND", []), ("i2c", "P2.p5", "P6.SCL", []),
        ("i2c", "P2.p3", "P6.SDA", []), ("3v3", "P2.p1", "P6.VCC", []),
        ("plug", "P2.p11", "P10.a", []),
        ("sig", "P10.b", "P9.A", []),
        ("gnd", "P9.K", "P2.p9", []),
        ("s_sig", "P6.c0P", "P7.S", []), ("s_plus", "P6.c0V", "P7.V", []), ("s_gnd", "P6.c0G", "P7.G", []),
        ("s_sig", "P6.c1P", "P8.S", []), ("s_plus", "P6.c1V", "P8.V", []), ("s_gnd", "P6.c1G", "P8.G", []),
    ],
}
CABLE_KINDS = {"ffc", "ribbon"}
# connections inside a board or module (not drawn)
INTERNAL = {
    "jetson": [("J4.p6", "J4.p30"),                       # Jetson GND pins are one ground
               ("J10.T-", "J10.B-"),                      # YwRobot: both rail pairs share GND
               ("J11.GND", "J11.TGND"), ("J11.TGND", "J11.c0G"), ("J11.TGND", "J11.c1G"),
               ("J11.TV+", "J11.c0V"), ("J11.TV+", "J11.c1V"), ("J11.TV+", "J11.V+")],
    "mover": [("P2.p6", "P2.p9"),
              ("P6.GND", "P6.TGND"), ("P6.TGND", "P6.c0G"), ("P6.TGND", "P6.c1G"),
              ("P6.TV+", "P6.c0V"), ("P6.TV+", "P6.c1V"), ("P6.TV+", "P6.V+")],
}
SOURCES = {
    "jetson": {"J4.p1": "Jetson 3.3 V", "J10.T+": "레이저 YwRobot 3.3 V", "J10.B+": "레이저 YwRobot 5 V",
               "J7.P": "서보 YwRobot 5 V", "J6.OUT": "어댑터 A 9 V", "J9.OUT": "어댑터 B 9 V"},
    "mover": {"P2.p1": "Pi 3.3 V", "P5.P": "표적기 YwRobot 5 V", "P4.OUT": "어댑터 C 9 V"},
}
GROUND = {
    "jetson": ["J4.p6", "J4.p30", "J5.TGND", "J5.BGND", "J7.N", "J8.SGND", "J10.T-", "J10.B-", "J11.GND",
               "J11.TGND", "J12.G", "J13.G", "Q1.E", "R2.b", "R4.b", "R5b.b"],
    "mover": ["P2.p6", "P2.p9", "P3.TGND", "P5.N", "P6.GND", "P6.TGND", "P7.G", "P8.G", "P9.K"],
}
# the intended connections, each pair must share a net
MUST = {
    "jetson": [("J4.p31", "R3b.b"), ("J4.p31", "R5a.a"), ("R3a.a", "J10.T+"), ("R3a.b", "R3b.a"), ("R4.a", "J10.T+"),
               ("Q1.B", "R1a.a"), ("Q1.B", "R2.a"), ("R1a.b", "R1b.a"), ("R1b.b", "J11.c15"), ("J14.+", "J10.B+"),
               ("J14.-", "Q1.C"),
               ("J11.TV+", "J7.P"), ("J11.VCC", "J4.p1"), ("J11.SDA", "J4.p3"), ("J11.SCL", "J4.p5"),
               ("J12.S", "J11.c0P"), ("J13.S", "J11.c1P"), ("J12.V", "J7.P"), ("J13.V", "J7.P"),
               ("R5a.b", "R5b.a"), ("J6.OUT", "J7.IN"), ("J9.OUT", "J10.IN")],
    "mover": [("P10.a", "P2.p11"), ("P10.b", "P9.A"), ("P6.TV+", "P5.P"), ("P6.VCC", "P2.p1"),
              ("P6.SDA", "P2.p3"), ("P6.SCL", "P2.p5"), ("P7.S", "P6.c0P"), ("P8.S", "P6.c1P"),
              ("P7.V", "P5.P"), ("P8.V", "P5.P"), ("P4.OUT", "P5.IN")],
}
UNUSED = {"J11.OE", "J11.V+", "P6.OE", "P6.V+"}     # drawn, deliberately left open


def tname(spec):
    return spec.split("@")[0]


def build_nets(fig, wires=None, internal=None):
    wires = WIRES[fig] if wires is None else wires
    internal = INTERNAL[fig] if internal is None else internal
    parent = {}

    def find(a):
        parent.setdefault(a, a)
        while parent[a] != a:
            parent[a] = parent[parent[a]]
            a = parent[a]
        return a

    def union(a, b):
        parent[find(a)] = find(b)

    for kind, a, b, _ in wires:
        if kind not in CABLE_KINDS:
            union(tname(a), tname(b))
    for a, b in internal:
        union(a, b)
    nets = {}
    for t in list(parent):
        nets.setdefault(find(t), set()).add(t)
    return find, nets


def check_netlist(fig, wires=None, internal=None):
    find, nets = build_nets(fig, wires, internal)
    for root, members in nets.items():
        srcs = sorted({SOURCES[fig][t] for t in members if t in SOURCES[fig]})
        assert len(srcs) <= 1, f"{fig}: two supplies on one net: {srcs}"
    g0 = find(GROUND[fig][0])
    for t in GROUND[fig]:
        assert find(t) == g0, f"{fig}: {t} is not on the common ground net"
    assert not any(t in SOURCES[fig] for t in nets[g0]), f"{fig}: a supply is shorted to ground"
    for a, b in MUST[fig]:
        assert find(a) == find(b), f"{fig}: {a} and {b} are not connected"
    return len(nets), sum(len(m) for m in nets.values())


def read_parts_list():
    rows, section = [], None
    for line in PARTS_LIST.read_text(encoding="utf-8").splitlines():
        m = re.match(r"^## (\d+)\.", line)
        if m:
            section = int(m.group(1))
            continue
        if section and section >= 1 and line.startswith("| ") and not line.startswith("| 부품") \
                and not line.startswith("|---"):
            cells = [c.strip() for c in line.strip().strip("|").split("|")]
            rows.append((cells[0], cells[1]))
    return rows


def check_parts_list(parts=None, parts_map=None):
    parts = PARTS if parts is None else parts
    parts_map = PARTS_MAP if parts_map is None else parts_map
    rows = read_parts_list()
    names = [n for n, _ in rows]
    assert len(names) == len(set(names)), "parts-list.md has two rows with the same name"
    used = set()
    for name, qty in rows:
        if name in NON_ELECTRICAL or name == WIRE_ROW:
            continue
        assert name in parts_map, f"parts-list row not drawn or not mapped: {name}"
        m = re.match(r"\s*(\d+)", qty)
        assert m, f"{name}: quantity '{qty}' has no number"
        groups = parts_map[name]
        assert int(m.group(1)) == len(groups), f"{name}: list says {qty}, drawing has {len(groups)}"
        for g in groups:
            for pid in g:
                assert pid in parts, f"{name}: part {pid} is not in the drawing"
                used.add(pid)
    assert set(parts_map) <= set(names), f"mapped rows missing from parts-list.md: {set(parts_map) - set(names)}"
    unmapped = set(parts) - used - {"J1", "P1"}          # boards are outside the parts list (student 2026-11-08)
    assert not unmapped, f"drawn parts with no parts-list row: {sorted(unmapped)}"
    return len(rows), sum(1 for n in names if n in parts_map), len(used)


def crosscheck_headers():
    """Pi pinout vs Jetson header: same power / ground pins, and Jetson.GPIO's BCM column = Pi GPIO numbers."""
    fields = 0
    for kind in ("3v3", "5v", "gnd"):
        a = {p for p, (_, k) in jc.HEADER.items() if k == kind}
        b = {p for p, (_, k) in PI_HEADER.items() if k == kind}
        assert a == b, f"{kind} pins differ between the Jetson and Pi tables: {sorted(a ^ b)}"
        fields += len(a)
    bcm = jetson_bcm()
    if bcm is None:
        print("BCM cross-check skipped (Jetson.GPIO not installed)")
        return fields
    for pin, n in bcm.items():
        name = PI_HEADER[pin][0]
        assert name.startswith(f"GPIO{n} ") or name == f"GPIO{n}", f"pin {pin}: Pi {name} vs Jetson BCM {n}"
        fields += 1
    assert bcm[CFG["j_pin_arm"]] == 6, "pin 31 should read GPIO6 on the T-board"
    print(f"header cross-check: {fields} fields match (power / ground sets + {len(bcm)} BCM numbers)")
    return fields


def positive_controls():
    def wires_without(fig, pred):
        return [w for w in WIRES[fig] if not pred(w)]

    controls = [
        ("no bleeder on the 3.3 V rail", lambda: check_values({**CFG, "r4_bleed": ()})),
        ("pin 31 pull-down 10 kOhm", lambda: check_values({**CFG, "r5_arm_pd": (10e3,)})),
        ("base resistor 10 kOhm", lambda: check_values({**CFG, "r1_base": (10e3,)})),
        ("base resistor 1 kOhm (the old value, datasheet VOH)", lambda: check_values({**CFG, "r1_base": (1e3,)})),
        ("one 220 Ohm base resistor, no board resistor", lambda: check_values({**CFG, "r1_base": (220.0,)})),
        ("bleeder 47 Ohm (resistor power)", lambda: check_values({**CFG, "r4_bleed": (47.0,)})),
        ("LED resistor 47 Ohm", lambda: check_values({**CFG, "r_led": (47.0,)})),
        ("LED on Pi pin 9 (GND)", lambda: check_values({**CFG, "p_pin_led": 9, "p_pin_led_gnd": 6})),
        ("Jetson 3.3 V pin wired to the arm rail",
         lambda: check_netlist("jetson", WIRES["jetson"] + [("3v3", "J4.p1", "J5.T3V3@12.0", [])])),
        ("pin 30 ground wire missing",
         lambda: check_netlist("jetson", wires_without("jetson", lambda w: w[1] == "J4.p30"))),
        ("SDA and SCL swapped",
         lambda: check_netlist("jetson", [w if w[1] not in ("J4.p5", "J4.p3") else
                                          ("i2c", w[1], "J11.SDA" if w[1] == "J4.p5" else "J11.SCL", [])
                                          for w in WIRES["jetson"]])),
        ("LED cathode not grounded", lambda: check_netlist("mover", wires_without("mover", lambda w: w[1] == "P9.K"))),
        ("sync LED missing from the drawing",
         lambda: check_parts_list({k: v for k, v in PARTS.items() if k != "P9"})),
        ("220 Ohm series row count off by one",
         lambda: check_parts_list(parts_map={**PARTS_MAP, "220 Ω 저항 2 개 직렬 (440 Ω)": [("R1a", "R1b")]})),
    ]
    for label, fn in controls:
        try:
            fn()
        except AssertionError as e:
            print(f"positive control caught: {label} -> {e}")
        else:
            print(f"positive control NOT caught: {label}")
            sys.exit(1)
    return len(controls)


# ---------------- drawing ----------------
INK, GRAY = jc.INK, jc.GRAY
RED, ORANGE, BLUE, GREEN, PURPLE = "#d62828", "#e07a2f", "#1f5fd6", "#2a9d8f", "#7b2cbf"
COL = {"5v": RED, "3v3": ORANGE, "gnd": INK, "i2c": BLUE, "sig": GREEN, "lsw": PURPLE, "dc": "#555555",
       "s_sig": jc.W_SIG, "s_plus": jc.W_PLUS, "s_gnd": jc.W_GND, "ffc": "#3a9d5d", "ribbon": "#a8a8a8"}
LW = {"ffc": 4.5, "ribbon": 8.0, "dc": 2.8}
TERMS, RAILS = {}, {}


def reg(pid, **terms):
    TERMS.setdefault(pid, {}).update({k.replace("_plus", "+").replace("_minus", "-"): v for k, v in terms.items()})


def pos(spec):
    pid, rest = spec.split(".", 1)
    if "@" in rest:
        name, x = rest.split("@")
        y, x0, x1 = RAILS[pid][name]
        x = float(x)
        assert x0 - 1e-6 <= x <= x1 + 1e-6, f"{spec}: point outside the rail"
        return (x, y)
    return TERMS[pid][rest]


def txt(ax, x, y, s, fs=7.6, color=INK, **kw):
    kw.setdefault("va", "center")
    ax.text(x, y, s, fontsize=fs, color=color, zorder=6, **kw)


def part_box(ax, pid, x, y, w, h, title, body="", fc="#eef3ff", ec=BLUE, fs=9, body_fs=7.4, title_dy=0.16):
    ls = "-" if PARTS[pid][2] else "--"
    jc.box(ax, x, y, w, h, f"{pid} {title}" if title else "", body, fc=fc, ec=ec, fs=fs, ls=ls, body_fs=body_fs,
           title_dy=title_dy)


def rail(ax, pid, name, y, x0, x1, color, label, lx):
    RAILS.setdefault(pid, {})[name] = (y, x0, x1)
    ax.plot([x0, x1], [y, y], color=color, lw=3.4, solid_capstyle="butt", zorder=2)
    txt(ax, lx, y + 0.22, label, fs=7, color=color, va="bottom", fontweight="bold")


def res(ax, pid, a, b, label, lpos, ha="left", body=0.9, amp=0.15):
    jc.resistor(ax, a, b, n=6, amp=amp, body=body)
    reg(pid, a=a, b=b)
    if label is not None:
        txt(ax, lpos[0], lpos[1], f"{pid} {label}", fs=7.4, ha=ha, fontweight="bold")


def adapter(ax, pid, x, y, title):
    part_box(ax, pid, x, y, 2.8, 1.2, title, fc="#f2f2f2", ec=GRAY, fs=7.8, title_dy=0.18)
    reg(pid, OUT=(x + 2.8, y + 0.6))
    jc.pad(ax, (x + 2.8, y + 0.6), s=0.2, fc="#bbbbbb")
    txt(ax, x + 0.1, y + 0.3, "배럴 플러그 → YwRobot DC 잭", fs=6.2, color=GRAY)


def ywrobot(ax, pid, x, y, w, h, title, lines, button, outs, jack_y):
    part_box(ax, pid, x, y, w, h, title, lines, fc="#fff4e6", ec=ORANGE, fs=8, body_fs=6.6, title_dy=0.15)
    reg(pid, IN=(x, jack_y))
    jc.pad(ax, (x, jack_y), s=0.22, fc="#bbbbbb")
    txt(ax, x + 0.15, jack_y - 0.32, "DC 잭", fs=6.2, color=GRAY)
    bx, by, blabel = button
    ax.add_patch(FancyBboxPatch((bx - 0.3, by - 0.3), 0.6, 0.6, boxstyle="round,pad=0.02,rounding_size=0.1",
                                fc="#ffb3b3", ec=RED, lw=1.6, zorder=4))
    txt(ax, bx, by - 0.45, blabel, fs=6.6, color=RED, ha="center", va="top", fontweight="bold")
    for name, (px, py, fc) in outs.items():
        jc.pad(ax, (px, py), s=0.22, fc=fc)
        reg(pid, **{name: (px, py)})


def tboard(ax, pid, x, y, w, h, title, pins, rib):
    part_box(ax, pid, x, y, w, h, title, fc="#fffbe6", ec="#b8860b", fs=8.2, title_dy=0.18)
    reg(pid, RIB=rib)
    for key, (px, py, label, side) in pins.items():
        jc.pad(ax, (px, py), s=0.2, fc="#ffd166")
        reg(pid, **{key: (px, py)})
        if side == "right":
            txt(ax, px - 0.18, py, label, fs=7, ha="right", fontweight="bold")
        elif side == "left":
            txt(ax, px + 0.18, py, label, fs=7, ha="left", fontweight="bold")
        else:
            txt(ax, px, py + 0.2, label, fs=7, ha="center", va="bottom", fontweight="bold")


def pca(ax, pid, x, y, w, h, title, body_xy, header_ys, tb, channels, extra=None):
    part_box(ax, pid, x, y, w, h, title, fc="#eef3ff", ec=BLUE, fs=7.8, title_dy=0.12)
    for name, py in header_ys.items():
        jc.pad(ax, (x, py))
        reg(pid, **{name: (x, py)})
        note = " (비움)" if f"{pid}.{name}" in UNUSED else ""
        txt(ax, x + 0.18, py, name + note, fs=6.6)
    ax.add_patch(Rectangle((tb[0] - 0.4, y + h - 0.05), tb[1] - tb[0] + 0.8, 0.4, fc="#cfe0ff", ec=BLUE, lw=1, zorder=2))
    txt(ax, (tb[0] + tb[1]) / 2, y + h + 0.42, "단자대 (서보 전원)", fs=6.4, color=BLUE, ha="center", va="bottom")
    for name, px in (("TV+", tb[0]), ("TGND", tb[1])):
        jc.pad(ax, (px, y + h + 0.15), s=0.22, fc="#9db9f2")
        reg(pid, **{name: (px, y + h + 0.15)})
        txt(ax, px + 0.18, y + h + 0.15, "V+" if name == "TV+" else "GND", fs=6.2)
    ax.text(body_xy[0], body_xy[1], "0x40 · 50 Hz\nVCC = 로직 3.3 V\nV+ = 서보 5 V\nPWM 핀 220 Ω 내장",
            fontsize=6.6, ha="center", va="top", linespacing=1.35, zorder=3)
    for ch, (yc, servo_label) in channels.items():
        txt(ax, x + w - 0.2, yc + 0.55, f"ch{ch} → {servo_label}", fs=6.6, ha="right", fontweight="bold")
        for dy, nm, col in ((0.3, "P", jc.W_SIG), (0.0, "V", jc.W_PLUS), (-0.3, "G", jc.W_GND)):
            jc.pad(ax, (x + w, yc + dy), s=0.19, fc=col)
            reg(pid, **{f"c{ch}{nm}": (x + w, yc + dy)})
    if extra:
        extra()


def servo(ax, pid, x, yc, title):
    part_box(ax, pid, x, yc - 0.6, 3.8, 1.2, title, "주황 신호 · 빨강 + · 갈색 GND", fs=7.8, body_fs=6.4, title_dy=0.12)
    for dy, nm, col in ((0.3, "S", jc.W_SIG), (0.0, "V", jc.W_PLUS), (-0.3, "G", jc.W_GND)):
        jc.pad(ax, (x, yc + dy), s=0.19, fc=col)
        reg(pid, **{nm: (x, yc + dy)})


def npn(ax, pid, c):
    """NPN with the base on the right, collector up, emitter down."""
    x, y = c
    ax.add_patch(Circle((x, y), 0.62, fc="white", ec=INK, lw=1.2, zorder=3))
    bx, cx = x + 0.22, x - 0.3
    ax.plot([bx, bx], [y - 0.36, y + 0.36], color=INK, lw=2.6, zorder=4)
    jc.wire(ax, (bx, y), (x + 0.95, y), z=4)
    jc.wire(ax, (bx, y + 0.17), (cx, y + 0.5), (cx, y + 0.95), z=4)
    jc.wire(ax, (cx, y - 0.5), (cx, y - 0.95), z=4)
    ax.annotate("", xy=(cx, y - 0.5), xytext=(bx, y - 0.17),
                arrowprops=dict(arrowstyle="-|>", color=INK, lw=1.2, shrinkA=0, shrinkB=0), zorder=4)
    for t, (tx, ty) in (("C", (cx - 0.3, y + 0.75)), ("E", (cx - 0.3, y - 0.8)), ("B", (x + 0.7, y + 0.18))):
        txt(ax, tx, ty, t, fs=7, color=GRAY)
    reg(pid, B=(x + 0.95, y), C=(cx, y + 0.95), E=(cx, y - 0.95))


def led_symbol(ax, x, y, color=RED, up=False):
    """Diode pointing right (anode left) or up (anode below), with light arrows."""
    if up:
        ax.add_patch(Polygon([(x - 0.25, y - 0.22), (x + 0.25, y - 0.22), (x, y + 0.22)], closed=True,
                             fc="#fdecec", ec=INK, lw=1.3, zorder=4))
        jc.wire(ax, (x - 0.25, y + 0.22), (x + 0.25, y + 0.22), z=4)
        arrows = [((x + 0.3, y + 0.05), (x + 0.75, y + 0.35)), ((x + 0.3, y - 0.17), (x + 0.75, y + 0.13))]
    else:
        ax.add_patch(Polygon([(x - 0.22, y - 0.25), (x - 0.22, y + 0.25), (x + 0.22, y)], closed=True,
                             fc="#fdecec", ec=INK, lw=1.3, zorder=4))
        jc.wire(ax, (x + 0.22, y - 0.25), (x + 0.22, y + 0.25), z=4)
        arrows = [((x - 0.05, y + 0.3), (x + 0.3, y + 0.75)), ((x + 0.17, y + 0.3), (x + 0.52, y + 0.75))]
    for a, b in arrows:
        ax.annotate("", xy=b, xytext=a, arrowprops=dict(arrowstyle="-|>", color=color, lw=1.1), zorder=4)


def draw_wires(ax, fig):
    for kind, a, b, via in WIRES[fig]:
        pa, pb = pos(a), pos(b)
        for spec, p in ((a, pa), (b, pb)):
            if "@" in spec:
                jc.dot(ax, p)
        if kind == "plug":
            continue
        pts = [pa, *via, pb]
        lw = LW.get(kind, 1.9)
        ax.plot(*zip(*pts), color=COL[kind], lw=lw, zorder=3, solid_capstyle="round", solid_joinstyle="round",
                path_effects=[pe.Stroke(linewidth=lw + 3.6, foreground="white"), pe.Normal()])


def check_drawn(fig):
    """After drawing: every part drawn, every wire end resolves, every drawn terminal wired or listed unused."""
    ids = [pid for pid, (f, _, _) in PARTS.items() if f == fig]
    for pid in ids:
        assert pid in TERMS or pid in RAILS, f"{pid} was not drawn"
    ends = set()
    for kind, a, b, _ in WIRES[fig]:
        for spec in (a, b):
            pos(spec)
            ends.add(tname(spec))
    for a, b in INTERNAL[fig]:
        ends.update((a, b))
    loose = [f"{pid}.{t}" for pid in ids for t in TERMS.get(pid, {})
             if f"{pid}.{t}" not in ends and f"{pid}.{t}" not in UNUSED]
    assert not loose, f"{fig}: terminals with no wire: {loose}"
    return len(ids), len(WIRES[fig])


def header_map(ax, header, used, silk, x_odd, y_top, dy, title, note):
    x_even = x_odd + 1.0
    txt(ax, x_odd + 0.5, y_top + 0.9, title, fs=9.5, ha="center", fontweight="bold")
    colors = {"3v3": ORANGE, "5v": RED, "gnd": "#333333", "i2c": BLUE}
    for pin in range(1, 41):
        name, kind = header[pin]
        x = x_odd if pin % 2 else x_even
        yy = y_top - ((pin - 1) // 2) * dy
        on = pin in used
        fc = colors.get(kind, GREEN if on else "#dddddd") if (on or kind in colors) else "#dddddd"
        if not on and kind in colors:
            fc = colors[kind] + "66" if len(colors[kind]) == 7 else colors[kind]
        ax.add_patch(Circle((x, yy), 0.3, fc=fc, ec="#555555", lw=0.8, zorder=4))
        txt(ax, x, yy, str(pin), fs=6, ha="center", color="white" if on else "#444444", fontweight="bold")
        if on:
            sk = silk(pin)
            label = f"{name} {used[pin]}" if sk == name else f"{name} (T형 「{sk}」) {used[pin]}"
        else:
            label = name
        if pin % 2:
            txt(ax, x - 0.42, yy, label, fs=7 if on else 6, ha="right", color=INK if on else GRAY,
                fontweight="bold" if on else "normal")
        else:
            txt(ax, x + 0.42, yy, label, fs=7 if on else 6, ha="left", color=INK if on else GRAY,
                fontweight="bold" if on else "normal")
    ax.add_patch(FancyBboxPatch((x_odd - 0.5, y_top - 19 * dy - 0.5), 2.0, 19 * dy + 1.0,
                                boxstyle="round,pad=0.02,rounding_size=0.15", fc="#f4f4f4", ec="#999999", lw=1, zorder=1))
    txt(ax, x_odd + 0.5, y_top - 19 * dy - 0.95, note, fs=6.6, ha="center", va="top", color=GRAY)


def notes(ax, y_top, cols, xs):
    for x, (title, body) in zip(xs, cols):
        ax.text(x, y_top, title, fontsize=9.5, fontweight="bold", va="top")
        ax.text(x, y_top - 0.6, body, fontsize=7.4, va="top", linespacing=1.45)


def legend_line(ax, x, y, laser=True):
    txt(ax, x, y, "선 색: 빨강 5 V · 주황 3.3 V · 검정 GND · 파랑 I2C · 초록 신호 · "
        + ("보라 레이저 − (스위칭) · " if laser else "")
        + "주황/빨강/갈색 = 서보선 · 회색 굵은 선 = 리본 / FFC · 진회색 = 어댑터 9 V      "
        "점 = 연결 · 흰 틈으로 끊겨 보이는 교차 = 연결 아님 · 실선 상자 = 확인된 부품 · 점선 상자 = 가정 (배치 · 선 수)",
        fs=7.6, color="#444444")


def draw_jetson(v):
    fig = plt.figure(figsize=(27.6, 17.94))
    ax = fig.add_axes([0.005, 0.005, 0.99, 0.99])
    ax.set_xlim(0, 46)
    ax.set_ylim(-3.2, 26.7)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.text(0.3, 26.3, "젯슨 쪽 배선도 — 사는 부품 없는 안: arm = 레이저용 YwRobot 전원 버튼 · 레이저 = MPS2222A + PCA9685 #1 ch15 "
            "(학생 요청 2026-12-01, 부품 = docs/parts-list.md)", fontsize=14, fontweight="bold", va="center")
    legend_line(ax, 0.3, 25.55)

    # J1 Jetson + J2 camera + J3 FFC
    part_box(ax, "J1", 0.4, 17.4, 6.8, 6.6, "Jetson Orin Nano 개발자 키트", fc="#eefaf0", ec="#3a9d5d", fs=8.6)
    for yy, t in ((22.9, "40 핀 확장 헤더 → 리본 → J4"), (21.9, "DC 잭 ← 19 V 어댑터 (키트 동봉, 목록 밖)"),
                  (20.9, "CSI CAM1 (22 핀) — 비움"), (19.9, "CSI CAM0 (22 핀) ← J3 (포트 가정)"),
                  (18.9, "GND 핀 6 · 30 = 보드 안에서 같은 GND")):
        ax.add_patch(Rectangle((0.6, yy - 0.36), 6.4, 0.72, fc="white", ec="#3a9d5d", lw=0.9, zorder=2))
        txt(ax, 0.75, yy, t, fs=7.2)
    reg("J1", HDR=(7.2, 22.9), CSI=(2.2, 17.4))
    part_box(ax, "J2", 0.4, 15.7, 3.6, 1.1, "IMX219 130° (15 핀)", fc="#eefaf0", ec="#3a9d5d", fs=8, title_dy=0.32)
    reg("J2", FFC=(2.2, 16.8))
    reg("J3")
    txt(ax, 4.2, 17.1, "J3 15↔22 핀 FFC\n(접점 방향 주의)", fs=7, fontweight="bold")

    # J6 + J7 on J8: servo power
    ax.add_patch(FancyBboxPatch((13.0, 18.2), 10.4, 5.2, boxstyle="round,pad=0.02,rounding_size=0.15",
                                fc="#f7f7f2", ec="#9a9a9a", lw=1.2, zorder=0.5))
    txt(ax, 16.1, 23.1, "J8 400 구멍 브레드보드 (서보 전원, J15 와 붙임 — YwRobot 두 개를 한 판에 꽂지 않음)", fs=7.4,
        fontweight="bold")
    reg("J8")
    rail(ax, "J8", "SGND", 22.4, 15.8, 23.2, INK, "− GND 레일", 17.2)
    rail(ax, "J8", "S5V", 19.2, 15.8, 23.2, RED, "+5 V 서보 레일 (왼쪽 · J7 왼쪽 점퍼 5 V)", 17.2)
    adapter(ax, "J6", 9.6, 21.3, "9 V 1 A 어댑터")
    ywrobot(ax, "J7", 13.2, 18.4, 2.6, 4.8, "YwRobot\n(서보)", "", (14.5, 20.5, "전원 버튼\n= 젯슨 쪽\n서보 차단"),
            {"P": (15.8, 19.2, "#f28b8b"), "N": (15.8, 22.4, "#888888")}, jack_y=21.9)
    txt(ax, 13.3, 18.75, "다른 쪽 레일: 점퍼 OFF", fs=5.8, color=GRAY)

    # J5 main breadboard with J10 laser / arm YwRobot on its rails
    ax.add_patch(FancyBboxPatch((3.8, 2.2), 18.2, 13.1, boxstyle="round,pad=0.02,rounding_size=0.15",
                                fc="#f7f7f2", ec="#9a9a9a", lw=1.2, zorder=0.5))
    txt(ax, 7.0, 15.05, "J5 400 구멍 브레드보드 (레이저 · arm) — 레일 4 줄 모두 J10 전원 (arm 버튼 뒤)", fs=7.6, fontweight="bold")
    reg("J5")
    rail(ax, "J5", "TGND", 14.7, 6.6, 21.8, INK, "− GND 레일", 16.2)
    rail(ax, "J5", "T3V3", 13.6, 6.6, 21.8, ORANGE, "+3.3 V_ARM 레일 (오른쪽 · J10 오른쪽 점퍼 3.3 V)", 16.2)
    rail(ax, "J5", "BGND", 4.0, 6.6, 21.8, INK, "− GND 레일", 15.0)
    rail(ax, "J5", "B5V", 2.9, 6.6, 21.8, RED, "+5 V_L 레일 (왼쪽 · J10 왼쪽 점퍼 5 V) → 레이저", 7.0)
    adapter(ax, "J9", 0.4, 7.4, "9 V 1 A 어댑터")
    ywrobot(ax, "J10", 4.0, 2.4, 2.6, 12.7, "YwRobot\n(레이저\n· arm)",
            "\n\n9 V → 5 V\n· 3.3 V\n\n출력\n< 700 mA",
            (5.3, 6.0, "전원 버튼\n= arm\n(사람이 켬)"),
            {"T-": (6.6, 14.7, "#888888"), "T+": (6.6, 13.6, "#f5b183"),
             "B-": (6.6, 4.0, "#888888"), "B+": (6.6, 2.9, "#f28b8b")}, jack_y=8.0)

    # arm sense network (left part of J5)
    res(ax, "R4", (7.7, 13.6), (7.7, 14.7), None, None, body=0.6, amp=0.11)
    txt(ax, 8.05, 14.15, "R4 220 Ω 방전 저항\n(arm OFF → 레일 0 V → 핀 31 LOW)", fs=6.6,
        fontweight="bold")
    res(ax, "R3a", (11.4, 13.6), (11.4, 11.1), "220 Ω", (11.15, 12.35), ha="right")
    res(ax, "R3b", (11.4, 11.1), (11.4, 8.6), "220 Ω", (11.15, 9.85), ha="right")
    txt(ax, 11.15, 11.1, "(arm 직렬, 합 440 Ω)", fs=6.2, ha="right", color=GRAY)
    res(ax, "R5a", (11.4, 8.6), (11.4, 6.3), "39 kΩ", (11.15, 7.45), ha="right")
    res(ax, "R5b", (11.4, 6.3), (11.4, 4.0), "30 kΩ", (11.15, 5.15), ha="right")
    jc.dot(ax, (11.4, 8.6))
    jc.dot(ax, (11.4, 6.3))
    txt(ax, 11.15, 8.95, "ARM_SENSE", fs=6.6, ha="right", color=GREEN, fontweight="bold")
    txt(ax, 9.2, 6.3, "R5 = 69 kΩ\n풀다운\n(> 50 kΩ)", fs=6.4, ha="center", color=GRAY)

    # J4 T-board
    sk = tboard_silk
    tboard(ax, "J4", 13.2, 6.0, 4.2, 6.4, "T형 보드 (J15 빵판에)",
           {"p6": (17.4, 11.6, f"6 · {sk(6)}", "right"), "p5": (17.4, 10.4, f"5 · {sk(5)}", "right"),
            "p3": (17.4, 9.8, f"3 · {sk(3)}", "right"), "p1": (17.4, 9.2, f"1 · {sk(1)}", "right"),
            "p31": (13.2, 8.6, f"31 · {sk(31)}", "left"), "p30": (14.2, 6.0, f"30 · {sk(30)}", "bottom")},
           rib=(15.3, 12.4))
    reg("J15")                                   # board under J4 (breadboard_jetson.png)
    ax.text(15.3, 8.35, "리본 = J1 헤더 그대로\n왼쪽 숫자 = 헤더 핀 번호\n오른쪽 = T형 실크 (사진)\n나머지 34 핀 비움",
            fontsize=6.3, ha="center", va="top", color=GRAY, zorder=3)
    txt(ax, 8.6, 16.45, "J4 40 핀 무지개 리본 (갈색 가장자리 = 1 번 핀, 꽂기 전 확인)", fs=7, fontweight="bold", color="#666666")

    # laser switch (right part of J5)
    npn(ax, "Q1", (19.0, 6.8))
    txt(ax, 18.35, 5.2, "Q1 MPS2222A (NPN, TO-92)\n핀 1 E · 2 B · 3 C (onsemi 기준)\n→ 꽂기 전 멀티미터로 확인", fs=6.5, ha="right",
        fontweight="bold")
    res(ax, "R1a", (20.4, 6.8), (21.7, 6.8), "220 Ω", (21.05, 7.12), ha="center", body=0.6, amp=0.11)
    res(ax, "R1b", (21.7, 6.8), (23.0, 6.8), "220 Ω", (22.35, 7.62), ha="center", body=0.6, amp=0.11)
    res(ax, "R2", (20.4, 6.8), (20.4, 4.0), "39 kΩ", (20.6, 5.4))
    jc.dot(ax, (20.4, 6.8))

    # J14 laser module (on the pan-tilt, leads to the breadboard)
    part_box(ax, "J14", 22.8, 0.9, 3.9, 3.9, "", fc="#fdecec", ec=RED)
    txt(ax, 24.75, 1.55, "J14 레이저 모듈\n(가정: 2 선 · 5 V · ≤ 40 mA)\n팬틸트 위 → 점퍼선", fs=6.8, ha="center",
        fontweight="bold")
    reg("J14", **{"+": (22.8, 2.9), "-": (23.4, 4.8)})
    jc.pad(ax, (22.8, 2.9), s=0.2, fc="#f28b8b")
    jc.pad(ax, (23.4, 4.8), s=0.2, fc="#c9a0ff")
    jc.wire(ax, (22.9, 2.9), (25.6, 2.9), (25.6, 3.13), z=3)
    led_symbol(ax, 25.6, 3.35, up=True)
    jc.wire(ax, (25.6, 3.57), (25.6, 4.1), (23.4, 4.1), (23.4, 4.7), z=3)
    txt(ax, 23.0, 3.15, "+ (빨강 선)", fs=6.2, color=RED)
    txt(ax, 23.55, 4.45, "− (검정 선)", fs=6.2, color=PURPLE)

    # J11 PCA9685 #1 + servos
    pca(ax, "J11", 23.8, 8.0, 5.6, 4.8, "PCA9685 #1 (Adafruit 배치 가정)", (26.3, 11.6),
        {"GND": 11.6, "OE": 11.0, "SCL": 10.4, "SDA": 9.8, "VCC": 9.2, "V+": 8.6}, (25.0, 26.6),
        {0: (11.4, "J12 pan"), 1: (9.6, "J13 tilt")})
    reg("J11", c15=(26.0, 8.0))
    jc.pad(ax, (26.0, 8.0), s=0.2, fc="#9be3d8")
    txt(ax, 26.2, 8.3, "ch15 PWM 핀만 (레이저)", fs=6.4, color=GREEN, fontweight="bold")
    servo(ax, "J12", 31.6, 11.4, "MG90S pan (팬틸트)")
    servo(ax, "J13", 31.6, 9.6, "MG90S tilt (팬틸트)")

    draw_wires(ax, "jetson")
    txt(ax, 26.15, 7.05, "ch15 → R1b", fs=6.4, color=GREEN)
    txt(ax, 21.0, 8.42, "레이저 − → Q1 컬렉터", fs=6.4, color=PURPLE)
    txt(ax, 12.2, 8.82, "핀 31", fs=6.4, color=GREEN)

    used = {1: "→ J11 VCC", 3: "→ J11 SDA", 5: "→ J11 SCL", 6: "→ J11 GND", 30: "→ J5 GND 레일",
            31: "← ARM_SENSE"}
    header_map(ax, jc.HEADER, used, tboard_silk, 40.2, 23.6, 1.06, "J1 40 핀 헤더 (쓰는 핀만 굵게)",
               "29 · 17 번은 v1.1 (2N7000 · 토글) 에서\n쓰던 핀 → 이번 안에서는 비움")

    notes(ax, 0.3, [
        ("근거 (확인한 출처)",
         "• onsemi MPS2222A Rev.3: hFE ≥ 50 (IC 150 mA · VCE 1 V),\n  VBE(sat) ≤ 1.2 V · VCE(sat) ≤ 0.3 V (150 mA · 15 mA),\n"
         "  PD 625 mW, TO-92 핀 1 E · 2 B · 3 C (이 제조사)\n"
         "• TI TXB0108 (v1.1 근거): 외부 풀 > 50 kΩ, 직렬 약 4 kΩ,\n  VIH ≥ 0.65 VCC · VIL ≤ 0.35 VCC, 구동 ≥ 2 mA\n"
         "• NXP PCA9685 Rev. 4: VOH ≥ 2.3 V (10 mA · VDD 3.0 V),\n  source 10 mA (5 V), 기본 totem pole = NPN 권장\n"
         "• Adafruit PCA9685 안내: PWM 핀마다 220 Ω,\n  OE 를 보드가 LOW 로 당김 = 출력 켜짐\n"
         "• 설치된 Jetson.GPIO 핀 표: 31 = GPIO11 = BCM 6"),
        ("계산 (값은 측정 아님)",
         f"• 레이저 베이스 전류 ≥ {v['i_b'] * 1e3:.2f} mA (출력 2.3 V · VBE 1.2 V ·\n  기판 220 Ω 있음, 모두 비관값)"
         f" 필요 {v['i_b_need'] * 1e3:.2f} mA → 여유 {v['i_b'] / v['i_b_need']:.2f} 배\n"
         f"• ch15 출력 ≤ {v['i_src_max'] * 1e3:.1f} mA (≤ 10 mA; 3.3 V · VBE 0.6 V · 기판 저항 없음)\n"
         f"• MPS2222A 손실 ≤ {v['p_q'] * 1e3:.0f} mW (40 mA × 0.3 V)\n"
         f"• arm ON: 핀 31 = {v['arm_hi']:.2f} V (≥ 2.15 V), 구동 {v['arm_drive'] * 1e3:.1f} mA\n"
         f"• arm OFF: 핀 31 = {v['arm_lo_min']:.2f} V (≤ 1.15 V, 시프터 3.5 kΩ)\n"
         f"  방전 저항이 없으면 {v['arm_lo_nobleed']:.2f} V → arm 으로 잘못 읽음\n"
         f"• J10 부하 약 {v['yw_l_ma']:.0f} mA (< 700 mA) · R4 {v['p_r4'] * 1e3:.0f} mW (≤ 125 mW)"),
        ("가정 (점선 · 「가정」 표시)",
         "• PCA9685 = Adafruit 호환 배치, 단자대 GND = 제어 GND\n• 레이저 2 선 · 5 V · ≤ 40 mA (라벨 확인 전)\n"
         "• YwRobot 버튼이 눌린 상태 유지 · 두 레일 함께 차단\n  (멀티미터로 확인)\n"
         "• 시프터 유지 저항 하한 3.5 kΩ (4 kΩ − 0.5 kΩ)\n• PCA9685 기판 220 Ω 유무 모름 → 양쪽 다 계산\n"
         "• 저항 값 = 띠 색 (멀티미터 측정 전)\n"
         "• 카메라 = CAM0, YwRobot 레일 왼쪽 · 오른쪽 배정\n• 빵판 · T형 배치 = breadboard_jetson.png"),
        ("주의",
         "• 순서: 젯슨 켬 → 프로그램 → arm 버튼 ON.\n  끌 때는 arm OFF → 젯슨 끔 (다른 전원 3.3 V 가\n  꺼진 젯슨 핀으로 가지 않게)\n"
         "• 젯슨 3.3 V · 5 V 핀을 J5 레일에 잇지 않음\n• ch15 는 레이저 전용, 전 채널 일괄 쓰기 금지\n"
         "• 프로그램이 죽어도 PCA9685 는 출력 유지\n  → 감시 스크립트가 ch15 OFF, 최후는 arm 버튼\n"
         "• 첫 시험은 레이저 대신 LED (§8)"),
        ("번호 ↔ 부품 목록",
         "J1 오린 (목록 밖) · J2 카메라 · J3 CSI 케이블\nJ4 T형 보드 + 리본 · J5 · J8 · J15 400 구멍 빵판\n"
         "J6 + J7 9 V 어댑터 + YwRobot (서보)\nJ15 = J4 받침 (J8 옆에 붙임)\nJ9 + J10 9 V 어댑터 + YwRobot (레이저 · arm)\n"
         "J11 PCA9685 #1 · J12 · J13 MG90S\nJ14 레이저 · Q1 MPS2222A\nR1a+b · R3a+b 220 Ω 직렬 · R4 220 Ω\nR2 39 kΩ · R5a/b 39 kΩ + 30 kΩ"),
    ], (0.4, 9.6, 19.2, 28.6, 37.6))
    return fig


def draw_mover(v):
    fig = plt.figure(figsize=(27.6, 16.2))
    ax = fig.add_axes([0.005, 0.005, 0.99, 0.99])
    ax.set_xlim(0, 46)
    ax.set_ylim(-4.4, 22.6)
    ax.set_aspect("equal")
    ax.axis("off")
    ax.text(0.3, 22.2, "표적기 쪽 배선도 — Raspberry Pi 3B · PCA9685 #2 · MG90S 2 · 동기 LED "
            "(젯슨 쪽과 전선 없음, 두 쪽 따로 2026-11-22 · 부품 = docs/parts-list.md)",
            fontsize=14, fontweight="bold", va="center")
    legend_line(ax, 0.3, 21.45, laser=False)

    part_box(ax, "P1", 0.4, 13.9, 6.8, 6.3, "Raspberry Pi 3B", fc="#eefaf0", ec="#3a9d5d", fs=8.6)
    for yy, t in ((19.0, "40 핀 헤더 → 리본 → P2"), (18.0, "micro-USB 5 V 2.5 A ← 어댑터 (목록 밖)"),
                  (17.0, "I2C 버스 1 (핀 3 · 5) · 3.3 V 로직"), (16.0, "GND 핀 6 · 9 = 보드 안에서 같은 GND"),
                  (15.0, "표적기 코드: mover/target_mover.py")):
        ax.add_patch(Rectangle((0.6, yy - 0.36), 6.4, 0.72, fc="white", ec="#3a9d5d", lw=0.9, zorder=2))
        txt(ax, 0.75, yy, t, fs=7.2)
    reg("P1", HDR=(7.2, 19.0))

    ax.add_patch(FancyBboxPatch((3.8, 3.0), 18.2, 10.6, boxstyle="round,pad=0.02,rounding_size=0.15",
                                fc="#f7f7f2", ec="#9a9a9a", lw=1.2, zorder=0.5))
    txt(ax, 7.0, 13.35, "P3 400 구멍 브레드보드 (표적기 쪽, P11 과 붙임) — 왼쪽 레일 = P5 서보 전원", fs=7.6, fontweight="bold")
    reg("P3")
    rail(ax, "P3", "TGND", 12.6, 6.6, 21.8, INK, "− GND 레일", 16.6)
    rail(ax, "P3", "T5V", 11.6, 6.6, 21.8, RED, "+5 V 서보 레일 (왼쪽 · P5 왼쪽 점퍼 5 V)", 16.6)
    txt(ax, 7.0, 3.4, "오른쪽 레일 2 줄은 쓰지 않음 (P5 오른쪽 점퍼 OFF) — Pi 3.3 V · 5 V 핀을 레일에 잇지 않음",
        fs=6.8, color=GRAY)
    adapter(ax, "P4", 0.4, 7.4, "9 V 1 A 어댑터")
    ywrobot(ax, "P5", 4.0, 3.2, 2.6, 10.2, "YwRobot\n(서보)", "\n\n9 V → 5 V\n\n출력\n< 700 mA",
            (5.3, 5.6, "전원 버튼\n= 표적기\n서보 차단\n(비상 정지)"),
            {"N": (6.6, 12.6, "#888888"), "P": (6.6, 11.6, "#f28b8b")}, jack_y=8.0)

    sk = tboard_silk
    tboard(ax, "P2", 12.0, 5.6, 4.6, 4.8, "T형 보드 (P11 빵판에)",
           {"p6": (16.6, 9.8, f"6 · {sk(6)}", "right"), "p5": (16.6, 8.6, f"5 · {sk(5)}", "right"),
            "p3": (16.6, 8.0, f"3 · {sk(3)}", "right"), "p1": (16.6, 7.4, f"1 · {sk(1)}", "right"),
            "p11": (13.0, 5.6, f"11 · {sk(11)}", "bottom"), "p9": (15.4, 5.6, f"9 · {sk(9)}", "bottom")},
           rib=(14.3, 10.4))
    reg("P11")                                   # board under P2 (breadboard_mover.png)
    ax.text(13.9, 9.7, "리본 = P1 헤더 그대로\n오른쪽 = T형 실크 (사진)\n나머지 34 핀 비움", fontsize=6.3,
            ha="center", va="top", color=GRAY, zorder=3)
    txt(ax, 8.6, 14.85, "P2 40 핀 무지개 리본 (갈색 가장자리 = 1 번 핀, 꽂기 전 확인)", fs=7, fontweight="bold", color="#666666")

    res(ax, "P10", (13.0, 5.6), (13.0, 3.3), "220 Ω (띠 색)", (13.25, 4.45))
    part_box(ax, "P9", 11.6, -1.2, 5.6, 2.6, "", fc="#fdecec", ec=RED)
    txt(ax, 14.4, -0.55, "P9 빨간 LED (다리 2 개) — 판 오른쪽 아래\n카메라에 보이게, 점퍼선으로 연결", fs=6.8,
        ha="center", fontweight="bold")
    reg("P9", A=(13.0, 1.4), K=(15.4, 1.4))
    jc.pad(ax, (13.0, 1.4), s=0.2, fc="#f28b8b")
    jc.pad(ax, (15.4, 1.4), s=0.2, fc="#888888")
    jc.wire(ax, (13.0, 1.3), (13.0, 0.6), (13.98, 0.6), z=3)
    led_symbol(ax, 14.2, 0.6)
    jc.wire(ax, (14.42, 0.6), (15.4, 0.6), (15.4, 1.3), z=3)
    txt(ax, 12.0, 1.05, "긴 다리 (+)", fs=6.2, color=RED)
    txt(ax, 15.55, 1.05, "짧은 다리 (−)", fs=6.2)

    pca(ax, "P6", 23.4, 6.4, 5.6, 4.6, "PCA9685 #2 (Adafruit 배치 가정)", (25.9, 9.9),
        {"GND": 9.8, "OE": 9.2, "SCL": 8.6, "SDA": 8.0, "VCC": 7.4, "V+": 6.8}, (24.6, 26.2),
        {0: (9.8, "P7 어깨"), 1: (8.0, "P8 팔꿈치")})
    servo(ax, "P7", 31.2, 9.8, "MG90S 어깨 (q1)")
    servo(ax, "P8", 31.2, 8.0, "MG90S 팔꿈치 (q2)")

    draw_wires(ax, "mover")

    used = {1: "→ P6 VCC", 3: "→ P6 SDA", 5: "→ P6 SCL", 6: "→ P6 GND", 9: "← P9 LED −", 11: "→ P10 → LED + (가정)"}
    header_map(ax, PI_HEADER, used, tboard_silk, 40.2, 20.0, 0.88, "P1 40 핀 헤더 (쓰는 핀만 굵게)",
               "LED 핀 11 · 9 는 2026-11-22 에이전트 제안\n(확정 전)")

    notes(ax, -1.6, [
        ("근거",
         "• Raspberry Pi 40 핀 표준 배치: 핀 11 = GPIO17 (BCM),\n  I2C 버스 1 = 핀 3 · 5 (03 문서 2 절)\n"
         "• 이 배치를 설치된 Jetson.GPIO 의 BCM 열과\n  대조함 (같은 핀 = 같은 BCM 번호)\n"
         "• Adafruit PCA9685 안내 (v1.1 근거)"),
        ("계산 (측정 아님)",
         f"• LED 220 Ω → {v['led_ma'][0]:.1f} mA\n  (빨강 순방향 2.0 V 전형값)\n"
         "• 서보 2 개 정지 · 이동 전류는 YwRobot 700 mA 에\n  빠듯할 수 있음 → V+ ≥ 4.8 V 실측"),
        ("가정",
         "• PCA9685 #2 = Adafruit 호환 배치\n• LED 핀 11 · 9, 저항 220 Ω 은 띠 색으로만 읽음\n"
         "• Pi 핀당 16 mA 이하 (흔히 인용되는 값)\n• 빵판 · T형 배치 = breadboard_mover.png"),
        ("주의",
         "• 서보 전원은 P5 만, Pi 5 V 핀과 잇지 않음\n• V+ < 4.8 V 면 학교 「5V 3A 스텝다운」 으로 바꿈\n"
         "• LED 는 공 · 레이저 검출 영역 밖 (오린 쪽에서 가림)\n• 첫 구동은 sweep_first · 방향 확인 (handoff)"),
        ("번호 ↔ 부품 목록",
         "P1 Pi 3B (목록 밖) · P2 T형 보드 + 리본\nP3 · P11 400 구멍 빵판 (P11 = P2 받침)\nP4 + P5 9 V 어댑터 + YwRobot\n"
         "P6 PCA9685 #2 · P7 · P8 MG90S\nP9 동기 LED · P10 LED 저항"),
    ], (0.4, 18.4, 25.2, 32.6, 39.8))
    return fig


def main():
    v = check_values(CFG)
    counts = {f: check_netlist(f) for f in WIRES}
    rows, mapped, ids = check_parts_list()
    crosscheck_headers()
    n_pc = positive_controls()
    print(f"netlist: " + ", ".join(f"{f} {n} nets / {t} terminals" for f, (n, t) in counts.items()))
    print(f"parts-list cross-check: {rows} rows, {mapped} electrical rows -> {ids} drawn parts, quantities match")
    print(f"positive controls: {n_pc}/{n_pc} caught")
    print("values: " + ", ".join(f"{k}={val:.4g}" if not isinstance(val, tuple) else
                                 f"{k}=" + "/".join(f"{x:.3g}" for x in val) for k, val in v.items()))
    OUT.mkdir(exist_ok=True)
    for name, draw, fig_id in (("circuit_full_jetson.png", draw_jetson, "jetson"),
                               ("circuit_full_mover.png", draw_mover, "mover")):
        fig = draw(v)
        n_parts, n_wires = check_drawn(fig_id)
        fig.savefig(OUT / name, dpi=100)
        plt.close(fig)
        print(f"{name}: {n_parts} parts, {n_wires} wires drawn")
    print("ok")


if __name__ == "__main__":
    main()
