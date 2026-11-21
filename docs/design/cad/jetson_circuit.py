"""Jetson-side circuit v1.1: modules drawn with their terminals, laser switch, arm sense, PCA9685 #1,
camera and 40-pin expansion header assignment.

Student decisions (2026-11-21): laser = pin 29, arm sense = pin 31, 3.3 V = pin 17, GND = pin 30;
use a circuit that works whether or not the dev-kit carrier routes these pins through a TI TXB0108
level shifter (forum reports say it does; the carrier spec was not checked).
Student instruction (2026-11-22): draw confirmed parts exactly, assume the rest and mark it.
Solid outline = confirmed part, dashed outline = assumed part.

v1   (2026-11-22): schematic, header map, notes.
v1.1 (2026-11-22): modules drawn with real terminals (PCA9685 control header / terminal block /
     channel headers, buck module IN/OUT, laser module leads, DPDT lugs, MG90S wire colors),
     Jetson DC jack and CSI camera added, "J12" designator dropped (not in NVIDIA docs).

Run: python3 docs/design/cad/jetson_circuit.py -> docs/design/images/jetson_circuit.png
Checks run before drawing; positive controls must fail the checks, otherwise exit 1.
"""
import importlib.util
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager
from matplotlib.patches import Circle, FancyBboxPatch, Polygon, Rectangle

for _fam in ("AppleGothic", "NanumGothic", "Noto Sans CJK KR", "Noto Sans CJK JP"):
    if any(f.name == _fam for f in font_manager.fontManager.ttflist):
        plt.rcParams["font.family"] = _fam
        break
plt.rcParams["axes.unicode_minus"] = False
OUT = Path(__file__).resolve().parent.parent / "images"

# ---------------- design values ----------------
CFG = dict(
    pin_laser=29, pin_arm=31, pin_arm_3v3=17, pin_arm_gnd=30,   # student decision 2026-11-21
    pin_pca_vcc=1, pin_sda=3, pin_scl=5, pin_pca_gnd=6,          # 03 section 2 (I2C bus 7)
    r1_gate_pd=100e3, r2_arm_pd=100e3, r3_arm_series=1e3,
)

V33 = 3.3
# TI TXB0108 datasheet SCES643L (Feb 2026)
R_TXB = 4.5e3           # 8.2.2: 4 kOhm series resistor in the I/O line, 4.5 kOhm incl. variation
R_PULL_MIN = 50e3       # 7.3.5: external pull-up / pull-down must be higher than 50 kOhm
VIH_FRAC, VIL_FRAC = 0.65, 0.35   # 5.3: data inputs VIH >= VCCI x 0.65, VIL <= VCCI x 0.35
I_DRIVE_MIN = 2e-3      # 7.3.2: the device driving the I/O must have at least +-2 mA drive
C_LOAD_MAX_PF = 70      # 7.3.5: designed to drive capacitive loads up to 70 pF
# onsemi 2N7000: VGS(th) 0.8 / 2.1 / 3.0 V (min / typ / max); RDS(on) specified only at VGS 4.5 V and 10 V;
# Ciss 20 typ / 50 max pF (NDS7002A/D rev 6); TO-92 style 22 = 1 source, 2 gate, 3 drain
VGS_TH_TYP, VGS_TH_MAX = 2.1, 3.0
CISS_MAX_PF = 50
I_LASER_MAX_MA = 40     # assumption: laser module label not checked yet
# Adafruit 16-channel PWM/servo driver guide (pinouts, hooking-it-up): VCC = logic 3-5 V, V+ = servo
# power 5-6 V (not used by the chip), OE low = outputs enabled and pulled low by default, each channel
# V+ / GND / PWM with the servo ground wire on the bottom row, 220 Ohm in series with every PWM pin,
# default address 0x40, capacitor rule of thumb n x 100 uF.
# NVIDIA Orin Nano devkit hardware layout: two 22-pin 0.5 mm CSI connectors (CAM0, CAM1), 15-pin
# cameras need a 15-to-22-pin cable, DC jack 5.5 x 2.5 mm.

# 40-pin expansion header (Orin Nano developer kit). GPIO names follow Jetson.GPIO 2.1.9
# JETSON_ORIN_NX_PIN_DEFS, which the library also uses for the Orin Nano.
HEADER = {
    1: ("3.3V", "3v3"), 2: ("5V", "5v"), 3: ("I2C1_SDA (버스 7)", "i2c"), 4: ("5V", "5v"),
    5: ("I2C1_SCL (버스 7)", "i2c"), 6: ("GND", "gnd"), 7: ("GPIO09", "gpio"), 8: ("UART1_TXD", "uart"),
    9: ("GND", "gnd"), 10: ("UART1_RXD", "uart"), 11: ("UART1_RTS", "gpio"), 12: ("I2S0_SCLK", "gpio"),
    13: ("SPI1_SCK", "gpio"), 14: ("GND", "gnd"), 15: ("GPIO12", "gpio"), 16: ("SPI1_CS1", "gpio"),
    17: ("3.3V", "3v3"), 18: ("SPI1_CS0", "gpio"), 19: ("SPI0_MOSI", "gpio"), 20: ("GND", "gnd"),
    21: ("SPI0_MISO", "gpio"), 22: ("SPI1_MISO", "gpio"), 23: ("SPI0_SCK", "gpio"), 24: ("SPI0_CS0", "gpio"),
    25: ("GND", "gnd"), 26: ("SPI0_CS1", "gpio"), 27: ("I2C0_SDA (버스 1)", "i2c"), 28: ("I2C0_SCL (버스 1)", "i2c"),
    29: ("GPIO01", "gpio"), 30: ("GND", "gnd"), 31: ("GPIO11", "gpio"), 32: ("GPIO07", "gpio"),
    33: ("GPIO13", "gpio"), 34: ("GND", "gnd"), 35: ("I2S0_FS", "gpio"), 36: ("UART1_CTS", "gpio"),
    37: ("SPI1_MOSI", "gpio"), 38: ("I2S0_SDIN", "gpio"), 39: ("GND", "gnd"), 40: ("I2S0_SDOUT", "gpio"),
}
PWM_PINS = {15, 32, 33}


def par(a, b):
    return a * b / (a + b)


def calc(c):
    """Node voltages assuming the pin sits behind a TXB0108 (worst case for this circuit)."""
    r1, r2, r3 = c["r1_gate_pd"], c["r2_arm_pd"], c["r3_arm_series"]
    return dict(
        gate_hi=V33 * r1 / (r1 + R_TXB),                              # TXB drives HIGH into R1
        arm_hi=V33 * par(R_TXB, r2) / (r3 + par(R_TXB, r2)),          # S1 at 3.3 V vs TXB holding LOW
        arm_lo=V33 * par(r3, r2) / (par(r3, r2) + R_TXB),             # S1 at GND vs TXB holding HIGH
        arm_drive=V33 / r3,
        i_pd=V33 / r2,
    )


def check(c):
    for k in ("pin_laser", "pin_arm"):
        name, kind = HEADER[c[k]]
        assert kind == "gpio" and name.startswith("GPIO") and c[k] not in PWM_PINS, \
            f"{k}={c[k]} is not a plain GPIO"
    for k in ("pin_arm_3v3", "pin_pca_vcc"):
        assert HEADER[c[k]][1] == "3v3", f"{k}={c[k]} is not a 3.3 V pin"
    for k in ("pin_arm_gnd", "pin_pca_gnd"):
        assert HEADER[c[k]][1] == "gnd", f"{k}={c[k]} is not a GND pin"
    assert (c["pin_sda"], c["pin_scl"]) == (3, 5), "PCA9685 #1 must use I2C bus 7 (pins 3 / 5)"
    pins = [v for k, v in c.items() if k.startswith("pin_")]
    assert len(pins) == len(set(pins)), "a header pin is used twice"
    for k in ("r1_gate_pd", "r2_arm_pd"):
        assert c[k] > R_PULL_MIN, f"{k}={c[k]:.0f} must exceed 50 kOhm (TXB0108 7.3.5)"
    v = calc(c)
    assert v["arm_hi"] >= VIH_FRAC * V33, f"arm HIGH {v['arm_hi']:.2f} V below VIH"
    assert v["arm_lo"] <= VIL_FRAC * V33, f"arm LOW {v['arm_lo']:.2f} V above VIL"
    assert v["arm_drive"] >= I_DRIVE_MIN, f"arm drive {v['arm_drive'] * 1e3:.2f} mA below 2 mA"
    assert v["gate_hi"] > VGS_TH_TYP, f"gate {v['gate_hi']:.2f} V not above typical VGS(th)"
    assert CISS_MAX_PF <= C_LOAD_MAX_PF, "gate capacitance above TXB0108 load limit"
    return v


def positive_controls():
    controls = [("laser on 5 V pin 2", dict(pin_laser=2)),
                ("gate pull-down 10 kOhm", dict(r1_gate_pd=10e3)),
                ("arm series 10 kOhm", dict(r3_arm_series=10e3))]
    for label, override in controls:
        try:
            check({**CFG, **override})
        except AssertionError as e:
            print(f"positive control caught: {label} -> {e}")
        else:
            print(f"positive control NOT caught: {label}")
            sys.exit(1)


def crosscheck_jetson_gpio():
    """Compare HEADER against the installed Jetson.GPIO pin table (data module only, no GPIO init)."""
    spec = importlib.util.find_spec("Jetson.GPIO") if importlib.util.find_spec("Jetson") else None
    if spec is None or not spec.submodule_search_locations:
        print("Jetson.GPIO cross-check skipped (library not installed)")
        return
    path = Path(spec.submodule_search_locations[0]) / "gpio_pin_data.py"
    mspec = importlib.util.spec_from_file_location("_gpio_pin_data", path)
    mod = importlib.util.module_from_spec(mspec)
    mspec.loader.exec_module(mod)
    lib = {t[3]: (t[5], t[7]) for t in mod.JETSON_ORIN_NX_PIN_DEFS}
    ours = {p for p, (_, kind) in HEADER.items() if kind == "gpio"}
    assert set(lib) == ours, f"GPIO pin sets differ: {sorted(set(lib) ^ ours)}"
    fields = 0
    for pin, (name, pwm) in lib.items():
        assert HEADER[pin][0] == name, f"pin {pin}: {HEADER[pin][0]} != {name}"
        assert (pwm is not None) == (pin in PWM_PINS), f"pin {pin}: PWM flag differs"
        fields += 2
    print(f"Jetson.GPIO cross-check: {len(lib)} GPIO pins, {fields} fields match ({path})")


# ---------------- drawing helpers ----------------
INK = "#222222"
BLUE, RED, ORANGE, GREEN, GRAY = "#1f5fd6", "#d62828", "#e07a2f", "#2a9d8f", "#777777"
W_SIG, W_PLUS, W_GND = "#f28c28", "#d62828", "#7a4b2a"     # MG90S orange / red / brown


def wire(ax, *pts, c=INK, lw=1.6, ls="-", z=2):
    xs, ys = zip(*pts)
    ax.plot(xs, ys, color=c, lw=lw, ls=ls, solid_capstyle="round", zorder=z)


def dot(ax, p):
    ax.add_patch(Circle(p, 0.09, color=INK, zorder=4))


def lug(ax, p, r=0.1):
    ax.add_patch(Circle(p, r, fc="white", ec=INK, lw=1.3, zorder=4))


def pad(ax, p, s=0.2, fc="#ffd166"):
    ax.add_patch(Rectangle((p[0] - s / 2, p[1] - s / 2), s, s, fc=fc, ec=INK, lw=1.0, zorder=4))


def resistor(ax, p0, p1, n=6, amp=0.17, body=1.1):
    p0, p1 = np.asarray(p0, float), np.asarray(p1, float)
    d = p1 - p0
    length = np.hypot(*d)
    u = d / length
    nrm = np.array([-u[1], u[0]])
    a = p0 + u * (length - body) / 2
    b = p1 - u * (length - body) / 2
    pts = [p0, a] + [a + u * body * (i + 0.5) / n + nrm * amp * (1 if i % 2 == 0 else -1) for i in range(n)] + [b, p1]
    wire(ax, *[tuple(p) for p in pts])


def gnd(ax, p):
    x, y = p
    wire(ax, (x, y), (x, y - 0.3))
    for i, w in enumerate((0.3, 0.2, 0.1)):
        wire(ax, (x - w, y - 0.3 - i * 0.11), (x + w, y - 0.3 - i * 0.11))


def netlabel(ax, p, text, point="right", color=BLUE, fc="#eef3ff", fs=8.5):
    """Flag whose arrow tip touches p; point='right' puts the flag left of p."""
    right = point == "right"
    ax.text(p[0] + (-0.32 if right else 0.32), p[1], text, ha="right" if right else "left", va="center",
            fontsize=fs, color=color, fontweight="bold", zorder=5,
            bbox=dict(boxstyle=("rarrow" if right else "larrow") + ",pad=0.22", fc=fc, ec=color, lw=1.1))


def nmos(ax, c):
    x, y = c
    ax.add_patch(Circle((x, y), 0.62, fc="none", ec=INK, lw=1.2, zorder=2))
    wire(ax, (x - 0.32, y - 0.38), (x - 0.32, y + 0.38))
    for y0, y1 in ((y + 0.22, y + 0.45), (y - 0.11, y + 0.11), (y - 0.45, y - 0.22)):
        wire(ax, (x - 0.17, y0), (x - 0.17, y1))
    wire(ax, (x - 0.17, y + 0.33), (x + 0.3, y + 0.33), (x + 0.3, y + 0.95))
    wire(ax, (x - 0.17, y - 0.33), (x + 0.3, y - 0.33), (x + 0.3, y - 0.95))
    wire(ax, (x + 0.3, y), (x + 0.3, y - 0.33))
    ax.annotate("", xy=(x - 0.15, y), xytext=(x + 0.3, y),
                arrowprops=dict(arrowstyle="-|>", color=INK, lw=1.2, shrinkA=0, shrinkB=0))
    wire(ax, (x - 0.95, y), (x - 0.32, y))
    for t, (tx, ty) in (("D", (x + 0.42, y + 0.75)), ("S", (x + 0.42, y - 0.8)), ("G", (x - 0.85, y + 0.12))):
        ax.text(tx, ty, t, fontsize=8, color=GRAY)
    return dict(D=(x + 0.3, y + 0.95), S=(x + 0.3, y - 0.95), G=(x - 0.95, y))


def diode_laser(ax, x, ym):
    ax.add_patch(Polygon([(x - 0.25, ym + 0.22), (x + 0.25, ym + 0.22), (x, ym - 0.22)], closed=True,
                         fc="#fdecec", ec=INK, lw=1.3, zorder=3))
    wire(ax, (x - 0.25, ym - 0.22), (x + 0.25, ym - 0.22), z=3)
    wire(ax, (x, ym + 0.45), (x, ym + 0.22), z=3)
    wire(ax, (x, ym - 0.22), (x, ym - 0.45), z=3)
    for dy in (0.1, -0.12):
        ax.annotate("", xy=(x + 0.7, ym + dy + 0.25), xytext=(x + 0.3, ym + dy),
                    arrowprops=dict(arrowstyle="-|>", color=RED, lw=1.1))


def spst(ax, a, b):
    lug(ax, a)
    lug(ax, b)
    ax.plot([a[0], b[0] - 0.1], [a[1], a[1] + 0.5], color=INK, lw=2.2, zorder=3)


def box(ax, x, y, w, h, title, body="", fc="#eef3ff", ec=BLUE, fs=10, ls="-", body_fs=8, title_dy=0.2):
    ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.02,rounding_size=0.12",
                                fc=fc, ec=ec, lw=1.5, ls=ls, zorder=1))
    ax.text(x + w / 2, y + h - title_dy, title, ha="center", va="top", fontsize=fs, fontweight="bold", zorder=3)
    if body:
        ax.text(x + w / 2, y + h - title_dy - 0.42, body, ha="center", va="top", fontsize=body_fs,
                linespacing=1.35, zorder=3)


def section(ax, x, y, text):
    ax.text(x, y, text, fontsize=11.5, fontweight="bold", color="#333333", va="top")


def small(ax, x, y, text, **kw):
    kw.setdefault("fontsize", 7.5)
    kw.setdefault("color", GRAY)
    ax.text(x, y, text, zorder=5, **kw)


# ---------------- figure ----------------
def draw_power_and_pca(ax, c):
    section(ax, 0.2, 17.15, "① 오린 · 카메라 · 서보 전원 · PCA9685 #1")

    # Jetson devkit (confirmed) and camera (confirmed part, port assumed)
    box(ax, 0.3, 12.5, 4.9, 4.2, "Jetson Orin Nano 개발자 키트", fc="#eefaf0", ec="#3a9d5d", fs=9.5)
    subs = [(15.45, "40핀 확장 헤더 → ③ 핀 배정"), (14.65, "DC 잭 5.5×2.5 ← 19 V 어댑터 (키트)"),
            (13.85, "CSI CAM1 (22핀) — 비움"), (13.05, "CSI CAM0 (22핀) ← 카메라 (포트 가정)")]
    for y, t in subs:
        ax.add_patch(Rectangle((0.55, y - 0.3), 4.4, 0.6, fc="white", ec="#3a9d5d", lw=1.0, zorder=2))
        ax.text(0.7, y, t, fontsize=7.8, va="center", zorder=3)
    box(ax, 0.3, 10.85, 2.6, 0.95, "IMX219 130° (15핀)", fc="#eefaf0", ec="#3a9d5d", fs=8.5, title_dy=0.3)
    wire(ax, (1.6, 11.8), (1.6, 12.75), c="#3a9d5d", lw=3.0)
    small(ax, 1.8, 12.15, "15↔22핀 FFC 케이블\n(접점 방향 주의)", va="center", color=INK)

    # 9 V adapter (confirmed) -> buck module (assumed type)
    box(ax, 5.7, 15.2, 2.1, 1.3, "9V 어댑터", fc="#f4f4f4", ec=GRAY, fs=9, title_dy=0.25)
    small(ax, 5.7, 15.05, "배럴 → 단자 어댑터 (가정)", va="top")
    wire(ax, (7.8, 16.2), (8.7, 16.2), c=ORANGE)
    wire(ax, (7.8, 15.5), (8.7, 15.5))
    box(ax, 8.7, 14.85, 3.0, 1.85, "9V→5V 모듈 (가정)", "단자형 강압 · ≥ 3 A\n출력 5.0 V 확인 후 연결",
        fc="#fff4e6", ec=ORANGE, fs=8.5, ls="--", body_fs=7, title_dy=0.15)
    for (x, y, t, ha) in ((8.85, 16.2, "IN+", "left"), (8.85, 15.5, "IN−", "left"),
                          (11.55, 16.2, "OUT+", "right"), (11.55, 15.5, "OUT−", "right")):
        pad(ax, (8.7 if ha == "left" else 11.7, y), s=0.18)
        small(ax, x + (0.08 if ha == "left" else -0.08), y - 0.02, t, ha=ha, va="center", color=INK, fontsize=6.5)
    wire(ax, (11.7, 15.5), (11.9, 15.5), (11.9, 15.3))
    gnd(ax, (11.9, 15.3))
    wire(ax, (11.7, 16.2), (12.75, 16.2), c=ORANGE)
    n5 = (12.35, 16.2)
    dot(ax, n5)
    spst(ax, (12.75, 16.2), (13.95, 16.2))
    small(ax, 13.35, 16.85, "SW2 서보 전원 차단 (작업자 쪽, §3-3)", ha="center", va="bottom", color=RED, fontsize=7.8)
    wire(ax, (13.95, 16.2), (16.4, 16.2), (16.4, 15.65), c=ORANGE)
    dot(ax, (15.2, 16.2))
    wire(ax, (15.2, 16.2), (15.2, 16.95), (15.6, 16.95), c=ORANGE)
    small(ax, 15.7, 16.95, "→ PCA9685 #2 V+ (Pi 쪽, 약 1 m, 범위 밖)", va="center", color=ORANGE)
    wire(ax, n5, (n5[0], 10.95), c=ORANGE)
    netlabel(ax, (n5[0], 10.95), "+5V_LASER → ②", point="left", color=ORANGE, fc="#fff4e6", fs=8)

    # PCA9685 board (part confirmed, pinout assumed Adafruit-compatible)
    px, py, pw, ph = 15.5, 10.85, 4.3, 4.55
    box(ax, px, py, pw, ph, "PCA9685 보드 #1 (가정: Adafruit 호환)", fc="#eef3ff", ec=BLUE, fs=8.5, ls="--",
        title_dy=0.12)
    ax.add_patch(Rectangle((16.0, py + ph - 0.05), 2.4, 0.4, fc="#cfe0ff", ec=BLUE, lw=1.0, zorder=2))
    small(ax, 17.2, py + ph + 0.42, "단자대", ha="center", va="bottom", color=BLUE)
    for x, t in ((16.4, "V+"), (17.9, "GND")):
        pad(ax, (x, py + ph + 0.15), s=0.22, fc="#9db9f2")
        small(ax, x + 0.18, py + ph + 0.15, t, va="center", color=INK, fontsize=6.5)
    wire(ax, (17.9, py + ph + 0.26), (17.9, 16.05), (19.2, 16.05))
    gnd(ax, (19.2, 16.05))
    header = [("GND", 14.75, f"핀 {c['pin_pca_gnd']} GND"), ("OE", 14.15, None), ("SCL", 13.55, f"핀 {c['pin_scl']} SCL"),
              ("SDA", 12.95, f"핀 {c['pin_sda']} SDA"), ("VCC", 12.35, f"핀 {c['pin_pca_vcc']} 3.3V"), ("V+", 11.75, None)]
    for name, y, lbl in header:
        pad(ax, (px, y))
        small(ax, px + 0.18, y, name, va="center", color=INK, fontsize=7)
        if lbl:
            wire(ax, (px - 0.7, y), (px - 0.1, y))
            netlabel(ax, (px - 0.7, y), lbl, fs=8)
    small(ax, px - 0.15, 14.15, "비움 (보드가 LOW 로 당김 = 출력 켜짐)", ha="right", va="center", fontsize=7)
    small(ax, px - 0.15, 11.75, "비움 (서보 전원은 단자대로)", ha="right", va="center", fontsize=7)
    small(ax, px + 0.18, 11.2, "제어 헤더 6 핀 순서는 흔한 배치 (가정)\n→ 보드 실크 인쇄를 보고 꽂음", fontsize=6.8, va="center")
    ax.text(17.75, 13.9, "0x40 · 50 Hz\nI2C 버스 7\nVCC = 로직 3.3 V\nV+ = 서보 5 V\nPWM 출력 = VCC 레벨\n(220 Ω 내장)",
            fontsize=7.2, ha="center", va="top", linespacing=1.35, zorder=3)
    # channel headers on the right edge: PWM (top) / V+ / GND (bottom)
    for ch, yc, servo in ((0, 13.95, "MG90S pan"), (1, 12.35, "MG90S tilt")):
        rows = ((yc + 0.32, "PWM", W_SIG), (yc, "V+", W_PLUS), (yc - 0.32, "GND", W_GND))
        small(ax, px + pw - 0.25, yc + 0.62, f"ch{ch}", ha="right", va="center", color=INK, fontsize=7.5)
        for y, t, col in rows:
            pad(ax, (px + pw, y), s=0.2)
            small(ax, px + pw - 0.18, y, t, ha="right", va="center", color=INK, fontsize=6.3)
            wire(ax, (px + pw + 0.1, y), (21.1, y), c=col, lw=2.2)
        box(ax, 21.1, yc - 0.55, 2.9, 1.1, servo, f"ch{ch} · 주황 신호 · 빨강 + · 갈색 GND",
            fc="#eef3ff", ec=BLUE, fs=8.5, body_fs=6.5, title_dy=0.15)
    small(ax, 21.1, 11.45, "갈색 (GND) 을 아래 줄에 (Adafruit 안내)\n선 색은 제조사마다 다를 수 있음",
          va="top", fontsize=6.8)
    small(ax, 0.3, 10.62, "• PCA9685 V+ · 단자대에 오린 5 V 핀 (2 · 4) 연결 금지   • 서보 전원과 보드 전원 분리   "
          "• ⏚ 기호는 모두 한 점 (공통 GND)", va="top", fontsize=7.8)
    wire(ax, (0.2, 10.3), (24.0, 10.3), c="#bbbbbb", lw=1.0, ls="--")


def draw_laser_and_arm(ax, c, v):
    section(ax, 0.2, 10.1, "② 레이저 구동 · arm 스위치 S1 · arm 감지")

    # S1: DPDT ON-ON (decided), lug numbering assumed (NKK-style: 2 and 5 common)
    bx, by, bw, bh = 9.25, 6.35, 2.1, 1.3
    ax.add_patch(FancyBboxPatch((bx, by), bw, bh, boxstyle="round,pad=0.02,rounding_size=0.1",
                                fc="#f2f2f2", ec=INK, lw=1.5, zorder=1))
    lugs = {1: (9.6, 7.3), 2: (10.3, 7.3), 3: (11.0, 7.3), 4: (9.6, 6.7), 5: (10.3, 6.7), 6: (11.0, 6.7)}
    wire(ax, lugs[2], lugs[3], c=GRAY, lw=1.2)          # drawn state = OFF: 2-3, 5-6
    wire(ax, lugs[5], lugs[6], c=GRAY, lw=1.2)
    for n, p in lugs.items():
        lug(ax, p)
        small(ax, p[0] - 0.14, p[1] + (0.17 if n <= 3 else -0.17), str(n), ha="right", va="center",
              color=INK, fontsize=7)
    ax.text(11.9, 8.95, "S1  DPDT ON-ON 토글 (arm 스위치, 비단락형)\n"
                        "위 줄 = 극 1 (레이저 전원), 아래 줄 = 극 2 (arm 감지)\n"
                        "가운데 2 · 5 = 공통, ON = 2-1 · 5-4, OFF = 2-3 · 5-6 (가정)\n"
                        "→ 단자 번호 · 연결은 멀티미터로 확인. 그림은 OFF 상태",
            fontsize=7.8, va="top", linespacing=1.45)

    # pole 1: lug 1 <- +5V_LASER, lug 2 -> laser module, lug 3 empty
    wire(ax, lugs[1], (9.6, 8.5), (9.25, 8.5), c=ORANGE)
    netlabel(ax, (9.25, 8.5), "+5V_LASER", color=ORANGE, fc="#fff4e6", fs=8)
    wire(ax, lugs[3], (11.0, 7.65))
    small(ax, 11.1, 7.75, "(비움)", va="center", fontsize=7)
    xl = 5.6
    wire(ax, lugs[2], (10.3, 9.2), (xl, 9.2), (xl, 7.35), c=ORANGE)

    # laser module (assumed: 2-wire 5 V with built-in resistor)
    ax.add_patch(FancyBboxPatch((xl - 0.6, 5.35), 1.2, 1.65, boxstyle="round,pad=0.02,rounding_size=0.1",
                                fc="#fdecec", ec=RED, lw=1.5, ls="--", zorder=1))
    diode_laser(ax, xl, 6.17)
    wire(ax, (xl, 7.35), (xl, 6.62), c=W_PLUS, lw=2.2)
    wire(ax, (xl, 5.72), (xl, 4.65), c=INK, lw=2.2)
    small(ax, xl + 0.12, 7.12, "+ 빨강", va="center", color=W_PLUS, fontsize=7)
    small(ax, xl + 0.12, 5.12, "− 검정", va="center", color=INK, fontsize=7)
    ax.text(xl - 0.75, 6.17, f"레이저 모듈 (가정)\n2선 · 5 V · ≤ {I_LASER_MAX_MA} mA\n내부 전류 제한 저항",
            fontsize=7.8, ha="right", va="center", linespacing=1.35)
    ax.text(0.3, 9.25, "⚠ 레이저 모듈이 3핀 (S · + · −) 형이면\n   이 그림대로 결선하지 말고 다시 확인",
            fontsize=7.8, color=RED, va="top", linespacing=1.4)

    # Q1 low-side switch
    q = nmos(ax, (xl - 0.3, 3.7))
    wire(ax, q["S"], (xl, 2.3))
    gnd(ax, (xl, 2.3))
    ax.text(xl + 0.65, 3.7, "Q1  2N7000 (TO-92)\n평평한 면 정면, 다리 아래:\n1 S · 2 G · 3 D (onsemi, 확인)",
            fontsize=7.8, va="center", linespacing=1.35)
    ng = (3.6, 3.7)
    wire(ax, q["G"], ng, (2.95, 3.7))
    dot(ax, ng)
    netlabel(ax, (2.95, 3.7), f"핀 {c['pin_laser']} LASER_EN", fs=8)
    resistor(ax, ng, (ng[0], 1.75))
    gnd(ax, (ng[0], 1.75))
    ax.text(ng[0] - 0.35, 2.75, "R1 100 kΩ\n게이트 풀다운", fontsize=8, ha="right", va="center", fontweight="bold")
    ax.text(0.3, 0.75, "⚠ 부팅 중 핀 29 상태는 SoC 기본 설정에 따름 → arm OFF 로 부팅",
            fontsize=8.3, color=RED, va="center")

    # pole 2: lug 4 <- 3.3 V, lug 6 <- GND, lug 5 -> R3 -> pin 31
    wire(ax, lugs[6], (11.0, 6.25), (11.9, 6.25))
    netlabel(ax, (11.9, 6.25), f"핀 {c['pin_arm_gnd']} GND", point="left", color=INK, fc="#eeeeee", fs=8)
    wire(ax, lugs[4], (9.6, 5.2), (11.9, 5.2), c=ORANGE)
    netlabel(ax, (11.9, 5.2), f"핀 {c['pin_arm_3v3']} 3.3V", point="left", color=ORANGE, fc="#fff4e6", fs=8)
    wire(ax, lugs[5], (10.3, 5.72), (14.6, 5.72))
    resistor(ax, (14.6, 5.72), (16.8, 5.72))
    ax.text(15.7, 6.05, "R3 1 kΩ 직렬", fontsize=8, ha="center", va="bottom", fontweight="bold")
    na = (17.4, 5.72)
    wire(ax, (16.8, 5.72), na, (18.0, 5.72))
    dot(ax, na)
    netlabel(ax, (18.0, 5.72), f"핀 {c['pin_arm']} ARM_SENSE", point="left", fs=8)
    resistor(ax, na, (na[0], 3.7))
    gnd(ax, (na[0], 3.7))
    ax.text(na[0] + 0.4, 4.7, "R2 100 kΩ\n선 끊김 → LOW", fontsize=8, va="center", fontweight="bold")
    ax.text(9.8, 2.75,
            f"• 시프터가 있으면: S1 ON → 핀 31 = {v['arm_hi']:.2f} V (≥ VIH {VIH_FRAC * V33:.2f} V),"
            f" S1 OFF → {v['arm_lo']:.2f} V (≤ VIL {VIL_FRAC * V33:.2f} V)\n"
            f"• S1 구동 {v['arm_drive'] * 1e3:.1f} mA ≥ 2 mA (TXB0108 조건), 풀다운 전류 {v['i_pd'] * 1e6:.0f} µA\n"
            "• 시프터가 있으면 선이 끊겨도 마지막 상태를 유지함 → 레이저 전원은 S1 극 1 이 끊음\n"
            "• R1 · Q1 · R2 · R3 는 작은 브레드보드 · 만능기판에 (가정), 오린 헤더와는 암-수 점퍼선",
            fontsize=7.8, va="top", linespacing=1.6)


def draw_schematic(ax, c, v):
    ax.set_xlim(0, 24.2)
    ax.set_ylim(0, 17.4)
    ax.set_aspect("equal")
    ax.axis("off")
    draw_power_and_pca(ax, c)
    draw_laser_and_arm(ax, c, v)


def draw_header(ax, c):
    ax.set_xlim(0, 10)
    ax.set_ylim(-2.4, 21.4)
    ax.axis("off")
    ax.text(5.0, 21.3, "③ 40핀 확장 헤더 배정", fontsize=11.5, fontweight="bold", ha="center", va="top")
    used = {
        c["pin_pca_vcc"]: "3.3V → PCA9685 VCC",
        c["pin_sda"]: "SDA → PCA9685 (버스 7)",
        c["pin_scl"]: "SCL → PCA9685 (버스 7)",
        c["pin_pca_gnd"]: "GND → PCA9685 GND",
        c["pin_arm_3v3"]: "3.3V → S1 단자 4",
        c["pin_laser"]: "GPIO01 → Q1 게이트",
        c["pin_arm_gnd"]: "GND → S1 단자 6",
        c["pin_arm"]: "GPIO11 ← R3 (ARM_SENSE)",
    }
    colors = {"3v3": ORANGE, "5v": RED, "gnd": "#444444", "i2c": BLUE, "gpio": GREEN, "uart": GRAY}
    ax.add_patch(FancyBboxPatch((4.25, 0.35), 1.5, 20.1, boxstyle="round,pad=0.05", fc="#f2f2f2", ec="#999999"))
    for pin in range(1, 41):
        y = 20 - (pin - 1) // 2
        x = 4.65 if pin % 2 else 5.35
        name, kind = HEADER[pin]
        on = pin in used
        fc = colors[kind] if (on or kind in ("3v3", "5v", "gnd")) else "#dddddd"
        ax.plot(x, y, "o", ms=15 if on else 12, mfc=fc, mec="black" if on else "#999999", mew=2 if on else 0.8, zorder=3)
        ax.text(x, y, str(pin), fontsize=6.5, ha="center", va="center", zorder=4,
                color="white" if fc != "#dddddd" else "#555555", fontweight="bold")
        label = used.get(pin, name)
        tx, ha = (4.1, "right") if pin % 2 else (5.9, "left")
        ax.text(tx, y, label, fontsize=7.8 if on else 6.8, ha=ha, va="center",
                fontweight="bold" if on else "normal", color=INK if on else "#888888")
    ax.text(5.0, -0.05, "핀 번호 기준 배치 (홀수 왼쪽 · 짝수 오른쪽).\n실물에서는 보드의 1번 표시를 확인",
            fontsize=7.5, ha="center", va="top", color=GRAY)
    legend = [("3.3V", ORANGE), ("5V", RED), ("GND", "#444444"), ("I2C", BLUE), ("사용 GPIO", GREEN), ("미사용", "#dddddd")]
    for i, (t, col) in enumerate(legend):
        lx, ly = 0.6 + (i % 3) * 3.1, -1.35 - (i // 3) * 0.8
        ax.plot(lx, ly, "o", ms=10, mfc=col, mec="#999999")
        ax.text(lx + 0.35, ly, t, fontsize=8, va="center")


def draw_notes(ax, v):
    ax.axis("off")
    cols = [
        ("근거 (확인한 출처)",
         "• TI TXB0108 (SCES643L): 외부 풀업 · 풀다운 > 50 kΩ, I/O 선 직렬\n"
         "  4 kΩ (계산 4.5 kΩ), VIH ≥ 0.65·VCCI · VIL ≤ 0.35·VCCI, ≤ 70 pF,\n"
         "  구동 측 ≥ ±2 mA. 40핀이 TXB0108 을 거친다 = 포럼 보고 (미확인)\n"
         "• onsemi 2N7000: VGS(th) 0.8 ~ 3.0 V, Ciss 20 (최대 50) pF\n"
         "• Adafruit PCA9685 안내: VCC 로직 3~5 V, V+ 서보 5~6 V,\n"
         "  OE LOW = 출력 켜짐 (기본 LOW), 채널 V+ · GND · PWM, 갈색 아래 줄\n"
         "• NVIDIA 개발자 키트: CSI 22핀 × 2 (CAM0 · CAM1),\n"
         "  15핀 카메라는 15↔22핀 케이블, DC 잭 5.5×2.5\n"
         "• Jetson.GPIO 2.1.9: 29 = GPIO01, 31 = GPIO11, 내부 풀업 무시"),
        ("계산 (시프터가 있다고 볼 때)",
         f"• 게이트 HIGH = 3.3 × 100k / (100k + 4.5k) = {v['gate_hi']:.2f} V\n"
         f"• arm ON (시프터가 LOW 유지 중): {v['arm_hi']:.2f} V ≥ {VIH_FRAC * V33:.2f} V\n"
         f"• arm OFF (시프터가 HIGH 유지 중): {v['arm_lo']:.2f} V ≤ {VIL_FRAC * V33:.2f} V\n"
         f"• S1 극 2 구동 3.3 V / 1 kΩ = {v['arm_drive'] * 1e3:.1f} mA ≥ 2 mA\n"
         f"• 풀다운 전류 3.3 V / 100 kΩ = {v['i_pd'] * 1e6:.0f} µA\n"
         "• 시프터가 없으면 게이트 = 3.3 V,\n"
         "  핀 31 은 S1 이 직접 정함\n"
         "• 위 값은 계산이며 측정 아님 (§4-7)"),
        ("가정 (점선 테두리 · 「가정」 표시)",
         "• PCA9685 보드 = Adafruit 호환 (헤더 · 단자대 · 채널 배치)\n"
         "• 9V→5V 모듈 = 단자형 강압 ≥ 3 A, 9 V 배럴 → 단자 어댑터\n"
         f"• 레이저 모듈 = 2선 5 V · ≤ {I_LASER_MAX_MA} mA · 내부 저항 (라벨 확인 전)\n"
         "• S1 단자 번호 (2 · 5 공통), 카메라 = CAM0\n"
         f"⚠ 2N7000 은 VGS {v['gate_hi']:.2f} V 에서 켜짐 보장 안 됨\n"
         f"  (VGS(th) 최대 {VGS_TH_MAX:.1f} V) → LED 시험 때 VDS 측정\n"
         "⚠ 부팅 중 핀 29 상태 미확인 → arm OFF 로 부팅\n"
         "• 참고: Adafruit 는 V+ 에 n × 100 µF 전해 콘덴서를 권장\n"
         "  (부품 목록에 없음, 추가는 학생 결정)"),
        ("저항 목록 · v2 대비 변경",
         "• R1 100 kΩ — Q1 게이트 풀다운\n"
         "• R2 100 kΩ — 핀 31 풀다운 (선 끊김)\n"
         "• R3 1 kΩ — S1 단자 5 → 핀 31 직렬\n"
         "  = 100 kΩ × 2, 1 kΩ × 1 (1/4 W 탄소피막 ±5 %)\n"
         "• 2N2222 + 1 kΩ + 10 kΩ → 2N7000 + 100 kΩ\n"
         "• arm 감지: 스위치→GND + 10 kΩ 풀업\n"
         "  → 3.3 V ↔ GND 전환 + 1 kΩ + 100 kΩ\n"
         "• arm 스위치 = DPDT ON-ON (비단락형)\n"
         "• GPIO 핀 미정 → 29 (레이저) · 31 (arm)"),
    ]
    xs = (0.0, 0.27, 0.49, 0.77)
    for x, (title, body) in zip(xs, cols):
        ax.text(x, 1.0, title, fontsize=10.5, fontweight="bold", va="top", transform=ax.transAxes)
        ax.text(x, 0.87, body, fontsize=8.2, va="top", linespacing=1.5, transform=ax.transAxes)


def main():
    v = check(CFG)
    positive_controls()
    crosscheck_jetson_gpio()
    print("values: " + ", ".join(f"{k}={val:.4g}" for k, val in v.items()))

    fig = plt.figure(figsize=(22, 14.2))
    fig.suptitle("젯슨 쪽 회로 구성도 v1.1 — 오린 · 카메라 · PCA9685 #1 · 레이저 · arm  "
                 "(핀 29 · 31 · 17 · 30 학생 결정 2026-11-21 · 실선 = 확정 부품, 점선 = 가정 부품)",
                 fontsize=14.5, fontweight="bold", y=0.988)
    draw_schematic(fig.add_axes([0.01, 0.245, 0.70, 0.725]), CFG, v)
    draw_header(fig.add_axes([0.72, 0.245, 0.27, 0.725]), CFG)
    draw_notes(fig.add_axes([0.02, 0.01, 0.97, 0.215]), v)
    OUT.mkdir(exist_ok=True)
    fig.savefig(OUT / "jetson_circuit.png", dpi=110)
    print("ok")


if __name__ == "__main__":
    main()
