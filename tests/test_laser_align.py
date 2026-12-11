#!/usr/bin/env python3
"""Hardware-free tests for tools/laser_align.py and the laser pulse map in src/sensing/calib.py.

    python3 tests/test_laser_align.py          (or: python3 -m pytest tests/test_laser_align.py)

Scripted keys drive the tool on the fake PCA9685. Checked: nothing is written before the laser-off
answer, only ch0 / ch1 LEDn (and the chip registers when it owns the chip) are written, ch15 never,
laser_on is 0 on every row, the recorded pulses and directions reach hw/laser_calib.json only on a
finished run, a held mover keeps its pulses, and the calib file is checked before use.
"""

from __future__ import annotations

import contextlib
import csv
import io
import json
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

import laser_align as A                    # noqa: E402
from hw import limits as L                 # noqa: E402
from src import pca9685 as P               # noqa: E402
from src.sensing import calib as CAL       # noqa: E402

K = CAL.DESIGN_US_PER_DEG
LASER_REGS = set(range(P.led_reg(0), P.led_reg(2)))
CHIP_REGS = {P.MODE1, P.PRE_SCALE}
SEEN = {"runs": 0, "rows": 0}


class Keys:
    """Scripted key presses: steps of (calls to wait, keys). When the script ends: 'q'."""

    def __init__(self, steps):
        self.steps, self.wait = list(steps), 0

    def __call__(self):
        if not self.steps:
            return "q"
        n, chars = self.steps[0]
        if self.wait < n:
            self.wait += 1
            return ""
        self.steps.pop(0)
        self.wait = 0
        if chars == "^C":
            raise KeyboardInterrupt()
        return chars


def pulse(bus, ch):
    st = P.decode_channel(bus.regs[P.led_reg(ch):P.led_reg(ch) + 4])
    return None if st["full_off"] else round(st["off"] * (P.prescale_for(50) + 1) / P.OSC_HZ * 1e6, 1)


def run(steps, bus=None, extra=()):
    d = tempfile.mkdtemp(prefix="laser-align-test-")
    calib = Path(d, "laser_calib.json")
    bus = bus or P.FakeBus()
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        code = A.main(["--dry-run", "--run-id", "t", "--out-dir", d, "--calib", str(calib), *extra],
                      bus=bus, keys=Keys(steps))
    csvs = list(Path(d).glob("t-orin.csv"))
    rows = list(csv.DictReader(open(csvs[0]))) if csvs else []
    head = json.loads(Path(d, "t-orin.json").read_text()) if csvs else {}
    SEEN["runs"] += 1
    SEEN["rows"] += len(rows)
    return code, out.getvalue(), rows, head, calib, bus


# pan: lower servo moved (l), A (+5 deg), Enter, direction y; tilt: upper (u), d d d (-3 deg), Enter, direction n
GOOD = [(0, "y"), (5, "l"), (5, "A"), (20, "\r"), (40, "y"), (5, "u"), (5, "ddd"), (20, "\r"), (40, "n")]


def test_calib_map_round_trip_and_refusals():
    c = CAL.make_laser_calib({"pan": {"boresight_us": 1555.56, "direction": 1},
                              "tilt": {"boresight_us": 1466.67, "direction": -1}})
    assert abs(CAL.laser_us("pan", 0.0, c) - 1555.56) < 1e-9 and abs(CAL.laser_us("pan", 9.0, c) - (1555.56 + 100)) < 1e-6
    assert abs(CAL.laser_us("tilt", 9.0, c) - (1466.67 - 100)) < 1e-6        # direction -1: up = less pulse
    for ax in ("pan", "tilt"):
        for deg in (-40.0, -3.3, 0.0, 17.0, 60.0):
            assert abs(CAL.laser_deg(ax, CAL.laser_us(ax, deg, c), c) - deg) < 1e-9
    bad = [{"pan": {"boresight_us": 1500, "direction": 1}},                                 # no tilt
           {"pan": {"boresight_us": 2600, "direction": 1}, "tilt": {"boresight_us": 1500, "direction": 1}},
           {"pan": {"boresight_us": 1500, "direction": 0}, "tilt": {"boresight_us": 1500, "direction": 1}},
           {"pan": {"boresight_us": float("nan"), "direction": 1}, "tilt": {"boresight_us": 1500, "direction": 1}}]
    for data in bad:
        try:
            CAL.make_laser_calib(data)
        except ValueError:
            continue
        raise AssertionError(f"accepted {data}")
    assert CAL.load_laser_calib(Path(tempfile.mkdtemp(), "none.json")) is None
    saved = L.LASER_SERVO_FIRST_RUN_US
    try:                                                   # positive control: the band comes from hw/limits.py
        L.LASER_SERVO_FIRST_RUN_US = (1400.0, 1600.0)
        try:
            CAL.make_laser_calib({"pan": {"boresight_us": 1700, "direction": 1},
                                  "tilt": {"boresight_us": 1500, "direction": 1}})
        except ValueError:
            pass
        else:
            raise AssertionError("1700 us accepted with a 1400..1600 band")
    finally:
        L.LASER_SERVO_FIRST_RUN_US = saved


def test_a_full_run_saves_the_boresight_and_directions():
    code, out, rows, head, calib, bus = run(GOOD)
    assert code == 0 and calib.exists(), out[-600:]
    data = json.loads(calib.read_text())
    assert abs(data["pan"]["boresight_us"] - (1500 + 5 * K)) < 0.01 and data["pan"]["direction"] == 1, data
    assert abs(data["tilt"]["boresight_us"] - (1500 - 3 * K)) < 0.01 and data["tilt"]["direction"] == -1, data
    assert CAL.load_laser_calib(calib)["tilt"]["us_per_deg"] == -K
    # preconditions: the code ran, commanded, and the pulses changed
    assert len(rows) > 100 and head["summary"]["ticks"] == len(rows), (len(rows), head["summary"]["ticks"])
    pans = [float(r["pan_us"]) for r in rows]
    tilts = [float(r["tilt_us"]) for r in rows]
    assert max(pans) - min(pans) > 100 and max(tilts) - min(tilts) > 100
    # the direction check went +10 deg of pulse from each boresight and came back
    assert abs(max(pans) - (1500 + 15 * K)) < 0.01 and abs(max(tilts) - (1500 + 7 * K)) < 0.01, (max(pans), max(tilts))
    assert {r["laser_on"] for r in rows} == {"0"} and head["settings"]["laser_power_off_confirmed"] is True
    stray = [(r, v) for r, v in bus.writes if r not in LASER_REGS | CHIP_REGS]
    assert stray == [], stray[:4]                                    # ch15 and ALL_LED never written
    ts = [float(r["t"]) for r in rows]
    assert all(b > a for a, b in zip(ts, ts[1:])) and (ts[-1] - ts[0]) / (len(ts) - 1) < 0.0215, ts[-1]
    step = max(abs(b - a) for a, b in zip(pans, pans[1:]))
    assert step <= L.LASER_ALIGN_SPEED_DEG_S * A.DT * K + 0.011, step    # jog speed limit (log keeps 0.01 us)
    assert abs(pulse(bus, 0) - (1500 + 5 * K)) <= 4.88 / 2 + 0.1, pulse(bus, 0)   # holds the boresight (1 count)
    assert head["summary"]["clipped"] == 0 and head["summary"]["readback_mismatches"] == 0


def test_no_pulse_before_the_laser_off_answer_and_quit_saves_nothing():
    for first in ("n", "\r", "x"):
        code, out, rows, head, calib, bus = run([(0, first)])
        assert code == 1 and bus.writes == [] and rows == [] and not calib.exists(), (first, out)
    code, out, rows, head, calib, bus = run([(0, "y"), (5, "l"), (5, "A"), (20, "\r"), (40, "y"), (5, "q")])
    assert code == 1 and not calib.exists() and head["summary"]["exit"] == "quit" and rows, out[-300:]
    code, out, rows, head, calib, bus = run([(0, "y"), (5, "l"), (5, "A"), (10, "^C")])
    assert code == 1 and not calib.exists() and head["summary"]["exit"].startswith("stopped"), out[-300:]
    assert pulse(bus, 0) is not None                                 # Ctrl-C holds where it is


def test_swapped_plugs_stop_before_anything_is_recorded():
    for script, words in (([(0, "y"), (5, "u")], "ch0 moved the UPPER servo"),                  # pan on the upper
                          ([(0, "y"), (5, "l"), (5, "\r"), (40, "y"), (5, "l")], "ch1 moved the LOWER servo")):
        code, out, rows, head, calib, bus = run(script)
        assert code == 1 and not calib.exists() and words in out and "swap the servo plugs" in out, out[-500:]
        assert head["summary"]["exit"].startswith("wrong servo"), head["summary"]["exit"]
        assert "ident" in {r["phase"] for r in rows}
    code, out, rows, head, calib, bus = run(GOOD)                    # control: the right answers save
    idents = [float(r["pan_us"]) for r in rows if r["phase"] == "ident" and r["axis"] == "pan"]
    assert code == 0 and abs(max(idents) - min(idents) - 2 * L.LASER_ALIGN_IDENT_DEG * K) < 0.02, (code, idents[:3])


def test_joins_a_chip_where_the_mover_holds_and_keeps_its_pulses():
    bus = P.FakeBus()
    mover = P.PCA9685Servos(bus, P.ADDRESS, (12, 13), L.MOVER_PULSE_US)
    mover.start()
    mover.set_pulse_us(12, 1344.4)
    mover.set_pulse_us(13, 1277.8)
    laser = P.PCA9685Servos(bus, P.ADDRESS, (0, 1), L.LASER_SERVO_FIRST_RUN_US)
    laser.start()
    laser.set_pulse_us(0, 1600.0)                                     # an earlier run left the laser holding
    laser.set_pulse_us(1, 1400.0)
    before = {ch: pulse(bus, ch) for ch in (12, 13)}
    n0 = len(bus.writes)
    code, out, rows, head, calib, bus = run(GOOD, bus=bus)
    assert code == 0 and head["settings"]["chip"]["mode"] == "joined", out[-400:]
    assert {ch: pulse(bus, ch) for ch in (12, 13)} == before           # the mover still pulses as before
    new = bus.writes[n0:]
    assert [(r, v) for r, v in new if r not in LASER_REGS] == [], [(r, v) for r, v in new if r not in LASER_REGS][:4]
    held = head["settings"]["held_us"]["pan"]                         # 1600 us as the chip counts it
    assert abs(held - 1600.0) <= 4.88 / 2 and "jump" not in {r["phase"] for r in rows}, (held, rows[0])
    step = L.LASER_ALIGN_SPEED_DEG_S * A.DT * K
    assert abs(float(rows[0]["pan_us"]) - held) <= step + 0.011, rows[0]     # first command: one step from there
    data = json.loads(calib.read_text())
    assert abs(data["pan"]["boresight_us"] - (held + 5 * K)) < 0.01, data
    out2 = io.StringIO()
    with contextlib.redirect_stdout(out2):
        assert A.main(["--dry-run", "--release"], bus=bus) == 0
    assert pulse(bus, 0) is None and pulse(bus, 1) is None and pulse(bus, 12) is not None, out2.getvalue()
    assert (bus.regs[P.MODE1] & P.MODE1_SLEEP) == 0                  # kept awake for the mover


def test_zz_preconditions():
    assert SEEN["runs"] >= 7 and SEEN["rows"] > 300, SEEN
    print(f"    {SEEN['runs']} tool runs, {SEEN['rows']} logged commands")


if __name__ == "__main__":
    tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_") and callable(f)]
    failed = 0
    for name, fn in tests:
        try:
            fn()
            print(f"PASS  {name}")
        except Exception as e:                            # report every test, then exit 1
            failed += 1
            print(f"FAIL  {name}: {type(e).__name__}: {e}")
    print(f"{len(tests) - failed}/{len(tests)} passed")
    sys.exit(1 if failed or not tests else 0)
