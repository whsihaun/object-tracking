#!/usr/bin/env python3
"""Hardware-free tests for tools/laser_pattern.py (beam-off sine sweep of the laser servos).

    python3 tests/test_laser_pattern.py          (or: python3 -m pytest tests/test_laser_pattern.py)

The tool runs on the fake PCA9685 with a short sweep patched into hw/limits.py (the real 60 s values
are checked by check_pattern on the committed hw/laser_calib.json). Checked: nothing is written
before the checks and the laser-off answer, only ch0 / ch1 LEDn (and the chip registers when it owns
the chip) are written, ch15 never, laser_on 0 on every row, the sweep stays inside boresight +/-
amplitude and moves the way the calibration says, a held mover keeps its pulses, q / Ctrl-C hold.
Positive controls: a sweep that leaves the pulse band, or outruns the jog speed, is refused.
"""

from __future__ import annotations

import contextlib
import csv
import io
import json
import math
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

import laser_pattern as LP                 # noqa: E402
from hw import limits as L                 # noqa: E402
from src import pca9685 as P               # noqa: E402
from src.sensing import calib as CAL       # noqa: E402

K = CAL.DESIGN_US_PER_DEG
LASER_REGS = set(range(P.led_reg(0), P.led_reg(2)))
CHIP_REGS = {P.MODE1, P.PRE_SCALE}
CALIB_0042 = {"pan": {"boresight_us": 2227.05, "direction": 1}, "tilt": {"boresight_us": 1561.29, "direction": -1}}
SHORT = dict(LASER_PATTERN_PAN_AMP_DEG=3.0, LASER_PATTERN_TILT_AMP_DEG=1.5, LASER_PATTERN_PAN_PERIOD_S=1.0,
             LASER_PATTERN_TILT_PERIOD_S=0.5, LASER_PATTERN_DURATION_S=2.0)       # peak 18.8 deg/s each
SEEN = {"runs": 0, "play_rows": 0}


class Keys:
    """Scripted key presses: steps of (calls to wait, keys); afterwards no key."""

    def __init__(self, steps):
        self.steps, self.wait = list(steps), 0

    def __call__(self):
        if not self.steps:
            return ""
        n, chars = self.steps[0]
        if self.wait < n:
            self.wait += 1
            return ""
        self.steps.pop(0)
        self.wait = 0
        if chars == "^C":
            raise KeyboardInterrupt()
        return chars


@contextlib.contextmanager
def patched(**kw):
    vals = {**SHORT, **kw}
    saved = {k: getattr(L, k) for k in vals}
    for k, v in vals.items():
        setattr(L, k, v)
    try:
        yield
    finally:
        for k, v in saved.items():
            setattr(L, k, v)


def pulse(bus, ch):
    st = P.decode_channel(bus.regs[P.led_reg(ch):P.led_reg(ch) + 4])
    return None if st["full_off"] else round(st["off"] * (P.prescale_for(50) + 1) / P.OSC_HZ * 1e6, 1)


def run(steps=((0, "y"),), bus=None, calib=CALIB_0042, **kw):
    d = tempfile.mkdtemp(prefix="laser-pattern-test-")
    path = Path(d, "laser_calib.json")
    if calib is not None:
        path.write_text(json.dumps(calib))
    bus = bus or P.FakeBus()
    out = io.StringIO()
    with patched(**kw), contextlib.redirect_stdout(out):
        code = LP.main(["--dry-run", "--run-id", "t", "--out-dir", d, "--calib", str(path)], bus=bus, keys=Keys(steps))
    csvs = list(Path(d).glob("t-orin.csv"))
    rows = list(csv.DictReader(open(csvs[0]))) if csvs else []
    head = json.loads(Path(d, "t-orin.json").read_text()) if csvs else {}
    SEEN["runs"] += 1
    SEEN["play_rows"] += sum(r["phase"] == "play" for r in rows)
    return code, out.getvalue(), rows, head, bus


def test_the_real_sweep_fits_the_band_around_the_committed_boresight():
    c = CAL.load_laser_calib()                                    # hw/laser_calib.json (00:42 run)
    assert c is not None
    got = LP.check_pattern(c)
    for ax, amp in (("pan", L.LASER_PATTERN_PAN_AMP_DEG), ("tilt", L.LASER_PATTERN_TILT_AMP_DEG)):
        b = c[ax]["us_ref"]
        assert got[ax] == (round(b - amp * K, 2), round(b + amp * K, 2)), (ax, got[ax], b)
    c42 = CAL.make_laser_calib(CALIB_0042)                        # by hand: 2227.05 +/- 111.11, 1561.29 -/+ 88.89
    assert LP.check_pattern(c42) == {"pan": (2115.94, 2338.16), "tilt": (1472.4, 1650.18)}
    axes, duration = LP.pattern()
    for amp, period in axes.values():                             # whole periods: the sweep ends on the boresight
        assert abs(duration / period - round(duration / period)) < 1e-9 and 2 * math.pi * amp / period <= 20.0


def test_a_run_sweeps_around_the_boresight_and_ends_there():
    code, out, rows, head, bus = run()
    assert code == 0 and head["summary"]["exit"] == "normal", out[-600:]
    play = [r for r in rows if r["phase"] == "play"]
    assert len(play) == round(SHORT["LASER_PATTERN_DURATION_S"] / LP.DT) == 100, len(play)
    assert head["summary"]["ticks"] == len(rows) and "jump" in {r["phase"] for r in rows}   # nothing was held
    bore = {"pan": 2227.05, "tilt": 1561.29}
    for ax, amp, period in (("pan", 3.0, 1.0), ("tilt", 1.5, 0.5)):
        us = [float(r[f"{ax}_us"]) for r in play]
        deg = [float(r[f"{ax}_deg"]) for r in play]
        want = [amp * math.sin(2 * math.pi * i * LP.DT / period) for i in range(1, len(play) + 1)]
        assert max(us) - min(us) > 2 * amp * K * 0.95, (ax, min(us), max(us))     # precondition: it moved
        assert all(abs(u - bore[ax]) <= amp * K + 0.011 for u in us), ax
        assert all(abs(d - w) < 2e-3 for d, w in zip(deg, want)), ax               # logged angle = the sine
        sign = CALIB_0042[ax]["direction"]                        # pulse = boresight + sign x K x the sine
        assert all(abs((u - bore[ax]) - sign * K * w) < 0.02 for u, w in zip(us, want)), ax
        assert abs(float(rows[-1][f"{ax}_us"]) - bore[ax]) < 0.011, (ax, rows[-1])        # ends on the boresight
        assert abs(pulse(bus, LP.A.CHANNELS[ax]) - bore[ax]) <= 4.88 / 2 + 0.1, ax         # and holds it (1 count)
    assert {r["laser_on"] for r in rows} == {"0"} and head["settings"]["laser_power_off_confirmed"] is True
    stray = [(r, v) for r, v in bus.writes if r not in LASER_REGS | CHIP_REGS]
    assert stray == [], stray[:4]                                    # ch15 and ALL_LED never written
    ts = [float(r["t"]) for r in rows]
    assert all(b > a for a, b in zip(ts, ts[1:])) and (ts[-1] - ts[0]) / (len(ts) - 1) < 0.0215, ts[-1]
    s = head["summary"]
    assert s["clipped"] == 0 and s["readback_mismatches"] == 0
    assert 1.9 < s["play_end_monotonic_s"] - s["play_start_monotonic_s"] < 2.3, s


def test_refusals_write_nothing():
    for kw, calib, steps, words in (
            ({}, None, ((0, "y"),), "no "),                                              # no calibration
            ({}, CALIB_0042, ((0, "n"),), "Stopped before any pulse"),                   # laser not confirmed OFF
            ({"LASER_PATTERN_PAN_AMP_DEG": 30.0, "LASER_PATTERN_PAN_PERIOD_S": 10.0},     # 2560 us > 2500
             CALIB_0042, ((0, "y"),), "leaves the pulse band"),
            ({"LASER_PATTERN_TILT_PERIOD_S": 0.25}, CALIB_0042, ((0, "y"),), "peak speed")):   # 37.7 deg/s
        code, out, rows, head, bus = run(steps, calib=calib, **kw)
        assert code == 1 and bus.writes == [] and rows == [] and words in out, (kw, out)
    code, out, rows, head, bus = run()                               # control: the same run without the fault
    assert code == 0 and bus.writes, out[-300:]


def test_joins_a_chip_where_the_mover_holds_and_keeps_its_pulses():
    bus = P.FakeBus()
    mover = P.PCA9685Servos(bus, P.ADDRESS, (12, 13), L.MOVER_PULSE_US)
    mover.start()
    mover.set_pulse_us(12, 1344.4)
    mover.set_pulse_us(13, 1277.8)
    laser = P.PCA9685Servos(bus, P.ADDRESS, (0, 1), L.LASER_SERVO_FIRST_RUN_US)
    laser.start()
    laser.set_pulse_us(0, 2150.0)                                     # laser_align left them near the boresight
    laser.set_pulse_us(1, 1600.0)
    before = {ch: pulse(bus, ch) for ch in (12, 13)}
    n0 = len(bus.writes)
    code, out, rows, head, bus = run(bus=bus)
    assert code == 0 and head["settings"]["chip"]["mode"] == "joined", out[-400:]
    assert {ch: pulse(bus, ch) for ch in (12, 13)} == before           # the mover still pulses as before
    new = bus.writes[n0:]
    assert [(r, v) for r, v in new if r not in LASER_REGS] == [], [(r, v) for r, v in new if r not in LASER_REGS][:4]
    held = head["settings"]["held_us"]["pan"]
    step = L.LASER_ALIGN_SPEED_DEG_S * LP.DT * K
    assert "jump" not in {r["phase"] for r in rows} and abs(float(rows[0]["pan_us"]) - held) <= step + 0.011, rows[0]
    glide = [float(r["pan_us"]) for r in rows if r["phase"] == "glide"]
    assert glide and max(abs(b - a) for a, b in zip(glide, glide[1:])) <= step + 0.011     # glide speed limit
    assert sum(r["phase"] == "play" for r in rows) == 100


def test_q_and_ctrl_c_stop_and_hold():
    for key, exit_word in (("q", "quit"), ("^C", "stopped")):
        code, out, rows, head, bus = run(((0, "y"), (40, key)))
        assert code == 1 and head["summary"]["exit"].startswith(exit_word), (key, out[-300:])
        n_play = sum(r["phase"] == "play" for r in rows)
        assert 0 < n_play < 100 and pulse(bus, 0) is not None and pulse(bus, 1) is not None, (key, n_play)


def test_zz_preconditions():
    assert SEEN["runs"] >= 9 and SEEN["play_rows"] >= 300, SEEN
    print(f"    {SEEN['runs']} tool runs, {SEEN['play_rows']} sweep commands")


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
