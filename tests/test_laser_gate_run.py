#!/usr/bin/env python3
"""Hardware-free tests for tools/laser_gate_run.py: synthetic camera, in-memory PCA9685 (FakeBus) and
arm switch (FakeGPIO), with test limits so the gate can switch ON.

    python3 tests/test_laser_gate_run.py        (or: python3 -m pytest tests/test_laser_gate_run.py)

Checked from the gate log, tick by tick: the ch15 read-back equals the decision on every tick; with
every condition met ch15 comes ON; the arm switch OFF, the ball leaving the view, a held pulse outside
the angle limits and a sleeping chip each turn it OFF with their own reason and it comes back when
they clear; a stalled control thread trips the watchdog and the latch holds until the arm switch has
been OFF and ON; a lost ch15 write stops the run with ch15 OFF; Ctrl-C (SIGINT) ends the run OFF;
the tool writes no register except the four LED15 ones (servos, MODE1 / MODE2 / PRE_SCALE untouched).
"""

from __future__ import annotations

import csv
import math
import signal
import sys
import tempfile
import threading
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

import laser_gate_run as G                 # noqa: E402
from hw import limits as L                 # noqa: E402
from src import camera as C                # noqa: E402
from src import detect_target as D         # noqa: E402
from src import pca9685 as P               # noqa: E402
from src import safety as S                # noqa: E402
from src.arm import ArmSwitch, FakeGPIO    # noqa: E402
from src.logger import RunLogger           # noqa: E402
from src.sensing import calib as CAL       # noqa: E402

CALIB = CAL.make_laser_calib({"pan": {"boresight_us": 2227.05, "direction": 1},
                              "tilt": {"boresight_us": 1561.29, "direction": -1}})
TEST_LIMITS = dict(LASER_PAN_DEG=(-20.0, 20.0), LASER_TILT_DEG=(-15.0, 15.0),
                   LASER_WORK_AREA_MM=((-200.0, 50.0), (200.0, 50.0), (200.0, 250.0), (-200.0, 250.0)))
PIVOT = (0.0, 150.0)
LED15 = set(range(P.led_reg(15), P.led_reg(15) + 4))
W, H = 640, 360
SEEN = {"runs": 0, "ticks": 0, "on_ticks": 0}


class Rig:
    """One run of G.run() on fake devices; events = [(seconds after start, function)] run on a timer."""

    def __init__(self, seconds=2.0, path=None, events=(), reader_cls=P.PCA9685Reader, out=None):
        self.out = out or tempfile.mkdtemp()
        self.bus = G.fake_chip(CALIB)
        self.writes0 = len(self.bus.writes)
        self.gpio = FakeGPIO(level=1)
        self.arm = ArmSwitch(gpio=self.gpio)
        self.reader = reader_cls(self.bus)
        self.switch = P.PCA9685LaserSwitch(self.bus)
        self.seconds, self.events = seconds, events
        self.backend = C.FakeBackend(width=W, height=H, fps=60.0, radius_px=20.0, noise_std=2.0,
                                     path=path or (lambda t: (W / 2 + 60 * math.sin(2 * math.pi * t),
                                                              H / 2 + 30 * math.cos(2 * math.pi * t))))
        self.messages = []

    def go(self, raise_exc=True):
        saved = {k: getattr(L, k) for k in TEST_LIMITS}
        saved_pivot = CAL.LASER_PIVOT_XY_MM
        for k, v in TEST_LIMITS.items():
            setattr(L, k, v)
        CAL.LASER_PIVOT_XY_MM = PIVOT
        self.gate = S.LaserGate(self.switch, S.SafetyConfig.from_limits())
        cam_log = RunLogger("t-cam", out_dir=self.out, extra_fields=G.CAM_FIELDS)
        gate_log = RunLogger("t-gate", out_dir=self.out, extra_fields=G.GATE_FIELDS)
        cam = C.Camera(self.backend)               # after the loggers: path(t) and the timers start together
        timers = [threading.Timer(t, fn) for t, fn in self.events]
        for tm in timers:
            tm.start()
        self.error = None
        try:
            with S.LaserGuard(self.gate):
                self.result = G.run(cam, D.ASSUMED, self.gate, self.switch, self.arm, self.reader, CALIB,
                                    cam_log, gate_log, self.seconds, on_change=self.messages.append)
        except BaseException as e:                 # noqa: B902
            self.error = e
            if raise_exc and not isinstance(e, (KeyboardInterrupt, RuntimeError)):
                raise
        finally:
            for tm in timers:
                tm.cancel()
            cam.close()
            cam_log.close()
            gate_log.close()
            for k, v in saved.items():
                setattr(L, k, v)
            CAL.LASER_PIVOT_XY_MM = saved_pivot
        self.rows = list(csv.DictReader(open(gate_log.csv_path)))
        SEEN["runs"] += 1
        SEEN["ticks"] += len(self.rows)
        SEEN["on_ticks"] += sum(r["ch15_on"] == "1" for r in self.rows)
        return self

    def check_common(self):
        bad = [r["tick"] for r in self.rows if r["decision_on"] != r["ch15_on"]]
        assert not bad, f"read-back differs from the decision at ticks {bad[:10]}"
        foreign = [(r, v) for r, v in self.bus.writes[self.writes0:] if r not in LED15]
        assert not foreign, f"writes outside LED15: {foreign[:10]}"
        assert G.run.__name__ and not self.switch.on and self.gate.closed is not None
        st = P.decode_channel(self.bus.regs[P.led_reg(15):P.led_reg(15) + 4])
        assert st["full_off"], f"ch15 not OFF at the end: {st}"


def segments(rows, key="ch15_on"):
    """[(value, first t, last t)] of consecutive rows with the same value."""
    out = []
    for r in rows:
        v, t = r[key], float(r["t"])
        if out and out[-1][0] == v:
            out[-1][2] = t
        else:
            out.append([v, t, t])
    return out


def test_on_when_every_condition_holds():
    rig = Rig(seconds=1.5).go()
    rig.check_common()
    seg = segments(rig.rows)
    assert [s[0] for s in seg] == ["0", "1"], seg
    assert seg[1][1] < 0.3, f"ON only at {seg[1][1]:.2f} s"          # 5 frames + 3 arm reads, then ON
    on = [r for r in rig.rows if r["ch15_on"] == "1"]
    assert all(r["reasons"] == "" for r in on) and rig.result["readback_disagreements"] == 0
    print(f"    ON from {seg[1][1]:.3f} s, {len(on)} of {len(rig.rows)} ticks ON")


def test_arm_off_turns_off_and_back_on():
    rig = Rig(seconds=2.0)
    rig.events = [(0.6, lambda: setattr(rig.gpio, "level", 0)), (1.2, lambda: setattr(rig.gpio, "level", 1))]
    rig.go()
    rig.check_common()
    seg = segments(rig.rows)
    assert [s[0] for s in seg] == ["0", "1", "0", "1"], seg
    off = [r for r in rig.rows if 0.7 < float(r["t"]) < 1.15]
    assert off and all(r["ch15_on"] == "0" and "disarmed" in r["reasons"] for r in off)
    first_low = next(r for r in rig.rows if float(r["t"]) > 0.55 and r["armed"] == "0")
    assert first_low["ch15_on"] == "0", "the tick that read the arm OFF must already be OFF"
    print(f"    OFF {seg[2][1]:.3f}..{seg[2][2]:.3f} s (arm low 0.6..1.2 s)")


def test_ball_out_of_view_turns_off():
    def path(t):
        return (-500.0, -500.0) if 0.6 <= t < 1.1 else (W / 2, H / 2)
    rig = Rig(seconds=1.8, path=path).go()
    rig.check_common()
    seg = segments(rig.rows)
    assert [s[0] for s in seg] == ["0", "1", "0", "1"], seg
    gone = [r for r in rig.rows if 0.65 < float(r["frame_ts"] or 0) < 1.05]
    assert gone and all(r["ch15_on"] == "0" and "tracking_unstable" in r["reasons"] and r["hits"] == "0" for r in gone)
    late = [r for r in gone if r["det_age_ms"] == "" or float(r["det_age_ms"]) > L.SAFETY_OCCLUSION_TIMEOUT_S * 1e3 + 20]
    assert late and all("occluded" in r["reasons"] for r in late)          # empty age: track dropped
    print(f"    OFF {seg[2][1]:.3f}..{seg[2][2]:.3f} s (ball out 0.6..1.1 s)")


def test_pulse_outside_angle_limit_and_sleeping_chip_turn_off():
    rig = Rig(seconds=2.0)
    pan_reg = P.led_reg(P.PAN_CH)
    reader = P.PCA9685Reader(rig.bus)
    far = round((CALIB["pan"]["us_ref"] + 25 * CAL.DESIGN_US_PER_DEG) / reader.tick_us)    # pan +25 deg
    home = rig.bus.regs[pan_reg + 2:pan_reg + 4]

    def set_pan(counts_lh):
        rig.bus.regs[pan_reg + 2:pan_reg + 4] = counts_lh
    rig.events = [(0.5, lambda: set_pan([far & 0xFF, far >> 8])), (0.9, lambda: set_pan(home)),
                  (1.3, lambda: rig.bus.regs.__setitem__(P.MODE1, P.MODE1_ASLEEP)),
                  (1.7, lambda: rig.bus.regs.__setitem__(P.MODE1, P.MODE1_AWAKE))]
    rig.go()
    rig.check_common()
    seg = segments(rig.rows)
    assert [s[0] for s in seg] == ["0", "1", "0", "1", "0", "1"], seg
    a = [r for r in rig.rows if 0.55 < float(r["t"]) < 0.85]
    assert a and all(r["ch15_on"] == "0" and "angle_limit" in r["reasons"] and float(r["pan_deg"]) > 24 for r in a)
    b = [r for r in rig.rows if 1.35 < float(r["t"]) < 1.65]
    assert b and all(r["ch15_on"] == "0" and r["chip_awake"] == "0" and "angle_limit" in r["reasons"] for r in b)
    print(f"    angle OFF {seg[2][1]:.3f}..{seg[2][2]:.3f} s, asleep OFF {seg[4][1]:.3f}..{seg[4][2]:.3f} s")


def test_watchdog_latches_until_arm_cycled():
    stall = {"once": True}

    class SlowReader(P.PCA9685Reader):
        def awake(self):
            if stall["once"] and time.monotonic() > stall.get("at", 1e18):
                stall["once"] = False
                time.sleep(0.15)                                   # control thread stalls 150 ms
            return super().awake()
    rig = Rig(seconds=2.2, reader_cls=SlowReader)
    rig.events = [(0.01, lambda: stall.__setitem__("at", time.monotonic() + 0.5)),
                  (1.2, lambda: setattr(rig.gpio, "level", 0)), (1.5, lambda: setattr(rig.gpio, "level", 1))]
    rig.go()
    rig.check_common()
    assert rig.result["watchdog_trips"] == 1, rig.result
    seg = segments(rig.rows)
    assert [s[0] for s in seg] == ["0", "1", "0", "1"], seg
    held = [r for r in rig.rows if seg[2][1] + 0.05 < float(r["t"]) < 1.15]
    assert held and all(r["ch15_on"] == "0" and r["latched"].startswith("watchdog") and r["reasons"] == "latched"
                        for r in held), held[:2]
    assert seg[3][1] > 1.5, f"came back at {seg[3][1]:.2f} s, before the arm switch was back ON"
    print(f"    tripped, latched {seg[2][1]:.3f}..{seg[3][1]:.3f} s, back after the arm cycle")


def test_lost_ch15_write_stops_the_run_off():
    rig = Rig(seconds=1.5)
    rig.events = [(0.5, lambda: rig.bus.drop_writes.add(P.led_reg(15) + 1))]   # ON_H writes lost
    rig.events.append((0.6, lambda: setattr(rig.gpio, "level", 0)))
    rig.events.append((0.7, lambda: setattr(rig.gpio, "level", 1)))
    rig.go(raise_exc=False)
    assert isinstance(rig.error, P.PCA9685Error) or "control thread failed" in str(rig.error), repr(rig.error)
    st = P.decode_channel(rig.bus.regs[P.led_reg(15):P.led_reg(15) + 4])
    assert st["full_off"] and rig.switch.readback_mismatches >= 1, st          # full OFF wins: output OFF
    assert rig.gate.closed is not None and not any(t.name in ("control", "watchdog") for t in threading.enumerate())
    foreign = [(r, v) for r, v in rig.bus.writes[rig.writes0:] if r not in LED15]
    assert not foreign, foreign
    print(f"    stopped with {rig.error}; ch15 OFF")


def test_sigint_ends_off():
    rig = Rig(seconds=5.0)
    rig.events = [(0.8, lambda: signal.pthread_kill(threading.main_thread().ident, signal.SIGINT))]
    rig.go(raise_exc=False)
    assert isinstance(rig.error, KeyboardInterrupt), rig.error
    rig.check_common()
    assert float(rig.rows[-1]["t"]) < 1.2 and any(r["ch15_on"] == "1" for r in rig.rows)
    assert rig.gate.closed.startswith("signal SIGINT"), rig.gate.closed
    print(f"    Ctrl-C at 0.8 s: last tick {float(rig.rows[-1]['t']):.3f} s, ch15 OFF, gate closed")


def test_zz_preconditions():
    assert SEEN["runs"] >= 7 and SEEN["ticks"] > 500 and SEEN["on_ticks"] > 100, SEEN
    print(f"    {SEEN['runs']} runs, {SEEN['ticks']} control ticks, {SEEN['on_ticks']} with ch15 ON")


if __name__ == "__main__":
    tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_") and callable(f)]
    failed = 0
    for name, fn in tests:
        try:
            fn()
            print(f"PASS  {name}")
        except Exception as e:                     # noqa: BLE001
            failed += 1
            print(f"FAIL  {name}: {type(e).__name__}: {e}")
    print(f"{len(tests) - failed}/{len(tests)} passed")
    sys.exit(1 if failed else 0)
