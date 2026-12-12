#!/usr/bin/env python3
"""Hardware-free tests for tools/laser_gate_run.py: synthetic camera, in-memory PCA9685 (FakeBus) and
arm switch (FakeGPIO), with test limits so the gate can switch ON.

    python3 tests/test_laser_gate_run.py        (or: python3 -m pytest tests/test_laser_gate_run.py)

Checked from the gate log, tick by tick: the ch15 read-back equals the decision on every tick; with
every condition met ch15 comes ON; the arm switch OFF, the ball leaving the view, a held pulse outside
the angle limits and a sleeping chip each turn it OFF with their own reason and it comes back when
they clear; a stalled control thread trips the watchdog and the latch holds until the arm switch has
been OFF and ON; a lost ch15 write stops the run with ch15 OFF; Ctrl-C (SIGINT) ends the run OFF and
keeps the control counters; a gate closed between a tick's decision and its read-back is counted
apart, not as a disagreement; MODE1 without auto-increment keeps ch15 OFF; a tick makes at most three
bus transfers when nothing switches; the run verdict fails on missing counters or zero ticks;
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

    def __init__(self, seconds=2.0, path=None, events=(), reader_cls=P.PCA9685Reader, out=None,
                 switch_cls=P.PCA9685LaserSwitch):
        self.out = out or tempfile.mkdtemp()
        self.bus = G.fake_chip(CALIB)
        self.writes0 = len(self.bus.writes)
        self.gpio = FakeGPIO(level=1)
        self.arm = ArmSwitch(gpio=self.gpio)
        self.reader = reader_cls(self.bus)
        self.switch = switch_cls(self.bus)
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
        self.result = {}
        self.transfers0 = self.bus.transfers
        try:
            with S.LaserGuard(self.gate):
                G.run(cam, D.ASSUMED, self.gate, self.switch, self.arm, self.reader, CALIB,
                      cam_log, gate_log, self.seconds, on_change=self.messages.append, out=self.result)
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

    def mid_tick_closes(self):
        """Rows decided ON whose read-back is OFF because the gate was closed in between."""
        return [r for r in self.rows if r["decision_on"] == "1" and r["ch15_on"] == "0" and r["closed"]]

    def check_common(self):
        mid = self.mid_tick_closes()
        assert len(mid) <= 1 and len(mid) == self.result.get("closed_mid_tick", 0), (mid, self.result)
        bad = [r["tick"] for r in self.rows if r["decision_on"] != r["ch15_on"] and r not in mid]
        assert not bad, f"read-back differs from the decision at ticks {bad[:10]}"
        assert self.result.get("control_ticks", 0) > 0 and self.result.get("readback_disagreements") == 0, self.result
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
        def snapshot(self, *a, **k):
            if stall["once"] and time.monotonic() > stall.get("at", 1e18):
                stall["once"] = False
                time.sleep(0.15)                                   # control thread stalls 150 ms
            return super().snapshot(*a, **k)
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
    r = rig.result                                  # the counters survive the KeyboardInterrupt
    assert r["control_ticks"] == len(rig.rows) and r["readback_disagreements"] == 0, r
    summary = {**r, "exit": "interrupted", "switch_readback_mismatches": rig.switch.readback_mismatches,
               "ch15_at_exit": "OFF", "cleanup_errors": []}
    assert G.verdict(summary) == [], G.verdict(summary)
    print(f"    Ctrl-C at 0.8 s: last tick {float(rig.rows[-1]['t']):.3f} s, ch15 OFF, gate closed, "
          f"{r['control_ticks']} ticks counted")


def test_gate_closed_between_decision_and_read_back_is_counted_apart():
    # the run end (main thread) closes the gate after a tick decided ON and before its read-back
    plan = {"at": None}

    class Switch(P.PCA9685LaserSwitch):
        def state(self, block=False):
            if plan["at"] is not None and time.monotonic() > plan["at"] and self.on and rig.gate.closed is None:
                rig.gate.close("test: run end")
            return super().state(block)
    rig = Rig(seconds=1.2, switch_cls=Switch)
    rig.events = [(0.01, lambda: plan.__setitem__("at", time.monotonic() + 0.6))]
    rig.go()
    rig.check_common()
    mid = rig.mid_tick_closes()
    assert len(mid) == 1 and rig.result["closed_mid_tick"] == 1 and rig.result["readback_disagreements"] == 0, rig.result
    after = [r for r in rig.rows if int(r["tick"]) > int(mid[0]["tick"])]
    assert after and all(r["ch15_on"] == "0" and "closed" in r["reasons"] for r in after), after[:2]
    print(f"    closed at tick {mid[0]['tick']} ({float(mid[0]['t']):.3f} s): counted apart, then OFF")


def test_mode1_without_auto_increment_keeps_ch15_off():
    rig = Rig(seconds=1.6)
    rig.events = [(0.5, lambda: rig.bus.regs.__setitem__(P.MODE1, P.MODE1_ALLCALL)),
                  (1.0, lambda: rig.bus.regs.__setitem__(P.MODE1, P.MODE1_AWAKE))]
    rig.go()
    rig.check_common()
    seg = segments(rig.rows)
    assert [s[0] for s in seg] == ["0", "1", "0", "1"], seg
    off = [r for r in rig.rows if 0.55 < float(r["t"]) < 0.95]
    assert off and all(r["ch15_on"] == "0" and r["chip_awake"] == "0" and r["pan_us"] == "" for r in off)
    print(f"    AI clear 0.5..1.0 s: OFF {seg[2][1]:.3f}..{seg[2][2]:.3f} s")


def test_at_most_three_bus_transfers_per_tick():
    marks = []
    rig = Rig(seconds=1.2)
    rig.events = [(t, lambda: marks.append((time.monotonic(), rig.bus.transfers))) for t in (0.4, 0.9)]
    rig.go()
    rig.check_common()
    (m1, n1), (m2, n2) = marks
    t0 = rig.result["t0_monotonic_s"]
    window = [r for r in rig.rows if m1 <= t0 + float(r["t"]) < m2]
    assert len(window) > 30 and all(r["ch15_on"] == "1" for r in window), len(window)   # steady ON
    per_tick = (n2 - n1) / len(window)
    assert per_tick <= 3.1, per_tick                # 2 (snapshot) + 1 (ch15 block); byte reads were 15
    print(f"    {per_tick:.2f} transfers per tick over {len(window)} steady ON ticks")


def test_verdict_needs_ticks_and_counters():
    good = {"exit": "interrupted", "control_ticks": 100, "readback_disagreements": 0, "closed_mid_tick": 1,
            "switch_readback_mismatches": 0, "ch15_at_exit": "OFF", "control_error": None, "cleanup_errors": []}
    assert G.verdict(good) == []
    for change in ({"control_ticks": None}, {"control_ticks": 0}, {"readback_disagreements": None},
                   {"readback_disagreements": 1}, {"ch15_at_exit": "NOT OFF"}, {"exit": "error x"},
                   {"control_error": "RuntimeError()"}, {"cleanup_errors": ["e"]}, {"switch_readback_mismatches": 1}):
        assert G.verdict({**good, **change}), change
    assert G.verdict({"exit": "interrupted"}), "a summary without counters must fail"


def test_main_fake_run_applies_and_logs_the_timing_set_up():
    import json
    out = tempfile.mkdtemp()
    saved = sys.getswitchinterval()
    try:
        code = G.main(["--run-id", "t-main", "--seconds", "1", "--fake", "--out", out])
        applied = sys.getswitchinterval()
    finally:
        sys.setswitchinterval(saved)
    head = json.load(open(next(Path(out).glob("t-main-gate*.json"))))
    st = head.get("settings", head)
    assert code == 0 and applied == G.GIL_SWITCH_INTERVAL_S, (code, applied)
    assert st["opencv_threads"] == G.OPENCV_THREADS and st["gil_switch_interval_s"] == G.GIL_SWITCH_INTERVAL_S, st
    assert "i2c_runtime_pm" in st
    print(f"    exit {code}, OpenCV threads {st['opencv_threads']}, GIL interval {st['gil_switch_interval_s']} s")


def test_zz_preconditions():
    assert SEEN["runs"] >= 10 and SEEN["ticks"] > 800 and SEEN["on_ticks"] > 200, SEEN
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
