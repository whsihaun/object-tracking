#!/usr/bin/env python3
"""Hardware-free tests for the laser switch (src/pca9685.PCA9685LaserSwitch, ch15), the arm reader
(src/arm.py) and their use by the gate (src/safety.LaserGate).

    python3 tests/test_laser_switch.py          (or: python3 -m pytest tests/test_laser_switch.py)

Checked: the switch writes only the four LED15 registers, byte by byte, OFF_H first when switching
off; ON is refused (and OFF written) on an asleep, inverted or open-drain chip; a lost write is caught
by the read-back and leaves the output OFF; a servo driver joining or closing does not touch ch15
while it is ON; the arm reader is armed only after N HIGH reads and drops at the first LOW or read
error; a LaserGate over the real switch is OFF from construction and follows allow_laser().
"""

from __future__ import annotations

import ast
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from hw import limits as L                         # noqa: E402
from src import pca9685 as P                       # noqa: E402
from src import safety as S                        # noqa: E402
from src.arm import ArmSwitch, FakeGPIO            # noqa: E402

LED15 = set(range(P.led_reg(15), P.led_reg(15) + 4))
SEEN = {"switches": 0}


def awake_bus():
    bus = P.FakeBus()
    servos = P.PCA9685Servos(bus, P.ADDRESS, (0, 1))
    servos.start()
    servos.set_pulse_us(0, 1500.0)
    return bus, servos


def output(bus):
    """What the pin does: full OFF wins, then full ON."""
    st = P.decode_channel(bus.regs[P.led_reg(15):P.led_reg(15) + 4])
    return False if st["full_off"] else bool(st["full_on"])


def test_switch_writes_only_led15_in_a_safe_order():
    bus, _ = awake_bus()
    sw = P.PCA9685LaserSwitch(bus)
    SEEN["switches"] += 1
    n0 = len(bus.writes)
    sw.set(True)
    on_writes = bus.writes[n0:]
    assert output(bus) is True and sw.on
    assert on_writes == [(P.led_reg(15) + 1, P.FULL_BIT), (P.led_reg(15) + 3, 0x00)], on_writes
    n1 = len(bus.writes)
    sw.set(False)
    off_writes = bus.writes[n1:]
    assert output(bus) is False and not sw.on
    assert off_writes[0] == (P.led_reg(15) + 3, P.FULL_BIT), off_writes     # one write and it is off
    assert all(r in LED15 for r, v in bus.writes[n0:]), bus.writes[n0:]
    for weird in (1, "on", None, 0.0):                                       # only True switches on
        sw.set(weird)
        assert output(bus) is False, weird
    try:
        sw._write(P.ALL_LED_REGS[0], 0)
    except P.PCA9685Error:
        pass
    else:
        raise AssertionError("ALL_LED write accepted")


def test_on_is_refused_on_a_chip_that_may_not_drive_the_base():
    for label, fix in (("asleep", lambda b: b.regs.__setitem__(P.MODE1, P.MODE1_ASLEEP)),
                       ("inverted", lambda b: b.regs.__setitem__(P.MODE2, 0x14)),
                       ("open-drain", lambda b: b.regs.__setitem__(P.MODE2, 0x00))):
        bus, _ = awake_bus()
        fix(bus)
        sw = P.PCA9685LaserSwitch(bus)
        SEEN["switches"] += 1
        try:
            sw.set(True)
        except P.PCA9685Error as e:
            assert "refused ON" in str(e), e
        else:
            raise AssertionError(f"ON accepted on a {label} chip")
        assert output(bus) is False and not sw.on, label
    bus, _ = awake_bus()                                                     # control: a normal chip
    P.PCA9685LaserSwitch(bus).set(True)
    assert output(bus) is True


def test_a_lost_write_is_caught_and_leaves_it_off():
    bus, _ = awake_bus()
    bus.drop_writes = {P.led_reg(15) + 3}                 # OFF_H never changes: stays full OFF
    sw = P.PCA9685LaserSwitch(bus)
    SEEN["switches"] += 1
    try:
        sw.set(True)
    except P.PCA9685Error as e:
        assert "read back" in str(e), e
    else:
        raise AssertionError("lost write not caught")
    assert output(bus) is False and not sw.on and sw.readback_mismatches == 1


def test_servo_drivers_never_touch_ch15():
    bus, servos = awake_bus()
    sw = P.PCA9685LaserSwitch(bus)
    SEEN["switches"] += 1
    sw.set(True)
    n0 = len(bus.writes)
    other = P.PCA9685Servos(bus, P.ADDRESS, (12, 13), L.MOVER_PULSE_US)
    other.start()
    other.set_pulse_us(12, 1500.0)
    r = other.close()
    assert all(reg not in LED15 for reg, v in bus.writes[n0:]) and output(bus) is True
    assert 15 in r["others_pulsing"] and not r["asleep"]    # ON ch15 keeps the chip awake
    try:
        servos._write_block(P.led_reg(15), [0, 0, 0, 0])
    except P.PCA9685Error:
        pass
    else:
        raise AssertionError("servo driver wrote ch15")


def test_arm_reader_needs_stable_high_and_drops_at_once():
    g = FakeGPIO(level=1)
    arm = ArmSwitch(gpio=g, stable_reads=3)
    assert g.setup_calls == [(L.ARM_SENSE_PIN, "IN")] and g.mode == "BOARD"
    assert [arm.armed() for _ in range(4)] == [False, False, True, True]
    g.level = 0
    assert arm.armed() is False
    g.level = 1
    assert [arm.armed() for _ in range(3)] == [False, False, True]
    g.level = OSError("gpio gone")
    assert arm.armed() is False and arm.errors == 1
    g.level = 7                                           # neither HIGH nor LOW
    assert arm.armed() is False
    arm.close()
    assert g.cleaned


def state(now, **kw):
    base = dict(now=now, armed=True, pan_deg=0.0, tilt_deg=0.0, aim_xy_mm=(0.0, 0.0), consecutive_detections=10,
                pos_std_mm=1.0, last_detection_t=now, intrusion=False, last_loop_t=now)
    base.update(kw)
    return S.SafetyState(**base)


def test_gate_over_the_real_switch():
    bus, _ = awake_bus()
    sw = P.PCA9685LaserSwitch(bus)
    SEEN["switches"] += 1
    sw.set(True)                                           # left ON by something earlier
    cfg = S.SafetyConfig(pan_deg=(-20.0, 20.0), tilt_deg=(-10.0, 10.0),
                         work_area_mm=((-100, -50), (100, -50), (100, 50), (-100, 50)),
                         confirm_frames=5, pos_std_max_mm=10.0, occlusion_timeout_s=0.2, watchdog_s=0.05)
    gate = S.LaserGate(sw, cfg)
    assert output(bus) is False                            # OFF from the first moment
    assert gate.update(state(1.0)).on and output(bus) is True
    for kw, reason in ((dict(armed=False), S.DISARMED), (dict(pan_deg=25.0), S.ANGLE_LIMIT),
                       (dict(aim_xy_mm=(150.0, 0.0)), S.WORK_AREA), (dict(intrusion=True), S.INTRUSION),
                       (dict(consecutive_detections=2), S.UNSTABLE)):
        d = gate.update(state(2.0, **kw))
        assert not d.on and reason in d.reasons and output(bus) is False, (kw, d)
        assert gate.update(state(2.01)).on and output(bus) is True, kw     # back on when it clears
    with S.LaserGuard(gate, signals=()):
        assert gate.update(state(3.0)).on and output(bus) is True
    assert output(bus) is False                            # guard exit switches it off


def test_only_the_gate_switches_the_laser():
    """No source file outside src/safety.py calls .set( on a laser output; tools may only build one."""
    offenders = []
    for path in list((ROOT / "src").glob("*.py")) + list((ROOT / "tools").glob("*.py")) + list((ROOT / "mover").glob("*.py")):
        if path.name in ("safety.py", "pca9685.py", "actuators.py"):
            continue
        tree = ast.parse(path.read_text())
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "set":
                src = ast.get_source_segment(path.read_text(), node) or ""
                if "laser" in src.lower() or "switch" in src.lower() or "out" in src.lower():
                    offenders.append(f"{path.name}: {src}")
    assert offenders == [], offenders


def test_zz_preconditions():
    assert SEEN["switches"] >= 7, SEEN
    print(f"    {SEEN['switches']} switches exercised")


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
