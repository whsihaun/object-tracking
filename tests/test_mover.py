#!/usr/bin/env python3
"""Hardware-free tests for mover/target_mover.py (docs/design/16_target_mover_code.md section 9).

Runs against a fake ServoKit and a virtual clock; nothing touches I2C or a servo. A tripwire fake
module makes any attempt to create the real ServoKit fail the test. Standard library only:

    python3 tests/test_mover.py          (or: python3 -m pytest tests/test_mover.py)

Exit status 1 on any failure. Each test checks its own preconditions (commands sent > 0, commands
change > 0) and has a positive control that must fail (AGENTS.md 5-4).
"""

import contextlib
import io
import math
import sys
import tempfile
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))


class _Tripwire(types.ModuleType):
    def __getattr__(self, name):
        raise AssertionError("a test tried to load the real ServoKit (hardware)")


sys.modules["adafruit_servokit"] = _Tripwire("adafruit_servokit")

from hw import limits as L                 # noqa: E402
import mover.target_mover as tm            # noqa: E402

# Rig geometry for the ball-position check (assumption from cad/rig_sketch_v4.py: L1 = L2 = 140 mm,
# shoulder axis 30 mm above the board bottom edge centre). Move to mover/kinematics.py when it exists.
L1 = L2 = 140.0
SHOULDER = (0.0, 30.0)


def ball_mm(q1, q2):
    a, b = math.radians(q1), math.radians(q1 + q2)
    return (SHOULDER[0] + L1 * math.cos(a) + L2 * math.cos(b),
            SHOULDER[1] + L1 * math.sin(a) + L2 * math.sin(b))


def ball_safe(q1, q2):
    (h0, h1), (z0, z1) = L.MOVER_BALL_AREA_MM
    h, z = ball_mm(q1, q2)
    return h0 <= h <= h1 and z0 <= z <= z1 and math.hypot(h - SHOULDER[0], z - SHOULDER[1]) >= L.MOVER_BALL_MIN_R_MM


class FakeTime:
    def __init__(self):
        self.now = 0.0

    def monotonic(self):
        return self.now

    def sleep(self, s):
        self.now += max(0.0, s)


class FakeServo:
    def __init__(self, ch, log):
        self.ch, self.log, self._angle = ch, log, None

    def set_pulse_width_range(self, lo, hi):
        self.pulse = (lo, hi)

    @property
    def angle(self):
        return self._angle

    @angle.setter
    def angle(self, value):
        assert 0 <= value <= 180, f"ServoKit would raise ValueError for {value}"
        self._angle = value
        self.log.append((self.ch, value))


class FakeKit:
    def __init__(self):
        self.log = []
        self.servo = [FakeServo(ch, self.log) for ch in range(16)]


def setup(direction_checked):
    tm.kit = FakeKit()
    tm.run_ranges = tm.servo_ranges(direction_checked)[0]
    tm.clipped = 0
    tm.time = FakeTime()
    return tm.kit


def angles(kit, ch):
    return [v for c, v in kit.log if c == ch]


def play_and_check(name, direction_checked):
    pattern = tm.PATTERNS[name]
    assert tm.check_pattern(pattern, direction_checked) == [], (name, tm.check_pattern(pattern, direction_checked))
    kit = setup(direction_checked)
    tm.play(pattern)
    lo, up = angles(kit, tm.LOWER), angles(kit, tm.UPPER)
    lc, la, lt, uc, ua, ut, repeats = pattern
    n_l, n_u = round(lt / tm.DT), round(ut / tm.DT)
    # preconditions: the code under test really sent commands, and they changed
    assert len(lo) == len(up) == math.lcm(n_l, n_u) * repeats + 1, name
    assert max(lo) - min(lo) > 0 and max(up) - min(up) > 0, name
    assert tm.clipped == 0, (name, tm.clipped)
    (lo_rng, up_rng), vmax = tm.servo_ranges(direction_checked)
    m = L.MOVER_PATTERN_MARGIN_DEG
    assert lo_rng[0] + m <= min(lo) and max(lo) <= lo_rng[1] - m, name
    assert up_rng[0] + m <= min(up) and max(up) <= up_rng[1] - m, name
    for seq in (lo, up):
        assert max(abs(b - a) for a, b in zip(seq, seq[1:])) / tm.DT <= vmax + 1e-9, name
    assert all(lo[k] == lo[k + n_l] for k in range(len(lo) - n_l)), name
    assert all(up[k] == up[k + n_u] for k in range(len(up) - n_u)), name
    assert (lo[0], up[0]) == (lo[-1], up[-1]) == (lc + la, uc + ua), name
    assert all(ball_safe(a - tm.LOWER_OFFSET, b - tm.UPPER_OFFSET) for a, b in zip(lo, up)), name
    return len(lo)


def test_limits_come_from_hw_limits():
    (lo, up), vmax = tm.servo_ranges(direction_checked=True)
    assert lo == L.MOVER_Q1_DEG and up == (L.MOVER_Q2_DEG[0] + 180, L.MOVER_Q2_DEG[1] + 180)
    assert vmax == L.MOVER_MAX_SPEED_DEG_S
    assert (tm.MIN_PULSE, tm.MAX_PULSE) == tuple(int(p) for p in L.MOVER_PULSE_US)
    # positive control: a changed value in hw/limits.py must show up in the mover
    saved = L.MOVER_Q1_DEG
    try:
        L.MOVER_Q1_DEG = (71.0, 150.0)
        assert tm.servo_ranges(direction_checked=True)[0][0] == (71.0, 150.0)
    finally:
        L.MOVER_Q1_DEG = saved


def test_limit_box_keeps_ball_safe():
    def unsafe(q1r, q2r):
        poses = [(a, b) for a in range(int(q1r[0]), int(q1r[1]) + 1) for b in range(int(q2r[0]), int(q2r[1]) + 1)]
        return len(poses), sum(not ball_safe(a, b) for a, b in poses)
    n, bad = unsafe(L.MOVER_Q1_DEG, L.MOVER_Q2_DEG)
    assert n > 0 and bad == 0, (n, bad)
    n_old, bad_old = unsafe((20, 160), (-165, -15))       # positive control: the earlier proposal
    assert bad_old > 0, n_old
    print(f"    limit box: {n} poses, 0 unsafe; old box: {bad_old} of {n_old} unsafe")


def test_patterns_full_limits():
    for name in tm.PATTERNS:
        play_and_check(name, direction_checked=True)


def test_first_run_allows_only_sweep_first():
    play_and_check("sweep_first", direction_checked=False)
    for name in tm.PATTERNS:
        if name != "sweep_first":
            assert tm.check_pattern(tm.PATTERNS[name], direction_checked=False), name   # must be refused


def test_bad_pattern_refused_and_cut_reported():
    bad = (90.0, 40, 6, 90.0, 40, 4, 1)                   # lower 50~130, below the limit
    assert tm.check_pattern(bad, direction_checked=True)
    assert tm.check_pattern((90.0, 8, 6.01, 90.0, 8, 4, 1), direction_checked=True)   # not whole ticks
    assert tm.check_pattern((90.0, 30, 1, 90.0, 8, 4, 1), direction_checked=True)     # 188 deg/s
    kit = setup(direction_checked=True)
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        tm.play(bad)                                      # played directly, bypassing the check
    assert tm.clipped > 0 and "WARNING" in out.getvalue(), (tm.clipped, out.getvalue())
    assert min(angles(kit, tm.LOWER)) == L.MOVER_Q1_DEG[0]


def test_same_commands_every_run():
    kit = setup(direction_checked=True)
    tm.play(tm.PATTERNS["sweep_a"])
    first = list(kit.log)
    kit = setup(direction_checked=True)
    tm.play(tm.PATTERNS["sweep_a"])
    assert len(first) > 0 and first == kit.log
    print(f"    sweep_a twice: {len(first)} commands x 2 fields compared, all equal")


def test_glide():
    kit = setup(direction_checked=False)
    tm.glide_to(98.0, 98.0)                                # power-on: no pulse yet, one direct command
    assert angles(kit, tm.LOWER) == [98.0] and angles(kit, tm.UPPER) == [98.0]
    # servos still hold a full-limit pose from an earlier run; a first-run glide must not jump
    kit = setup(direction_checked=False)
    kit.servo[tm.LOWER]._angle, kit.servo[tm.UPPER]._angle = 152.5, 157.0
    tm.glide_to(98.0, 98.0)
    lo, up = [152.5] + angles(kit, tm.LOWER), [157.0] + angles(kit, tm.UPPER)
    assert len(lo) > 2 and lo[-1] == 98.0 and up[-1] == 98.0
    step = max(max(abs(b - a) for a, b in zip(s, s[1:])) for s in (lo, up))
    assert step <= tm.SLOW_SPEED * tm.DT + 1e-9 and tm.clipped == 0, (step, tm.clipped)


def test_runs_only_on_raspberry_pi():
    with tempfile.TemporaryDirectory() as d:
        jetson, pi = Path(d, "jetson"), Path(d, "pi")
        jetson.write_text("NVIDIA Jetson Orin Nano Engineering Reference Developer Kit Super\0")
        pi.write_text("Raspberry Pi 3 Model B Rev 1.2\0")
        assert not tm.on_raspberry_pi(jetson) and tm.on_raspberry_pi(pi)
        assert not tm.on_raspberry_pi(Path(d, "missing"))
    saved = tm.on_raspberry_pi
    try:
        for guard, argv in ((lambda: False, ["sweep_first"]),                 # not a Pi
                            (lambda: True, ["sweep_a"])):                     # Pi, but first-run limits
            tm.on_raspberry_pi = guard
            out = io.StringIO()
            with contextlib.redirect_stdout(out):
                try:
                    tm.main(argv)
                    raise AssertionError(f"main{argv} did not refuse")
                except SystemExit as e:
                    assert e.code == 1, e.code
            assert "Refusing" in out.getvalue(), out.getvalue()
    finally:
        tm.on_raspberry_pi = saved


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
