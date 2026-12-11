#!/usr/bin/env python3
"""Hardware-free tests for src/safety.py (docs/design/08_safety.md sections 2-3).

Runs on fake states and a MockLaser; nothing touches a GPIO, I2C or the laser. Standard library only:

    python3 tests/test_safety.py          (or: python3 -m pytest tests/test_safety.py)

Exit status 1 on any failure. Positive controls: every condition, broken alone, must turn the laser
OFF with exactly its own reason, and the same check must catch a gate that ignores one condition.
The last test checks the preconditions (decisions made > 0, both ON and OFF seen, laser writes > 0).
"""

import dataclasses
import math
import signal
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from hw import limits as L                 # noqa: E402
from src import safety as S                # noqa: E402
from src.actuators import MockLaser        # noqa: E402

# Test-only limits (the real ones in hw/limits.py are None until the laser rig is measured).
TEST_LIMITS = dict(LASER_PAN_DEG=(-20.0, 20.0), LASER_TILT_DEG=(-15.0, 5.0),
                   LASER_WORK_AREA_MM=((-250.0, 50.0), (250.0, 50.0), (250.0, 400.0), (-250.0, 400.0)))
SEEN = {"decisions": 0, "on": 0, "off": 0, "laser_writes": 0}


def patched_limits(**values):
    """Temporarily set hw.limits attributes; returns a restore function."""
    saved = {k: getattr(L, k) for k in values}
    for k, v in values.items():
        setattr(L, k, v)
    return lambda: [setattr(L, k, v) for k, v in saved.items()]


def make_cfg():
    restore = patched_limits(**TEST_LIMITS)
    try:
        return S.SafetyConfig.from_limits()
    finally:
        restore()


OK = S.SafetyState(now=10.0, armed=True, pan_deg=0.0, tilt_deg=0.0, aim_xy_mm=(0.0, 200.0),
                   consecutive_detections=L.SAFETY_CONFIRM_FRAMES, pos_std_mm=2.0,
                   last_detection_t=9.99, last_loop_t=9.995)


def decide(state, cfg, fn=None):
    d = (fn or S.allow_laser)(state, cfg)
    SEEN["decisions"] += 1
    SEEN["on" if d.on else "off"] += 1
    return d


# (reason, changed fields) -- each case breaks exactly one condition of the OK state
SINGLE_BREAKS = [
    (S.DISARMED, dict(armed=False)),
    (S.ANGLE_LIMIT, dict(pan_deg=20.5)),
    (S.ANGLE_LIMIT, dict(tilt_deg=6.0)),                  # above the tilt max (eye-level side)
    (S.WORK_AREA, dict(aim_xy_mm=(300.0, 200.0))),
    (S.WORK_AREA, dict(aim_xy_mm=None)),
    (S.WORK_AREA, dict(aim_xy_mm=(250.0, 200.0))),        # on the edge counts as outside
    (S.UNSTABLE, dict(consecutive_detections=L.SAFETY_CONFIRM_FRAMES - 1)),
    (S.UNSTABLE, dict(pos_std_mm=L.SAFETY_POS_STD_MAX_MM + 0.1)),
    (S.OCCLUDED, dict(last_detection_t=10.0 - L.SAFETY_OCCLUSION_TIMEOUT_S - 0.01)),
    (S.OCCLUDED, dict(last_detection_t=None)),
    (S.WATCHDOG, dict(last_loop_t=10.0 - L.SAFETY_WATCHDOG_S - 0.01)),
]


def check_conditions(fn, cfg):
    """Return a list of failures of the single-break table for decision function fn."""
    failures = []
    d = decide(OK, cfg, fn)
    if not (d.on and d.reasons == ()):
        failures.append(f"OK state gave {d}")
    for reason, change in SINGLE_BREAKS:
        d = decide(dataclasses.replace(OK, **change), cfg, fn)
        if d.on or d.reasons != (reason,):
            failures.append(f"{change} gave {d}, expected OFF with ({reason!r},)")
    return failures


def test_each_condition_alone_turns_off():
    failures = check_conditions(S.allow_laser, make_cfg())
    assert not failures, failures
    kinds = sorted({r for r, _ in SINGLE_BREAKS})
    print(f"    {len(SINGLE_BREAKS)} single breaks over {len(kinds)} conditions, each OFF with only its reason")


def test_checker_catches_a_gate_that_ignores_a_condition():
    def broken(state, cfg):                               # positive control: arm switch ignored
        d = S.allow_laser(state, cfg)
        reasons = tuple(r for r in d.reasons if r != S.DISARMED)
        return S.Decision(not reasons, reasons)
    failures = check_conditions(broken, make_cfg())
    assert len(failures) == 1 and "armed" in failures[0], failures


def test_threshold_values_still_on():
    cfg = make_cfg()
    for change in (dict(consecutive_detections=L.SAFETY_CONFIRM_FRAMES), dict(pos_std_mm=L.SAFETY_POS_STD_MAX_MM),
                   dict(pan_deg=20.0, tilt_deg=-15.0), dict(aim_xy_mm=(249.9, 50.1))):
        d = decide(dataclasses.replace(OK, **change), cfg)
        assert d.on, (change, d)


def test_unmeasured_limits_keep_laser_off():
    restore = patched_limits(LASER_PAN_DEG=None, LASER_TILT_DEG=None, LASER_WORK_AREA_MM=None)
    try:
        d = decide(OK, S.SafetyConfig.from_limits())
    finally:
        restore()
    assert not d.on and d.reasons == (S.LIMITS_UNSET,), d
    for missing in TEST_LIMITS:                           # any one of the three missing is enough
        restore = patched_limits(**{**TEST_LIMITS, missing: None})
        try:
            d = decide(OK, S.SafetyConfig.from_limits())
        finally:
            restore()
        assert not d.on and S.LIMITS_UNSET in d.reasons, (missing, d)



BOARD_MM = ((-250.0, 250.0), (0.0, 300.0))      # 500 wide x 300 tall, board frame (student, 2026-12-12)


def test_rig_limits_keep_the_beam_on_the_board():
    """The hw/limits.py laser limits against their source (the tape-measured rig in src/sensing/calib.py):
    every corner of the angle box lands on the board, the work area lies inside the board, and the
    boresight aim point (pan = tilt = 0) is inside the work area. Positive control: a tilt max of
    +15 deg must put a corner above the board's top edge."""
    from src.sensing import calib as CAL
    cfg = S.SafetyConfig.from_limits()
    assert None not in (cfg.pan_deg, cfg.tilt_deg, cfg.work_area_mm, CAL.LASER_PIVOT_XY_MM), cfg

    def corners(pan, tilt):
        return [CAL.laser_aim_mm(p, t) for p in pan for t in tilt]

    def on_board(xy):
        return BOARD_MM[0][0] < xy[0] < BOARD_MM[0][1] and BOARD_MM[1][0] < xy[1] < BOARD_MM[1][1]
    pts = corners(cfg.pan_deg, cfg.tilt_deg)
    assert all(on_board(xy) for xy in pts), pts
    assert all(on_board(xy) for xy in cfg.work_area_mm), cfg.work_area_mm
    assert S._inside_polygon(CAL.laser_aim_mm(0.0, 0.0), cfg.work_area_mm)
    assert not all(on_board(xy) for xy in corners(cfg.pan_deg, (cfg.tilt_deg[0], 15.0))), "positive control"
    print("    angle-box corners on the board: " + ", ".join(f"({x:+.0f}, {y:.0f})" for x, y in pts))

def test_config_reads_hw_limits():
    # positive control: a changed value in hw/limits.py must show up in the gate
    restore = patched_limits(**TEST_LIMITS, SAFETY_CONFIRM_FRAMES=7, SAFETY_WATCHDOG_S=0.02)
    try:
        cfg = S.SafetyConfig.from_limits()
    finally:
        restore()
    assert cfg.confirm_frames == 7 and cfg.watchdog_s == 0.02 and cfg.pan_deg == (-20.0, 20.0), cfg
    d = decide(OK, cfg)                                   # OK has only SAFETY_CONFIRM_FRAMES (5) detections
    assert not d.on and S.UNSTABLE in d.reasons, d


def test_bad_inputs_turn_off():
    cfg = make_cfg()
    nan, inf = math.nan, math.inf
    cases = [
        (S.DISARMED, dict(armed=1)), (S.DISARMED, dict(armed=None)),
        (S.ANGLE_LIMIT, dict(pan_deg=nan)), (S.ANGLE_LIMIT, dict(tilt_deg=-inf)),
        (S.WORK_AREA, dict(aim_xy_mm=(nan, 200.0))), (S.WORK_AREA, dict(aim_xy_mm=(1.0,))),
        (S.UNSTABLE, dict(pos_std_mm=nan)), (S.UNSTABLE, dict(pos_std_mm=-1.0)),
        (S.UNSTABLE, dict(consecutive_detections=5.0)), (S.UNSTABLE, dict(consecutive_detections=True)),
        (S.OCCLUDED, dict(last_detection_t=nan)), (S.OCCLUDED, dict(last_detection_t=10.5)),   # future
        (S.WATCHDOG, dict(last_loop_t=inf)), (S.WATCHDOG, dict(last_loop_t=10.5)),             # future
    ]
    for reason, change in cases:
        d = decide(dataclasses.replace(OK, **change), cfg)
        assert not d.on and reason in d.reasons, (change, d)
    d = decide(dataclasses.replace(OK, now=nan), cfg)
    assert not d.on and S.OCCLUDED in d.reasons and S.WATCHDOG in d.reasons, d


def test_config_cannot_switch_a_condition_off():
    base = dataclasses.asdict(make_cfg())
    bad = {"confirm_frames": [0, -1, 1.5, True, None],
           "pos_std_max_mm": [0, -1.0, math.inf, math.nan, None],
           "occlusion_timeout_s": [0, -0.1, math.inf, math.nan, None],
           "watchdog_s": [0.0, -0.05, math.inf, math.nan, None],
           "pan_deg": [(5.0, -5.0), (1.0, 1.0), (0.0, math.inf), (1.0,)],
           "tilt_deg": [(math.nan, 0.0)],
           "work_area_mm": [((0, 0), (1, 1)), ((0, 0), (1, 1), (2, 2)), ((0, 0), (1, 0), (math.nan, 1))]}
    rejected = 0
    for field, values in bad.items():
        for v in values:
            try:
                S.SafetyConfig(**{**base, field: v})
            except (ValueError, TypeError):
                rejected += 1
            else:
                raise AssertionError(f"{field}={v!r} was accepted")
    print(f"    {rejected} bad config values rejected")


def test_gate_switches_records_and_counts():
    laser = MockLaser()
    gate = S.LaserGate(laser, make_cfg())
    assert laser.history == [False], "the gate must write OFF when it is created"
    assert gate.update(OK).on and laser.on
    gate.update(OK)                                        # no change -> no second write
    d = gate.update(dataclasses.replace(OK, armed=False))
    assert not d.on and not laser.on and laser.history == [False, True, False], laser.history
    assert gate.off_events[S.DISARMED] == 1 and gate.blocked_ticks[S.DISARMED] == 1
    assert [a.kind for a in gate.audit] == ["on", "off"] and gate.audit[1].detail == S.DISARMED, gate.audit
    SEEN["laser_writes"] += len(laser.history)


def test_watchdog_latches_until_arm_switch_cycled():
    laser = MockLaser()
    gate = S.LaserGate(laser, make_cfg())
    assert gate.update(OK).on
    assert not gate.update(dataclasses.replace(OK, last_loop_t=9.0)).on and gate.latched == S.WATCHDOG
    for _ in range(50):                                    # loop healthy again: still latched
        d = gate.update(OK)
        assert not d.on and d.reasons == (S.LATCHED,), d
    assert not gate.update(dataclasses.replace(OK, armed=False)).on
    assert gate.update(OK).on and gate.latched is None and laser.on      # person cycled the arm switch
    assert [a.kind for a in gate.audit] == ["on", "latch", "off", "unlatch", "on"], gate.audit
    SEEN["laser_writes"] += len(laser.history)


def test_trip_latches_too():
    laser = MockLaser()
    gate = S.LaserGate(laser, make_cfg())
    assert gate.update(OK).on
    gate.trip(10.0, "capture thread died")
    assert not laser.on and gate.latched == "capture thread died"
    assert not gate.update(OK).on
    gate.update(dataclasses.replace(OK, armed=False))
    assert gate.update(OK).on
    SEEN["laser_writes"] += len(laser.history)


def test_closed_gate_stays_off():
    laser = MockLaser()
    gate = S.LaserGate(laser, make_cfg())
    assert decide_gate(gate).on and laser.on
    gate.close("exit")
    n = len(laser.history)
    for _ in range(5):
        d = decide_gate(gate)
        assert not d.on and d.reasons == (S.CLOSED,), d
    gate.update(dataclasses.replace(OK, armed=False))      # cycling the arm switch does not reopen it
    assert not decide_gate(gate).on
    assert laser.history[n - 1] is False and True not in laser.history[n:], laser.history
    assert gate.closed == "exit" and gate.off_events["exit"] == 1, (gate.closed, gate.off_events)
    SEEN["laser_writes"] += len(laser.history)


def guarded_run(raise_inside):
    laser = MockLaser()
    gate = S.LaserGate(laser, make_cfg())
    before = {s: signal.getsignal(s) for s in (signal.SIGINT, signal.SIGTERM)}
    caught = None
    try:
        with S.LaserGuard(gate) as guard:
            assert gate.update(OK).on and laser.on
            raise_inside()
    except BaseException as e:                             # noqa: B902 -- SystemExit / KeyboardInterrupt too
        caught = e
    after = {s: signal.getsignal(s) for s in before}
    assert guard.signals_installed and after == before, "signal handlers were not restored"
    assert laser.history[-1] is False and not laser.on, laser.history
    d = decide_gate(gate)                                  # a control thread still ticking after the exit
    assert not d.on and S.CLOSED in d.reasons and not laser.on, (d, laser.history)
    SEEN["laser_writes"] += len(laser.history)
    return caught, gate


def decide_gate(gate, state=OK):
    d = gate.update(state)
    SEEN["decisions"] += 1
    SEEN["on" if d.on else "off"] += 1
    return d


def test_guard_exception_turns_off():
    def boom():
        raise RuntimeError("detector crashed")
    caught, gate = guarded_run(boom)
    assert isinstance(caught, RuntimeError), caught       # not swallowed
    assert gate.off_events["exception RuntimeError"] == 1, gate.off_events


def test_guard_sigterm_and_sigint_turn_off():
    caught, gate = guarded_run(lambda: signal.raise_signal(signal.SIGTERM))
    assert isinstance(caught, SystemExit) and caught.code == 128 + signal.SIGTERM, caught
    assert gate.off_events["signal SIGTERM"] == 1, gate.off_events
    caught, gate = guarded_run(lambda: signal.raise_signal(signal.SIGINT))
    assert isinstance(caught, KeyboardInterrupt), caught
    assert gate.off_events["signal SIGINT"] == 1, gate.off_events


def test_guard_normal_exit_turns_off():
    caught, gate = guarded_run(lambda: None)
    assert caught is None and gate.off_events["exit"] == 1, gate.off_events


def test_zz_preconditions():
    # AGENTS.md 5-4: a PASS means something only if the code under test really ran
    assert SEEN["decisions"] > 0 and SEEN["on"] > 0 and SEEN["off"] > 0 and SEEN["laser_writes"] > 0, SEEN
    print(f"    decisions {SEEN['decisions']} (on {SEEN['on']}, off {SEEN['off']}), mock laser writes {SEEN['laser_writes']}")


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
