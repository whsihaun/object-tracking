#!/usr/bin/env python3
"""Hardware-free tests for mover/target_mover.py (docs/design/16_target_mover_code.md section 9).

Since 2026-12-11 the mover runs on the Jetson's PCA9685 #1 (ch12 lower, ch13 upper) through
src/pca9685.py. These tests run it on src.pca9685.FakeBus with a virtual clock; nothing touches I2C
or a servo. Standard library only:

    .venv/bin/python tests/test_mover.py          (or: python3 -m pytest tests/test_mover.py)

Exit status 1 on any failure. Each test checks its own preconditions (commands sent > 0, commands
change > 0) and has a positive control that must fail (AGENTS.md 5-4).
"""

import contextlib
import csv
import io
import json
import math
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from hw import limits as L                 # noqa: E402
from src import pca9685 as P               # noqa: E402
import mover.target_mover as tm            # noqa: E402
from mover import kinematics as K          # noqa: E402

MOVER_REGS = set(range(P.led_reg(12), P.led_reg(14)))
CHIP_REGS = {P.MODE1, P.PRE_SCALE}
SEEN = {"commands": 0, "main_runs": 0}
# calib.json contents: the design map itself, and one like the 18:18 run suggested (lower horn ~27 deg off)
DESIGN_CALIB = {"lower": {"points": [{"q_deg": 90.0, "us": 1500.0}, {"q_deg": 180.0, "us": 2500.0}]},
                "upper": {"points": [{"q_deg": -90.0, "us": 1500.0}, {"q_deg": 0.0, "us": 2500.0}]}}
OFF27_CALIB = {"lower": {"points": [{"q_deg": 180.0, "us": 2200.0}, {"q_deg": 90.0, "us": 1200.0}]},
               "upper": {"points": [{"q_deg": 0.0, "us": 2400.0}]}}


class Keys:
    """Scripted key presses for --align: steps of (ticks to wait, keys). When the script ends: 'q'."""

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
        return chars


def held_bus(lower_deg, upper_deg):
    """A fake chip on which an earlier run left ch12 / ch13 holding these design servo angles."""
    bus = P.FakeBus()
    d = P.PCA9685Servos(bus, P.ADDRESS, (12, 13), L.MOVER_PULSE_US)
    d.start()
    d.set_pulse_us(12, tm.MIN_PULSE + lower_deg * tm.DESIGN_US_PER_DEG)
    d.set_pulse_us(13, tm.MIN_PULSE + upper_deg * tm.DESIGN_US_PER_DEG)
    bus.writes.clear()
    return bus


def ball_safe(q1, q2):
    (h0, h1), (z0, z1) = L.MOVER_BALL_AREA_MM
    h, z = K.ball_mm(q1, q2)
    return h0 <= h <= h1 and z0 <= z <= z1 and K.shoulder_distance_mm(q1, q2) >= L.MOVER_BALL_MIN_R_MM


class FakeTime:
    """Virtual clock for target_mover (its `time` module). on_sleep(now) may raise, e.g. KeyboardInterrupt."""

    def __init__(self, on_sleep=None):
        self.now = 1000.0
        self.on_sleep = on_sleep

    def monotonic(self):
        return self.now

    def sleep(self, s):
        self.now += max(0.0, s)
        if self.on_sleep:
            self.on_sleep(self.now)

    @staticmethod
    def strftime(fmt):
        return "2026-12-11-0000"


class ListLog:
    def __init__(self):
        self.rows = []

    def log(self, row):
        self.rows.append(row)


def setup(direction_checked, bus=None):
    """Driver on a fake chip, fresh run state, virtual clock; returns (bus, rows)."""
    bus = bus or P.FakeBus()
    tm.time = FakeTime()
    tm.calib = None
    tm.drv = P.PCA9685Servos(bus, P.ADDRESS, (tm.LOWER, tm.UPPER), L.MOVER_PULSE_US)
    tm.drv.start(adopt=True)
    tm.run_ranges = tm.servo_ranges(direction_checked)[0]
    tm.log = ListLog()
    tm.reset_run()
    return bus, tm.log.rows


def angles(rows, which, phase=None):
    return [r[f"{which}_deg"] for r in rows if phase is None or r["phase"] == phase]


def chip_us(bus, ch):
    """Pulse the fake chip is putting out on ch now (None = full OFF)."""
    st = P.decode_channel(bus.regs[P.led_reg(ch):P.led_reg(ch) + 4])
    return None if st["full_off"] else st["off"] * tm.drv.tick_us


def run_main(argv, bus, on_sleep=None, model_text="NVIDIA Jetson Orin Nano Engineering Reference Developer Kit Super",
             calib=None, keys=None):
    """main() on the fake chip and clock; returns (code, printed lines, csv rows, header).

    calib: contents for a calib.json in the run folder (None = no file). The repository's own
    mover/calib.json is never read. header["calib_path"] is that file's path in every case."""
    out_dir = tempfile.mkdtemp(prefix="test-mover-")
    model = Path(out_dir, "model")
    model.write_text(model_text + "\0")
    calib_path = Path(out_dir, "calib.json")
    if calib is not None:
        calib_path.write_text(json.dumps(calib))
    tm.time = FakeTime(on_sleep)
    out = io.StringIO()
    code = None
    with contextlib.redirect_stdout(out):
        try:
            code = tm.main(argv + ["--out-dir", out_dir, "--run-id", "t-mover", "--calib", str(calib_path)],
                           bus=bus, model_path=model, keys=keys)
        except SystemExit as e:
            code = e.code
    csvs = list(Path(out_dir).glob("*-orin.csv"))
    rows = list(csv.DictReader(open(csvs[0]))) if csvs else []
    header = json.loads(Path(out_dir, "t-mover-orin.json").read_text()) if csvs else {}
    if csvs:
        header["csv_path"] = str(csvs[0])
    header["calib_path"] = str(calib_path)
    SEEN["main_runs"] += 1
    return code, out.getvalue().splitlines(), rows, header


def play_and_check(name, direction_checked):
    pattern = tm.PATTERNS[name]
    assert tm.check_pattern(pattern, direction_checked) == [], (name, tm.check_pattern(pattern, direction_checked))
    bus, rows = setup(direction_checked)
    tm.play(pattern)
    lo, up = angles(rows, "lower"), angles(rows, "upper")
    lc, la, lt, uc, ua, ut, repeats = pattern
    n_l, n_u = round(lt / tm.DT), round(ut / tm.DT)
    # preconditions: the code under test really sent commands, and they changed
    assert len(lo) == len(up) == math.lcm(n_l, n_u) * repeats + 1 == tm.drv.commands // 2, name
    assert max(lo) - min(lo) > 0 and max(up) - min(up) > 0, name
    assert tm.clipped == 0 and tm.drv.clipped == 0, (name, tm.clipped, tm.drv.clipped)
    (lo_rng, up_rng), vmax = tm.pattern_ranges(direction_checked)     # inside the joint limits and the visible box
    m = L.MOVER_PATTERN_MARGIN_DEG
    assert lo_rng[0] + m <= min(lo) and max(lo) <= lo_rng[1] - m, name
    assert up_rng[0] + m <= min(up) and max(up) <= up_rng[1] - m, name
    for seq in (lo, up):
        assert max(abs(b - a) for a, b in zip(seq, seq[1:])) / tm.DT <= vmax + 1e-6, name
    assert all(abs(lo[k] - lo[k + n_l]) < 1e-9 for k in range(len(lo) - n_l)), name
    assert all(abs(up[k] - up[k + n_u]) < 1e-9 for k in range(len(up) - n_u)), name
    assert (lo[0], up[0]) == (lo[-1], up[-1]) == (lc + la, uc + ua), name
    assert all(ball_safe(a - tm.LOWER_OFFSET, b - tm.UPPER_OFFSET) for a, b in zip(lo, up)), name
    # only the mover channels and (at start) the chip registers were written
    stray = [(r, v) for r, v in bus.writes if r not in MOVER_REGS | CHIP_REGS]
    assert stray == [], (name, stray[:4])
    assert [round(r["t"], 4) for r in rows] == [round(k * tm.DT, 4) for k in range(len(rows))], name
    SEEN["commands"] += tm.drv.commands
    return len(lo)


def test_limits_and_channels_come_from_hw_limits():
    (lo, up), vmax = tm.servo_ranges(direction_checked=True)
    assert lo == L.MOVER_Q1_DEG and up == (L.MOVER_Q2_DEG[0] + 180, L.MOVER_Q2_DEG[1] + 180)
    assert vmax == L.MOVER_MAX_SPEED_DEG_S
    assert (tm.MIN_PULSE, tm.MAX_PULSE) == tuple(int(p) for p in L.MOVER_PULSE_US)
    assert (tm.LOWER, tm.UPPER) == (12, 13) and {L.PCA_CHANNEL_OWNER[c] for c in (12, 13)} == {"mover"}
    # positive control: a changed value in hw/limits.py must show up in the mover
    saved = L.MOVER_Q1_DEG
    try:
        L.MOVER_Q1_DEG = (71.0, 150.0)
        assert tm.servo_ranges(direction_checked=True)[0][0] == (71.0, 150.0)
    finally:
        L.MOVER_Q1_DEG = saved


def test_angle_to_pulse_map_and_counts_on_the_chip():
    assert [tm.angle_to_us(a) for a in (0, 90, 180)] == [500.0, 1500.0, 2500.0]
    assert all(abs(tm.us_to_angle(tm.angle_to_us(a)) - a) < 1e-9 for a in (0, 37.5, 90, 155))
    bus, rows = setup(direction_checked=False)
    tm.set_angles(90.0, 98.0)
    SEEN["commands"] += 2
    assert abs(chip_us(bus, 12) - 1500.0) <= tm.drv.tick_us / 2 and abs(chip_us(bus, 13) - 1588.9) <= tm.drv.tick_us
    assert chip_us(bus, 0) is None and chip_us(bus, 15) is None          # laser channels untouched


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


def test_patterns_stay_in_the_camera_visible_box():
    box, _ = tm.pattern_ranges(direction_checked=True)
    assert box == ((80.0, 140.0), (75.0, 160.0)), box            # visible q2 -15 is cut to the limit -20
    assert tm.pattern_ranges(direction_checked=False)[0] == tm.servo_ranges(direction_checked=False)[0]
    old_full_10s = (112.5, 40.5, 10, 115.0, 43, 2.5, 1)            # positive control: fits the joint limits ...
    lc, la, _, uc, ua, _, _ = old_full_10s
    (f_l, f_u), _ = tm.servo_ranges(direction_checked=True)
    assert f_l[0] < lc - la and lc + la < f_l[1] and f_u[0] < uc - ua and uc + ua < f_u[1]
    assert any("not 2 deg inside 80~140" in p for p in tm.check_pattern(old_full_10s, True))   # ... not the box
    saved = L.MOVER_VISIBLE_Q1_DEG
    try:                                                            # a changed value in hw/limits.py shows up
        L.MOVER_VISIBLE_Q1_DEG = (85.0, 130.0)
        assert tm.pattern_ranges(direction_checked=True)[0][0] == (85.0, 130.0)
        L.MOVER_VISIBLE_Q1_DEG = (160.0, 170.0)                     # no overlap with the limits: refused
        try:
            tm.pattern_ranges(direction_checked=True)
        except ValueError:
            pass
        else:
            raise AssertionError("a visible box outside the limits was accepted")
    finally:
        L.MOVER_VISIBLE_Q1_DEG = saved


def test_visible_box_is_the_largest_fully_seen_box_of_the_1935_scan():
    sys.path.insert(0, str(ROOT / "tools"))
    import scan_map as S
    path = ROOT / "logs" / "runs" / "2026-12-11-1935-mover-scan-map.csv"
    table = [{k: float(v) for k, v in r.items()} for r in csv.DictReader(open(path))]
    assert len(table) == 224 and all(r["frames"] >= 10 for r in table), len(table)
    box = S.largest_box(table, 0.9)
    assert (box[0], box[1]) == (L.MOVER_VISIBLE_Q1_DEG, L.MOVER_VISIBLE_Q2_DEG), box
    inside = [r for r in table if L.MOVER_VISIBLE_Q1_DEG[0] <= r["q1"] <= L.MOVER_VISIBLE_Q1_DEG[1]
              and L.MOVER_VISIBLE_Q2_DEG[0] <= r["q2"] <= L.MOVER_VISIBLE_Q2_DEG[1]]
    assert len(inside) == box[2] == 70 and min(r["rate"] for r in inside) >= 0.9, len(inside)
    full = [r for r in table if L.MOVER_Q1_DEG[0] <= r["q1"] <= L.MOVER_Q1_DEG[1]
            and L.MOVER_Q2_DEG[0] <= r["q2"] <= L.MOVER_Q2_DEG[1]]
    unseen = [(r["q1"], r["q2"]) for r in full if r["rate"] < 0.9]
    assert unseen, "control: the joint-limit box has points the camera did not see"
    print(f"    visible box: {len(inside)} points all seen; joint-limit box: {len(unseen)} of {len(full)} unseen")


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
    bus, rows = setup(direction_checked=True)
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        tm.play(bad)                                      # played directly, bypassing the check
    assert tm.clipped > 0 and "WARNING" in out.getvalue(), (tm.clipped, out.getvalue())
    assert min(angles(rows, "lower")) == L.MOVER_Q1_DEG[0]
    assert sum(r["clipped"] for r in rows) == tm.clipped, "every cut command is marked in the log"


def test_hold_sweep_upper_moves_only_while_the_lower_stops():
    for name, pattern in tm.HOLD_SWEEPS.items():
        assert tm.check_hold_sweep(pattern, True) == [], (name, tm.check_hold_sweep(pattern, True))
        assert tm.check_hold_sweep(pattern, False), name                      # first-run limits: refused
        stations, uc, ua, ut, sweeps, speed, repeats = pattern
        bus, rows = setup(direction_checked=True)
        tm.play_commands(tm.hold_sweep_ticks(pattern))
        lo, up = angles(rows, "lower"), angles(rows, "upper")
        n_u = round(ut / tm.DT)
        route = list(stations) + list(stations[-2:0:-1])
        moves = sum(round(abs(b - a) / (speed * tm.DT)) for a, b in zip(route, route[1:] + route[:1]))
        cycle = len(route) * n_u * sweeps + moves
        # preconditions: commands were sent and both joints moved
        assert len(lo) == len(up) == 1 + repeats * cycle == tm.drv.commands // 2, (name, len(lo))
        assert max(lo) - min(lo) > 0 and max(up) - min(up) > 0, name
        assert tm.clipped == 0 and tm.drv.clipped == 0, (name, tm.clipped, tm.drv.clipped)
        (lo_rng, up_rng), vmax = tm.pattern_ranges(direction_checked=True)
        m = L.MOVER_PATTERN_MARGIN_DEG
        assert lo_rng[0] + m <= min(lo) and max(lo) <= lo_rng[1] - m, name
        assert up_rng[0] + m <= min(up) and max(up) <= up_rng[1] - m, name
        d_lo = [b - a for a, b in zip(lo, lo[1:])]
        d_up = [b - a for a, b in zip(up, up[1:])]
        assert not any(abs(a) > 1e-9 and abs(b) > 1e-9 for a, b in zip(d_lo, d_up)), "both joints moved in one tick"
        assert all(abs(abs(d) / tm.DT - speed) < 1e-6 for d in d_lo if abs(d) > 1e-9), "lower move speed"
        assert all(lo[k] in stations for k in range(len(d_up)) if abs(d_up[k]) > 1e-9), "upper swept off a station"
        assert max(abs(d) for d in d_up) / tm.DT <= min(vmax, ua * 2 * math.pi / ut) + 1e-6, name
        assert sum(abs(d) > 1e-9 for d in d_up) > 0 and sum(abs(d) > 1e-9 for d in d_lo) > 0, name
        assert all(abs(lo[k] - lo[k + cycle]) < 1e-9 and abs(up[k] - up[k + cycle]) < 1e-9
                   for k in range(len(lo) - cycle)), "cycles differ"
        assert (lo[0], up[0]) == (lo[-1], up[-1]) == (stations[0], uc + ua), name
        assert all(ball_safe(a - tm.LOWER_OFFSET, b - tm.UPPER_OFFSET) for a, b in zip(lo, up)), name
        stray = [(r, v) for r, v in bus.writes if r not in MOVER_REGS | CHIP_REGS]
        assert stray == [], (name, stray[:4])
        SEEN["commands"] += tm.drv.commands
        print(f"    {name}: {len(lo)} commands ({(len(lo) - 1) * tm.DT:g} s), upper at most "
              f"{max(abs(d) for d in d_up) / tm.DT:.1f} deg/s, lower {speed:g} deg/s between stations")
    # positive controls: each must be refused
    base = tm.HOLD_SWEEPS["hold_sweep"]
    fast = (base[0], 134.0, 24, 0.5, 2, 8.0, 1)                       # upper 301.6 deg/s
    assert any("upper peak speed" in p for p in tm.check_hold_sweep(fast, True)), tm.check_hold_sweep(fast, True)
    wide = ((145.0, 110.0), 134.0, 24, 1.5, 2, 8.0, 1)                # station outside the visible box
    assert any("lower" in p and "inside" in p for p in tm.check_hold_sweep(wide, True))
    assert tm.check_hold_sweep((base[0], 134.0, 24, 1.51, 2, 8.0, 1), True)     # not whole ticks
    assert tm.check_hold_sweep(((), 134.0, 24, 1.5, 2, 8.0, 1), True)            # no station
    assert tm.check_hold_sweep((base[0], 134.0, 24, 1.5, 2, 200.0, 1), True)     # lower 200 deg/s


def test_main_plays_a_hold_sweep_and_logs_its_kind():
    bus = P.FakeBus()
    code, lines, rows, header = run_main(["hold_sweep", "--dry-run", "--direction-checked"], bus, calib=DESIGN_CALIB)
    play = [r for r in rows if r["phase"] == "play"]
    expect = tm.hold_sweep_ticks(tm.HOLD_SWEEPS["hold_sweep"])
    assert code == 0 and len(play) == len(expect) > 0, (code, len(play), lines[-5:])
    assert all(abs(float(r["lower_deg"]) - a) < 1e-3 and abs(float(r["upper_deg"]) - b) < 1e-3
               for r, (a, b) in zip(play, expect)), "logged play differs from the command list"
    assert header["settings"]["pattern_kind"] == "hold_sweep" and header["settings"]["pattern"] == "hold_sweep"
    assert sum(int(r["clipped"]) for r in rows) == 0
    code2, _, rows2, header2 = run_main(["wide_l20_u110", "--dry-run", "--direction-checked"], P.FakeBus(),
                                        calib=DESIGN_CALIB)
    assert code2 == 0 and header2["settings"]["pattern_kind"] == "cos", "control: a cos pattern is logged as cos"


def test_rand_sweep_seeded_fast_both_joints_and_inside():
    spec = tm.RAND_SWEEPS["rand_sweep"]
    splits = tm.RAND_SWEEP_SEEDS
    all_seeds = [s for v in splits.values() for s in v]
    assert len(all_seeds) == len(set(all_seeds)) and len(splits["train"]) >= 10, "seed sets overlap"
    assert [tm.seed_split(s) for s in (1, 101, 201, 999)] == ["train", "val", "test", None]
    (lo_rng, up_rng), vmax = tm.pattern_ranges(direction_checked=True)
    m = L.MOVER_PATTERN_MARGIN_DEG
    v_up, v_lo, a_up = spec["upper_speed_deg_s"][1], spec["lower_speed_deg_s"][1], spec["upper_acc_max_deg_s2"]
    for seed in all_seeds:
        assert tm.check_rand_sweep(spec, seed, True) == [], (seed, tm.check_rand_sweep(spec, seed, True))
        assert tm.check_rand_sweep(spec, seed, False), seed                     # first-run limits: refused
    for seed in (1, 101, 201):
        cmds = tm.rand_sweep_ticks(spec, seed)
        bus, rows = setup(direction_checked=True)
        tm.play_commands(cmds)
        lo, up = angles(rows, "lower"), angles(rows, "upper")
        # preconditions: every command was sent and both joints moved
        assert len(lo) == len(cmds) == tm.drv.commands // 2 >= spec["play_s"] / tm.DT, (seed, len(lo))
        assert max(lo) - min(lo) > 20 and max(up) - min(up) > 20, seed
        assert tm.clipped == 0 and tm.drv.clipped == 0, (seed, tm.clipped, tm.drv.clipped)
        assert lo_rng[0] + m <= min(lo) and max(lo) <= lo_rng[1] - m, seed
        assert up_rng[0] + m <= min(up) and max(up) <= up_rng[1] - m, seed
        d_lo = [abs(b - a) / tm.DT for a, b in zip(lo, lo[1:])]
        d_up = [abs(b - a) / tm.DT for a, b in zip(up, up[1:])]
        acc = max(abs(up[k + 1] - 2 * up[k] + up[k - 1]) for k in range(1, len(up) - 1)) / tm.DT ** 2
        assert max(d_lo) <= v_lo + 1e-6 and max(d_up) <= min(vmax, v_up) + 1e-6 and acc <= a_up * 1.001, seed
        both = sum(a > 1e-9 and b > 1e-9 for a, b in zip(d_lo, d_up)) / len(d_lo)
        fast = sum(d >= 80 for d in d_up) / len(d_up)
        assert both > 0.3 and fast > 0.1 and max(d_up) > 100, (seed, both, fast, max(d_up))   # the harder task
        assert (lo[0], up[0]) == (lo[-1], up[-1]) == spec["start_deg"], seed
        assert all(ball_safe(a - tm.LOWER_OFFSET, b - tm.UPPER_OFFSET) for a, b in zip(lo, up)), seed
        stray = [(r, v) for r, v in bus.writes if r not in MOVER_REGS | CHIP_REGS]
        assert stray == [], (seed, stray[:4])
        SEEN["commands"] += tm.drv.commands
        print(f"    seed {seed} ({tm.seed_split(seed)}): {len(lo)} commands ({(len(lo) - 1) * tm.DT:.1f} s), upper at "
              f"most {max(d_up):.1f} deg/s and {acc:.0f} deg/s^2, {fast:.0%} of ticks >= 80 deg/s, both joints "
              f"moving {both:.0%}, lower at most {max(d_lo):.1f} deg/s")
    # same seed, same list (also in a fresh interpreter); another seed, another list
    a, b, c = tm.rand_sweep_ticks(spec, 7), tm.rand_sweep_ticks(spec, 7), tm.rand_sweep_ticks(spec, 8)
    assert a == b and a != c
    code = ("import sys; sys.path.insert(0, '.'); import mover.target_mover as tm; "
            "print(repr(tm.rand_sweep_ticks(tm.RAND_SWEEPS['rand_sweep'], 7)[1:400:37]))")
    out = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True, check=True).stdout
    assert out.strip() == repr(a[1:400:37]), "a fresh interpreter draws another list"
    # positive controls: each problem must be found
    box = (lo_rng, up_rng)
    base = [(110.0, 130.0)] * 5
    jump = base + [(110.0, 135.0)] + [(110.0, 135.0)] * 5                         # upper 250 deg/s in one tick
    assert any("upper peak speed" in p for p in tm.command_problems(jump, box, (8, 110), 800))
    kick = base + [(110.0, 130.0 + 2.0 * k) for k in range(1, 6)] + [(110.0, 140.0)] * 5   # 100 deg/s, 5000 deg/s^2
    pk = tm.command_problems(kick, box, (8, 110), 800)
    assert any("acceleration" in p for p in pk) and not any("speed" in p for p in pk), pk
    out_box = base + [(145.0, 130.0)]
    assert any("lower" in p and "inside" in p for p in tm.command_problems(out_box, box, (1000, 1000), 1e9))
    wide = ((0.0, 180.0), (0.0, 180.0))
    unsafe = next((a, b) for a in range(0, 181, 5) for b in range(0, 181, 5)
                  if not ball_safe(a - tm.LOWER_OFFSET, b - tm.UPPER_OFFSET))
    assert any("ball" in p for p in tm.command_problems(base + [unsafe], wide, (1e6, 1e6), 1e12)), unsafe
    assert tm.check_rand_sweep(spec, None, True) == ["a random sweep needs --seed"]
    assert any("above the run's limit" in p for p in tm.check_rand_sweep(dict(spec, upper_speed_deg_s=(70.0, 130.0)), 1, True))
    assert any("upper" in p and "inside" in p for p in tm.check_rand_sweep(dict(spec, upper_deg=(110.0, 161.0)), 1, True))
    assert any("no point" in p for p in tm.check_rand_sweep(dict(spec, upper_min_travel_deg=50.0), 1, True))  # > 48 deg range


def test_main_plays_a_rand_sweep_and_logs_its_seed():
    code, lines, rows, header = run_main(["rand_sweep", "--seed", "201", "--dry-run", "--direction-checked"],
                                         P.FakeBus(), calib=DESIGN_CALIB)
    play = [r for r in rows if r["phase"] == "play"]
    expect = tm.rand_sweep_ticks(tm.RAND_SWEEPS["rand_sweep"], 201)
    assert code == 0 and len(play) == len(expect) > 0, (code, len(play), lines[-5:])
    assert all(abs(float(r["lower_deg"]) - a) < 1e-3 and abs(float(r["upper_deg"]) - b) < 1e-3
               for r, (a, b) in zip(play, expect)), "logged play differs from the command list"
    st = header["settings"]
    assert (st["pattern_kind"], st["seed"], st["seed_split"], st["play_commands"]) == ("rand_sweep", 201, "test",
                                                                                        len(expect) - 1), st
    assert st["pattern_values"]["upper_acc_max_deg_s2"] == tm.RAND_SWEEPS["rand_sweep"]["upper_acc_max_deg_s2"]
    assert sum(int(r["clipped"]) for r in rows) == 0
    code2, lines2, _, _ = run_main(["rand_sweep", "--dry-run", "--direction-checked"], P.FakeBus(), calib=DESIGN_CALIB)
    assert code2 == 1 and any("needs --seed" in x for x in lines2), lines2[-3:]
    code3, lines3, _, _ = run_main(["hold_sweep", "--seed", "1", "--dry-run", "--direction-checked"], P.FakeBus(),
                                   calib=DESIGN_CALIB)
    assert code3 == 1 and any("Refusing --seed" in x for x in lines3), lines3[-3:]


def test_same_commands_every_run():
    bus1, first = setup(direction_checked=True)
    tm.play(tm.PATTERNS["sweep_a"])
    bus2, second = setup(direction_checked=True)
    tm.play(tm.PATTERNS["sweep_a"])
    assert len(first) > 0 and first == second and bus1.writes == bus2.writes
    print(f"    sweep_a twice: {len(first)} rows x {len(first[0])} fields and {len(bus1.writes)} register writes "
          "compared, all equal")


def test_glide():
    bus, rows = setup(direction_checked=False)
    tm.glide_to(98.0, 98.0)                                # power-on: no pulse yet, one direct command
    assert angles(rows, "lower")[0] == 98.0 and set(r["phase"] for r in rows) == {"jump"}
    assert len(rows) == 1 + round(tm.JUMP_SETTLE_S / tm.DT)
    # servos still hold a full-limit pose from an earlier run; a first-run glide must not jump
    bus, rows = setup(direction_checked=False)
    tm.pose[0], tm.pose[1] = 152.5, 157.0
    tm.glide_to(98.0, 98.0)
    lo, up = [152.5] + angles(rows, "lower"), [157.0] + angles(rows, "upper")
    assert len(lo) > 2 and lo[-1] == 98.0 and up[-1] == 98.0
    step = max(max(abs(b - a) for a, b in zip(s, s[1:])) for s in (lo, up))
    assert step <= tm.SLOW_SPEED * tm.DT + 1e-9 and tm.clipped == 0, (step, tm.clipped)


def test_main_dry_run_plays_logs_50hz_and_holds():
    bus = P.FakeBus()
    code, lines, rows, header = run_main(["sweep_first", "--dry-run"], bus)
    assert code == 0 and "Commands cut by the limits: 0" in lines, lines[-6:]
    s = header["summary"]
    assert s["exit"] == "normal" and s["ticks"] == len(rows) > 0 and s["readback_mismatches"] == 0, s
    phases = [r["phase"] for r in rows]
    assert phases[0] == "jump" and "hold" in phases and phases[-1] == "play", sorted(set(phases))
    assert len({r["lower_us"] for r in rows}) > 2, "commands must change"
    # still holding the start pose after main returned (docs/design/16 section 7)
    lc, la, _, uc, ua, _, _ = tm.PATTERNS["sweep_first"]
    assert abs(chip_us(bus, 12) - tm.angle_to_us(lc + la)) <= tm.drv.tick_us
    assert abs(chip_us(bus, 13) - tm.angle_to_us(uc + ua)) <= tm.drv.tick_us
    assert not bus.regs[P.MODE1] & P.MODE1_SLEEP
    # the whole run is one 50 Hz log; control: drop one row in the middle -> VOID
    csv_path = Path(header["csv_path"])
    ok = subprocess.run([sys.executable, str(ROOT / "tools/check_log.py"), str(csv_path), "--rate", "50"],
                        capture_output=True, text=True)
    assert ok.returncode == 0 and ok.stdout.startswith("PASS"), ok.stdout
    text = csv_path.read_text().splitlines()
    cut = csv_path.with_name("cut-orin.csv")
    cut.write_text("\n".join(text[:200] + text[201:]) + "\n")
    bad = subprocess.run([sys.executable, str(ROOT / "tools/check_log.py"), str(cut), "--rate", "50"],
                         capture_output=True, text=True)
    assert bad.returncode == 1 and bad.stdout.startswith("VOID"), bad.stdout


def test_next_run_picks_up_the_held_pose_without_a_jump():
    bus = P.FakeBus()
    assert run_main(["sweep_first", "--dry-run"], bus)[0] == 0
    code, lines, rows, header = run_main(["sweep_a", "--dry-run", "--direction-checked"], bus, calib=DESIGN_CALIB)
    assert code == 0 and header["settings"]["chip"]["mode"] == "joined", lines[-4:]
    assert set(header["settings"]["adopted_us"]) == {"12", "13"} and rows[0]["phase"] == "glide", rows[0]
    lo = [float(r["lower_deg"]) for r in rows]
    assert abs(lo[0] - 98.0) <= tm.SLOW_SPEED * tm.DT + 0.5, lo[:3]           # first step from ~98, not a jump
    assert max(abs(b - a) for a, b in zip(lo, lo[1:])) <= tm.L.MOVER_MAX_SPEED_DEG_S * tm.DT + 1e-6
    # control: a fresh chip (no held pulse) starts with the jump
    code, lines, rows, header = run_main(["sweep_first", "--dry-run"], P.FakeBus())
    assert code == 0 and rows[0]["phase"] == "jump" and header["settings"]["adopted_us"] == {}


def test_ctrl_c_goes_back_to_the_start_pose_and_holds():
    fired = []

    def ctrl_c(now):
        if not fired and now >= 1000.0 + 10.0:          # 10 s in: inside the pattern
            fired.append(now)
            raise KeyboardInterrupt
    bus = P.FakeBus()
    code, lines, rows, header = run_main(["sweep_first", "--dry-run"], bus, on_sleep=ctrl_c)
    assert fired and code == 0 and header["summary"]["exit"] == "stopped (Ctrl-C)", header.get("summary")
    assert rows[-1]["phase"] == "return" and any(r["phase"] == "play" for r in rows)
    lc, la, _, uc, ua, _, _ = tm.PATTERNS["sweep_first"]
    assert (float(rows[-1]["lower_deg"]), float(rows[-1]["upper_deg"])) == (lc + la, uc + ua)
    assert chip_us(bus, 12) is not None and chip_us(bus, 13) is not None, "must keep holding"
    total = math.lcm(round(6 / tm.DT), round(4 / tm.DT)) * 5 + 1
    assert sum(r["phase"] == "play" for r in rows) < total, "the pattern must have been cut short"


def test_exception_sends_no_new_command_and_holds():
    bus = P.FakeBus()

    def fault(now):
        if now >= 1000.0 + 5.0:                          # a corrupted read-back from 5 s on
            bus.corrupt_reads = {P.led_reg(13) + 2}
    code, lines, rows, header = run_main(["sweep_first", "--dry-run"], bus, on_sleep=fault)
    assert code == 1 and header["summary"]["exit"].startswith("exception PCA9685Error"), header.get("summary")
    assert any(ln.startswith("FAIL") for ln in lines), lines[-5:]
    last_reg = bus.writes[-1][0]
    assert P.led_reg(13) <= last_reg < P.led_reg(14), "the failing ch13 write must be the last write"
    assert chip_us(bus, 12) is not None, "no release on an exception (the arm would fall)"


def test_release_turns_the_mover_off_and_sleeps_only_when_alone():
    bus = P.FakeBus()
    assert run_main(["sweep_first", "--dry-run"], bus)[0] == 0
    bus.regs[P.led_reg(0):P.led_reg(0) + 4] = [0, 0, 0x33, 0x01]   # the laser process is pulsing ch0
    code, lines, rows, header = run_main(["--release", "--dry-run"], bus)
    assert code == 0 and chip_us(bus, 12) is None and chip_us(bus, 13) is None, lines
    assert chip_us(bus, 0) is not None and not bus.regs[P.MODE1] & P.MODE1_SLEEP and "kept awake" in lines[-1], lines
    # control: nothing else pulsing -> the chip goes to sleep
    bus.regs[P.led_reg(0):P.led_reg(0) + 4] = P.FULL_OFF_REGS
    code, lines, rows, header = run_main(["--release", "--dry-run"], bus)
    assert code == 0 and bus.regs[P.MODE1] & P.MODE1_SLEEP and "asleep True" in lines[-1], lines


def test_joins_a_chip_the_laser_is_using():
    bus = P.FakeBus()
    bus.regs[P.MODE1], bus.regs[P.PRE_SCALE] = P.MODE1_AWAKE, 121
    bus.regs[P.led_reg(0):P.led_reg(0) + 4] = ch0 = [0, 0, 0x33, 0x01]
    code, lines, rows, header = run_main(["sweep_first", "--dry-run"], bus)
    assert code == 0 and header["settings"]["chip"]["mode"] == "joined" and len(rows) > 0, lines[-4:]
    assert not [w for w in bus.writes if w[0] in CHIP_REGS or w[0] not in MOVER_REGS], bus.writes[:4]
    assert bus.regs[P.led_reg(0):P.led_reg(0) + 4] == ch0
    # control: the same chip asleep with ch0 left pulsing -> refused before any write
    bus = P.FakeBus()
    bus.regs[P.PRE_SCALE] = 121
    bus.regs[P.led_reg(0):P.led_reg(0) + 4] = [0, 0, 0x33, 0x01]
    code, lines, rows, header = run_main(["sweep_first", "--dry-run"], bus)
    assert code == 1 and bus.writes == [] and rows == [] and "Refusing" in lines[-1], lines


def test_refusals_before_any_write():
    cases = [(["sweep_first"], "Raspberry Pi 3 Model B Rev 1.2"),                 # not a Jetson
             (["sweep_a"], "NVIDIA Jetson Orin Nano"),                            # first-run limits
             (["--bogus"], "NVIDIA Jetson Orin Nano")]
    for argv, model in cases:
        bus = P.FakeBus()
        code, lines, rows, header = run_main(argv, bus, model_text=model)
        assert code in (1, 2) and bus.writes == [] and rows == [], (argv, code, bus.writes)
    saved = dict(L.PCA_CHANNEL_OWNER)
    try:
        L.PCA_CHANNEL_OWNER[13] = "laser"                                         # owner table says no
        bus = P.FakeBus()
        code, lines, rows, header = run_main(["sweep_first", "--dry-run"], bus)
        assert code == 1 and bus.writes == [] and "PCA_CHANNEL_OWNER" in lines[-1], lines
    finally:
        L.PCA_CHANNEL_OWNER.clear()
        L.PCA_CHANNEL_OWNER.update(saved)
    with tempfile.TemporaryDirectory() as d:
        jetson, pi = Path(d, "jetson"), Path(d, "pi")
        jetson.write_text("NVIDIA Jetson Orin Nano Engineering Reference Developer Kit Super\0")
        pi.write_text("Raspberry Pi 3 Model B Rev 1.2\0")
        assert P.on_jetson(jetson) and not P.on_jetson(pi) and not P.on_jetson(Path(d, "missing"))


def test_calib_map_and_its_refusals():
    tm.calib = tm.make_calib(DESIGN_CALIB)                 # the design map written as a calibration
    try:
        for s in (70.0, 90.0, 133.3, 160.0):
            for joint in ("lower", "upper"):
                assert abs(tm.angle_to_us(s, joint) - tm.angle_to_us(s)) < 1e-9, (s, joint)
        tm.calib = tm.make_calib(OFF27_CALIB)
        assert abs(tm.angle_to_us(90.0, "lower") - 1200.0) < 1e-9          # q1 90 = the measured pulse
        assert abs(tm.angle_to_us(180.0, "lower") - 2200.0) < 1e-9
        assert abs(tm.angle_to_us(180.0, "upper") - 2400.0) < 1e-9         # q2 0 (servo 180), one point
        assert abs(tm.calib["upper"]["us_per_deg"] - tm.DESIGN_US_PER_DEG) < 1e-12   # 1 point: design slope
        for s in (72.0, 112.5, 153.0):
            for joint in ("lower", "upper"):
                assert abs(tm.us_to_angle(tm.angle_to_us(s, joint), joint) - s) < 1e-9
        assert abs(tm.angle_to_us(90.0, "lower") - tm.angle_to_us(90.0)) > 250   # control: differs from design
        assert tm.pulse_problems(tm.servo_ranges(True)[0]) == []
        tm.calib = tm.make_calib({"lower": {"points": [{"q_deg": 90.0, "us": 700.0}]},
                                  "upper": OFF27_CALIB["upper"]})
        assert tm.pulse_problems(tm.servo_ranges(True)[0]), "q1 70 would need 478 us"
    finally:
        tm.calib = None
    bad = [{"lower": DESIGN_CALIB["lower"]},                                                     # no upper
           {"lower": {"points": [{"q_deg": 90.0, "us": 1500.0}, {"q_deg": 100.0, "us": 1611.0}]},
            "upper": DESIGN_CALIB["upper"]},                                                     # 10 deg apart
           {"lower": {"points": [{"q_deg": 90.0, "us": 1500.0}, {"q_deg": 180.0, "us": 1600.0}]},
            "upper": DESIGN_CALIB["upper"]},                                                     # 1.1 us/deg
           {"lower": {"points": [{"q_deg": 90.0, "us": 2600.0}]}, "upper": DESIGN_CALIB["upper"]}]   # off the pulses
    for data in bad:
        try:
            tm.make_calib(data)
        except ValueError:
            continue
        raise AssertionError(f"accepted {data}")


def test_full_limits_need_a_usable_calib_before_any_write():
    cases = [(None, "--align first"),
             ({"lower": {"points": [{"q_deg": 90.0, "us": 1500.0}, {"q_deg": 180.0, "us": 1600.0}]},
               "upper": DESIGN_CALIB["upper"]}, "not usable"),
             ({"lower": {"points": [{"q_deg": 90.0, "us": 700.0}]}, "upper": OFF27_CALIB["upper"]}, "re-seat")]
    for calib, words in cases:
        bus = P.FakeBus()
        code, lines, rows, header = run_main(["full_10s", "--dry-run", "--direction-checked"], bus, calib=calib)
        assert code == 1 and bus.writes == [] and rows == [] and words in " ".join(lines), (words, lines)
    # control: a usable calibration runs, and the first run still works without one
    assert run_main(["full_10s", "--dry-run", "--direction-checked"], P.FakeBus(), calib=OFF27_CALIB)[0] == 0
    assert run_main(["sweep_first", "--dry-run"], P.FakeBus())[0] == 0


def test_calibrated_run_sends_the_measured_pulses():
    bus = P.FakeBus()
    code, lines, rows, header = run_main(["full_10s", "--dry-run", "--direction-checked"], bus, calib=OFF27_CALIB)
    assert code == 0 and header["settings"]["calib"]["lower"]["us_ref"] == 2200.0, lines[-4:]
    k = tm.DESIGN_US_PER_DEG
    for r in rows:
        s_l, s_u = float(r["lower_deg"]), float(r["upper_deg"])
        assert abs(float(r["lower_us"]) - (2200.0 + k * (s_l - 180.0))) < 0.01, r
        assert abs(float(r["upper_us"]) - (2400.0 + k * (s_u - 180.0))) < 0.01, r
    assert abs(chip_us(bus, 12) - (2200.0 + k * (138.0 - 180.0))) <= tm.drv.tick_us   # holds q1 138 = 1733 us
    # control: the same run with the design map puts out other pulses
    bus2 = P.FakeBus()
    assert run_main(["full_10s", "--dry-run", "--direction-checked"], bus2, calib=DESIGN_CALIB)[0] == 0
    assert abs(chip_us(bus2, 12) - chip_us(bus, 12)) > 250
    SEEN["commands"] += 2 * len(rows)


def test_align_on_the_pose_the_1818_run_left():
    bus = held_bus(153.0, 158.0)
    script = ([(0, "D"), (20, "D"), (20, "aaa"), (15, "\n")]          # ref 1 lower lying left: 153 -> 143 -> 146
              + [(0, "D")] + [(13, "D")] * 15 + [(13, "ddd"), (10, "\n")]   # ref 2 lower vertical: -> 63
              + [(0, "dd"), (10, "\n")]                                 # ref 3 upper in line: 158 -> 156
              + [(0, "s")])                                             # ref 4 skipped
    code, lines, rows, header = run_main(["--align", "--dry-run"], bus, keys=Keys(script))
    s = header["summary"]
    assert code == 0 and s["exit"] == "normal" and s["saved"] is True, (s.get("exit"), lines[-6:])
    data = json.loads(Path(header["calib_path"]).read_text())
    lo, up = data["lower"]["points"], data["upper"]["points"]
    assert [p["q_deg"] for p in lo] == [180.0, 90.0] and [p["q_deg"] for p in up] == [0.0], data
    for p, want in zip(lo + up, (146.0, 63.0, 156.0)):
        # design_deg is stored to 0.01 deg = 0.06 us
        assert abs(p["design_deg"] - want) < 0.3 and abs(p["us"] - tm.angle_to_us(p["design_deg"])) < 0.06, p
    c = tm.make_calib(data)
    assert abs(c["lower"]["us_per_deg"] - 83 * tm.DESIGN_US_PER_DEG / 90) < 0.1, c
    # no jump, at most 0.4 deg per 20 ms, one servo at a time, inside the pulse limits
    lo_d, up_d = [float(r["lower_deg"]) for r in rows], [float(r["upper_deg"]) for r in rows]
    step = L.MOVER_ALIGN_SPEED_DEG_S * tm.DT                   # first row = held pose + one jog step at most
    assert abs(lo_d[0] - 153.0) < step + 0.3 and abs(up_d[0] - 158.0) < 0.3 and {r["phase"] for r in rows} == {"align"}
    for seq in (lo_d, up_d):
        assert max(abs(b - a) for a, b in zip(seq, seq[1:])) <= L.MOVER_ALIGN_SPEED_DEG_S * tm.DT + 1e-9
    split = max(i for i, v in enumerate(up_d) if abs(v - up_d[0]) < 1e-9)      # last row before the upper moved
    assert len(set(lo_d[split + 1:])) == 1 and len(set(up_d[:split + 1])) == 1
    assert all(500.0 <= float(r[f]) <= 2500.0 for r in rows for f in ("lower_us", "upper_us"))
    ok = subprocess.run([sys.executable, str(ROOT / "tools/check_log.py"), header["csv_path"], "--rate", "50"],
                        capture_output=True, text=True)
    assert ok.returncode == 0 and ok.stdout.startswith("PASS"), ok.stdout
    assert abs(chip_us(bus, 12) - tm.angle_to_us(lo[1]["design_deg"])) <= tm.drv.tick_us, "keeps holding"
    # the next run reads the held pulse through the new map: lower vertical = q1 90, glides from there
    code, lines, rows2, header2 = run_main(["full_10s", "--dry-run", "--direction-checked"], bus, calib=data)
    assert code == 0 and rows2[0]["phase"] == "glide", lines[-4:]
    assert abs(float(rows2[0]["lower_deg"]) - 90.0) < tm.SLOW_SPEED * tm.DT + 0.3, rows2[0]
    SEEN["commands"] += len(rows) + len(rows2)


def test_align_key_repeat_cannot_run_ahead():
    def jog(script):
        bus, rows = setup(direction_checked=False)
        raw = ((0.0, 180.0), (0.0, 180.0))
        tm.set_angles(120.0, 120.0, raw, "jump")
        with contextlib.redirect_stdout(io.StringIO()):
            points, why = tm.align(Keys(script + [(60, "\n"), (0, "s"), (0, "s"), (0, "s")]))
        assert why == "normal", why
        return min(angles(rows, "lower")), points["lower"][0]["design_deg"]
    burst = jog([(0, "D" * 40)])                       # 40 key repeats at once
    assert abs(burst[0] - 115.0) < 1e-6 and abs(burst[1] - 115.0) < 1e-6, burst
    spread = jog([(0, "D")] + [(13, "D")] * 7)          # control: the same 8 x 5 deg, one press per 13 ticks
    assert abs(spread[0] - 80.0) < 1e-6, spread


def test_align_needs_a_known_start_and_saves_only_a_finished_run():
    bus = P.FakeBus()                                  # nothing held, no --start-deg
    code, lines, rows, header = run_main(["--align", "--dry-run"], bus, keys=Keys([]))
    assert code == 1 and rows == [] and "--start-deg" in " ".join(lines), lines
    assert chip_us(bus, 12) is None and chip_us(bus, 13) is None, "no pulse may be sent"
    bus = P.FakeBus()
    code, lines, rows, header = run_main(["--align", "--dry-run", "--start-deg", "200,90"], bus, keys=Keys([]))
    assert code == 1 and bus.writes == [], lines
    # --start-deg: the first pulse jumps there; quitting saves nothing and keeps holding
    bus = P.FakeBus()
    code, lines, rows, header = run_main(["--align", "--dry-run", "--start-deg", "140,150"], bus,
                                         keys=Keys([(0, "D"), (20, "q")]))
    assert code == 0 and rows[0]["phase"] == "jump" and (float(rows[0]["lower_deg"]), float(rows[0]["upper_deg"])) == (140.0, 150.0)
    assert header["summary"]["exit"] == "quit" and header["summary"]["saved"] is False
    assert not Path(header["calib_path"]).exists() and chip_us(bus, 12) is not None
    # Ctrl-C while jogging: holds where it is, nothing saved
    fired = []

    def ctrl_c(now):
        if not fired and now >= 1000.5:
            fired.append(now)
            raise KeyboardInterrupt
    bus = held_bus(120.0, 120.0)
    code, lines, rows, header = run_main(["--align", "--dry-run"], bus, on_sleep=ctrl_c,
                                         keys=Keys([(0, "D")] + [(13, "D")] * 5))
    assert fired and code == 0 and header["summary"]["exit"] == "stopped (Ctrl-C)", header.get("summary")
    assert header["summary"]["saved"] is False and not Path(header["calib_path"]).exists()
    assert abs(chip_us(bus, 12) - tm.angle_to_us(float(rows[-1]["lower_deg"]))) <= tm.drv.tick_us


def test_kinematics_known_poses():
    cases = {(90.0, -90.0): (140.0, 170.0), (180.0, 0.0): (-280.0, 30.0), (90.0, 0.0): (0.0, 310.0),
             (0.0, 0.0): (280.0, 30.0)}
    for (q1, q2), want in cases.items():
        got = K.ball_mm(q1, q2)
        assert abs(got[0] - want[0]) < 1e-9 and abs(got[1] - want[1]) < 1e-9, (q1, q2, got)
    assert abs(K.shoulder_distance_mm(90.0, -180.0)) < 1e-9          # folded back onto the shoulder


def test_scan_grid_stays_off_the_floor_and_shoulder():
    (l0, l1), (u0, u1) = tm.scan_ranges()
    assert (l0, l1) == L.MOVER_SCAN_Q1_DEG and (u0 - 180, u1 - 180) == L.MOVER_SCAN_Q2_DEG
    pts = tm.scan_points()
    grid = [(a, b) for a in tm._grid(l0, l1, L.MOVER_SCAN_STEP_DEG) for b in tm._grid(u0, u1, L.MOVER_SCAN_STEP_DEG)]
    unsafe = [p for p in grid if not tm.scan_pose_ok(*p)]
    assert len(pts) > 100 and len(unsafe) > 0 and len(pts) + len(unsafe) == len(grid), (len(pts), len(unsafe))
    assert grid[0][0] == l0 and grid[-1] == (l1, u1)                 # both ends of both ranges are on the grid
    assert all(l0 <= a <= l1 and u0 <= b <= u1 and tm.scan_pose_ok(a, b) for a, b in pts)
    for p, q in zip([tm.SCAN_HOME] + pts, pts + [tm.SCAN_HOME]):    # every move on the way is checked too
        legs = [p] + tm.scan_route(p, q)
        assert all(tm._leg_ok(x, y) for x, y in zip(legs, legs[1:])), (p, q)
    # positive controls: a floor point has no route; the floor margin really thins the grid
    try:
        tm.scan_route(tm.SCAN_HOME, unsafe[0])
        raise AssertionError(f"route to {unsafe[0]}")
    except ValueError:
        pass
    saved = L.MOVER_SCAN_MIN_BALL_Z_MM
    try:
        L.MOVER_SCAN_MIN_BALL_Z_MM = 150.0
        assert len(tm.scan_points()) < len(pts)
    finally:
        L.MOVER_SCAN_MIN_BALL_Z_MM = saved
    print(f"    scan grid: {len(pts)} points, {len(unsafe)} left out, {tm.scan_ticks(pts) * tm.DT:.0f} s")


def test_scan_dry_run_holds_every_point_and_never_leaves_the_safe_poses():
    bus = P.FakeBus()
    code, lines, rows, header = run_main(["scan", "--dry-run", "--direction-checked"], bus, calib=OFF27_CALIB)
    assert code == 0 and header["summary"]["exit"] == "normal", lines[-5:]
    pts = tm.scan_points()
    lo = [float(r["lower_deg"]) for r in rows]
    up = [float(r["upper_deg"]) for r in rows]
    assert all(tm.scan_pose_ok(a, b) for a, b in zip(lo, up)), "a logged pose has the ball in the floor or the shoulder"
    moves = [(a, b) for (a, b), r in zip(zip(lo, up), rows) if r["phase"] != "jump"]
    for k in (0, 1):
        assert max(abs(y[k] - x[k]) for x, y in zip(moves, moves[1:])) <= tm.SLOW_SPEED * tm.DT + 1e-6
    held = [(round(a, 6), round(b, 6)) for (a, b), r in zip(zip(lo, up), rows) if r["phase"] == "scan_hold"]
    assert len(held) == len(pts) * round(L.MOVER_SCAN_HOLD_S / tm.DT), (len(held), len(pts))
    assert sorted(set(held)) == sorted((round(a, 6), round(b, 6)) for a, b in pts)
    scan_rows = sum(r["phase"].startswith("scan") for r in rows)
    assert scan_rows == tm.scan_ticks(pts), (scan_rows, tm.scan_ticks(pts))
    assert (lo[-1], up[-1]) == tm.SCAN_HOME and header["settings"]["scan"]["points"] == len(pts)
    ok = subprocess.run([sys.executable, str(ROOT / "tools/check_log.py"), header["csv_path"], "--rate", "50"],
                        capture_output=True, text=True)
    assert ok.returncode == 0 and ok.stdout.startswith("PASS"), ok.stdout
    SEEN["commands"] += len(rows)


def test_scan_refusals_and_ctrl_c():
    for argv, calib in ((["scan", "--dry-run"], OFF27_CALIB), (["scan", "--dry-run", "--direction-checked"], None)):
        bus = P.FakeBus()
        code, lines, rows, header = run_main(argv, bus, calib=calib)
        assert code == 1 and bus.writes == [] and rows == [], (argv, lines)
    fired = []

    def ctrl_c(now):
        if not fired and now >= 1000.0 + 60.0:                # a minute into the scan
            fired.append(now)
            raise KeyboardInterrupt
    bus = P.FakeBus()
    code, lines, rows, header = run_main(["scan", "--dry-run", "--direction-checked"], bus, on_sleep=ctrl_c,
                                         calib=OFF27_CALIB)
    assert fired and code == 0 and header["summary"]["exit"] == "stopped (Ctrl-C)", header.get("summary")
    lo = [float(r["lower_deg"]) for r in rows]
    up = [float(r["upper_deg"]) for r in rows]
    assert rows[-1]["phase"] == "return" and (lo[-1], up[-1]) == tm.SCAN_HOME
    assert all(tm.scan_pose_ok(a, b) for a, b in zip(lo, up))
    assert sum(r["phase"] == "scan_hold" for r in rows) < len(tm.scan_points()) * 25, "cut short"


def test_zz_preconditions():
    assert SEEN["commands"] > 1000 and SEEN["main_runs"] >= 10, SEEN
    print(f"    mover commands {SEEN['commands']}, main() runs {SEEN['main_runs']}")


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
