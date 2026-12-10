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

# Rig geometry for the ball-position check (assumption from cad/rig_sketch_v4.py: L1 = L2 = 140 mm,
# shoulder axis 30 mm above the board bottom edge centre). Move to mover/kinematics.py when it exists.
L1 = L2 = 140.0
SHOULDER = (0.0, 30.0)
MOVER_REGS = set(range(P.led_reg(12), P.led_reg(14)))
CHIP_REGS = {P.MODE1, P.PRE_SCALE}
SEEN = {"commands": 0, "main_runs": 0}


def ball_mm(q1, q2):
    a, b = math.radians(q1), math.radians(q1 + q2)
    return (SHOULDER[0] + L1 * math.cos(a) + L2 * math.cos(b),
            SHOULDER[1] + L1 * math.sin(a) + L2 * math.sin(b))


def ball_safe(q1, q2):
    (h0, h1), (z0, z1) = L.MOVER_BALL_AREA_MM
    h, z = ball_mm(q1, q2)
    return h0 <= h <= h1 and z0 <= z <= z1 and math.hypot(h - SHOULDER[0], z - SHOULDER[1]) >= L.MOVER_BALL_MIN_R_MM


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


def run_main(argv, bus, on_sleep=None, model_text="NVIDIA Jetson Orin Nano Engineering Reference Developer Kit Super"):
    """main() on the fake chip and clock; returns (code, printed lines, csv rows, header)."""
    out_dir = tempfile.mkdtemp(prefix="test-mover-")
    model = Path(out_dir, "model")
    model.write_text(model_text + "\0")
    tm.time = FakeTime(on_sleep)
    out = io.StringIO()
    code = None
    with contextlib.redirect_stdout(out):
        try:
            code = tm.main(argv + ["--out-dir", out_dir, "--run-id", "t-mover"], bus=bus, model_path=model)
        except SystemExit as e:
            code = e.code
    csvs = list(Path(out_dir).glob("*-orin.csv"))
    rows = list(csv.DictReader(open(csvs[0]))) if csvs else []
    header = json.loads(Path(out_dir, "t-mover-orin.json").read_text()) if csvs else {}
    if csvs:
        header["csv_path"] = str(csvs[0])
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
    (lo_rng, up_rng), vmax = tm.servo_ranges(direction_checked)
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
    code, lines, rows, header = run_main(["sweep_a", "--dry-run", "--direction-checked"], bus)
    assert code == 0 and header["settings"]["chip"]["mode"] == "joined", header["settings"]["chip"]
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
