"""
Target mover: swing the two servos back and forth (based on servo_demo.py)
--------------------------------------------------------------------------
Hardware : Jetson Orin Nano, PCA9685 #1 (I2C bus 7, 0x40), shared with the laser servos (owner table
           in hw/limits.py). Servo 1 (lower) = ch12, servo 2 (upper) = ch13 (wiring of 2026-12-11 03:26).
           Until 2026-12-10 this ran on a Raspberry Pi + PCA9685 #2 (ch0 / ch1, ServoKit).
Run      : .venv/bin/python mover/target_mover.py                               (sweep_first, first run)
           .venv/bin/python mover/target_mover.py --align                       (measure the horns -> mover/calib.json)
           .venv/bin/python mover/target_mover.py full_10s --direction-checked  (needs mover/calib.json)
           .venv/bin/python mover/target_mover.py --release                     (stop holding the pose)
           .venv/bin/python mover/target_mover.py sweep_first --dry-run         (fake PCA9685, no hardware)
           .venv/bin/python mover/target_mover.py rand_sweep --seed 201 --direction-checked   (random, seeded)
Stop     : Ctrl-C -> goes back slowly to the start pose and holds it (Ctrl-C again: holds where it is)
           Emergency stop = J7 (servo power)

Align (--align): the horns are not where the design assumed (2026-12-11 18:18: at servo 153 the lower stick
already hit the floor, the design puts the floor at 180). The student jogs one servo at a time with the keys
to reference poses (ALIGN_REFS) and presses Enter at each; the pulse at each pose goes to mover/calib.json.
angle_to_us() then uses that measured line, so pattern and limit angles are the real joint angles. Jogging
is capped by MOVER_PULSE_US and MOVER_ALIGN_* (hw/limits.py) only, because the joint limits need the offset.
The servos have no angle read-out, so the first pulse needs a known start: a pulse still held from an earlier
run, or --start-deg (the first pulse jumps there).

Each servo follows  angle = center + amplitude * cos(2*pi*t / period).
Patterns are in servo angles: lower = q1, upper = q2 + 180 (docs/design/16_target_mover_code.md).
Limits come from hw/limits.py only (AGENTS.md 3-2, 8). Servo angle -> pulse is angle_to_us() below,
the only place (MOVER_PULSE_US over 0..180 deg, as ServoKit did; the MG90S map is measured in stage 2).

Without --direction-checked the run uses the first-run limits (servo 80~100, 30 deg/s).
That range is symmetric around 90, so it stays safe even if a servo turns the other way.
The full limits are only safe once the turning direction and the horn position are checked.

One command for both servos every 20 ms, on one schedule from the first command to the last (move to
the start pose, 2 s hold, pattern, way back after Ctrl-C), so the whole log is a 50 Hz log:
    python3 tools/check_log.py logs/runs/<run id>-orin.csv --rate 50
The log is for evaluation only (AGENTS.md 8: the tracking code does not read it). Its t is seconds
after t0_monotonic_s (in the summary), the Jetson's monotonic clock, the same clock as the camera log.

After the run the servos keep holding the start pose: without a pulse the arm falls over (assumption,
docs/design/16 section 7). The next run picks that pulse up and glides from there instead of jumping.
While the mover holds, tools/servo_first_drive.py refuses to start: --release turns ch12 / ch13 off
(and puts the chip to sleep if nothing else is pulsing).
"""

import argparse
import json
import math
import os
import random
import select
import signal
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))   # repository root, for hw / src
from hw import limits as L                                          # noqa: E402
from mover import kinematics as K                                   # noqa: E402
from src import pca9685 as P                                        # noqa: E402
from src.logger import RunLogger                                    # noqa: E402

# ---------------- Settings ----------------
LOWER = L.MOVER_LOWER_CH  # servo 1 (lower) channel, ch12
UPPER = L.MOVER_UPPER_CH  # servo 2 (upper) channel, ch13

# Pulse range for 0~180 degrees (MG90S 500~2500 us, hw/limits.py).
MIN_PULSE, MAX_PULSE = (int(p) for p in L.MOVER_PULSE_US)
DESIGN_US_PER_DEG = (MAX_PULSE - MIN_PULSE) / 180.0

# Servo angle = joint angle + offset (lower = q1, upper = q2 + 180; docs/design/04 section 3).
LOWER_OFFSET = 0.0
UPPER_OFFSET = 180.0

# Measured pulse map (written by --align). Without it the design map above is used.
CALIB_PATH = Path(__file__).resolve().parent / "calib.json"
# Reference poses for --align, in order: (joint, joint angle, what the student sees). q1 = stick 1 from
# horizontal (180 = lying left), q2 = stick 2 relative to stick 1 (0 = in line, -90 = right angle).
ALIGN_REFS = (
    ("lower", 180.0, "stick 1 lies LEFT, horizontal (if it touches the floor first: just touching)"),
    ("lower", 90.0, "stick 1 stands VERTICAL"),
    ("upper", 0.0, "stick 2 is IN LINE with stick 1 (straight arm)"),
    ("upper", -90.0, "stick 2 is at a RIGHT ANGLE to stick 1, pointing to the right"),
)
ALIGN_KEYS = {"a": 1.0, "A": 5.0, "d": -1.0, "D": -5.0}
# scan: starts and ends here (servo angles: stick 1 vertical, stick 2 at a right angle)
SCAN_HOME = (90.0 + LOWER_OFFSET, -90.0 + UPPER_OFFSET)
SCAN_CHECK_STEP_DEG = 0.5                       # pose spacing when a move is checked against the floor

# name: (lower center, amplitude, period s,  upper center, amplitude, period s,  repeats), servo degrees.
# Every pattern but sweep_first fills part of pattern_ranges(): the camera-visible box cut to the joint
# limits, q1 80..140 / q2 -105..-20 = servo 80..140 / 75..160 (2026-12-11 19:50, option A).
PATTERNS = {
    "sweep_first": (90.0, 8, 6,    90.0, 8, 4,     5),   # first run: both stay in 82~98
    "sweep_a":     (110.0, 20, 6,  117.5, 20, 4,   5),
    "sweep_a_x2":  (110.0, 20, 3,  117.5, 20, 2,   10),
    "wide":        (110.0, 28, 12, 117.5, 40.5, 8, 3),   # the whole pattern box
    "wide_x2":     (110.0, 28, 6,  117.5, 40.5, 4, 5),
    "wide_l20":    (110.0, 28, 20, 117.5, 40.5, 4, 3),   # wide_x2 with the lower joint 8.8 deg/s at most
                                                         # (the new lower servo shakes when it moves fast)
    "wide_l20_u110": (110.0, 28, 20, 134.0, 24, 4, 3),   # wide_l20 with the upper joint 110..158 (was 77..158):
                                                         # at upper 77 the ball aims below the laser work area
                                                         # (16 % of play frames, 2026-12-14 12:58 / 13:07)
    "full_10s":    (110.0, 28, 10, 117.5, 40.5, 2.5, 1),  # whole pattern box in 10 s: lower once, upper 4x
}

# Hold-and-sweep patterns (2026-12-14, student's choice, clock read 13:51): the lower joint stops at each
# station while the upper joint alone sweeps fast (cos, starting and ending at centre + amplitude), then the
# lower joint alone moves at a constant speed to the next station, the upper holding centre + amplitude (the
# new lower servo shakes the ball above ~10 deg/s, 2026-12-14 05:55). Stations are visited there and back
# (138 -> 110 -> 82 -> 110 -> 138), so every cycle closes at the start pose (first station, upper high).
# name: (stations, upper centre, amplitude, period s, sweeps per stop, lower move speed deg/s, repeats),
# servo degrees. Upper 110..158 as wide_l20_u110 (inside the laser work area); 1.5 s = 100.5 deg/s at most.
HOLD_SWEEPS = {
    "hold_sweep": ((138.0, 110.0, 82.0), 134.0, 24, 1.5, 2, 8.0, 3),   # 26 s a cycle, play 78 s
}

# Random sweeps (2026-12-14, student's choice "task 최대", plan approved, clock read 15:08): a seed draws the
# whole play, so a seed is a fixed trajectory (AGENTS.md 8) and the seeds of training, validation and test
# never overlap (RAND_SWEEP_SEEDS). Both joints move at once, unlike hold_sweep:
#   upper: half-cosine moves between random points of upper_deg (at least upper_min_travel_deg apart), each
#          with a random peak speed in upper_speed_deg_s, made longer if its peak acceleration would pass
#          upper_acc_max_deg_s2; before a move, with probability upper_pause_p, a still pause in upper_pause_s.
#          Velocity is 0 at every joint of two moves, so a reversal never jumps the speed.
#   lower: holds lower_hold_s, then moves at a constant random speed in lower_speed_deg_s (at most 8 deg/s:
#          the new lower servo shakes the ball above ~10 deg/s, 2026-12-14 05:55) to a random point of
#          lower_deg at least lower_min_travel_deg away, and again.
# Both run until play_s has passed and their current move or pause has ended; then the upper goes back to
# the start at return_upper_speed_deg_s, then the lower at its top speed, so a play ends at the start pose.
# The box is hold_sweep's (lower stations 82..138, upper 110..158): 0 % of the ball outside the laser work
# area there (2026-12-14 13:56). Agent's assumptions, to be watched in the mover-only check: upper_acc_max
# 800 deg/s^2 = 1.9 x hold_sweep's 421 (the laser then needs about 0.28 x 800 = 224 deg/s^2, ramp limit 800),
# moves of 20 deg or more at 70..110 deg/s: 18 % of the upper ticks at 80 deg/s or more (hold_sweep 19.7 %).
RAND_SWEEPS = {
    "rand_sweep": {
        "lower_deg": (82.0, 138.0), "upper_deg": (110.0, 158.0), "start_deg": (138.0, 158.0),
        "upper_speed_deg_s": (70.0, 110.0), "upper_acc_max_deg_s2": 800.0, "upper_min_travel_deg": 20.0,
        "upper_pause_p": 0.15, "upper_pause_s": (0.1, 0.5),
        "lower_hold_s": (1.0, 4.0), "lower_speed_deg_s": (4.0, 8.0), "lower_min_travel_deg": 10.0,
        "return_upper_speed_deg_s": 60.0, "play_s": 120.0,
    },
}
RAND_SWEEP_SEEDS = {"train": tuple(range(1, 17)), "val": (101, 102, 103), "test": (201, 202, 203)}

DT = 0.02                                       # 50 Hz, same as the PCA9685 output
SLOW_SPEED = L.MOVER_FIRST_RUN_MAX_SPEED_DEG_S  # deg/s when moving to / back to the start pose
JUMP_SETTLE_S = 1.0                             # hold after the first (jumping) command
HOLD_BEFORE_PLAY_S = 2.0                        # hold at the start pose before the pattern
EXTRA_FIELDS = ("phase", "lower_deg", "upper_deg", "lower_us", "upper_us", "clipped")
# ------------------------------------------

drv = None                 # PCA9685Servos on ch12 / ch13, created in main() so importing this file touches no hardware
log = None                 # RunLogger (tests: anything with .log(row)); one row per command
run_ranges = None          # (lower range, upper range) in servo angles for this run
clipped = 0                # number of commands cut by the limits in this run
pose = [None, None]        # last commanded (lower, upper) servo angles; None = no pulse yet
ticks = 0                  # commands sent in this run
next_tick = None           # monotonic time of the next 20 ms mark
t0 = None                  # monotonic time that the log's t counts from
calib = None               # per-joint pulse map from make_calib(); None = the design map


def _offset(joint):
    return LOWER_OFFSET if joint == "lower" else UPPER_OFFSET


def angle_to_us(angle, joint=None):
    """Servo angle -> pulse width (us). The only mover angle -> pulse conversion.

    Without a calibration (or without a joint): the design map, 0~180 deg = MIN_PULSE~MAX_PULSE.
    With one: the line measured through that joint's reference poses (mover/calib.json)."""
    if calib is None or joint is None:
        return MIN_PULSE + angle * DESIGN_US_PER_DEG
    c = calib[joint]
    return c["us_ref"] + c["us_per_deg"] * (angle - _offset(joint) - c["q_ref"])


def us_to_angle(us, joint=None):
    """Inverse of angle_to_us (to pick up the pulse a previous run left)."""
    if calib is None or joint is None:
        return (us - MIN_PULSE) / DESIGN_US_PER_DEG
    c = calib[joint]
    return c["q_ref"] + (us - c["us_ref"]) / c["us_per_deg"] + _offset(joint)


def make_calib(data):
    """Check the reference points of mover/calib.json; return the per-joint map or raise ValueError.

    One point per joint: the design slope through it (offset only). Two: the measured line."""
    lo_us, hi_us = L.MOVER_PULSE_US
    out = {}
    for joint in ("lower", "upper"):
        pts = ((data or {}).get(joint) or {}).get("points") or []
        if not 1 <= len(pts) <= 2:
            raise ValueError(f"{joint}: needs 1 or 2 reference points, has {len(pts)}")
        pts = [(float(p["q_deg"]), float(p["us"])) for p in pts]
        for q, us in pts:
            if not (math.isfinite(q) and math.isfinite(us) and lo_us <= us <= hi_us):
                raise ValueError(f"{joint}: point q {q:g} deg / {us:g} us is outside {lo_us:g}~{hi_us:g} us")
        (q_a, us_a), k = pts[0], DESIGN_US_PER_DEG
        if len(pts) == 2:
            q_b, us_b = pts[1]
            if abs(q_b - q_a) < 30.0:
                raise ValueError(f"{joint}: reference angles {q_a:g} and {q_b:g} are less than 30 deg apart")
            k = (us_b - us_a) / (q_b - q_a)
            if not 0.5 <= abs(k) / DESIGN_US_PER_DEG <= 2.0:
                raise ValueError(f"{joint}: {k:.2f} us/deg is far from the design {DESIGN_US_PER_DEG:.2f} "
                                 "(wrong reference pose?)")
        out[joint] = {"q_ref": q_a, "us_ref": us_a, "us_per_deg": k, "points": len(pts)}
    return out


def load_calib(path):
    """mover/calib.json -> make_calib() result; None if the file does not exist."""
    path = Path(path)
    if not path.exists():
        return None
    return make_calib(json.loads(path.read_text()))


def pulse_problems(ranges):
    """Range ends whose pulse (with the current map) falls outside MOVER_PULSE_US."""
    lo_us, hi_us = L.MOVER_PULSE_US
    problems = []
    for joint, rng in zip(("lower", "upper"), ranges):
        us = sorted(angle_to_us(a, joint) for a in rng)
        if us[0] < lo_us - 1e-6 or us[1] > hi_us + 1e-6:
            problems.append(f"{joint} {rng[0]:g}~{rng[1]:g} deg needs {us[0]:.0f}~{us[1]:.0f} us, outside "
                            f"{lo_us:g}~{hi_us:g} us: re-seat that horn by a tooth and align again")
    return problems


def servo_ranges(direction_checked):
    """Servo-angle ranges and speed limit for a run, from hw/limits.py."""
    if direction_checked:
        q1, q2, vmax = L.MOVER_Q1_DEG, L.MOVER_Q2_DEG, L.MOVER_MAX_SPEED_DEG_S
    else:
        q1, q2, vmax = L.MOVER_Q1_FIRST_RUN_DEG, L.MOVER_Q2_FIRST_RUN_DEG, L.MOVER_FIRST_RUN_MAX_SPEED_DEG_S
    lower = (q1[0] + LOWER_OFFSET, q1[1] + LOWER_OFFSET)
    upper = (q2[0] + UPPER_OFFSET, q2[1] + UPPER_OFFSET)
    return (lower, upper), vmax


def pattern_ranges(direction_checked):
    """Servo-angle box a pattern must fit: the run's joint limits cut to the camera-visible box
    (hw/limits.py MOVER_VISIBLE_*). The clamp in set_angles stays servo_ranges()."""
    (lower, upper), vmax = servo_ranges(direction_checked)
    v1, v2 = L.MOVER_VISIBLE_Q1_DEG, L.MOVER_VISIBLE_Q2_DEG
    vis = ((v1[0] + LOWER_OFFSET, v1[1] + LOWER_OFFSET), (v2[0] + UPPER_OFFSET, v2[1] + UPPER_OFFSET))
    box = tuple((max(r[0], v[0]), min(r[1], v[1])) for r, v in zip((lower, upper), vis))
    if any(lo > hi for lo, hi in box):
        raise ValueError(f"the visible box {vis} and the limits {(lower, upper)} do not overlap")
    return box, vmax


def check_pattern(pattern, direction_checked):
    """Return a list of problems; empty means the pattern fits the pattern box of this run."""
    lc, la, lt, uc, ua, ut, repeats = pattern
    (lower, upper), vmax = pattern_ranges(direction_checked)
    margin = L.MOVER_PATTERN_MARGIN_DEG
    problems = []
    for label, c, a, t, rng in (("lower", lc, la, lt, lower), ("upper", uc, ua, ut, upper)):
        if c - a < rng[0] + margin or c + a > rng[1] - margin:
            problems.append(f"{label} {c - a:g}~{c + a:g} is not {margin:g} deg inside {rng[0]:g}~{rng[1]:g}")
        speed = a * 2 * math.pi / t
        if speed > vmax:
            problems.append(f"{label} peak speed {speed:.1f} deg/s is above {vmax:g} deg/s")
        if abs(t / DT - round(t / DT)) > 1e-9:
            problems.append(f"{label} period {t:g} s is not a whole number of {DT * 1000:g} ms ticks")
    if repeats < 1:
        problems.append("repeats must be at least 1")
    return problems


def hold_sweep_ticks(pattern):
    """Commands (lower, upper) of a hold-sweep pattern (HOLD_SWEEPS), one per 20 ms tick, from the start
    pose (first station, upper at centre + amplitude) back to it."""
    stations, uc, ua, ut, sweeps, speed, repeats = pattern
    n_u = round(ut / DT)
    route = list(stations) + list(stations[-2:0:-1])     # there and back, the ends once
    out = [(stations[0], uc + ua)]
    for _ in range(repeats):
        for i, s in enumerate(route):
            for k in range(1, n_u * sweeps + 1):          # upper alone; ends at uc + ua again
                out.append((s, uc + ua * math.cos(2 * math.pi * (k % n_u) / n_u)))
            nxt = route[(i + 1) % len(route)]
            m = round(abs(nxt - s) / (speed * DT))
            for k in range(1, m + 1):                     # lower alone, constant speed
                out.append((s + (nxt - s) * k / m, uc + ua))
    return out


def check_hold_sweep(pattern, direction_checked):
    """Return a list of problems; empty means the hold-sweep pattern fits the pattern box of this run and
    no tick moves a joint faster than the run's speed limit."""
    stations, uc, ua, ut, sweeps, speed, repeats = pattern
    problems = []
    if not stations:
        problems.append("no station")
    if abs(ut / DT - round(ut / DT)) > 1e-9 or round(ut / DT) < 2:
        problems.append(f"upper period {ut:g} s is not a whole number (>= 2) of {DT * 1000:g} ms ticks")
    if sweeps < 1 or repeats < 1 or speed <= 0:
        problems.append("sweeps and repeats must be at least 1 and the move speed above 0")
    if problems:
        return problems
    (lower, upper), vmax = pattern_ranges(direction_checked)
    margin = L.MOVER_PATTERN_MARGIN_DEG
    cmds = hold_sweep_ticks(pattern)
    for label, j, rng in (("lower", 0, lower), ("upper", 1, upper)):
        vals = [c[j] for c in cmds]
        if min(vals) < rng[0] + margin or max(vals) > rng[1] - margin:
            problems.append(f"{label} {min(vals):g}~{max(vals):g} is not {margin:g} deg inside {rng[0]:g}~{rng[1]:g}")
        top = max(abs(b - a) for a, b in zip(vals, vals[1:])) / DT
        if top > vmax + 1e-9:
            problems.append(f"{label} peak speed {top:.1f} deg/s is above {vmax:g} deg/s")
    return problems


def seed_split(seed):
    """'train', 'val' or 'test' for a seed of RAND_SWEEP_SEEDS, None for any other seed."""
    return next((k for k, v in RAND_SWEEP_SEEDS.items() if seed in v), None)


def _half_cos(a, b, speed, acc_max):
    """Ticks after a of a half-cosine move a -> b: peak speed at most `speed`, peak acceleration at most acc_max."""
    d = abs(b - a)
    t = max(math.pi * d / (2 * speed), math.sqrt(math.pi ** 2 * d / (2 * acc_max)))
    n = max(2, math.ceil(t / DT - 1e-9))
    return [a + (b - a) * (1 - math.cos(math.pi * k / n)) / 2 for k in range(1, n + 1)]


def _line(a, b, speed):
    """Ticks after a of a constant-speed move a -> b at `speed` at most (whole ticks)."""
    n = max(1, math.ceil(abs(b - a) / (speed * DT) - 1e-9))
    return [a + (b - a) * k / n for k in range(1, n + 1)]


def _pick(rng, now, lo, hi, min_travel):
    """A random point of lo..hi at least min_travel from now (always exists while hi - lo >= 2 min_travel)."""
    for _ in range(1000):
        b = rng.uniform(lo, hi)
        if abs(b - now) >= min_travel:
            return b
    raise ValueError(f"no point of {lo:g}..{hi:g} is {min_travel:g} deg away from {now:g}")


def rand_sweep_ticks(spec, seed):
    """Commands (lower, upper) of a random-sweep pattern (RAND_SWEEPS) for one seed, one per 20 ms tick, from
    the start pose back to it. Same seed, same list (random.Random: the same on every machine)."""
    rng = random.Random(seed)
    lo0, up0 = spec["start_deg"]
    n_play = round(spec["play_s"] / DT)
    up = []
    u = up0
    while len(up) < n_play:
        if rng.random() < spec["upper_pause_p"]:
            up += [u] * max(1, round(rng.uniform(*spec["upper_pause_s"]) / DT))
        b = _pick(rng, u, *spec["upper_deg"], spec["upper_min_travel_deg"])
        up += _half_cos(u, b, rng.uniform(*spec["upper_speed_deg_s"]), spec["upper_acc_max_deg_s2"])
        u = b
    lo = []
    x = lo0
    while len(lo) < len(up):
        lo += [x] * max(1, round(rng.uniform(*spec["lower_hold_s"]) / DT))
        if len(lo) >= len(up):
            break
        b = _pick(rng, x, *spec["lower_deg"], spec["lower_min_travel_deg"])
        lo += _line(x, b, rng.uniform(*spec["lower_speed_deg_s"]))
        x = b
    n = max(len(up), len(lo))                         # both are still at the end: pad the shorter one
    up += [up[-1]] * (n - len(up))
    lo += [lo[-1]] * (n - len(lo))
    back_u = _half_cos(up[-1], up0, spec["return_upper_speed_deg_s"], spec["upper_acc_max_deg_s2"]) if up[-1] != up0 else []
    lo += [lo[-1]] * len(back_u)
    up += back_u
    back_l = _line(lo[-1], lo0, spec["lower_speed_deg_s"][1]) if lo[-1] != lo0 else []
    up += [up0] * len(back_l)
    lo += back_l
    return [(lo0, up0)] + list(zip(lo, up))


def command_problems(cmds, box, speed_caps, acc_cap_upper):
    """Problems of a command list (lower, upper) at DT: a joint outside its box by less than the pattern
    margin, a tick faster than its joint's cap, an upper acceleration above acc_cap_upper, or a pose whose
    ball (mover/kinematics.py) leaves MOVER_BALL_AREA_MM or comes closer than MOVER_BALL_MIN_R_MM to the
    shoulder. Empty = fine."""
    margin = L.MOVER_PATTERN_MARGIN_DEG
    problems = []
    for label, j, rng, cap in (("lower", 0, box[0], speed_caps[0]), ("upper", 1, box[1], speed_caps[1])):
        vals = [c[j] for c in cmds]
        if min(vals) < rng[0] + margin or max(vals) > rng[1] - margin:
            problems.append(f"{label} {min(vals):g}~{max(vals):g} is not {margin:g} deg inside {rng[0]:g}~{rng[1]:g}")
        top = max(abs(b - a) for a, b in zip(vals, vals[1:])) / DT
        if top > cap + 1e-6:
            problems.append(f"{label} peak speed {top:.1f} deg/s is above {cap:g} deg/s")
    u = [c[1] for c in cmds]
    acc = max((abs(u[k + 1] - 2 * u[k] + u[k - 1]) for k in range(1, len(u) - 1)), default=0.0) / DT ** 2
    if acc > acc_cap_upper * 1.001:
        problems.append(f"upper peak acceleration {acc:.0f} deg/s^2 is above {acc_cap_upper:g} deg/s^2")
    (h0, h1), (z0, z1) = L.MOVER_BALL_AREA_MM
    bad = 0
    for a, b in cmds:
        q1, q2 = a - LOWER_OFFSET, b - UPPER_OFFSET
        h, z = K.ball_mm(q1, q2)
        bad += not (h0 <= h <= h1 and z0 <= z <= z1 and K.shoulder_distance_mm(q1, q2) >= L.MOVER_BALL_MIN_R_MM)
    if bad:
        problems.append(f"{bad} poses put the ball outside MOVER_BALL_AREA_MM or near the shoulder")
    return problems


def check_rand_sweep(spec, seed, direction_checked):
    """Return a list of problems; empty means this seed's random sweep fits the pattern box of this run, keeps
    the spec's speed and acceleration caps (and the run's speed limit) on every tick, and keeps the ball safe."""
    if seed is None:
        return ["a random sweep needs --seed"]
    (lower, upper), vmax = pattern_ranges(direction_checked)
    problems = []
    for label, cap in (("upper", spec["upper_speed_deg_s"][1]), ("lower", spec["lower_speed_deg_s"][1]),
                       ("return", spec["return_upper_speed_deg_s"])):
        if cap > vmax:
            problems.append(f"{label} speed cap {cap:g} deg/s is above the run's limit {vmax:g} deg/s")
    for label, (a, b), rng in (("lower", spec["lower_deg"], lower), ("upper", spec["upper_deg"], upper)):
        if a < rng[0] + L.MOVER_PATTERN_MARGIN_DEG or b > rng[1] - L.MOVER_PATTERN_MARGIN_DEG:
            problems.append(f"{label} {a:g}~{b:g} is not {L.MOVER_PATTERN_MARGIN_DEG:g} deg inside {rng[0]:g}~{rng[1]:g}")
    if problems:
        return problems
    try:
        cmds = rand_sweep_ticks(spec, seed)
    except ValueError as e:
        return [str(e)]
    caps = (min(vmax, spec["lower_speed_deg_s"][1]),
            min(vmax, max(spec["upper_speed_deg_s"][1], spec["return_upper_speed_deg_s"])))
    return command_problems(cmds, (lower, upper), caps, spec["upper_acc_max_deg_s2"])


def reset_run():
    """Fresh counters and schedule for a run (main() and the tests)."""
    global clipped, ticks, next_tick, t0, pose
    clipped, ticks, next_tick, pose = 0, 0, None, [None, None]
    t0 = time.monotonic()


def wait_tick():
    """Wait for the next 20 ms mark (absolute time, so delays don't add up)."""
    global next_tick
    now = time.monotonic()
    if next_tick is None:
        next_tick = now
    time.sleep(max(0.0, next_tick - now))
    next_tick += DT


def set_angles(lower, upper, ranges=None, phase="play"):
    """Send one command on the next 20 ms mark, cut to the limits. A cut is counted and reported (AGENTS.md 8)."""
    global clipped, ticks
    lo_rng, up_rng = ranges or run_ranges
    lo, cut_l = L.clamp(lower, *lo_rng, name="lower")
    up, cut_u = L.clamp(upper, *up_rng, name="upper")
    if cut_l or cut_u:
        clipped += 1
        if clipped == 1:
            print(f"WARNING: command ({lower:.1f}, {upper:.1f}) cut to ({lo:.1f}, {up:.1f}); "
                  "the count is printed at the end")
    wait_tick()
    r_l = drv.set_pulse_us(LOWER, angle_to_us(lo, "lower"))   # the driver clips into MOVER_PULSE_US again
    r_u = drv.set_pulse_us(UPPER, angle_to_us(up, "upper"))
    pose[0], pose[1] = lo, up
    ticks += 1
    if log is not None:
        log.log({"t": round(time.monotonic() - t0, 4), "tick": ticks, "laser_on": 0, "phase": phase,
                 "lower_deg": round(lo, 4), "upper_deg": round(up, 4),
                 "lower_us": round(r_l["applied_us"], 2), "upper_us": round(r_u["applied_us"], 2),
                 "clipped": int(cut_l or cut_u or r_l["clipped"] or r_u["clipped"])})


def hold(lower, upper, seconds, phase="hold", ranges=None):
    """Keep sending the same pose for `seconds` (the log stays a 50 Hz log)."""
    full = ranges or servo_ranges(direction_checked=True)[0]
    for _ in range(round(seconds / DT)):
        set_angles(lower, upper, full, phase)


def glide_to(lower, upper, phase="glide", ranges=None):
    """Move slowly from the current angles, so the servos don't jump."""
    cur_l, cur_u = pose
    if cur_l is None or cur_u is None:      # no pulse yet (just powered on): this first command jumps
        set_angles(lower, upper, phase="jump")
        hold(lower, upper, JUMP_SETTLE_S, phase="jump")
        return
    # Glide inside the full limits (or `ranges`) widened to where the arm is now: the servos may still
    # hold a pose from an earlier run (or from --align) outside this run's range, and cutting to the
    # range would jump at full speed. The path runs from the held pose to the target, so it stays in that box.
    f_l, f_u = ranges or servo_ranges(direction_checked=True)[0]
    box = ((min(f_l[0], cur_l), max(f_l[1], cur_l)), (min(f_u[0], cur_u), max(f_u[1], cur_u)))
    steps = max(1, math.ceil(max(abs(lower - cur_l), abs(upper - cur_u)) / (SLOW_SPEED * DT)))
    for i in range(1, steps + 1):
        set_angles(cur_l + (lower - cur_l) * i / steps, cur_u + (upper - cur_u) * i / steps, box, phase)


def play(pattern):
    """Play the pattern from t = 0. Ends at the start pose."""
    lc, la, lt, uc, ua, ut, repeats = pattern
    n_l, n_u = round(lt / DT), round(ut / DT)          # period in 20 ms ticks
    total = math.lcm(n_l, n_u) * repeats               # the pattern closes every lcm
    for k in range(total + 1):
        set_angles(lc + la * math.cos(2 * math.pi * (k % n_l) / n_l),
                   uc + ua * math.cos(2 * math.pi * (k % n_u) / n_u))


def play_commands(commands):
    """Play a precomputed command list (hold_sweep_ticks), one command per 20 ms tick."""
    for lo, up in commands:
        set_angles(lo, up)


def scan_ranges():
    """Servo-angle box of the scan (hw/limits.py MOVER_SCAN_*)."""
    q1, q2 = L.MOVER_SCAN_Q1_DEG, L.MOVER_SCAN_Q2_DEG
    return ((q1[0] + LOWER_OFFSET, q1[1] + LOWER_OFFSET), (q2[0] + UPPER_OFFSET, q2[1] + UPPER_OFFSET))


def scan_pose_ok(lower, upper):
    """Ball above the floor margin and clear of the shoulder (mover/kinematics.py)."""
    q1, q2 = lower - LOWER_OFFSET, upper - UPPER_OFFSET
    return (K.ball_mm(q1, q2)[1] >= L.MOVER_SCAN_MIN_BALL_Z_MM
            and K.shoulder_distance_mm(q1, q2) >= L.MOVER_BALL_MIN_R_MM)


def _grid(lo, hi, step):
    values = [lo + i * step for i in range(int((hi - lo) // step) + 1)]
    return values + [hi] if hi - values[-1] > 1e-9 else values


def scan_points():
    """Grid points (servo angles) in snake order: lower steps, upper sweeps back and forth.
    Points whose ball would come too low or too close to the shoulder are left out."""
    (l0, l1), (u0, u1) = scan_ranges()
    ups = _grid(u0, u1, L.MOVER_SCAN_STEP_DEG)
    return [(a, b) for i, a in enumerate(_grid(l0, l1, L.MOVER_SCAN_STEP_DEG))
            for b in (ups if i % 2 == 0 else ups[::-1]) if scan_pose_ok(a, b)]


def _leg_ok(a, b):
    n = max(1, math.ceil(max(abs(b[0] - a[0]), abs(b[1] - a[1])) / SCAN_CHECK_STEP_DEG))
    return all(scan_pose_ok(a[0] + (b[0] - a[0]) * i / n, a[1] + (b[1] - a[1]) * i / n) for i in range(n + 1))


def scan_route(a, b):
    """Waypoints from a to b (b last) on which every pose passes scan_pose_ok: straight, one joint
    first, the other first, or through SCAN_HOME. ValueError if none does."""
    for via in ([], [(a[0], b[1])], [(b[0], a[1])], [SCAN_HOME]):
        legs = [tuple(a)] + via + [tuple(b)]
        if all(_leg_ok(p, q) for p, q in zip(legs, legs[1:])):
            return via + [tuple(b)]
    raise ValueError(f"no route from {a} to {b} keeps the ball off the floor and the shoulder")


def scan_ticks(points, start=SCAN_HOME):
    """Commands the scan sends from `start` through every point and back (for the duration)."""
    n, cur = 0, start
    for p in list(points) + [SCAN_HOME]:
        for wp in scan_route(cur, p):
            n += max(1, math.ceil(max(abs(wp[0] - cur[0]), abs(wp[1] - cur[1])) / (SLOW_SPEED * DT)))
            cur = wp
        n += round(L.MOVER_SCAN_HOLD_S / DT) if p != SCAN_HOME else 0
    return n


def go_safely(target, ranges, phase):
    """Glide to target along scan_route() from the current pose."""
    for wp in scan_route(tuple(pose), target):
        glide_to(*wp, phase=phase, ranges=ranges)


def play_scan(points, ranges):
    """Visit every grid point, hold MOVER_SCAN_HOLD_S there (phase scan_hold), then back to SCAN_HOME."""
    column = None
    for a, b in points:
        if a != column:
            column = a
            print(f"  scan: lower {a:g} deg")
        go_safely((a, b), ranges, "scan_move")
        hold(a, b, L.MOVER_SCAN_HOLD_S, phase="scan_hold", ranges=ranges)
    go_safely(SCAN_HOME, ranges, "scan_move")


class TerminalKeys:
    """Single key presses from the terminal without Enter (cbreak; Ctrl-C still works). Call = keys so far."""

    def __enter__(self):
        import termios
        import tty
        self.fd = sys.stdin.fileno()
        self.saved = termios.tcgetattr(self.fd)
        tty.setcbreak(self.fd)
        return self

    def __call__(self):
        out = ""
        while select.select([self.fd], [], [], 0)[0]:
            ch = os.read(self.fd, 1).decode(errors="ignore")
            if not ch:
                break
            out += ch
        return out

    def __exit__(self, *exc):
        import termios
        termios.tcsetattr(self.fd, termios.TCSADRAIN, self.saved)


def align(keys, refs=ALIGN_REFS):
    """Jog one servo at a time to each reference pose; Enter records the pulse there.

    keys() returns the keys pressed since the last call. Servo angles here are the design map's
    (calib is None). Returns (points per joint, exit reason)."""
    raw = ((0.0, 180.0), (0.0, 180.0))                 # = MOVER_PULSE_US with the design map
    step = L.MOVER_ALIGN_SPEED_DEG_S * DT
    ahead = L.MOVER_ALIGN_MAX_AHEAD_DEG
    points = {"lower": [], "upper": []}
    target = list(pose)
    for n, (joint, q_ref, text) in enumerate(refs, 1):
        j = 0 if joint == "lower" else 1
        target = list(pose)                            # the other servo holds where it is
        print(f"[{n}/{len(refs)}] move the {joint} servo until: {text}")
        print("      a / d = +1 / -1 deg, A / D = +5 / -5 deg, space = stop, Enter = record, s = skip, q = quit")
        moving = False
        while True:
            done = None
            for ch in keys():
                if ch in ALIGN_KEYS:
                    target[j] += ALIGN_KEYS[ch]
                elif ch == " ":
                    target[j] = pose[j]
                elif ch in "\r\n":
                    target[j], done = pose[j], "record"
                elif ch == "s":
                    target[j], done = pose[j], "skip"
                elif ch == "q":
                    return points, "quit"
                lo = max(raw[j][0], pose[j] - ahead)       # the target never runs far ahead (key repeat)
                hi = min(raw[j][1], pose[j] + ahead)
                target[j] = min(max(target[j], lo), hi)
            new = list(pose)
            new[j] = pose[j] + max(-step, min(step, target[j] - pose[j]))
            set_angles(new[0], new[1], raw, phase="align")
            now_moving = abs(target[j] - pose[j]) > 1e-9
            if moving and not now_moving:
                print(f"      {joint} servo at {pose[j]:.1f} deg ({angle_to_us(pose[j]):.1f} us)")
            moving = now_moving
            if done == "record":
                us = angle_to_us(pose[j])
                points[joint].append({"q_deg": q_ref, "us": round(us, 2), "design_deg": round(pose[j], 2),
                                      "pose": text})
                print(f"      recorded: {joint} joint {q_ref:g} deg = {us:.1f} us (the design map said "
                      f"{angle_to_us(q_ref + _offset(joint)):.1f} us)")
                break
            if done == "skip":
                print(f"      skipped {joint} {q_ref:g} deg")
                break
    return points, "normal"


def calib_report(c):
    """Lines that say how far each horn is from the design (for the screen and the log)."""
    lines = []
    for joint, q_mid in (("lower", 90.0), ("upper", -90.0)):
        k = c[joint]["us_per_deg"]
        us = c[joint]["us_ref"] + k * (q_mid - c[joint]["q_ref"])
        lines.append(f"{joint}: joint {q_mid:g} deg = {us:.1f} us = design servo angle {us_to_angle(us):.1f} "
                     f"(design {q_mid + _offset(joint):g}); {k:.2f} us/deg (design {DESIGN_US_PER_DEG:.2f})"
                     + ("" if k > 0 else ", turns the other way than the design")
                     + ("" if c[joint]["points"] == 2 else ", slope assumed (1 point)"))
    return lines


def main_align(args, st, bus, keys):
    """--align: jog to the reference poses, write mover/calib.json. Returns the exit code."""
    global log, run_ranges
    run_ranges = ((0.0, 180.0), (0.0, 180.0))
    run_id = args.run_id or time.strftime("%Y-%m-%d-%H%M") + "-mover-align" + ("-dry" if args.dry_run else "")
    out_dir = args.out_dir or (tempfile.mkdtemp(prefix="mover-dryrun-") if args.dry_run else None)
    settings = {"dry_run": args.dry_run, "mode": "align", "refs": [list(r) for r in ALIGN_REFS],
                "jog_speed_deg_s": L.MOVER_ALIGN_SPEED_DEG_S, "max_ahead_deg": L.MOVER_ALIGN_MAX_AHEAD_DEG,
                "dt_s": DT, "channels": {"lower": LOWER, "upper": UPPER},
                "pulse_us_0_180": [MIN_PULSE, MAX_PULSE], "calib_path": str(args.calib),
                "chip": {k: st[k] for k in ("before", "after", "mode", "others_pulsing")},
                "adopted_us": {str(k): v for k, v in st["adopted"].items()}, "start_deg": args.start_deg}
    log = RunLogger(run_id, out_dir=out_dir, extra_fields=EXTRA_FIELDS, settings=settings)
    reset_run()
    if len(st["adopted"]) == 2:
        pose[0], pose[1] = us_to_angle(st["adopted"][LOWER]), us_to_angle(st["adopted"][UPPER])
        print(f"PCA9685: {st['mode']}, picked up the held pose ({pose[0]:.1f}, {pose[1]:.1f}) "
              f"= ({st['adopted'][LOWER]:.1f}, {st['adopted'][UPPER]:.1f}) us")
    summary, points = {}, {"lower": [], "upper": []}
    old = {s: signal.signal(s, _interrupt) for s in (signal.SIGTERM, signal.SIGHUP)}
    try:
        try:
            if pose[0] is None:                            # nothing held: first pulse jumps to --start-deg
                print(f"PCA9685: {st['mode']}, nothing held: first pulse at --start-deg {args.start_deg}")
                for _ in range(1 + round(JUMP_SETTLE_S / DT)):
                    set_angles(*args.start_deg, run_ranges, phase="jump")
            points, summary["exit"] = align(keys)
        except KeyboardInterrupt as e:
            summary["exit"] = f"stopped ({str(e) or 'Ctrl-C'})"
            print("Stopped: holding where it is, nothing saved")
    except Exception as e:
        summary["exit"] = f"exception {type(e).__name__}: {e}"
        print(f"FAIL  {type(e).__name__}: {e}. No new command: the servos hold the last pose (J7 = stop).")
    finally:
        for s, h in old.items():
            signal.signal(s, h)
        summary.update({"ticks": ticks, "clipped": clipped, "driver_clipped": drv.clipped,
                        "readback_mismatches": drv.readback_mismatches, "final_pose_deg": list(pose),
                        "t0_monotonic_s": t0, "points": points})
        saved = summary["exit"] == "normal"
        data = {"created": time.strftime("%Y-%m-%d %H:%M"), "run_id": run_id,
                "note": "q_deg = joint angle (lower q1 from horizontal, upper q2 relative to stick 1); "
                        "us = pulse sent at that pose; design_deg = design servo angle of that pulse",
                "lower": {"points": points["lower"]}, "upper": {"points": points["upper"]}}
        if saved:
            try:
                c = make_calib(data)
            except ValueError as e:
                saved, summary["calib_error"] = False, str(e)
                print(f"Not saved: {e}")
        if saved:
            Path(args.calib).write_text(json.dumps(data, indent=1) + "\n")
            summary["calib"] = c
            summary["calib_report"] = calib_report(c)
            print(f"Saved {args.calib}")
            for line in summary["calib_report"]:
                print("  " + line)
        summary["saved"] = saved
        log.close(summary)
        if hasattr(bus, "close"):
            bus.close()
    print(f"log: {log.csv_path}")
    print(f"ch{LOWER} / ch{UPPER} keep holding. To stop holding: .venv/bin/python mover/target_mover.py --release")
    return 0 if not summary["exit"].startswith("exception") else 1


def _interrupt(signum, frame):
    raise KeyboardInterrupt(f"signal {signum}")      # SIGTERM / SIGHUP: same way out as Ctrl-C


def main(argv=None, bus=None, model_path="/proc/device-tree/model", keys=None):
    global drv, log, run_ranges, calib
    p = argparse.ArgumentParser(description="Swing the two target mover servos (Jetson PCA9685 #1 ch12 / ch13).")
    p.add_argument("pattern", nargs="?", default="sweep_first", choices=list(PATTERNS) + list(HOLD_SWEEPS) + list(RAND_SWEEPS) + ["scan"],
                   help="a sweep pattern, or scan (grid over MOVER_SCAN_*, for the camera)")
    p.add_argument("--seed", type=int, default=None,
                   help="random sweeps only: the seed that draws the play (RAND_SWEEP_SEEDS: train / val / test)")
    p.add_argument("--direction-checked", action="store_true",
                   help="use the full limits; only after sweep_first showed both servos turn the expected way")
    p.add_argument("--release", action="store_true",
                   help="stop holding: ch12 / ch13 full OFF (the chip sleeps if nothing else is pulsing)")
    p.add_argument("--dry-run", action="store_true", help="fake PCA9685 registers, no hardware")
    p.add_argument("--run-id", default=None, help="log name (default: <date>-<HHMM>-mover-<pattern>)")
    p.add_argument("--out-dir", default=None, help="log folder (default logs/runs; dry run: a temp folder)")
    p.add_argument("--align", action="store_true",
                   help="jog each servo to the reference poses with the keys; writes --calib")
    p.add_argument("--start-deg", default=None,
                   help="--align when no pulse is held: LOWER,UPPER design servo angles for the first pulse")
    p.add_argument("--calib", default=str(CALIB_PATH), help=f"pulse map file (default {CALIB_PATH})")
    args = p.parse_args(argv)

    def refuse(lines):
        print(lines[0])
        for line in lines[1:]:
            print("  -", line)
        sys.exit(1)

    if not args.dry_run and not P.on_jetson(model_path):
        refuse(["Refusing to run: this is not a Jetson. The mover is on the Jetson's PCA9685 #1 ch12 / ch13 "
                "since 2026-12-11."])
    owners = {ch: L.PCA_CHANNEL_OWNER.get(ch) for ch in (LOWER, UPPER)}
    if set(owners.values()) != {"mover"}:
        refuse([f"Refusing to run: hw/limits.py PCA_CHANNEL_OWNER gives {owners}, not the mover."])
    calib = None
    is_scan = args.pattern == "scan"
    is_hold_sweep = args.pattern in HOLD_SWEEPS
    is_rand = args.pattern in RAND_SWEEPS
    pattern = None if is_scan else (HOLD_SWEEPS[args.pattern] if is_hold_sweep
                                     else RAND_SWEEPS[args.pattern] if is_rand else PATTERNS[args.pattern])
    if args.seed is not None and not is_rand:
        refuse([f"Refusing --seed with {args.pattern!r}: only random sweeps ({', '.join(RAND_SWEEPS)}) take a seed"])
    if args.align:
        if args.start_deg is not None:
            try:
                args.start_deg = [float(v) for v in args.start_deg.split(",")]
                assert len(args.start_deg) == 2 and all(0.0 <= v <= 180.0 for v in args.start_deg)
            except (ValueError, AssertionError):
                refuse([f"Refusing --start-deg {args.start_deg!r}: give LOWER,UPPER, each 0~180"])
        if keys is None and not sys.stdin.isatty():
            refuse(["Refusing --align: it reads single keys, run it in a terminal"])
    elif not args.release:
        try:
            calib = load_calib(args.calib)
        except (ValueError, KeyError, TypeError, json.JSONDecodeError) as e:
            refuse([f"Refusing to run: {args.calib} is not usable: {e}"])
        if is_scan:
            problems = [] if args.direction_checked else ["scan goes past the full limits: add --direction-checked"]
            try:
                scan_ticks(scan_points())
            except ValueError as e:
                problems.append(str(e))
        elif is_hold_sweep:
            problems = check_hold_sweep(pattern, args.direction_checked)
        elif is_rand:
            problems = check_rand_sweep(pattern, args.seed, args.direction_checked)
        else:
            problems = check_pattern(pattern, args.direction_checked)
        if args.direction_checked and calib is None:
            problems.append(f"the full limits need {args.calib} (the horns are not where the design assumed): "
                            "run --align first")
        problems += pulse_problems(scan_ranges() if is_scan else servo_ranges(args.direction_checked)[0])
        if problems:
            mode = "full" if args.direction_checked else "first-run (add --direction-checked after the direction check)"
            refuse([f"Refusing {args.pattern!r} with the {mode} limits:"] + problems)

    if bus is None:
        bus = P.FakeBus() if args.dry_run else P.open_bus(P.BUS)
    drv = P.PCA9685Servos(bus, P.ADDRESS, (LOWER, UPPER), L.MOVER_PULSE_US)
    if args.release:
        r = drv.close()
        kept = f" (kept awake: ch {r['others_pulsing']} still pulsing)" if r["others_pulsing"] else ""
        print(f"Released ch{LOWER} / ch{UPPER}: {r['released']}, chip asleep {r['asleep']}{kept}"
              + (f", errors {r['errors']}" if r["errors"] else ""))
        return 0 if r["released"] == [LOWER, UPPER] and not r["errors"] else 1
    try:
        st = drv.start(adopt=True)
    except (OSError, P.PCA9685Error) as e:
        refuse([f"Refusing to run: PCA9685 0x{P.ADDRESS:02X} on bus {P.BUS}: {e}"])
    if args.align:
        if len(st["adopted"]) != 2 and args.start_deg is None:
            refuse(["Refusing --align: no pulse is held on ch12 / ch13, so where the arm is now is unknown "
                    "(no pulse was sent).",
                    "give --start-deg LOWER,UPPER (design servo angles near where the arm rests; "
                    "the first pulse jumps there)"])
        if keys is not None:
            return main_align(args, st, bus, keys)
        with TerminalKeys() as k:
            return main_align(args, st, bus, k)

    if is_scan:
        run_ranges, vmax = scan_ranges(), SLOW_SPEED
        points = scan_points()
        start_pose = SCAN_HOME
        total = scan_ticks(points) * DT
    else:
        run_ranges, vmax = servo_ranges(args.direction_checked)
        if is_hold_sweep or is_rand:
            commands = rand_sweep_ticks(pattern, args.seed) if is_rand else hold_sweep_ticks(pattern)
            start_pose = commands[0]
            total = (len(commands) - 1) * DT
        else:
            lc, la, lt, uc, ua, ut, repeats = pattern
            start_pose = (lc + la, uc + ua)
            total = math.lcm(round(lt / DT), round(ut / DT)) * repeats * DT
    run_id = args.run_id or (time.strftime("%Y-%m-%d-%H%M") + f"-mover-{args.pattern}"
                             + (f"-s{args.seed}" if is_rand else "") + ("-dry" if args.dry_run else ""))
    out_dir = args.out_dir or (tempfile.mkdtemp(prefix="mover-dryrun-") if args.dry_run else None)
    scan_settings = None if not is_scan else {
        "points": len(points), "step_deg": L.MOVER_SCAN_STEP_DEG, "hold_s": L.MOVER_SCAN_HOLD_S,
        "min_ball_z_mm": L.MOVER_SCAN_MIN_BALL_Z_MM, "min_ball_r_mm": L.MOVER_BALL_MIN_R_MM, "home_deg": list(SCAN_HOME),
        "geometry_assumed_mm": {"l1": K.L1_MM, "l2": K.L2_MM, "shoulder": list(K.SHOULDER_MM)}}
    settings = {"dry_run": args.dry_run, "pattern": args.pattern,
                "pattern_values": dict(pattern) if is_rand else list(pattern or ()),
                "pattern_kind": "scan" if is_scan else ("hold_sweep" if is_hold_sweep
                                                        else "rand_sweep" if is_rand else "cos"),
                "seed": args.seed, "seed_split": seed_split(args.seed) if is_rand else None,
                "play_commands": len(commands) - 1 if (is_hold_sweep or is_rand) else None,
                "scan": scan_settings,
                "direction_checked": args.direction_checked, "ranges_deg": [list(r) for r in run_ranges],
                "pattern_box_deg": None if is_scan else [list(r) for r in pattern_ranges(args.direction_checked)[0]],
                "max_speed_deg_s": vmax, "glide_speed_deg_s": SLOW_SPEED, "dt_s": DT,
                "channels": {"lower": LOWER, "upper": UPPER}, "pulse_us_0_180": [MIN_PULSE, MAX_PULSE],
                "offsets_deg": {"lower": LOWER_OFFSET, "upper": UPPER_OFFSET},
                "calib_path": str(args.calib), "calib": calib,
                "chip": {k: st[k] for k in ("before", "after", "mode", "others_pulsing")},
                "adopted_us": {str(k): v for k, v in st["adopted"].items()}}
    log = RunLogger(run_id, out_dir=out_dir, extra_fields=EXTRA_FIELDS, settings=settings)
    reset_run()
    if len(st["adopted"]) == 2:                    # a previous run left both servos holding: glide from there
        pose[0], pose[1] = us_to_angle(st["adopted"][LOWER], "lower"), us_to_angle(st["adopted"][UPPER], "upper")

    kind = "scan box" if is_scan else ("full" if args.direction_checked else "first run")
    print(f"Limits: lower {run_ranges[0]}, upper {run_ranges[1]} ({kind}, from hw/limits.py)")
    if not is_scan:
        p_l, p_u = pattern_ranges(args.direction_checked)[0]
        print(f"Pattern box (camera-visible, cut to the limits): lower {p_l}, upper {p_u}")
    print(f"Pulse map: {args.calib}" if calib else f"Pulse map: design (no {args.calib})")
    held = f", picked up the held pose ({pose[0]:.1f}, {pose[1]:.1f})" if pose[0] is not None else ""
    others = f", other channels pulsing: {st['others_pulsing']}" if st["others_pulsing"] else ""
    print(f"PCA9685: {st['mode']}{held}{others}")
    summary = {}
    old = {s: signal.signal(s, _interrupt) for s in (signal.SIGTERM, signal.SIGHUP)}
    try:
        try:
            print(f"{args.pattern}: moving to the start pose {start_pose}")
            glide_to(*start_pose)
            hold(*start_pose, HOLD_BEFORE_PLAY_S)
            print(f"Playing for {total:.0f} s (Ctrl-C to stop)")
            if is_scan:
                print(f"scan: {len(points)} grid points, hold {L.MOVER_SCAN_HOLD_S:g} s each")
                play_scan(points, run_ranges)
            elif is_hold_sweep or is_rand:
                play_commands(commands)
            else:
                play(pattern)
            summary["exit"] = "normal"
            print("Done, holding the start pose")
        except KeyboardInterrupt as e:
            summary["exit"] = f"stopped ({str(e) or 'Ctrl-C'})"
            print("Stopped, going back to the start pose (Ctrl-C again = hold where it is)")
            try:
                if is_scan:
                    go_safely(start_pose, run_ranges, "return")
                else:
                    glide_to(*start_pose, phase="return")
                print("Holding the start pose")
            except KeyboardInterrupt:
                summary["exit"] += ", stopped again on the way back"
                print("Holding where it is")
    except Exception as e:      # first anomaly (AGENTS.md 5-1): no new command, the servos keep the last pulse
        summary["exit"] = f"exception {type(e).__name__}: {e}"
        print(f"FAIL  {type(e).__name__}: {e}. No new command: the servos hold the last pose (J7 = stop).")
    finally:
        for s, h in old.items():
            signal.signal(s, h)
        summary.update({"ticks": ticks, "clipped": clipped, "driver_clipped": drv.clipped,
                        "readback_mismatches": drv.readback_mismatches, "final_pose_deg": list(pose),
                        "t0_monotonic_s": t0})
        log.close(summary)
        if hasattr(bus, "close"):
            bus.close()                            # closes the I2C handle only: the chip keeps the pulse
    print(f"Commands cut by the limits: {clipped}")
    print(f"log: {log.csv_path}")
    print(f"ch{LOWER} / ch{UPPER} keep holding. To stop holding: .venv/bin/python mover/target_mover.py --release")
    return 0 if not summary["exit"].startswith("exception") else 1


if __name__ == "__main__":
    sys.exit(main())
