"""
Target mover: swing the two servos back and forth (based on servo_demo.py)
--------------------------------------------------------------------------
Hardware : same as pca-tutorial (Raspberry Pi + PCA9685 0x40 + 2x MG90S)
           servo 1 (lower) = channel 0, servo 2 (upper) = channel 1
Run      : python3 mover/target_mover.py                                 (sweep_first, first run)
           python3 mover/target_mover.py sweep_a --direction-checked     (after the direction check)
Stop     : Ctrl-C -> goes back slowly to the start pose
           Emergency stop = power module switch (servo power)

Each servo follows  angle = center + amplitude * cos(2*pi*t / period).
Patterns are in servo angles: lower = q1, upper = q2 + 180 (docs/design/16_target_mover_code.md).
Limits come from hw/limits.py only (AGENTS.md 3-2, 8).

Without --direction-checked the run uses the first-run limits (servo 80~100, 30 deg/s).
That range is symmetric around 90, so it stays safe even if a servo turns the other way.
The full limits are only safe once the turning direction and the horn position are checked.
No sync LED and no log yet (the LED is not wired).
"""

import argparse
import math
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))   # repository root, for hw.limits
from hw import limits as L                                          # noqa: E402

# ---------------- Settings ----------------
LOWER = 0                 # servo 1 (lower) channel
UPPER = 1                 # servo 2 (upper) channel
I2C_ADDRESS = 0x40

# Pulse range for 0~180 degrees (MG90S 500~2500 us, hw/limits.py).
MIN_PULSE, MAX_PULSE = (int(p) for p in L.MOVER_PULSE_US)

# Servo angle = joint angle + offset (lower = q1, upper = q2 + 180; docs/design/04 section 3).
LOWER_OFFSET = 0.0
UPPER_OFFSET = 180.0

# name: (lower center, amplitude, period s,  upper center, amplitude, period s,  repeats)
PATTERNS = {
    "sweep_first": (90.0, 8, 6,   90.0, 8, 4,   5),    # first run: both stay in 82~98
    "sweep_a":     (92.0, 20, 6,  92.0, 20, 4,  5),
    "sweep_a_x2":  (92.0, 20, 3,  92.0, 20, 2,  10),
    "wide":        (112.5, 40, 12, 115.0, 42, 8, 3),
    "wide_x2":     (112.5, 40, 6, 115.0, 42, 4,  5),
}

DT = 0.02                                       # 50 Hz, same as the PCA9685 output
SLOW_SPEED = L.MOVER_FIRST_RUN_MAX_SPEED_DEG_S  # deg/s when moving to / back to the start pose
# ------------------------------------------

kit = None                 # ServoKit, created in main() so importing this file touches no hardware
run_ranges = None          # (lower range, upper range) in servo angles for this run
clipped = 0                # number of commands cut by the limits in this run


def servo_ranges(direction_checked):
    """Servo-angle ranges and speed limit for a run, from hw/limits.py."""
    if direction_checked:
        q1, q2, vmax = L.MOVER_Q1_DEG, L.MOVER_Q2_DEG, L.MOVER_MAX_SPEED_DEG_S
    else:
        q1, q2, vmax = L.MOVER_Q1_FIRST_RUN_DEG, L.MOVER_Q2_FIRST_RUN_DEG, L.MOVER_FIRST_RUN_MAX_SPEED_DEG_S
    lower = (q1[0] + LOWER_OFFSET, q1[1] + LOWER_OFFSET)
    upper = (q2[0] + UPPER_OFFSET, q2[1] + UPPER_OFFSET)
    return (lower, upper), vmax


def check_pattern(pattern, direction_checked):
    """Return a list of problems; empty means the pattern fits the limits of this run."""
    lc, la, lt, uc, ua, ut, repeats = pattern
    (lower, upper), vmax = servo_ranges(direction_checked)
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


def set_angles(lower, upper, ranges=None):
    """Send one command, cut to the limits. A cut is counted and reported (AGENTS.md 8)."""
    global clipped
    lo_rng, up_rng = ranges or run_ranges
    lo, cut_l = L.clamp(lower, *lo_rng, name="lower")
    up, cut_u = L.clamp(upper, *up_rng, name="upper")
    if cut_l or cut_u:
        clipped += 1
        if clipped == 1:
            print(f"WARNING: command ({lower:.1f}, {upper:.1f}) cut to ({lo:.1f}, {up:.1f}); "
                  "the count is printed at the end")
    kit.servo[LOWER].angle = lo
    kit.servo[UPPER].angle = up


def glide_to(lower, upper):
    """Move slowly from the current angles, so the servos don't jump."""
    cur_l, cur_u = kit.servo[LOWER].angle, kit.servo[UPPER].angle
    if cur_l is None or cur_u is None:      # no pulse yet (just powered on): this first command jumps
        set_angles(lower, upper)
        time.sleep(1)
        return
    # Glide inside the full limits: the servos may still hold a pose from an earlier run that is
    # outside this run's (first-run) range, and cutting to that range would jump at full speed.
    full, _ = servo_ranges(direction_checked=True)
    steps = max(1, math.ceil(max(abs(lower - cur_l), abs(upper - cur_u)) / (SLOW_SPEED * DT)))
    for i in range(1, steps + 1):
        set_angles(cur_l + (lower - cur_l) * i / steps, cur_u + (upper - cur_u) * i / steps, full)
        time.sleep(DT)


def play(pattern):
    """Play the pattern from t = 0. Ends at the start pose."""
    lc, la, lt, uc, ua, ut, repeats = pattern
    n_l, n_u = round(lt / DT), round(ut / DT)          # period in 20 ms ticks
    ticks = math.lcm(n_l, n_u) * repeats               # the pattern closes every lcm
    start = time.monotonic()
    for k in range(ticks + 1):
        # wait for the k-th 20 ms mark (absolute time, so delays don't add up)
        time.sleep(max(0.0, start + k * DT - time.monotonic()))
        set_angles(lc + la * math.cos(2 * math.pi * (k % n_l) / n_l),
                   uc + ua * math.cos(2 * math.pi * (k % n_u) / n_u))


def on_raspberry_pi(model_path="/proc/device-tree/model"):
    """True only on a Raspberry Pi. On the Jetson the same address 0x40 is the laser PCA9685."""
    try:
        return "Raspberry Pi" in Path(model_path).read_text(errors="ignore")
    except OSError:
        return False


def main(argv=None):
    global kit, run_ranges, clipped
    p = argparse.ArgumentParser(description="Swing the two target mover servos (Raspberry Pi only).")
    p.add_argument("pattern", nargs="?", default="sweep_first", choices=PATTERNS)
    p.add_argument("--direction-checked", action="store_true",
                   help="use the full limits; only after sweep_first showed both servos turn the expected way")
    args = p.parse_args(argv)

    if not on_raspberry_pi():
        print("Refusing to run: this is not a Raspberry Pi. On the Jetson, PCA9685 0x40 ch0/ch1 are the laser servos.")
        sys.exit(1)
    pattern = PATTERNS[args.pattern]
    problems = check_pattern(pattern, args.direction_checked)
    if problems:
        mode = "full" if args.direction_checked else "first-run (add --direction-checked after the direction check)"
        print(f"Refusing {args.pattern!r} with the {mode} limits:")
        for line in problems:
            print("  -", line)
        sys.exit(1)

    from adafruit_servokit import ServoKit          # imported here: the module must load without hardware
    kit = ServoKit(channels=16, address=I2C_ADDRESS)
    for ch in (LOWER, UPPER):
        kit.servo[ch].set_pulse_width_range(MIN_PULSE, MAX_PULSE)
    run_ranges, _ = servo_ranges(args.direction_checked)
    clipped = 0

    lc, la, lt, uc, ua, ut, repeats = pattern
    start_pose = (lc + la, uc + ua)
    total = math.lcm(round(lt / DT), round(ut / DT)) * repeats * DT
    print(f"Limits: lower {run_ranges[0]}, upper {run_ranges[1]} "
          f"({'full' if args.direction_checked else 'first run'}, from hw/limits.py)")
    try:
        print(f"{args.pattern}: moving to the start pose {start_pose}")
        glide_to(*start_pose)
        time.sleep(2)
        print(f"Playing for {total:.0f} s (Ctrl-C to stop)")
        play(pattern)
        print("Done, holding the start pose")
    except KeyboardInterrupt:
        print("Stopped by user, going back to the start pose")
        glide_to(*start_pose)
    print(f"Commands cut by the limits: {clipped}")
    # No release at the end: the servos keep holding the pose.


if __name__ == "__main__":
    main()
