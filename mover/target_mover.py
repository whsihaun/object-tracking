"""
Target mover: swing the two servos back and forth (based on servo_demo.py)
--------------------------------------------------------------------------
Hardware : Jetson Orin Nano, PCA9685 #1 (I2C bus 7, 0x40), shared with the laser servos (owner table
           in hw/limits.py). Servo 1 (lower) = ch12, servo 2 (upper) = ch13 (wiring of 2026-12-11 03:26).
           Until 2026-12-10 this ran on a Raspberry Pi + PCA9685 #2 (ch0 / ch1, ServoKit).
Run      : .venv/bin/python mover/target_mover.py                               (sweep_first, first run)
           .venv/bin/python mover/target_mover.py sweep_a --direction-checked   (after the direction check)
           .venv/bin/python mover/target_mover.py --release                     (stop holding the pose)
           .venv/bin/python mover/target_mover.py sweep_first --dry-run         (fake PCA9685, no hardware)
Stop     : Ctrl-C -> goes back slowly to the start pose and holds it (Ctrl-C again: holds where it is)
           Emergency stop = J7 (servo power)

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
import math
import signal
import sys
import tempfile
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))   # repository root, for hw / src
from hw import limits as L                                          # noqa: E402
from src import pca9685 as P                                        # noqa: E402
from src.logger import RunLogger                                    # noqa: E402

# ---------------- Settings ----------------
LOWER = L.MOVER_LOWER_CH  # servo 1 (lower) channel, ch12
UPPER = L.MOVER_UPPER_CH  # servo 2 (upper) channel, ch13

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


def angle_to_us(angle):
    """Servo angle (0~180 deg) -> pulse width (us). The only mover angle -> pulse conversion."""
    return MIN_PULSE + angle * (MAX_PULSE - MIN_PULSE) / 180.0


def us_to_angle(us):
    """Inverse of angle_to_us (to pick up the pulse a previous run left)."""
    return (us - MIN_PULSE) * 180.0 / (MAX_PULSE - MIN_PULSE)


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
    r_l = drv.set_pulse_us(LOWER, angle_to_us(lo))       # the driver clips into MOVER_PULSE_US again
    r_u = drv.set_pulse_us(UPPER, angle_to_us(up))
    pose[0], pose[1] = lo, up
    ticks += 1
    if log is not None:
        log.log({"t": round(time.monotonic() - t0, 4), "tick": ticks, "laser_on": 0, "phase": phase,
                 "lower_deg": round(lo, 4), "upper_deg": round(up, 4),
                 "lower_us": round(r_l["applied_us"], 2), "upper_us": round(r_u["applied_us"], 2),
                 "clipped": int(cut_l or cut_u or r_l["clipped"] or r_u["clipped"])})


def hold(lower, upper, seconds, phase="hold"):
    """Keep sending the same pose for `seconds` (the log stays a 50 Hz log)."""
    full, _ = servo_ranges(direction_checked=True)
    for _ in range(round(seconds / DT)):
        set_angles(lower, upper, full, phase)


def glide_to(lower, upper, phase="glide"):
    """Move slowly from the current angles, so the servos don't jump."""
    cur_l, cur_u = pose
    if cur_l is None or cur_u is None:      # no pulse yet (just powered on): this first command jumps
        set_angles(lower, upper, phase="jump")
        hold(lower, upper, JUMP_SETTLE_S, phase="jump")
        return
    # Glide inside the full limits: the servos may still hold a pose from an earlier run that is
    # outside this run's (first-run) range, and cutting to that range would jump at full speed.
    full, _ = servo_ranges(direction_checked=True)
    steps = max(1, math.ceil(max(abs(lower - cur_l), abs(upper - cur_u)) / (SLOW_SPEED * DT)))
    for i in range(1, steps + 1):
        set_angles(cur_l + (lower - cur_l) * i / steps, cur_u + (upper - cur_u) * i / steps, full, phase)


def play(pattern):
    """Play the pattern from t = 0. Ends at the start pose."""
    lc, la, lt, uc, ua, ut, repeats = pattern
    n_l, n_u = round(lt / DT), round(ut / DT)          # period in 20 ms ticks
    total = math.lcm(n_l, n_u) * repeats               # the pattern closes every lcm
    for k in range(total + 1):
        set_angles(lc + la * math.cos(2 * math.pi * (k % n_l) / n_l),
                   uc + ua * math.cos(2 * math.pi * (k % n_u) / n_u))


def _interrupt(signum, frame):
    raise KeyboardInterrupt(f"signal {signum}")      # SIGTERM / SIGHUP: same way out as Ctrl-C


def main(argv=None, bus=None, model_path="/proc/device-tree/model"):
    global drv, log, run_ranges
    p = argparse.ArgumentParser(description="Swing the two target mover servos (Jetson PCA9685 #1 ch12 / ch13).")
    p.add_argument("pattern", nargs="?", default="sweep_first", choices=PATTERNS)
    p.add_argument("--direction-checked", action="store_true",
                   help="use the full limits; only after sweep_first showed both servos turn the expected way")
    p.add_argument("--release", action="store_true",
                   help="stop holding: ch12 / ch13 full OFF (the chip sleeps if nothing else is pulsing)")
    p.add_argument("--dry-run", action="store_true", help="fake PCA9685 registers, no hardware")
    p.add_argument("--run-id", default=None, help="log name (default: <date>-<HHMM>-mover-<pattern>)")
    p.add_argument("--out-dir", default=None, help="log folder (default logs/runs; dry run: a temp folder)")
    args = p.parse_args(argv)

    if not args.dry_run and not P.on_jetson(model_path):
        print("Refusing to run: this is not a Jetson. The mover is on the Jetson's PCA9685 #1 ch12 / ch13 "
              "since 2026-12-11.")
        sys.exit(1)
    owners = {ch: L.PCA_CHANNEL_OWNER.get(ch) for ch in (LOWER, UPPER)}
    if set(owners.values()) != {"mover"}:
        print(f"Refusing to run: hw/limits.py PCA_CHANNEL_OWNER gives {owners}, not the mover.")
        sys.exit(1)
    pattern = PATTERNS[args.pattern]
    problems = [] if args.release else check_pattern(pattern, args.direction_checked)
    if problems:
        mode = "full" if args.direction_checked else "first-run (add --direction-checked after the direction check)"
        print(f"Refusing {args.pattern!r} with the {mode} limits:")
        for line in problems:
            print("  -", line)
        sys.exit(1)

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
        print(f"Refusing to run: PCA9685 0x{P.ADDRESS:02X} on bus {P.BUS}: {e}")
        sys.exit(1)

    run_ranges, vmax = servo_ranges(args.direction_checked)
    lc, la, lt, uc, ua, ut, repeats = pattern
    start_pose = (lc + la, uc + ua)
    total = math.lcm(round(lt / DT), round(ut / DT)) * repeats * DT
    run_id = args.run_id or time.strftime("%Y-%m-%d-%H%M") + f"-mover-{args.pattern}" + ("-dry" if args.dry_run else "")
    out_dir = args.out_dir or (tempfile.mkdtemp(prefix="mover-dryrun-") if args.dry_run else None)
    settings = {"dry_run": args.dry_run, "pattern": args.pattern, "pattern_values": list(pattern),
                "direction_checked": args.direction_checked, "ranges_deg": [list(r) for r in run_ranges],
                "max_speed_deg_s": vmax, "glide_speed_deg_s": SLOW_SPEED, "dt_s": DT,
                "channels": {"lower": LOWER, "upper": UPPER}, "pulse_us_0_180": [MIN_PULSE, MAX_PULSE],
                "offsets_deg": {"lower": LOWER_OFFSET, "upper": UPPER_OFFSET},
                "chip": {k: st[k] for k in ("before", "after", "mode", "others_pulsing")},
                "adopted_us": {str(k): v for k, v in st["adopted"].items()}}
    log = RunLogger(run_id, out_dir=out_dir, extra_fields=EXTRA_FIELDS, settings=settings)
    reset_run()
    if len(st["adopted"]) == 2:                    # a previous run left both servos holding: glide from there
        pose[0], pose[1] = us_to_angle(st["adopted"][LOWER]), us_to_angle(st["adopted"][UPPER])

    print(f"Limits: lower {run_ranges[0]}, upper {run_ranges[1]} "
          f"({'full' if args.direction_checked else 'first run'}, from hw/limits.py)")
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
            play(pattern)
            summary["exit"] = "normal"
            print("Done, holding the start pose")
        except KeyboardInterrupt as e:
            summary["exit"] = f"stopped ({str(e) or 'Ctrl-C'})"
            print("Stopped, going back to the start pose (Ctrl-C again = hold where it is)")
            try:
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
