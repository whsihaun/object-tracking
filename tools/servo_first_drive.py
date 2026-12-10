#!/usr/bin/env python3
"""First drive of the laser pan / tilt servos on PCA9685 #1 (Jetson; ch0 pan, ch1 tilt). The student runs it.

AGENTS.md 3-1: the agent does not run this on hardware. The student runs it next to the rig and hands
over the printed summary and the log. Every step waits for Enter; Ctrl+C at any prompt or during a glide
releases both servos (full OFF) and puts the PCA9685 to sleep.

    .venv/bin/python tools/servo_first_drive.py                         # real run (Jetson only)
    .venv/bin/python tools/servo_first_drive.py --dry-run --no-wait     # fake registers, no hardware

Steps
  0  read-only checks: Jetson board, 0x40 answers on bus 7, ch15 (laser) is full OFF. Any failure ->
     exit 1 before the first write. Then 50 Hz prescale and wake, both servo channels still full OFF.
  1  ch0 (pan)  -> LASER_SERVO_CENTER_US          4  ch1 glide: centre -> high -> low -> centre
  2  ch1 (tilt) -> LASER_SERVO_CENTER_US          5  release both (full OFF), sleep, read-only post-check
  3  ch0 glide: centre -> high -> low -> centre
Glides move at LASER_SERVO_FIRST_RUN_SPEED_US_S, one command per 20 ms PWM period; every command is
clipped into LASER_SERVO_FIRST_RUN_US (hw/limits.py) and read back from the chip.

Log: logs/runs/<run_id>-orin.csv / .json (src/logger.py), one row per command. Not a fixed-rate log:
the rows stop while a prompt waits, so tools/check_log.py --rate does not apply to it.
ch15 is never written (src/pca9685.py refuses it), so laser_on is 0 on every row.
"""

from __future__ import annotations

import argparse
import math
import signal
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from hw import limits as L                                   # noqa: E402
from src import pca9685 as P                                 # noqa: E402
from src.logger import RunLogger                             # noqa: E402

DT_S = 1.0 / P.SERVO_FREQ_HZ                                 # one command per PWM period
EXTRA_FIELDS = ("step", "ch", "cmd_us", "applied_us", "clipped", "counts", "readback_ok")
NAMES = {P.PAN_CH: "ch0 (pan)", P.TILT_CH: "ch1 (tilt)"}


def on_jetson(model_path="/proc/device-tree/model") -> bool:
    """True only on a Jetson. On the Raspberry Pi the same 0x40 ch0 / ch1 are the target mover."""
    try:
        return "NVIDIA Jetson" in Path(model_path).read_text(errors="ignore")
    except OSError:
        return False


def glide_points(start_us: float, end_us: float, speed_us_s: float, dt_s: float = DT_S) -> list[float]:
    """Commands from start (excluded) to end (included), at most speed_us_s * dt_s apart."""
    if speed_us_s <= 0 or dt_s <= 0:
        raise ValueError("speed and dt must be positive")
    n = max(1, math.ceil(abs(end_us - start_us) / (speed_us_s * dt_s) - 1e-9))
    return [start_us + (end_us - start_us) * i / n for i in range(1, n + 1)]


def _raise_exit(signum, frame):
    raise SystemExit(128 + signum)


def run(argv=None, bus=None, wait=None, model_path="/proc/device-tree/model", out=print) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--dry-run", action="store_true", help="fake PCA9685 registers, no hardware")
    ap.add_argument("--no-wait", action="store_true", help="do not wait for Enter (only with --dry-run)")
    ap.add_argument("--run-id", default=None, help="log name (default: <date>-<HHMM>-servo-first)")
    ap.add_argument("--out-dir", default=None, help="log folder (default logs/runs; dry run: a temp folder)")
    a = ap.parse_args(argv)
    if a.no_wait and not a.dry_run:
        out("--no-wait is only for --dry-run: on hardware every step waits for the person at the rig.")
        return 2
    if wait is None:
        wait = (lambda msg: out(msg)) if a.no_wait else (lambda msg: input(msg + "\n  [Enter] "))

    # --- step 0: read-only checks, nothing is written before all of them pass --------------------
    if not a.dry_run and not on_jetson(model_path):
        out("Refusing to run: this is not a Jetson. On the Raspberry Pi, 0x40 ch0 / ch1 are the target mover.")
        return 1
    if bus is None:
        bus = P.FakeBus() if a.dry_run else P.open_bus(P.BUS)
    drv = P.PCA9685Servos(bus, P.ADDRESS, (P.PAN_CH, P.TILT_CH), L.LASER_SERVO_FIRST_RUN_US)
    try:
        regs = {"mode1": drv.read(P.MODE1), "mode2": drv.read(P.MODE2), "prescale": drv.read(P.PRE_SCALE)}
        states = {ch: drv.read_channel(ch) for ch in (P.PAN_CH, P.TILT_CH, P.LASER_CH)}
    except OSError as e:
        out(f"FAIL  no answer from 0x{P.ADDRESS:02X} on bus {P.BUS}: {e}. Check `i2cdetect -y -r 7`; nothing written.")
        return 1
    out(f"PCA9685 0x{P.ADDRESS:02X} bus {P.BUS}: MODE1 0x{regs['mode1']:02X} MODE2 0x{regs['mode2']:02X} "
        f"PRE_SCALE {regs['prescale']}")
    for ch, s in states.items():
        out(f"  ch{ch}: {s}")
    if not states[P.LASER_CH]["full_off"]:
        out("FAIL  ch15 (laser switch) is not full OFF. Turn J10 OFF and power-cycle the PCA9685; nothing written.")
        return 1

    run_id = a.run_id or time.strftime("%Y-%m-%d-%H%M") + ("-servo-dryrun" if a.dry_run else "-servo-first")
    out_dir = a.out_dir or (tempfile.mkdtemp(prefix="servo-dryrun-") if a.dry_run else None)
    center, (low, high) = L.LASER_SERVO_CENTER_US, L.LASER_SERVO_FIRST_RUN_US
    speed = L.LASER_SERVO_FIRST_RUN_SPEED_US_S
    settings = {"dry_run": a.dry_run, "bus": P.BUS, "address": P.ADDRESS, "freq_hz": P.SERVO_FREQ_HZ,
                "prescale": drv.prescale, "tick_us": drv.tick_us, "osc_hz_assumed": P.OSC_HZ,
                "center_us": center, "limits_us": [low, high], "speed_us_s": speed, "dt_s": DT_S,
                "registers_before": regs, "channels_before": {str(k): v for k, v in states.items()}}
    log = RunLogger(run_id, out_dir=out_dir, extra_fields=EXTRA_FIELDS, settings=settings)
    t0 = time.monotonic()
    tally = {"commands": 0, "clipped": 0, "distinct_counts": set()}
    summary = {}
    old = {s: signal.signal(s, _raise_exit) for s in (signal.SIGTERM, signal.SIGHUP)}

    def command(step, ch, us):
        r = drv.set_pulse_us(ch, us)
        tally["commands"] += 1
        tally["clipped"] += r["clipped"]
        tally["distinct_counts"].add((ch, r["counts"]))
        if r["clipped"]:
            out(f"  WARNING {NAMES[ch]}: {us:.1f} us clipped to {r['applied_us']:.1f} us")
        log.log({"t": round(time.monotonic() - t0, 4), "tick": tally["commands"], "laser_on": 0,
                 "step": step, **{k: r[k] for k in ("ch", "cmd_us", "applied_us", "clipped", "counts", "readback_ok")}})

    def glide(step, ch, targets):
        here = drv.last_us[ch]
        for target in targets:
            next_t = time.monotonic()
            for us in glide_points(here, target, speed):
                command(step, ch, us)
                next_t += DT_S
                time.sleep(max(0.0, next_t - time.monotonic()))
            here = target
            out(f"  {NAMES[ch]} at {target:.0f} us")

    try:
        wait("Before step 0: J10 (laser rail) OFF, J7 (servo power) OFF, both servos loose on the desk with "
             "a horn on, brown wire on the GND row. Enter = set 50 Hz and wake the PCA9685 (no pulse yet).")
        st = drv.start()
        out(f"step 0  awake: MODE1 0x{st['after']['mode1']:02X}, PRE_SCALE {st['after']['prescale']} "
            f"({1e6 / (4096 * drv.tick_us):.2f} Hz, {drv.tick_us:.3f} us per count)")
        wait("Turn J7 (servo power) ON now. The servos must stay still (no pulse yet). "
             f"Enter = step 1: {NAMES[P.PAN_CH]} to {center:.0f} us.")
        command(1, P.PAN_CH, center)
        wait(f"step 1 sent. Expect: ch0 servo moved once (fast) and now holds. Enter = step 2: "
             f"{NAMES[P.TILT_CH]} to {center:.0f} us.")
        command(2, P.TILT_CH, center)
        wait(f"step 2 sent. Expect: ch1 servo moved once and holds. Enter = step 3: {NAMES[P.PAN_CH]} glide "
             f"{center:.0f} -> {high:.0f} -> {low:.0f} -> {center:.0f} us at {speed:.0f} us/s (about 4 s).")
        glide(3, P.PAN_CH, (high, low, center))
        wait(f"step 3 done. Expect: ch0 turned a little one way, then the other, slowly. "
             f"Enter = step 4: the same glide on {NAMES[P.TILT_CH]}.")
        glide(4, P.TILT_CH, (high, low, center))
        wait("step 4 done. Enter = step 5: release both servos (no pulse) and sleep.")
        summary["exit"] = "normal"
    except KeyboardInterrupt:
        summary["exit"] = "Ctrl+C"
        out("\nCtrl+C: releasing both servos.")
    except SystemExit as e:
        summary["exit"] = f"signal (exit {e.code})"
        out("\nSignal: releasing both servos.")
    except Exception as e:                                    # stop at the first anomaly (AGENTS.md 5-1)
        summary["exit"] = f"exception {type(e).__name__}: {e}"
        out(f"\nFAIL  {type(e).__name__}: {e}. Releasing both servos.")
    finally:
        closed = drv.close()
        for s, h in old.items():
            signal.signal(s, h)
        # read-only post-check: both servo channels full OFF, chip asleep, ch15 still full OFF
        try:
            post = {ch: drv.read_channel(ch) for ch in (P.PAN_CH, P.TILT_CH, P.LASER_CH)}
            post_mode1 = drv.read(P.MODE1)
            post_ok = (all(post[ch]["full_off"] for ch in post) and bool(post_mode1 & P.MODE1_SLEEP)
                       and not closed["errors"])
        except OSError as e:
            post, post_mode1, post_ok = {}, None, False
            closed["errors"].append(f"post-check read: {e}")
        summary.update({"commands": tally["commands"], "clipped": tally["clipped"],
                        "distinct_counts": len(tally["distinct_counts"]),
                        "readback_mismatches": drv.readback_mismatches, "close": closed,
                        "post_mode1": post_mode1, "post_channels": {str(k): v for k, v in post.items()},
                        "post_ok": post_ok})
        log.close(summary)
        if bus is not None and hasattr(bus, "close"):
            bus.close()

    # AGENTS.md 5-4: a normal exit means something only if commands went out and changed
    ran = tally["commands"] > 0 and summary["distinct_counts"] > 2
    ok = summary["exit"] == "normal" and post_ok and ran and drv.readback_mismatches == 0
    out(f"step 5  released {closed['released']}, asleep {closed['asleep']}, errors {closed['errors'] or 'none'}")
    out(f"summary: exit {summary['exit']} | commands {tally['commands']} | clipped {tally['clipped']} | "
        f"distinct (ch, counts) {summary['distinct_counts']} | read-back mismatches {drv.readback_mismatches} | "
        f"post-check {'PASS' if post_ok else 'FAIL'}")
    out(f"log: {log.csv_path}")
    out(f"RESULT {'PASS' if ok else 'FAIL'}" + ("" if a.dry_run else " -- now turn J7 (servo power) OFF."))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(run())
