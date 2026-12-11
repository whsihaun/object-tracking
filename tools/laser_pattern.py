#!/usr/bin/env python3
"""Fixed sine sweep of the laser pan / tilt servos around the boresight (PCA9685 #1 ch0 / ch1). The student runs it.

    .venv/bin/python tools/laser_pattern.py              # real run (Jetson only)
    .venv/bin/python tools/laser_pattern.py --dry-run    # fake PCA9685 registers, no hardware
    .venv/bin/python tools/laser_align.py --release      # afterwards: stop holding ch0 / ch1

For the beam-off run with the camera and the target mover: it moves the laser servos only. AGENTS.md
3-1 / 8: the agent does not run this on hardware. The laser module stays unpowered (arm OFF): the
tool asks first, never touches ch15 (src/pca9685.py refuses it) and logs laser_on 0 on every row.

Steps
  0. checks before any write: hw/laser_calib.json loads (src/sensing/calib.py); the sweep extremes
     are inside LASER_SERVO_FIRST_RUN_US and its peak speeds at or below LASER_ALIGN_SPEED_DEG_S;
     the laser module power is OFF (asked). Any failure -> exit 1, nothing written.
  1. join the chip (a mover pulsing ch12 / ch13 keeps its pulses) and glide each servo from the pulse
     it holds to the boresight at LASER_ALIGN_SPEED_DEG_S (nothing held: the first pulse jumps there).
  2. play: pan = A_p sin(2 pi t / T_p), tilt = A_t sin(2 pi t / T_t) [design deg from the boresight,
     angle frame ASSUMED in src/sensing/calib.py] for LASER_PATTERN_DURATION_S, one command per 20 ms.
  3. glide back to the boresight (the durations are whole periods, so it is there already) and hold.
q or Ctrl-C / SIGTERM: stop and hold where they are. Log: logs/runs/<run_id>-orin.csv / .json, one row
per 20 ms (tools/check_log.py --rate 50), with play_start / play_end on the Jetson monotonic clock.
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
sys.path.insert(0, str(ROOT / "tools"))

import laser_align as A                        # noqa: E402
from hw import limits as L                     # noqa: E402
from src import pca9685 as P                   # noqa: E402
from src.logger import RunLogger               # noqa: E402
from src.sensing import calib as CAL           # noqa: E402

DT = A.DT
AXES = ("pan", "tilt")


def pattern():
    """The sweep from hw/limits.py, read at call time: {axis: (amplitude deg, period s)}, duration s."""
    return ({"pan": (L.LASER_PATTERN_PAN_AMP_DEG, L.LASER_PATTERN_PAN_PERIOD_S),
             "tilt": (L.LASER_PATTERN_TILT_AMP_DEG, L.LASER_PATTERN_TILT_PERIOD_S)},
            L.LASER_PATTERN_DURATION_S)


def check_pattern(c) -> dict:
    """Refuse a sweep that leaves the pulse band or outruns the jog speed; return {axis: (min us, max us)}."""
    axes, duration = pattern()
    if not (isinstance(duration, (int, float)) and math.isfinite(duration) and duration > 0):
        raise ValueError(f"LASER_PATTERN_DURATION_S must be a positive number, got {duration!r}")
    lo, hi = L.LASER_SERVO_FIRST_RUN_US
    out = {}
    for ax, (amp, period) in axes.items():
        if not all(isinstance(v, (int, float)) and math.isfinite(v) and v > 0 for v in (amp, period)):
            raise ValueError(f"{ax}: amplitude and period must be positive numbers, got {amp!r}, {period!r}")
        peak = 2 * math.pi * amp / period
        if peak > L.LASER_ALIGN_SPEED_DEG_S:
            raise ValueError(f"{ax}: peak speed {peak:.1f} deg/s is above LASER_ALIGN_SPEED_DEG_S "
                             f"{L.LASER_ALIGN_SPEED_DEG_S:g}")
        ends = sorted((CAL.laser_us(ax, -amp, c), CAL.laser_us(ax, amp, c)))
        if ends[0] < lo or ends[1] > hi:
            raise ValueError(f"{ax}: the sweep {ends[0]:.1f}..{ends[1]:.1f} us leaves the pulse band "
                             f"{lo:g}..{hi:g} us (boresight {CAL.laser_us(ax, 0.0, c):.1f} us +/- {amp:g} deg)")
        out[ax] = (round(ends[0], 2), round(ends[1], 2))
    return out


def play(a, c, keys):
    """Step 2 on Aligner `a`: the sweep, one command per tick. q raises A.Stop."""
    axes, duration = pattern()
    for i in range(1, round(duration / DT) + 1):
        for ch in keys():
            if ch == "q":
                raise A.Stop()
        t = i * DT
        for ax, (amp, period) in axes.items():
            a.pose[ax] = CAL.laser_us(ax, amp * math.sin(2 * math.pi * t / period), c)
        a.tick("play")


def main(argv=None, bus=None, keys=None, model_path="/proc/device-tree/model") -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--dry-run", action="store_true", help="fake PCA9685 registers, no hardware")
    p.add_argument("--calib", default=str(CAL.LASER_CALIB_PATH), help="laser calibration (tools/laser_align.py)")
    p.add_argument("--run-id", default=None, help="log name (default <date>-<HHMM>-laser-pattern)")
    p.add_argument("--out-dir", default=None, help="log folder (default logs/runs; dry run: a temp folder)")
    a = p.parse_args(argv)
    try:
        c = CAL.load_laser_calib(a.calib)
        if c is None:
            print(f"Refusing: no {a.calib} (run tools/laser_align.py first)")
            return 1
        ranges = check_pattern(c)
    except ValueError as e:
        print(f"Refusing, nothing written: {e}")
        return 1
    if not a.dry_run and not P.on_jetson(model_path):
        print("Refusing: not a Jetson (use --dry-run)")
        return 1
    if bus is None:
        bus = P.FakeBus() if a.dry_run else P.open_bus(P.BUS)
    drv = P.PCA9685Servos(bus, P.ADDRESS, (L.LASER_PAN_CH, L.LASER_TILT_CH), L.LASER_SERVO_FIRST_RUN_US)
    if keys is None:
        with A.TerminalKeys() as k:
            return _run(a, bus, drv, k, c, ranges)
    return _run(a, bus, drv, keys, c, ranges)


def _run(a, bus, drv, keys, c, ranges) -> int:
    if not A.confirm_laser_off(keys):
        print("Stopped before any pulse: turn the laser module power OFF (arm OFF) first.")
        return 1
    try:
        st = drv.start(adopt=True)
    except (OSError, P.PCA9685Error) as e:
        print(f"Refusing to run: PCA9685 0x{P.ADDRESS:02X} on bus {P.BUS}: {e}")
        return 1
    bore = {ax: CAL.laser_us(ax, 0.0, c) for ax in AXES}
    held = {ax: st["adopted"].get(ch) for ax, ch in A.CHANNELS.items()}
    pose = {ax: (held[ax] if held[ax] is not None else bore[ax]) for ax in AXES}
    axes, duration = pattern()
    run_id = a.run_id or time.strftime("%Y-%m-%d-%H%M") + "-laser-pattern" + ("-dry" if a.dry_run else "")
    out_dir = a.out_dir or (tempfile.mkdtemp(prefix="laser-pattern-dry-") if a.dry_run else None)
    settings = {"tool": "tools/laser_pattern.py", "dry_run": a.dry_run, "channels": A.CHANNELS,
                "pulse_band_us": list(L.LASER_SERVO_FIRST_RUN_US), "glide_speed_deg_s": L.LASER_ALIGN_SPEED_DEG_S,
                "pattern": {ax: {"amp_deg": amp, "period_s": per} for ax, (amp, per) in axes.items()},
                "duration_s": duration, "sweep_us": ranges, "calib_path": a.calib, "calib": c,
                "boresight_us": bore, "held_us": held, "laser_power_off_confirmed": True,
                "chip": {k: st[k] for k in ("before", "after", "mode", "others_pulsing")}}
    log = RunLogger(run_id, out_dir=out_dir, extra_fields=A.EXTRA_FIELDS, settings=settings)
    print(f"PCA9685: {st['mode']}; ch0 / ch1 "
          + ("picked up the held pulses " if all(v is not None for v in held.values()) else "start at ")
          + f"pan {pose['pan']:.1f} us, tilt {pose['tilt']:.1f} us"
          + (f"; other channels pulsing: {st['others_pulsing']}" if st["others_pulsing"] else ""))
    print(f"Sweep around the boresight (pan {bore['pan']:.1f} us, tilt {bore['tilt']:.1f} us): "
          f"pan +/-{axes['pan'][0]:g} deg every {axes['pan'][1]:g} s ({ranges['pan'][0]:.0f}..{ranges['pan'][1]:.0f} us), "
          f"tilt +/-{axes['tilt'][0]:g} deg every {axes['tilt'][1]:g} s ({ranges['tilt'][0]:.0f}..{ranges['tilt'][1]:.0f} us), "
          f"{duration:g} s. q = stop and hold.")
    summary = {}
    player = A.Aligner(drv, log, keys, pose)
    player.calib = c
    old = {s: signal.signal(s, A._interrupt) for s in (signal.SIGTERM, signal.SIGHUP)}
    try:
        try:
            if any(v is None for v in held.values()):          # nothing held: the first pulse jumps
                for _ in range(1 + round(A.JUMP_SETTLE_S / DT)):
                    player.tick("jump")
            for ax in AXES:
                player.glide(ax, bore[ax], "glide")
            print("At the boresight; playing.")
            summary["play_start_monotonic_s"] = time.monotonic()
            play(player, c, keys)
            summary["play_end_monotonic_s"] = time.monotonic()
            for ax in AXES:
                player.glide(ax, bore[ax], "glide")
            summary["exit"] = "normal"
        except A.Stop:
            summary["exit"] = "quit"
        except KeyboardInterrupt as e:
            summary["exit"] = f"stopped ({str(e) or 'Ctrl-C'})"
    except Exception as e:
        summary["exit"] = f"exception {type(e).__name__}: {e}"
        print(f"FAIL  {type(e).__name__}: {e}. No new command: the servos hold the last pulse (J7 = stop).")
    finally:
        for s, h in old.items():
            signal.signal(s, h)
        summary.update({"ticks": player.ticks, "clipped": player.cut, "driver_clipped": drv.clipped,
                        "readback_mismatches": drv.readback_mismatches, "final_us": player.pose,
                        "t0_monotonic_s": player.t0})
        log.close(summary)
        if hasattr(bus, "close"):
            bus.close()
    ok = summary["exit"] == "normal" and player.cut == 0 and drv.readback_mismatches == 0
    print(f"{'PASS' if ok else 'FAIL'}  exit {summary['exit']}, {player.ticks} commands, clipped {player.cut}, "
          f"readback mismatches {drv.readback_mismatches}")
    print(f"log: {log.csv_path}")
    print("ch0 / ch1 keep holding. To stop holding: .venv/bin/python tools/laser_align.py --release")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
