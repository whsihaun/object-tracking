#!/usr/bin/env python3
"""Laser pan / tilt boresight calibration on PCA9685 #1 (ch0 pan, ch1 tilt). The student runs it.

    .venv/bin/python tools/laser_align.py              # real run (Jetson only), keys in this terminal
    .venv/bin/python tools/laser_align.py --dry-run    # fake PCA9685 registers, no hardware
    .venv/bin/python tools/laser_align.py --release    # stop holding ch0 / ch1

AGENTS.md 3-1 / 8: the agent does not run this on hardware. The laser module stays unpowered: the tool
asks first, never touches ch15 (src/pca9685.py refuses it) and logs laser_on 0 on every row.

For each axis (pan = the LOWER servo on ch0, turns left-right; then tilt = the UPPER servo on ch1,
turns up-down; channels from hw/limits.py):
  0. which servo: it wiggles +/- LASER_ALIGN_IDENT_DEG; answer u (the upper one moved) or l (the lower
     one). A wrong answer means the plugs differ from hw/limits.py: stop, nothing saved.
  1. jog that servo with a / d (+1 / -1 deg of design pulse, 11.1 us), A / D (+5 / -5), space = stop,
     until the laser module points square to the board; Enter records the pulse (the boresight).
  2. direction: the servo moves +LASER_ALIGN_CHECK_DEG of design pulse; answer y if the module turned
     right (pan) / up (tilt), n if the other way, r to see the move again. Then back to the boresight.
q quits without saving. Only a run that finishes both axes writes hw/laser_calib.json (checked by
src/sensing/calib.py, where the pulse <-> angle conversion lives). The servos keep holding the
boresight afterwards (--release stops that). Ctrl-C / SIGTERM: hold where they are, nothing saved.

The other process on the chip (target mover on ch12 / ch13) keeps its pulses: a chip that is awake
at the 50 Hz prescale is joined, not reset (src/pca9685.py start()).
"""

from __future__ import annotations

import argparse
import json
import signal
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from hw import limits as L                     # noqa: E402
from src import pca9685 as P                   # noqa: E402
from src.logger import RunLogger               # noqa: E402
from src.sensing import calib as CAL           # noqa: E402

DT = 1.0 / P.SERVO_FREQ_HZ                     # one command per PWM period
CHANNELS = {"pan": L.LASER_PAN_CH, "tilt": L.LASER_TILT_CH}
JOG_KEYS = {"a": 1.0, "A": 5.0, "d": -1.0, "D": -5.0}
JUMP_SETTLE_S = 1.0
CENTER_US = 1500.0
EXTRA_FIELDS = ("phase", "axis", "pan_us", "tilt_us", "clipped")
WORD = {"pan": "RIGHT", "tilt": "UP"}
SERVO = {"pan": "LOWER servo (ch0, pan: turns left-right)", "tilt": "UPPER servo (ch1, tilt: turns up-down)"}
EXPECT = {"pan": "l", "tilt": "u"}                  # which servo each channel must move (hw/limits.py owner table)
BORESIGHT = {"pan": "the laser module points square to the board, left-right (not turned left or right)",
             "tilt": "the laser module points square to the board, up-down (level with the board's normal)"}


class Stop(Exception):
    """q pressed: leave without saving."""


class WrongServo(Exception):
    """The channel moved the other servo than hw/limits.py says: leave without saving."""


class Aligner:
    """50 Hz command loop on ch0 / ch1: every tick sends both pulses (the idle one holds) and logs a row."""

    def __init__(self, drv, log, keys, pose_us):
        self.drv, self.log, self.keys = drv, log, keys
        self.pose = dict(pose_us)                       # last commanded pulse per axis
        self.ticks, self.cut = 0, 0
        self.t0 = time.monotonic()
        self.next_tick = None
        self.calib = None                               # set (src/sensing/calib.py) to log pan_deg / tilt_deg

    def tick(self, phase, axis=""):
        now = time.monotonic()
        if self.next_tick is None:
            self.next_tick = now
        time.sleep(max(0.0, self.next_tick - now))
        self.next_tick += DT
        lo, hi = L.LASER_SERVO_FIRST_RUN_US
        cut = False
        for ax in ("pan", "tilt"):
            us, c = L.clamp(self.pose[ax], lo, hi, name=f"{ax} pulse")
            self.pose[ax] = us
            cut |= c
            r = self.drv.set_pulse_us(CHANNELS[ax], us)
            cut |= r["clipped"]
        self.ticks += 1
        self.cut += cut
        row = {"t": round(time.monotonic() - self.t0, 4), "tick": self.ticks, "laser_on": 0,
               "phase": phase, "axis": axis, "pan_us": round(self.pose["pan"], 2),
               "tilt_us": round(self.pose["tilt"], 2), "clipped": int(cut)}
        if self.calib is not None:
            for ax in ("pan", "tilt"):
                row[f"{ax}_deg"] = round(CAL.laser_deg(ax, self.pose[ax], self.calib), 3)
        self.log.log(row)

    def glide(self, axis, target_us, phase):
        step = L.LASER_ALIGN_SPEED_DEG_S * DT * CAL.DESIGN_US_PER_DEG
        while abs(target_us - self.pose[axis]) > 1e-9:
            d = target_us - self.pose[axis]
            self.pose[axis] += max(-step, min(step, d))
            self.tick(phase, axis)

    def wait_key(self, allowed, phase, axis=""):
        """Hold (keep ticking) until one of `allowed` is pressed; q raises Stop."""
        while True:
            for ch in self.keys():
                if ch == "q":
                    raise Stop()
                if ch in allowed:
                    return ch
            self.tick(phase, axis)

    def jog(self, axis):
        """Jog until Enter; returns the pulse recorded."""
        step = L.LASER_ALIGN_SPEED_DEG_S * DT * CAL.DESIGN_US_PER_DEG
        ahead = L.LASER_ALIGN_MAX_AHEAD_DEG * CAL.DESIGN_US_PER_DEG
        lo, hi = L.LASER_SERVO_FIRST_RUN_US
        target, moving = self.pose[axis], False
        while True:
            for ch in self.keys():
                if ch == "q":
                    raise Stop()
                if ch in JOG_KEYS:
                    target += JOG_KEYS[ch] * CAL.DESIGN_US_PER_DEG
                elif ch == " ":
                    target = self.pose[axis]
                elif ch in "\r\n":
                    return self.pose[axis]
                target = min(max(target, self.pose[axis] - ahead, lo), self.pose[axis] + ahead, hi)
            self.pose[axis] += max(-step, min(step, target - self.pose[axis]))
            self.tick("align", axis)
            now_moving = abs(target - self.pose[axis]) > 1e-9
            if moving and not now_moving:
                print(f"      {axis} at {self.pose[axis]:.1f} us")
            moving = now_moving

    def identify(self, axis):
        """Wiggle this axis' channel; the student says which servo moved. Raises WrongServo."""
        base = self.pose[axis]
        amp = L.LASER_ALIGN_IDENT_DEG * CAL.DESIGN_US_PER_DEG
        while True:
            for _ in range(2):
                self.glide(axis, base + amp, "ident")
                self.glide(axis, base - amp, "ident")
            self.glide(axis, base, "ident")
            print("      Which servo moved?  u = the UPPER one (up-down), l = the LOWER one (left-right), "
                  "r = show again")
            ans = self.wait_key("ulr", "ident", axis)
            if ans != "r":
                break
        if ans != EXPECT[axis]:
            raise WrongServo(f"ch{CHANNELS[axis]} moved the {'UPPER' if ans == 'u' else 'LOWER'} servo, but "
                             f"hw/limits.py has ch{CHANNELS[axis]} = {axis} ({SERVO[axis]})")

    def direction(self, axis, base_us):
        """Move +LASER_ALIGN_CHECK_DEG of design pulse, ask which way it went; back to base. Returns +1 / -1."""
        out = base_us + L.LASER_ALIGN_CHECK_DEG * CAL.DESIGN_US_PER_DEG
        while True:
            self.glide(axis, out, "check")
            print(f"      Did the laser module turn {WORD[axis]}?  y = yes, n = no (the other way), r = show again")
            ans = self.wait_key("ynr", "check", axis)
            self.glide(axis, base_us, "check")
            if ans != "r":
                return 1 if ans == "y" else -1


def run_align(a):
    """Both axes on Aligner `a`; returns (data for hw/laser_calib.json or None, exit reason)."""
    data = {}
    try:
        for n, axis in enumerate(("pan", "tilt"), 1):
            print(f"[{n}/2] {SERVO[axis]}: first a short wiggle")
            a.identify(axis)
            print(f"      move it until {BORESIGHT[axis]}")
            print("      a / d = +1 / -1 deg, A / D = +5 / -5 deg, space = stop, Enter = record, q = quit")
            us = a.jog(axis)
            print(f"      recorded {axis} boresight = {us:.1f} us ({us - CENTER_US:+.1f} us from the centre)")
            sign = a.direction(axis, us)
            data[axis] = {"boresight_us": round(us, 2), "direction": sign,
                          "check_deg": L.LASER_ALIGN_CHECK_DEG, "pose": BORESIGHT[axis]}
            print(f"      {axis} direction {'+' if sign > 0 else '-'} (more pulse = "
                  f"{WORD[axis].lower() if sign > 0 else 'the other way'})")
    except Stop:
        return None, "quit"
    except WrongServo as e:
        print(f"Stopped, nothing saved: {e}.")
        print("  The plugs are the other way round: with J7 (servo power) OFF, swap the servo plugs on "
              "ch0 and ch1 (lower = ch0, upper = ch1), then run this again.")
        return None, f"wrong servo: {e}"
    except KeyboardInterrupt as e:
        return None, f"stopped ({str(e) or 'Ctrl-C'})"
    return data, "normal"


def _interrupt(signum, frame):
    raise KeyboardInterrupt(f"signal {signum}")


class TerminalKeys:
    """Single key presses without Enter (cbreak; Ctrl-C still works). Call = keys pressed so far."""

    def __enter__(self):
        import termios
        import tty
        self.fd = sys.stdin.fileno()
        self.saved = termios.tcgetattr(self.fd)
        tty.setcbreak(self.fd)
        return self

    def __call__(self):
        import os
        import select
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


def confirm_laser_off(keys) -> bool:
    print("Laser module power OFF (unplugged, or the arm switch OFF)?  y = yes, any other key = stop")
    while True:
        k = keys()
        if k:
            return k[0] == "y"
        time.sleep(DT)


def main(argv=None, bus=None, keys=None, model_path="/proc/device-tree/model") -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--dry-run", action="store_true", help="fake PCA9685 registers, no hardware")
    p.add_argument("--release", action="store_true", help="stop holding: ch0 / ch1 full OFF")
    p.add_argument("--start-us", type=float, default=CENTER_US,
                   help="first pulse when ch0 / ch1 hold nothing (default 1500 = centre; the servo jumps there)")
    p.add_argument("--calib", default=str(CAL.LASER_CALIB_PATH), help="output file")
    p.add_argument("--run-id", default=None, help="log name (default <date>-<HHMM>-laser-align)")
    p.add_argument("--out-dir", default=None, help="log folder (default logs/runs; dry run: a temp folder)")
    a = p.parse_args(argv)
    lo, hi = L.LASER_SERVO_FIRST_RUN_US
    if not lo <= a.start_us <= hi:
        p.error(f"--start-us must be inside {lo:g}..{hi:g}")
    if not a.dry_run and not P.on_jetson(model_path):
        print("Refusing: not a Jetson (use --dry-run)")
        return 1
    if bus is None:
        bus = P.FakeBus() if a.dry_run else P.open_bus(P.BUS)
    drv = P.PCA9685Servos(bus, P.ADDRESS, (L.LASER_PAN_CH, L.LASER_TILT_CH), L.LASER_SERVO_FIRST_RUN_US)
    if a.release:
        r = drv.close()
        kept = f" (kept awake: ch {r['others_pulsing']} still pulsing)" if r["others_pulsing"] else ""
        print(f"Released ch0 / ch1: {r['released']}, chip asleep {r['asleep']}{kept}"
              + (f", errors {r['errors']}" if r["errors"] else ""))
        return 0 if r["released"] == [0, 1] and not r["errors"] else 1
    if keys is None:
        with TerminalKeys() as k:
            return _run(a, bus, drv, k)
    return _run(a, bus, drv, keys)


def _run(a, bus, drv, keys) -> int:
    if not confirm_laser_off(keys):
        print("Stopped before any pulse: turn the laser module power OFF first.")
        return 1
    try:
        st = drv.start(adopt=True)
    except (OSError, P.PCA9685Error) as e:
        print(f"Refusing to run: PCA9685 0x{P.ADDRESS:02X} on bus {P.BUS}: {e}")
        return 1
    held = {ax: st["adopted"].get(ch) for ax, ch in CHANNELS.items()}
    pose = {ax: (us if us is not None else a.start_us) for ax, us in held.items()}
    run_id = a.run_id or time.strftime("%Y-%m-%d-%H%M") + "-laser-align" + ("-dry" if a.dry_run else "")
    out_dir = a.out_dir or (tempfile.mkdtemp(prefix="laser-align-dry-") if a.dry_run else None)
    settings = {"tool": "tools/laser_align.py", "dry_run": a.dry_run, "channels": CHANNELS,
                "pulse_band_us": list(L.LASER_SERVO_FIRST_RUN_US), "jog_speed_deg_s": L.LASER_ALIGN_SPEED_DEG_S,
                "max_ahead_deg": L.LASER_ALIGN_MAX_AHEAD_DEG, "check_deg": L.LASER_ALIGN_CHECK_DEG,
                "ident_deg": L.LASER_ALIGN_IDENT_DEG, "servos": SERVO,
                "design_us_per_deg": CAL.DESIGN_US_PER_DEG, "held_us": held, "start_us": a.start_us,
                "calib_path": a.calib, "laser_power_off_confirmed": True,
                "chip": {k: st[k] for k in ("before", "after", "mode", "others_pulsing")}}
    log = RunLogger(run_id, out_dir=out_dir, extra_fields=EXTRA_FIELDS, settings=settings)
    print(f"PCA9685: {st['mode']}; ch0 / ch1 "
          + ("picked up the held pulses " if all(v is not None for v in held.values()) else "start at ")
          + f"pan {pose['pan']:.1f} us, tilt {pose['tilt']:.1f} us"
          + (f"; other channels pulsing: {st['others_pulsing']}" if st["others_pulsing"] else ""))
    summary, data = {}, None
    aligner = Aligner(drv, log, keys, pose)
    old = {s: signal.signal(s, _interrupt) for s in (signal.SIGTERM, signal.SIGHUP)}
    try:
        try:
            if any(v is None for v in held.values()):          # nothing held: the first pulse jumps
                for _ in range(1 + round(JUMP_SETTLE_S / DT)):
                    aligner.tick("jump")
            data, summary["exit"] = run_align(aligner)
        except KeyboardInterrupt as e:
            data, summary["exit"] = None, f"stopped ({str(e) or 'Ctrl-C'})"
    except Exception as e:
        data, summary["exit"] = None, f"exception {type(e).__name__}: {e}"
        print(f"FAIL  {type(e).__name__}: {e}. No new command: the servos hold the last pulse (J7 = stop).")
    finally:
        for s, h in old.items():
            signal.signal(s, h)
        saved = False
        if data is not None and summary["exit"] == "normal":
            out = {"created": time.strftime("%Y-%m-%d %H:%M"), "run_id": run_id,
                   "note": "boresight_us = pulse with the laser square to the board (pan / tilt 0, by eye); "
                           "direction = +1 if more pulse turns it right (pan) / up (tilt); slope = design "
                           "until the stage-3 laser grid (src/sensing/calib.py)", **data}
            try:
                summary["calib"] = CAL.make_laser_calib(out)
                Path(a.calib).write_text(json.dumps(out, indent=1) + "\n")
                saved = True
            except ValueError as e:
                summary["calib_error"] = str(e)
                print(f"Not saved: {e}")
        summary.update({"saved": saved, "data": data, "ticks": aligner.ticks, "clipped": aligner.cut,
                        "driver_clipped": drv.clipped, "readback_mismatches": drv.readback_mismatches,
                        "final_us": aligner.pose, "t0_monotonic_s": aligner.t0})
        log.close(summary)
        if hasattr(bus, "close"):
            bus.close()
    if saved:
        print(f"Saved {a.calib}: pan {data['pan']['boresight_us']:.1f} us ({data['pan']['direction']:+d}), "
              f"tilt {data['tilt']['boresight_us']:.1f} us ({data['tilt']['direction']:+d})")
    else:
        print(f"Nothing saved ({summary['exit']}).")
    print(f"log: {log.csv_path}")
    print("ch0 / ch1 keep holding. To stop holding: .venv/bin/python tools/laser_align.py --release")
    return 0 if summary["exit"] == "normal" and saved else 1


if __name__ == "__main__":
    sys.exit(main())
