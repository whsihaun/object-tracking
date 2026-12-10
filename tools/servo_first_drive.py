#!/usr/bin/env python3
"""First drive of servos on PCA9685 #1 (Jetson; ch0 laser pan, ch1 laser tilt by default). The student runs it.

AGENTS.md 3-1: the agent does not run this on hardware. The student runs it next to the rig and hands
over the printed summary and the log. Every step waits for Enter; Ctrl+C at any prompt or during a glide
releases every driven servo (full OFF) and puts the PCA9685 to sleep.

    .venv/bin/python tools/servo_first_drive.py                         # real run, ch0 + ch1 (Jetson only)
    .venv/bin/python tools/servo_first_drive.py --channels 10           # real run, ch10 only
    .venv/bin/python tools/servo_first_drive.py --dry-run --no-wait     # fake registers, no hardware

--channels picks the servo channels (any of 0..14; ch15 is the laser switch and is refused). It was added
on 2026-12-10 for the student's comparison: ch0 / ch1 (JetBot camera servos, PWM or not unknown) did not
move, so one MG90S on ch10 checks the chip, the servo power and the PWM output on its own.

--swing-us N sets the glide to centre +/- N us (default 100, about +/-9 deg; from 5, about one PCA9685
count, up to the LASER_SERVO_FIRST_RUN_US band around the centre, which the student widened to the whole
MG90S range on 2026-12-11 01:37). The band in hw/limits.py still clips every command. Step 1 still sends
the centre at once: how far a servo jumps there depends on where it rests, which no swing can limit (a
hobby servo reports no position).

Fail-safe band: only the laser servo channels (ch0 pan, ch1 tilt; hw/limits.py owner table) get the wide
swing. Every other channel (the target mover on ch12 / ch13, or a servo plugged anywhere else) is cut
further, before the driver, to the part of both mover joint ranges that is symmetric around the centre
(about +/-20 deg): a mover servo on an unexpected channel then still stays inside its wedges, even if it
turns the other way (mover/target_mover.py keeps unchecked servos symmetric for the same reason).

--cycles N repeats the out-and-back swing N times per glide (default 1). --together glides every chosen
channel at the same time, one command each per 20 ms period, in one step after the one-by-one centring
(the student asked on 2026-12-10 to watch all servos at once). The centring stays one channel per step:
that fast jump is the large one.

Steps, for the chosen channels c1..ck
  0      read-only checks: Jetson board, 0x40 answers on bus 7, ch15 (laser) and every channel not
         chosen are full OFF. Any failure -> exit 1 before the first write. Then 50 Hz prescale and
         wake, the chosen channels still full OFF.
  1..k   c_i -> LASER_SERVO_CENTER_US, one channel per step
  k+1..  c_i glide: centre -> (centre + swing -> centre - swing) x cycles -> centre, one channel per step
         (--together: one step k+1 for all channels at once)
  last   release every chosen channel (full OFF), sleep, read-only post-check of all 16 channels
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
from mover import target_mover as M                          # noqa: E402  (servo ranges only, no hardware)
from src import pca9685 as P                                 # noqa: E402
from src.logger import RunLogger                             # noqa: E402

DT_S = 1.0 / P.SERVO_FREQ_HZ                                 # one command per PWM period
SWING_MIN_US = 5.0                                           # about one PCA9685 count (4.88 us at 50 Hz)
CYCLES_MAX = 20                                              # 20 x 4 s = 80 s at the default swing
MOVER_CHANNELS = (L.MOVER_LOWER_CH, L.MOVER_UPPER_CH)       # target mover servos on PCA9685 #1 (2026-12-11 03:26)
WIDE_CHANNELS = (L.LASER_PAN_CH, L.LASER_TILT_CH)            # the only channels allowed the wide swing
EXTRA_FIELDS = ("step", "ch", "cmd_us", "applied_us", "clipped", "counts", "readback_ok")
NAMES = {P.PAN_CH: "ch0 (pan)", P.TILT_CH: "ch1 (tilt)"}


def name(ch: int) -> str:
    return NAMES.get(ch, f"ch{ch} (mover)" if ch in MOVER_CHANNELS else f"ch{ch}")


on_jetson = P.on_jetson                                      # PCA9685 #1 on bus 7 exists only there


def parse_channels(text: str) -> tuple[int, ...]:
    """'0,1' -> (0, 1). Each of 0..14, no repeats; ch15 (laser switch) is refused."""
    chans = tuple(int(x) for x in text.split(",") if x.strip() != "")
    if not chans or len(set(chans)) != len(chans) or any(not 0 <= ch <= 14 for ch in chans):
        raise ValueError(f"--channels {text!r}: give distinct channels from 0..14 (ch15 is the laser switch)")
    return chans


def parse_swing(text: str, center: float, low: float, high: float) -> float:
    """'30' -> 30.0. From SWING_MIN_US up to the hw/limits.py band around the centre; it never widens it."""
    try:
        swing = float(text)
    except ValueError:
        swing = math.nan                                     # nan fails the range check below
    top = min(center - low, high - center)
    if not SWING_MIN_US <= swing <= top:
        raise ValueError(f"--swing-us {text!r}: give {SWING_MIN_US:g}..{top:g} us (hw/limits.py band "
                         f"{low:g}..{high:g} us around {center:g} us)")
    return swing


def mover_band_us(center_us: float) -> tuple[float, float]:
    """Pulse band for the mover channels: both joint ranges (hw/limits.py, as servo angles from
    mover/target_mover.py), cut to the part symmetric around the 90 deg centre. MG90S pulse map as on the
    Pi (MOVER_PULSE_US over 0..180 deg, linear like ServoKit)."""
    (lower, upper), _ = M.servo_ranges(True)
    half_deg = min(90.0 - lower[0], lower[1] - 90.0, 90.0 - upper[0], upper[1] - 90.0)
    p0, p1 = L.MOVER_PULSE_US
    us_per_deg = (p1 - p0) / 180.0
    if abs(p0 + 90.0 * us_per_deg - center_us) > 1e-9 or half_deg <= 0:
        raise ValueError(f"mover band: centre {center_us} us is not 90 deg, or no room around it")
    return center_us - half_deg * us_per_deg, center_us + half_deg * us_per_deg


def parse_cycles(text: str) -> int:
    """'3' -> 3. A whole number from 1 to CYCLES_MAX."""
    if not text.strip().isdigit() or not 1 <= int(text) <= CYCLES_MAX:
        raise ValueError(f"--cycles {text!r}: give a whole number from 1 to {CYCLES_MAX}")
    return int(text)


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
    ap.add_argument("--channels", default=f"{P.PAN_CH},{P.TILT_CH}", help="servo channels, e.g. 10 or 0,1")
    ap.add_argument("--swing-us", default="100", help="glide to centre +/- this many us (5..100, default 100)")
    ap.add_argument("--cycles", default="1", help=f"swings out and back per glide (1..{CYCLES_MAX}, default 1)")
    ap.add_argument("--together", action="store_true", help="after the one-by-one centring, glide every chosen "
                    "channel at the same time in one step")
    ap.add_argument("--dry-run", action="store_true", help="fake PCA9685 registers, no hardware")
    ap.add_argument("--no-wait", action="store_true", help="do not wait for Enter (only with --dry-run)")
    ap.add_argument("--run-id", default=None, help="log name (default: <date>-<HHMM>-servo-first)")
    ap.add_argument("--out-dir", default=None, help="log folder (default logs/runs; dry run: a temp folder)")
    a = ap.parse_args(argv)
    center, (low, high) = L.LASER_SERVO_CENTER_US, L.LASER_SERVO_FIRST_RUN_US
    try:
        chans = parse_channels(a.channels)
        swing = parse_swing(a.swing_us, center, low, high)
        cycles = parse_cycles(a.cycles)
        mover_lo, mover_hi = mover_band_us(center)
    except ValueError as e:
        out(str(e))
        return 2
    if a.no_wait and not a.dry_run:
        out("--no-wait is only for --dry-run: on hardware every step waits for the person at the rig.")
        return 2
    if wait is None:
        wait = (lambda msg: out(msg)) if a.no_wait else (lambda msg: input(msg + "\n  [Enter] "))
    names = ", ".join(name(ch) for ch in chans)

    # --- step 0: read-only checks, nothing is written before all of them pass --------------------
    if not a.dry_run and not on_jetson(model_path):
        out("Refusing to run: this is not a Jetson. On the Raspberry Pi, 0x40 ch0 / ch1 are the target mover.")
        return 1
    if bus is None:
        bus = P.FakeBus() if a.dry_run else P.open_bus(P.BUS)
    drv = P.PCA9685Servos(bus, P.ADDRESS, chans, L.LASER_SERVO_FIRST_RUN_US)
    try:
        regs = {"mode1": drv.read(P.MODE1), "mode2": drv.read(P.MODE2), "prescale": drv.read(P.PRE_SCALE)}
        states = {ch: drv.read_channel(ch) for ch in range(16)}
    except OSError as e:
        out(f"FAIL  no answer from 0x{P.ADDRESS:02X} on bus {P.BUS}: {e}. Check `i2cdetect -y -r 7`; nothing written.")
        return 1
    out(f"PCA9685 0x{P.ADDRESS:02X} bus {P.BUS}: MODE1 0x{regs['mode1']:02X} MODE2 0x{regs['mode2']:02X} "
        f"PRE_SCALE {regs['prescale']}")
    for ch in sorted(set(chans) | {P.LASER_CH}):
        out(f"  ch{ch}: {states[ch]}")
    if not states[P.LASER_CH]["full_off"]:
        out("FAIL  ch15 (laser switch) is not full OFF. Turn J10 OFF and power-cycle the PCA9685; nothing written.")
        return 1
    live = [ch for ch in range(15) if ch not in chans and not states[ch]["full_off"]]
    if live:
        hint = (" The target mover holds its pose between runs: `.venv/bin/python mover/target_mover.py --release`."
                if set(live) & set(MOVER_CHANNELS) else "")
        out(f"FAIL  channel(s) {live} not chosen but not full OFF (a pulse may be going out); nothing written.{hint}")
        return 1

    run_id = a.run_id or time.strftime("%Y-%m-%d-%H%M") + ("-servo-dryrun" if a.dry_run else "-servo-first")
    out_dir = a.out_dir or (tempfile.mkdtemp(prefix="servo-dryrun-") if a.dry_run else None)
    speed = L.LASER_SERVO_FIRST_RUN_SPEED_US_S
    up, down = center + swing, center - swing
    # per channel (high, low): every channel but the laser servos kept inside the mover band (fail-safe)
    swing_of = {ch: (up, down) if ch in WIDE_CHANNELS else (min(up, mover_hi), max(down, mover_lo))
                for ch in chans}
    seqs = {ch: swing_of[ch] * cycles + (center,) for ch in chans}
    settings = {"dry_run": a.dry_run, "channels": list(chans), "bus": P.BUS, "address": P.ADDRESS,
                "freq_hz": P.SERVO_FREQ_HZ, "prescale": drv.prescale, "tick_us": drv.tick_us,
                "osc_hz_assumed": P.OSC_HZ, "center_us": center, "limits_us": [low, high],
                "swing_us": swing, "cycles": cycles, "together": a.together, "speed_us_s": speed,
                "mover_channels": [ch for ch in chans if ch in MOVER_CHANNELS], "mover_band_us": [mover_lo, mover_hi],
                "wide_channels": [ch for ch in chans if ch in WIDE_CHANNELS],
                "targets_us": {str(ch): list(swing_of[ch]) for ch in chans}, "dt_s": DT_S, "registers_before": regs,
                "channels_before": {str(k): v for k, v in states.items()}}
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
            out(f"  WARNING {name(ch)}: {us:.1f} us clipped to {r['applied_us']:.1f} us")
        log.log({"t": round(time.monotonic() - t0, 4), "tick": tally["commands"], "laser_on": 0,
                 "step": step, **{k: r[k] for k in ("ch", "cmd_us", "applied_us", "clipped", "counts", "readback_ok")}})

    def glide(step, chs):
        """Each channel in chs follows its own target sequence (seqs); all get a command in the same 20 ms period."""
        here = {ch: drv.last_us[ch] for ch in chs}
        for j in range(len(seqs[chs[0]])):
            pts = {ch: glide_points(here[ch], seqs[ch][j], speed) for ch in chs}
            n = max(len(p) for p in pts.values())
            next_t = time.monotonic()
            for i in range(n):
                for ch in chs:                                # a shorter glide holds its target meanwhile
                    command(step, ch, pts[ch][min(i, len(pts[ch]) - 1)])
                next_t += DT_S
                time.sleep(max(0.0, next_t - time.monotonic()))
            here = {ch: seqs[ch][j] for ch in chs}
            out("  " + ", ".join(f"{name(ch)} at {here[ch]:.0f}" for ch in chs) + " us")

    k = len(chans)
    last = k + 2 if a.together else 2 * k + 1                # the release step
    for ch in chans:
        if swing_of[ch] != (up, down):
            out(f"  {name(ch)}: glide kept to {swing_of[ch][1]:.0f}..{swing_of[ch][0]:.0f} us, the part of the mover "
                f"joint limits symmetric around {center:.0f} us ({mover_lo:.0f}..{mover_hi:.0f} us, direction unchecked; "
                "only ch0 / ch1 get the wide swing)")
    swings = f"{up:.0f} -> {down:.0f}" if cycles == 1 else f"({up:.0f} -> {down:.0f}) x {cycles}"
    glide_text = (f"glide {center:.0f} -> {swings} -> {center:.0f} us at {speed:.0f} us/s "
                  f"(about {4 * cycles * swing / speed:.1f} s)")
    try:
        wait(f"Before step 0: J10 (laser rail) OFF, J7 (servo power) OFF, brown wire on the GND row. In step 1 each "
             f"servo on {names} jumps at once from where it rests to {center:.0f} us: nothing mounted on it may hit "
             "or pull. Enter = set 50 Hz and wake the PCA9685 (no pulse yet).")
        st = drv.start()
        out(f"step 0  awake: MODE1 0x{st['after']['mode1']:02X}, PRE_SCALE {st['after']['prescale']} "
            f"({1e6 / (4096 * drv.tick_us):.2f} Hz, {drv.tick_us:.3f} us per count)")
        nxt = f"step 1: {name(chans[0])} to {center:.0f} us"
        wait(f"Turn J7 (servo power) ON now. The servos must stay still (no pulse yet). Enter = {nxt}.")
        first_glide = (f"step {k + 1}: {names} together, {glide_text}" if a.together
                       else f"step {k + 1}: {name(chans[0])} {glide_text}")
        for i, ch in enumerate(chans, start=1):
            command(i, ch, center)
            nxt = f"step {i + 1}: {name(chans[i])} to {center:.0f} us" if i < k else first_glide
            wait(f"step {i} sent. Expect: {name(ch)} moved once (fast) and now holds. Enter = {nxt}.")
        release = f"step {last}: release every servo (no pulse) and sleep"
        if a.together:
            glide(k + 1, chans)
            wait(f"step {k + 1} done. Expect: {names} turned a little one way, then the other, slowly, all at the "
                 f"same time. Enter = {release}.")
        else:
            for i, ch in enumerate(chans, start=k + 1):
                glide(i, (ch,))
                nxt = f"step {i + 1}: {name(chans[i - k])} {glide_text}" if i < 2 * k else release
                wait(f"step {i} done. Expect: {name(ch)} turned a little one way, then the other, slowly. "
                     f"Enter = {nxt}.")
        summary["exit"] = "normal"
    except KeyboardInterrupt:
        summary["exit"] = "Ctrl+C"
        out("\nCtrl+C: releasing every servo.")
    except SystemExit as e:
        summary["exit"] = f"signal (exit {e.code})"
        out("\nSignal: releasing every servo.")
    except Exception as e:                                    # stop at the first anomaly (AGENTS.md 5-1)
        summary["exit"] = f"exception {type(e).__name__}: {e}"
        out(f"\nFAIL  {type(e).__name__}: {e}. Releasing every servo.")
    finally:
        closed = drv.close()
        for s, h in old.items():
            signal.signal(s, h)
        # read-only post-check: all 16 channels full OFF, chip asleep with the fixed MODE1 value
        try:
            post = {ch: drv.read_channel(ch) for ch in range(16)}
            post_mode1 = drv.read(P.MODE1)
            post_ok = (all(s["full_off"] for s in post.values())
                       and (post_mode1 & ~P.MODE1_RESTART & 0xFF) == P.MODE1_ASLEEP and not closed["errors"])
        except OSError as e:
            post, post_mode1, post_ok = {}, None, False
            closed["errors"].append(f"post-check read: {e}")
        summary.update({"commands": tally["commands"], "clipped": tally["clipped"],
                        "distinct_counts": len(tally["distinct_counts"]),
                        "readback_mismatches": drv.readback_mismatches, "close": closed,
                        "post_mode1": post_mode1, "post_channels": {str(c): s for c, s in post.items()},
                        "post_ok": post_ok})
        log.close(summary)
        if bus is not None and hasattr(bus, "close"):
            bus.close()

    # AGENTS.md 5-4: a normal exit means something only if commands went out and changed
    ran = tally["commands"] > 0 and summary["distinct_counts"] > 2
    ok = summary["exit"] == "normal" and post_ok and ran and drv.readback_mismatches == 0
    out(f"step {last}  released {closed['released']}, asleep {closed['asleep']}, "
        f"errors {closed['errors'] or 'none'}")
    out(f"summary: channels {list(chans)} | exit {summary['exit']} | commands {tally['commands']} | "
        f"clipped {tally['clipped']} | distinct (ch, counts) {summary['distinct_counts']} | "
        f"read-back mismatches {drv.readback_mismatches} | post-check {'PASS' if post_ok else 'FAIL'}"
        + ("" if post_mode1 is None else f" (MODE1 0x{post_mode1:02X})"))
    out(f"log: {log.csv_path}")
    out(f"RESULT {'PASS' if ok else 'FAIL'}" + ("" if a.dry_run else " -- now turn J7 (servo power) OFF."))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(run())
