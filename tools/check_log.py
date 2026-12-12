#!/usr/bin/env python3
"""Check a control-loop CSV log before anyone analyses it (AGENTS.md section 4-5).

A log passes only if all of these hold:
  1. timestamps strictly increase
  2. sample count matches rate x duration (within --count-tol)
  3. the largest gap between samples is below --gap-factor / rate (1.75: a whole lost sample makes
     about 2x; AGENTS.md 4-5, r6 2026-12-13, was 1.5)
  4. if a tick column exists, ticks advance by exactly one per row
  5. no empty or non-numeric cell in the checked columns

Camera logs (a non-empty --seq-col column, written by tools/vision_run.py) are judged by lost
frames instead (AGENTS.md 4-5, r4 2026-12-12): the frame arrival times (--frame-col) take the
place of the row times in 1 and 2, the frame counter advances by exactly one per row (no frame
replaced unread; a stalled loop shows up here), the largest arrival gap is below
--frame-gap-factor x the median arrival gap (one lost frame makes about 2x), and a dropped column,
if present, stays 0. The processing delay (row time - arrival) and the largest row-time gap are
printed as metrics, not judged.

Exit status is 0 for PASS and 1 for VOID, so scripts can stop on a bad log.
Standard library only, so it runs on a fresh Raspberry Pi OS image.

Example:
  python3 tools/check_log.py logs/2026-11-03-step.csv --rate 50
  python3 tools/check_log.py logs/run.csv --rate 100 --time-col t --time-unit s
"""

import argparse
import csv
import math
import sys

UNIT_TO_SECONDS = {"s": 1.0, "ms": 1e-3, "us": 1e-6, "ns": 1e-9}


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Integrity check for a sampled CSV log.")
    p.add_argument("log", help="CSV file with a header row")
    p.add_argument("--rate", type=float, required=True, help="intended sample rate in Hz")
    p.add_argument("--time-col", default="t", help="timestamp column (default: t)")
    p.add_argument("--time-unit", default="s", choices=sorted(UNIT_TO_SECONDS), help="timestamp unit (default: s)")
    p.add_argument("--tick-col", default="tick", help="loop counter column, checked if present (default: tick)")
    p.add_argument("--count-tol", type=float, default=0.01,
                   help="allowed relative difference between actual and expected sample count (default: 0.01)")
    p.add_argument("--gap-factor", type=float, default=1.75,
                   help="largest allowed gap, in sample periods (default: 1.75, AGENTS.md 4-5 r6)")
    p.add_argument("--seq-col", default="seq", help="camera frame counter; a non-empty one = camera log (default: seq)")
    p.add_argument("--frame-col", default="frame_ts", help="camera frame arrival time column (default: frame_ts)")
    p.add_argument("--frame-gap-factor", type=float, default=1.75,
                   help="camera logs: largest allowed arrival gap, in median arrival gaps (default: 1.75)")
    return p.parse_args(argv)


def _is_camera_log(path, seq_col):
    with open(path, newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None or seq_col not in reader.fieldnames:
            return False
        first = next(reader, None)
        return first is not None and first[seq_col] not in ("", None)


def _pct(values, q):
    v = sorted(values)
    return v[min(len(v) - 1, int(round(q * (len(v) - 1))))]


def check_camera(args):
    """AGENTS.md 4-5 (r4): a camera log is VOID only if frames were lost."""
    scale = UNIT_TO_SECONDS[args.time_unit]
    problems, arrive, done, seqs, dropped = [], [], [], [], []
    with open(args.log, newline="") as f:
        reader = csv.DictReader(f)
        for col in (args.frame_col, args.time_col, args.seq_col):
            if col not in reader.fieldnames:
                print(f"VOID  {args.log}: camera log without a '{col}' column")
                return 1
        has_drop = "dropped" in reader.fieldnames
        has_tick = args.tick_col in reader.fieldnames
        ticks = []
        for line_no, row in enumerate(reader, start=2):
            try:
                a, d = float(row[args.frame_col]) * scale, float(row[args.time_col]) * scale
                q = int(row[args.seq_col])
                if not (math.isfinite(a) and math.isfinite(d)):
                    raise ValueError
            except (TypeError, ValueError):
                problems.append(f"line {line_no}: bad frame time / time / seq "
                                f"{row[args.frame_col]!r} / {row[args.time_col]!r} / {row[args.seq_col]!r}")
                continue
            arrive.append(a)
            done.append(d)
            seqs.append(q)
            if has_drop:
                try:
                    dropped.append(int(row["dropped"]))
                except (TypeError, ValueError):
                    problems.append(f"line {line_no}: bad dropped {row['dropped']!r}")
            if has_tick:
                try:
                    ticks.append(int(row[args.tick_col]))
                except (TypeError, ValueError):
                    problems.append(f"line {line_no}: bad tick {row[args.tick_col]!r}")
    n = len(arrive)
    if n < 3:
        print(f"VOID  {args.log}: only {n} usable frames")
        return 1
    gaps = [b - a for a, b in zip(arrive, arrive[1:])]
    back = [i for i, g in enumerate(gaps) if g <= 0]
    if back:
        problems.append(f"frame times do not increase at {len(back)} place(s), first after row {back[0] + 1}")
    duration = arrive[-1] - arrive[0]
    expected = duration * args.rate + 1
    count_err = (n - expected) / expected
    if abs(count_err) > args.count_tol:
        problems.append(f"frame count {n} vs expected {expected:.0f} ({count_err:+.1%}, limit +/-{args.count_tol:.0%})")
    steps = [i for i, (a, b) in enumerate(zip(seqs, seqs[1:])) if b - a != 1]
    if steps:
        problems.append(f"seq does not advance by 1 at {len(steps)} place(s) (frames replaced unread), "
                        f"first after row {steps[0] + 1}")
    if has_drop and any(dropped):
        problems.append(f"dropped column reaches {max(dropped)}")
    if has_tick and len(ticks) == n:
        jumps = [i for i, (a, b) in enumerate(zip(ticks, ticks[1:])) if b - a != 1]
        if jumps:
            problems.append(f"tick does not advance by 1 at {len(jumps)} place(s), first after row {jumps[0] + 1}")
    median_gap = _pct([g for g in gaps if g > 0] or [float("nan")], 0.5)
    max_gap = max(gaps)
    if max_gap > args.frame_gap_factor * median_gap:
        worst = gaps.index(max_gap)
        problems.append(f"largest frame gap {max_gap * 1e3:.1f} ms after row {worst + 1} "
                        f"(limit {args.frame_gap_factor:g} x median {median_gap * 1e3:.2f} ms = "
                        f"{args.frame_gap_factor * median_gap * 1e3:.1f} ms: a frame was lost)")
    delay = [(d - a) * 1e3 for a, d in zip(arrive, done)]
    row_gap = max(b - a for a, b in zip(done, done[1:])) * 1e3
    summary = (f"camera log, judged by frames: n={n} duration={duration:.3f}s expected={expected:.0f} "
               f"median_frame_gap={median_gap * 1e3:.2f}ms max_frame_gap={max_gap * 1e3:.1f}ms "
               f"({max_gap / median_gap:.2f}x) seq_steps_not_1={len(steps)}")
    metrics = (f"metrics (not judged): processing delay median {_pct(delay, 0.5):.2f} ms, p99 {_pct(delay, 0.99):.2f} ms, "
               f"max {max(delay):.2f} ms; largest row-time gap {row_gap:.1f} ms")
    if problems:
        print(f"VOID  {args.log}: {summary}")
        for msg in problems:
            print(f"      - {msg}")
        print(f"      {metrics}")
        return 1
    print(f"PASS  {args.log}: {summary}")
    print(f"      {metrics}")
    return 0


def main(argv=None):
    args = parse_args(argv)
    if _is_camera_log(args.log, args.seq_col):
        return check_camera(args)
    scale = UNIT_TO_SECONDS[args.time_unit]
    problems = []

    with open(args.log, newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None or args.time_col not in reader.fieldnames:
            print(f"VOID  {args.log}: no '{args.time_col}' column (columns: {reader.fieldnames})")
            return 1
        has_tick = args.tick_col in reader.fieldnames
        times, ticks = [], []
        for line_no, row in enumerate(reader, start=2):
            try:
                t = float(row[args.time_col]) * scale
                if not math.isfinite(t):
                    raise ValueError
            except (TypeError, ValueError):
                problems.append(f"line {line_no}: bad timestamp {row[args.time_col]!r}")
                continue
            times.append(t)
            if has_tick:
                try:
                    ticks.append(int(row[args.tick_col]))
                except (TypeError, ValueError):
                    problems.append(f"line {line_no}: bad tick {row[args.tick_col]!r}")

    n = len(times)
    if n < 2:
        print(f"VOID  {args.log}: only {n} usable samples")
        return 1

    period = 1.0 / args.rate
    gaps = [b - a for a, b in zip(times, times[1:])]
    backwards = [i for i, g in enumerate(gaps) if g <= 0]
    if backwards:
        problems.append(f"timestamps do not increase at {len(backwards)} place(s), first after row {backwards[0] + 1}")

    duration = times[-1] - times[0]
    expected = duration * args.rate + 1
    count_err = (n - expected) / expected
    if abs(count_err) > args.count_tol:
        problems.append(f"sample count {n} vs expected {expected:.0f} ({count_err:+.1%}, limit +/-{args.count_tol:.0%})")

    max_gap = max(gaps)
    if max_gap > args.gap_factor * period:
        worst = gaps.index(max_gap)
        problems.append(f"largest gap {max_gap * 1e3:.1f} ms after row {worst + 1} "
                        f"(limit {args.gap_factor * period * 1e3:.1f} ms)")

    if has_tick and len(ticks) == n:
        jumps = [i for i, (a, b) in enumerate(zip(ticks, ticks[1:])) if b - a != 1]
        if jumps:
            problems.append(f"tick does not advance by 1 at {len(jumps)} place(s), first after row {jumps[0] + 1}")

    positive = [g for g in gaps if g > 0]
    mean_rate = (len(positive) / sum(positive)) if positive else float("nan")
    summary = (f"n={n} duration={duration:.3f}s expected={expected:.0f} "
               f"mean_rate={mean_rate:.2f}Hz max_gap={max_gap * 1e3:.1f}ms tick={'yes' if has_tick else 'no'}")

    if problems:
        print(f"VOID  {args.log}: {summary}")
        for msg in problems:
            print(f"      - {msg}")
        return 1
    print(f"PASS  {args.log}: {summary}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
