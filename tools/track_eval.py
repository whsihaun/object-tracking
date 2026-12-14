#!/usr/bin/env python3
"""Tracking metrics of a track_run camera log over the target mover's play phase (logs/experiments/
2026-12-13-tracking-ablation.md, section 1).

    .venv/bin/python tools/track_eval.py logs/runs/<run>-cam-orin.csv logs/runs/<time>-mover-<pattern>-orin.csv [...]

Arguments come in pairs (camera log, mover log of the same run). Window = the mover's rows with phase
"play", turned into the Jetson's monotonic clock by the mover summary's t0_monotonic_s; camera frames go
there by the run summary's t0_monotonic_s + frame_ts (the same clock, AGENTS.md 4-4). Per window:
  frames        camera frames in the window
  ball          frames with a ball detection
  laser_on      frames with the laser ON
  pairs         laser ON, ball and spot found: the error is measured (spot - ball centre, ball scale mm)
  spot_missed   laser ON and ball found, but no spot (a miss candidate, counted apart)
  err_rms_mm    RMS of the pairs' error; hit = share of pairs within r = 20 mm (calib.HIT_RADIUS_MM)
  hit_all       hits / (pairs + spot_missed): a laser-ON frame without a spot counted as a miss
"""

from __future__ import annotations

import csv
import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from src.sensing import calib as CAL  # noqa: E402


def _f(x):
    try:
        v = float(x)
        return v if math.isfinite(v) else None
    except (TypeError, ValueError):
        return None


def _on(x) -> bool:
    return str(x).strip() in ("1", "True", "true")


def summary(path: Path) -> dict:
    return json.loads(path.with_suffix(".json").read_text())["summary"]


def play_window(mover_csv: Path) -> tuple:
    t0 = summary(mover_csv)["t0_monotonic_s"]
    ts = [float(r["t"]) for r in csv.DictReader(open(mover_csv)) if r["phase"] == "play"]
    if not ts:
        raise ValueError(f"{mover_csv}: no play phase")
    return t0 + ts[0], t0 + ts[-1]


def evaluate(cam_csv: Path, mover_csv: Path) -> dict:
    a, b = play_window(mover_csv)
    return evaluate_window(cam_csv, a, b)


def evaluate_window(cam_csv: Path, a: float, b: float) -> dict:
    """The metrics of evaluate() over frames with a <= t0_monotonic_s + frame_ts <= b (the Jetson's monotonic clock)."""
    t0 = summary(cam_csv)["t0_monotonic_s"]
    n = ball = on = missed = 0
    err = []
    for r in csv.DictReader(open(cam_csv)):
        ft = _f(r["frame_ts"])
        if ft is None or not (a <= t0 + ft <= b):
            continue
        n += 1
        det = _on(r["detected"])
        ball += det
        lon = _on(r["laser_on"])
        on += lon
        e = _f(r["err_mm"])
        if lon and det and e is not None:
            err.append(e)
        elif lon and det and not _on(r["spot_detected"]):
            missed += 1
    e = np.array(err)
    return {"window_s": round(b - a, 2), "frames": n, "ball": ball, "laser_on": on, "pairs": len(e), "spot_missed": missed,
            "err_rms_mm": float(np.sqrt(np.mean(e ** 2))) if len(e) else None,
            "err_p95_mm": float(np.percentile(e, 95)) if len(e) else None,
            "hit": float(np.mean(e <= CAL.HIT_RADIUS_MM)) if len(e) else None,
            "hit_all": float(np.sum(e <= CAL.HIT_RADIUS_MM) / (len(e) + missed)) if len(e) + missed else None}


def main(argv=None) -> int:
    args = list(sys.argv[1:] if argv is None else argv)
    if not args or len(args) % 2:
        print(__doc__)
        return 1
    print("| run | window [s] | frames | ball | laser ON | pairs | spot missed | err RMS [mm] | err p95 [mm] | hit (r 20 mm) | hit, missed = miss |")
    print("|---|---|---|---|---|---|---|---|---|---|---|")
    for cam, mover in zip(args[0::2], args[1::2]):
        m = evaluate(Path(cam), Path(mover))
        fmt = lambda v, s: "-" if v is None else format(v, s)
        print(f"| {Path(cam).name.replace('-cam-orin.csv', '')} | {m['window_s']} | {m['frames']} | {m['ball']} | {m['laser_on']} | "
              f"{m['pairs']} | {m['spot_missed']} | {fmt(m['err_rms_mm'], '.2f')} | {fmt(m['err_p95_mm'], '.2f')} | {fmt(m['hit'], '.3f')} | "
              f"{fmt(m['hit_all'], '.3f')} |")
    return 0


if __name__ == "__main__":
    sys.exit(main())
