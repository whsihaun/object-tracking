#!/usr/bin/env python3
"""One command for a tracking run against the target mover: tools/track_run.py first, then after
--mover-delay seconds mover/target_mover.py <pattern> --direction-checked, both as child processes.

    .venv/bin/python tools/track_with_mover.py --pattern wide_x2 -- --run-id <id> --mode kf_lag --beam on ...
    .venv/bin/python tools/track_with_mover.py --pattern rand_sweep --seed 201 -- --run-id <id> ...

Everything after `--` goes to track_run.py unchanged. --seed goes to the mover (a random pattern needs
one, the others refuse it, as target_mover.py does; checked here before anything starts). The mover stays a separate process (AGENTS.md
section 0 / 8): this tool only starts and stops the two, it reads neither log.

Stop: Ctrl-C in this terminal reaches all three processes (one process group): track_run switches the
laser OFF (safety.LaserGuard) and the mover goes back slowly to its start pose (its own Ctrl-C), then this
tool waits for both. If one child ends with an error, the other gets SIGINT (the same way out). The mover
is not started if track_run is already gone after the delay.
"""

from __future__ import annotations

import argparse
import signal
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from mover.target_mover import RAND_SWEEPS          # noqa: E402

TRACK = ROOT / "tools" / "track_run.py"
MOVER = ROOT / "mover" / "target_mover.py"
WAIT_AFTER_STOP_S = 60.0      # the mover's slow way back after Ctrl-C fits in this


def _stop(p: subprocess.Popen, name: str) -> None:
    if p.poll() is None:
        print(f"[track_with_mover] stopping {name} (SIGINT)", flush=True)
        p.send_signal(signal.SIGINT)


def _wait(procs: dict, timeout_s: float) -> None:
    end = time.monotonic() + timeout_s
    for name, p in procs.items():
        try:
            p.wait(timeout=max(0.1, end - time.monotonic()))
        except subprocess.TimeoutExpired:
            print(f"[track_with_mover] {name} still running after {timeout_s:g} s: SIGTERM", flush=True)
            p.terminate()
            p.wait()


def mover_args(pattern: str, seed, dry_run: bool) -> list:
    return ([pattern, "--direction-checked"] + (["--seed", str(seed)] if seed is not None else [])
            + (["--dry-run"] if dry_run else []))


def main(argv=None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    track_args = argv[argv.index("--") + 1:] if "--" in argv else []
    own = argv[:argv.index("--")] if "--" in argv else argv
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--pattern", required=True, help="target_mover.py pattern, e.g. wide_x2")
    ap.add_argument("--mover-delay", type=float, default=6.0,
                    help="seconds between starting track_run and the mover (camera start + slew to the ball)")
    ap.add_argument("--seed", type=int, default=None, help="mover seed (random patterns, e.g. rand_sweep)")
    ap.add_argument("--mover-dry-run", action="store_true", help="mover with fake registers (tests)")
    a = ap.parse_args(own)
    if not track_args:
        ap.error("give the track_run.py arguments after --")
    if a.pattern in RAND_SWEEPS and a.seed is None:
        ap.error(f"{a.pattern} is a random pattern: give --seed")
    if a.pattern not in RAND_SWEEPS and a.seed is not None:
        ap.error(f"--seed is for random patterns ({', '.join(RAND_SWEEPS)}), not {a.pattern}")
    py = sys.executable
    procs = {}
    print(f"[track_with_mover] track_run {' '.join(track_args)}", flush=True)
    procs["track_run"] = subprocess.Popen([py, str(TRACK), *track_args], cwd=ROOT)
    try:
        t_end = time.monotonic() + a.mover_delay
        while time.monotonic() < t_end and procs["track_run"].poll() is None:
            time.sleep(0.05)
        if procs["track_run"].poll() is not None:
            rc = procs["track_run"].returncode
            print(f"[track_with_mover] track_run ended (exit {rc}) before the mover started: mover not started", flush=True)
            return rc or 1
        margs = mover_args(a.pattern, a.seed, a.mover_dry_run)
        print(f"[track_with_mover] mover {' '.join(margs)} ({a.mover_delay:g} s after track_run)", flush=True)
        procs["mover"] = subprocess.Popen([py, str(MOVER), *margs], cwd=ROOT)
        while all(p.poll() is None for p in procs.values()):
            time.sleep(0.05)
        for name, p in procs.items():                  # one ended with an error: stop the other
            if p.poll() not in (None, 0):
                for other, q in procs.items():
                    if other != name:
                        _stop(q, other)
        _wait(procs, 1e9 if all(p.returncode in (None, 0) for p in procs.values()) else WAIT_AFTER_STOP_S)
    except KeyboardInterrupt:                           # the children got the same Ctrl-C
        print("[track_with_mover] Ctrl-C: waiting for track_run (laser OFF) and the mover (back to start)", flush=True)
        _wait(procs, WAIT_AFTER_STOP_S)
    codes = {n: p.returncode for n, p in procs.items()}
    print(f"[track_with_mover] exit codes {codes}", flush=True)
    return 0 if all(c == 0 for c in codes.values()) and len(codes) == 2 else 1


if __name__ == "__main__":
    sys.exit(main())
