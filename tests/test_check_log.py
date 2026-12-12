#!/usr/bin/env python3
"""Tests for tools/check_log.py, camera logs judged by lost frames (AGENTS.md 4-5, r4 2026-12-12).

    python3 tests/test_check_log.py          (or: python3 -m pytest tests/test_check_log.py)

Synthetic 60 Hz camera logs with the arrival jitter and processing spikes seen on the rig
(2026-12-12 diagnosis: arrival gaps up to 1.56x the median, processing up to 22 ms) must PASS,
and each kind of lost frame must be VOID (positive controls): a frame missing at the source (one
arrival gap of 2 periods), a frame replaced unread (seq step 2), a non-zero dropped column, and a
short log. Non-camera logs keep the row-time rule (a 34 ms gap at 60 Hz is VOID).
"""

from __future__ import annotations

import contextlib
import csv
import io
import random
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))

import check_log as CL                     # noqa: E402

P = 1 / 60.0
SEEN = {"runs": 0}


def camera_log(n=3600, lost_at=None, seq_jump_at=None, dropped_at=None, seed=1):
    """Arrivals at 60 Hz with +/-1 ms jitter and a few 9 ms-late buffers; processing 6 ms with 20 ms spikes."""
    rng = random.Random(seed)
    rows, k, seq, dropped = [], 0, 1, 0
    for i in range(n):
        if lost_at is not None and i == lost_at:
            k += 1                                       # the source skips a frame: no row, no seq
        a = k * P + rng.uniform(-0.001, 0.001)
        if i % 400 == 200:
            a += 0.009                                   # a late buffer: gap 1.54x, the next one short
        proc = 0.020 if i % 500 == 250 else 0.006 + rng.uniform(0, 0.002)
        if seq_jump_at is not None and i == seq_jump_at:
            seq += 1                                     # a frame replaced before the loop read it
            dropped += 1
        if dropped_at is not None and i == dropped_at:
            dropped += 1
        rows.append({"t": round(a + proc, 6), "tick": i, "frame_ts": round(a, 6), "seq": seq,
                     "dropped": dropped, "proc_ms": round(proc * 1e3, 3)})
        k += 1
        seq += 1
    return rows


def write(rows):
    d = tempfile.mkdtemp(prefix="check-log-test-")
    p = Path(d, "log.csv")
    with open(p, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    return p


def check(path, rate=60, extra=()):
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        code = CL.main([str(path), "--rate", str(rate), *extra])
    SEEN["runs"] += 1
    return code, out.getvalue()


def test_jitter_and_processing_spikes_pass_but_fail_the_row_time_rule():
    p = write(camera_log())
    code, out = check(p)
    assert code == 0 and "judged by frames" in out and "largest row-time gap" in out, out
    t = [r["t"] for r in camera_log()]
    assert max(b - a for a, b in zip(t, t[1:])) > 1.5 * P   # precondition: the old rule would call it VOID
    code_old, out_old = check(p, extra=("--seq-col", "no_such_column", "--gap-factor", "1.5"))
    assert code_old == 1 and "largest gap" in out_old, out_old


def test_each_kind_of_lost_frame_is_void():
    for kw, words in (({"lost_at": 1700}, "a frame was lost"),          # a plain lost frame
                      ({"lost_at": 1800}, "a frame was lost"),          # one next to a late buffer
                      ({"seq_jump_at": 900}, "seq does not advance by 1"),
                      ({"dropped_at": 3000}, "dropped column reaches 1"),
                      ({"n": 2}, "only 2 usable frames")):
        code, out = check(write(camera_log(**kw)))
        assert code == 1 and words in out, (kw, out)
    code, out = check(write(camera_log(n=3600)), rate=30)     # frame count against the stated rate
    assert code == 1 and "frame count" in out, out


def test_non_camera_logs_keep_the_row_time_rule():
    rows = [{"t": round(i * 0.02, 4), "tick": i} for i in range(500)]
    code, out = check(write(rows), rate=50)
    assert code == 0 and "judged by frames" not in out, out
    rows[300:] = [{"t": round(r["t"] + 0.02, 4), "tick": r["tick"]} for r in rows[300:]]    # one 40 ms gap: a lost sample
    code, out = check(write(rows), rate=50)
    assert code == 1 and "largest gap" in out, out


def test_one_slow_tick_passes_a_lost_tick_is_void():
    """r6 (2026-12-13): at 100 Hz one tick 16 ms late (the scout runs' 15.3 / 16.0 ms) passes; a whole lost
    tick (20 ms) is VOID, and so is the 16 ms tick under the old 1.5 factor (positive controls)."""
    base = [{"t": round(i * 0.01, 4), "tick": i} for i in range(3000)]
    for extra_s, want in ((0.006, 0), (0.010, 1)):
        rows = base[:1500] + [{"t": round(r["t"] + extra_s, 4), "tick": r["tick"]} for r in base[1500:]]
        code, out = check(write(rows), rate=100)
        assert code == want, (extra_s, out)
    code, out = check(write(rows[:0] + base[:1500] + [{"t": round(r["t"] + 0.006, 4), "tick": r["tick"]} for r in base[1500:]]),
                      rate=100, extra=("--gap-factor", "1.5"))
    assert code == 1 and "largest gap" in out, out
    mover_like = [{"t": round(i * 0.02, 4), "tick": i, "frame_ts": "", "seq": ""} for i in range(100)]
    code, out = check(write(mover_like), rate=50)            # empty seq column: not a camera log
    assert code == 0 and "judged by frames" not in out, out


def test_rig_logs():
    """The 2026-12-12 01:12 camera log (VOID by row time, 0 frames dropped) and the 01:15 mover log."""
    cam = ROOT / "logs/runs/2026-12-12-0112-int3-cam-orin.csv"
    mover = ROOT / "logs/runs/2026-12-12-0115-mover-wide-orin.csv"
    if not cam.exists():
        print("    (rig logs not present, skipped)")
        return
    code, out = check(cam)
    assert code == 0 and "seq_steps_not_1=0" in out, out
    code, out = check(mover, rate=50)
    assert code == 0 and "judged by frames" not in out, out
    slow = ROOT / "logs/runs/2026-12-13-0110-abl-kf_lag-s1-ctrl-orin.csv"      # one 15.3 ms gap: PASS under r6
    lost = ROOT / "logs/runs/2026-12-13-0030-track-ff-parallax2-ctrl-orin.csv"  # one 20.3 ms gap: VOID
    if slow.exists() and lost.exists():
        code, out = check(slow, rate=100)
        assert code == 0 and "max_gap=15.3ms" in out, out
        code, out = check(lost, rate=100)
        assert code == 1 and "largest gap 20.3 ms" in out, out


def test_zz_preconditions():
    assert SEEN["runs"] >= 10, SEEN
    print(f"    {SEEN['runs']} checker runs")


if __name__ == "__main__":
    tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_") and callable(f)]
    failed = 0
    for name, fn in tests:
        try:
            fn()
            print(f"PASS  {name}")
        except Exception as e:                            # report every test, then exit 1
            failed += 1
            print(f"FAIL  {name}: {type(e).__name__}: {e}")
    print(f"{len(tests) - failed}/{len(tests)} passed")
    sys.exit(1 if failed or not tests else 0)
