#!/usr/bin/env python3
"""Hardware-free tests for tools/scan_map.py on synthetic mover and camera logs with a known answer.

    python3 tests/test_scan_map.py          (or: python3 -m pytest tests/test_scan_map.py)

The synthetic camera sees the ball only where q1 - q2 >= 110 deg, frames start 2.000 s after the
camera log start, and the arm follows the commands 80 ms late. The tool must place the frames,
find the seen points and their box, and a clock one scan point off must give a wrong map (control).
"""

from __future__ import annotations

import csv
import io
import contextlib
import json
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))

import scan_map as S                       # noqa: E402

DT, FPS = 0.02, 60.0
MOVER_T0, CAM_START, FIRST_FRAME, LAG = 1000.0, 995.0, 2.0, 0.08
POINTS = [(q1, q2) for i, q1 in enumerate((50.0, 60.0, 70.0, 80.0))
          for q2 in ((-60.0, -50.0, -40.0) if i % 2 == 0 else (-40.0, -50.0, -60.0))]   # snake order
SEEN = {"runs": 0, "frames": 0}


def seen(q1, q2):
    return q1 - q2 >= 110.0


def write(folder, name, fields, rows, head):
    with open(Path(folder, f"{name}.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    Path(folder, f"{name}.json").write_text(json.dumps(head))
    return Path(folder, f"{name}.csv")


def make_logs(folder, with_t0):
    cmd, mrows = [], []                                   # commanded (q1, q2) per 20 ms tick
    cur = (90.0, -90.0)

    def tick(q, phase):
        mrows.append({"t": round(len(mrows) * DT, 4), "phase": phase, "lower_deg": q[0], "upper_deg": q[1] + 180.0})
        cmd.append(q)
    for _ in range(50):
        tick(cur, "hold")
    for p in POINTS:
        for k in range(1, 16):                            # 0.3 s move
            tick((cur[0] + (p[0] - cur[0]) * k / 15, cur[1] + (p[1] - cur[1]) * k / 15), "scan_move")
        for _ in range(25):                               # 0.5 s hold
            tick(p, "scan_hold")
        cur = p
    for _ in range(50):
        tick(cur, "hold")
    mover = write(folder, "m-orin", ["t", "phase", "lower_deg", "upper_deg"], mrows,
                  {"summary": {"t0_monotonic_s": MOVER_T0}})
    crows = []                                            # frames from 3 s before the mover until 1 s after it
    n = int((MOVER_T0 - CAM_START - FIRST_FRAME + len(mrows) * DT + 1.0) * FPS)
    for i in range(n):
        t_abs = CAM_START + FIRST_FRAME + i / FPS
        k = int(np.clip(np.floor((t_abs - LAG - MOVER_T0) / DT), 0, len(cmd) - 1))   # the arm is LAG behind
        q1, q2 = cmd[k]
        vis = seen(q1, q2)
        crows.append({"frame_ts": round(i / FPS, 6), "seq": i + 1, "detected": int(vis),
                      "u_px": round(10 * q1, 3) if vis else "", "v_px": round(-10 * q2, 3) if vis else ""})
    summary = {"t0_monotonic_s": CAM_START + FIRST_FRAME} if with_t0 else {}
    camera = write(folder, "c-orin", ["frame_ts", "seq", "detected", "u_px", "v_px"], crows,
                   {"start_monotonic_s": CAM_START, "summary": summary})
    SEEN["frames"] += n
    return mover, camera


def table_for(mover, camera, first):
    mrows, mhead = S.load(mover)
    crows, _ = S.load(camera)
    cam = (np.array([r["detected"] == "1" for r in crows]), np.array([S._num(r["u_px"]) for r in crows]),
           np.array([S._num(r["v_px"]) for r in crows]), np.array([float(r["frame_ts"]) for r in crows]),
           np.array([int(r["seq"]) for r in crows]))
    return S.point_table(mrows, mhead, cam, first, 0.25), (mrows, mhead, cam)


def wrong(table):
    return [(r["q1"], r["q2"]) for r in table if (r["rate"] == 1.0) != seen(r["q1"], r["q2"])
            or r["rate"] not in (0.0, 1.0)]


def test_known_clock_gives_the_true_map_and_box():
    with tempfile.TemporaryDirectory() as d:
        mover, camera = make_logs(d, with_t0=True)
        table, _ = table_for(mover, camera, CAM_START + FIRST_FRAME)
        assert [(r["q1"], r["q2"]) for r in table] == POINTS and all(r["frames"] >= 14 for r in table), table
        assert wrong(table) == [], wrong(table)
        assert sum(seen(*p) for p in POINTS) == 9 and S.largest_box(table) == ((60.0, 80.0), (-60.0, -50.0), 6)
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            code = S.main([str(mover), str(camera), "--out", str(Path(d, "map.csv"))])
        text = out.getvalue()
        assert code == 0 and "(camera summary t0_monotonic_s)" in text and "q1 60..80, q2 -60..-50 (6 points)" in text, text
        assert len(list(csv.DictReader(open(Path(d, "map.csv"))))) == len(POINTS)
        SEEN["runs"] += 1


def test_motion_match_finds_the_clock_minus_the_lag_and_offset_wins_over_it():
    with tempfile.TemporaryDirectory() as d:
        mover, camera = make_logs(d, with_t0=False)
        _, (mrows, mhead, cam) = table_for(mover, camera, 0.0)
        off, r, r_far = S.motion_match(mrows, mhead, cam, CAM_START, (0.0, 4.0))
        assert abs(off - (FIRST_FRAME - LAG)) <= 0.011 and r > r_far, (off, r, r_far)
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            assert S.main([str(mover), str(camera), "--offset", "2.0"]) == 0
        assert "first frame used: 2.000 s" in out.getvalue() and "(--offset)" in out.getvalue(), out.getvalue()
        SEEN["runs"] += 1
        print(f"    motion match {off:.3f} s (truth {FIRST_FRAME - LAG:.3f}), r {r:.3f} vs {r_far:.3f} elsewhere")


def test_a_clock_one_point_off_gives_a_wrong_map():
    with tempfile.TemporaryDirectory() as d:
        mover, camera = make_logs(d, with_t0=True)
        table, _ = table_for(mover, camera, CAM_START + FIRST_FRAME + 0.8)        # one point period late
        assert wrong(table), "control: the shifted clock must misplace points"
        SEEN["runs"] += 1
        print(f"    clock 0.8 s off: {len(wrong(table))} of {len(table)} points wrong")


def test_zz_preconditions():
    assert SEEN["runs"] == 3 and SEEN["frames"] > 0, SEEN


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
