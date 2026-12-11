#!/usr/bin/env python3
"""Map each held point of a mover scan to what the camera saw (hw/limits.py MOVER_VISIBLE_*).

    python3 tools/scan_map.py <mover scan csv> <camera csv> [--offset S] [--out map.csv]

The mover log gives t (s since its summary t0_monotonic_s) and the commanded servo angles; the
camera log gives frame_ts (s since its first frame). Where the first frame sits on the monotonic
clock, in order of preference:
  1. the camera summary t0_monotonic_s (tools/vision_run.py since 2026-12-11 19:4x),
  2. --offset: seconds from the camera log's start_monotonic_s to its first frame, measured,
  3. a motion match: ball moving between frames (> MOVE_PX) against commanded motion. The match also
     absorbs the servo lag, and peaks repeat at the scan point period, so it is printed as a
     cross-check whenever the ball moved, and used only when nothing else is given.
Each point keeps the camera frames from `--settle` s after the hold starts to its end, and its rate
is the detected fraction of those frames. The largest joint box with every point at rate >= --seen
is printed: that is where the MOVER_VISIBLE_* values come from.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from mover import target_mover as tm      # noqa: E402  servo angle <-> joint angle offsets live there

OFFSET_STEP_S = 0.005
MOVE_PX = 2.0          # ball centre change between frames that counts as moving (still: ~0.5 px jitter)


def load(csv_path):
    with open(csv_path, newline="") as f:
        rows = list(csv.DictReader(f))
    return rows, json.loads(Path(csv_path).with_suffix(".json").read_text())


def _num(x):
    return float(x) if x not in ("", None) else math.nan


def holds(mrows, t0):
    """Hold segments of a scan: [(q1, q2, t_start, t_end)] on the monotonic clock."""
    segs, cur = [], None
    for r in mrows:
        if r["phase"] != "scan_hold":
            if cur:
                segs.append(cur)
            cur = None
            continue
        key, t = (float(r["lower_deg"]), float(r["upper_deg"])), t0 + float(r["t"])
        if cur and cur[0] == key:
            cur[2] = t
        else:
            if cur:
                segs.append(cur)
            cur = [key, t, t]
    if cur:
        segs.append(cur)
    return [(lo - tm.LOWER_OFFSET, up - tm.UPPER_OFFSET, a, b) for (lo, up), a, b in segs]


def motion_match(mrows, mhead, cam, base, search):
    """Best offset (s after `base`) of the first frame by matching motion; (offset, r, best r > 0.25 s away)."""
    t0 = mhead["summary"]["t0_monotonic_s"]
    m_t = np.array([t0 + float(r["t"]) for r in mrows])
    lo = np.array([float(r["lower_deg"]) for r in mrows])
    up = np.array([float(r["upper_deg"]) for r in mrows])
    m_move = (np.r_[0.0, np.hypot(np.diff(lo), np.diff(up))] > 1e-6).astype(float)
    det, u, v, ts, seq = cam
    both = det[1:] & det[:-1] & (np.diff(seq) == 1)
    ct = ((ts[1:] + ts[:-1]) / 2)[both]
    cd = (np.hypot(np.diff(u), np.diff(v))[both] > MOVE_PX).astype(float)   # moving or not: a big move
    # in pixels must not outweigh many small ones (it made a false peak on the synthetic logs)
    grid = np.arange(search[0], search[1], OFFSET_STEP_S)
    scores = np.full(len(grid), -1.0)
    for i, g in enumerate(grid):
        idx = np.searchsorted(m_t, ct + base + g)
        ok = (idx > 0) & (idx < len(m_t))
        if ok.sum() >= 50 and m_move[idx[ok]].std() > 0 and cd[ok].std() > 0:
            scores[i] = np.corrcoef(cd[ok], m_move[idx[ok]])[0, 1]
    best = int(np.argmax(scores))
    far = np.abs(grid - grid[best]) > 0.25
    return float(grid[best]), float(scores[best]), float(scores[far].max()) if far.any() else math.nan


def point_table(mrows, mhead, cam, first_frame_s, settle):
    det, u, v, ts, seq = cam
    c_abs = first_frame_s + ts
    out = []
    for q1, q2, ta, tb in holds(mrows, mhead["summary"]["t0_monotonic_s"]):
        sel = (c_abs >= ta + settle) & (c_abs <= tb)
        n, k = int(sel.sum()), int(det[sel].sum())
        out.append({"q1": q1, "q2": q2, "frames": n, "detected": k, "rate": round(k / n, 4) if n else math.nan,
                    "u_med": round(float(np.median(u[sel & det])), 1) if k else math.nan,
                    "v_med": round(float(np.median(v[sel & det])), 1) if k else math.nan,
                    "seq_mid": int(np.median(seq[sel])) if n else -1})
    return out


def largest_box(table, seen=0.9):
    """Largest (q1, q2) box, by angle area, whose every scanned grid point has rate >= seen.
    Returns ((q1_lo, q1_hi), (q2_lo, q2_hi), points) or None."""
    ok = {(r["q1"], r["q2"]) for r in table if r["rate"] >= seen}
    q1s, q2s = sorted({r["q1"] for r in table}), sorted({r["q2"] for r in table})
    best = None
    for i in range(len(q1s)):
        for j in range(i, len(q1s)):
            for k in range(len(q2s)):
                for m in range(k, len(q2s)):
                    cells = [(a, b) for a in q1s[i:j + 1] for b in q2s[k:m + 1]]
                    if not all(c in ok for c in cells):
                        break                       # a taller box with these columns only adds cells
                    area = (q1s[j] - q1s[i]) * (q2s[m] - q2s[k])
                    if best is None or (area, len(cells)) > best[0]:
                        best = ((area, len(cells)), (q1s[i], q1s[j]), (q2s[k], q2s[m]), len(cells))
    return None if best is None else best[1:]


def rate_map(table, seen=0.9):
    q1s = sorted({r["q1"] for r in table})
    q2s = sorted({r["q2"] for r in table}, reverse=True)
    cell = {(r["q1"], r["q2"]): r for r in table}
    lines = [f"rate map (rows q2, columns q1): # >= {seen:g}, + 0.1..{seen:g}, . < 0.1, blank = not scanned",
             "q2\\q1 " + "".join(f"{q:>4.0f}" for q in q1s)]
    for q2 in q2s:
        line = f"{q2:>5.0f} "
        for q1 in q1s:
            r = cell.get((q1, q2))
            line += "    " if r is None else ("   #" if r["rate"] >= seen else "   +" if r["rate"] >= 0.1 else "   .")
        lines.append(line)
    return lines


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("mover")
    p.add_argument("camera")
    p.add_argument("--offset", type=float, default=None,
                   help="s from the camera log's start_monotonic_s to its first frame (measured)")
    p.add_argument("--search", type=float, nargs=2, default=(0.0, 5.0), help="motion-match offsets [s]")
    p.add_argument("--settle", type=float, default=0.25, help="s left out at the start of each hold")
    p.add_argument("--seen", type=float, default=0.9, help="rate that counts as seen")
    p.add_argument("--out", default=None, help="write the per-point table here (csv)")
    a = p.parse_args(argv)

    mrows, mhead = load(a.mover)
    crows, chead = load(a.camera)
    cam = (np.array([r["detected"] in ("1", "True", "true") for r in crows]),
           np.array([_num(r["u_px"]) for r in crows]), np.array([_num(r["v_px"]) for r in crows]),
           np.array([float(r["frame_ts"]) for r in crows]), np.array([int(r["seq"]) for r in crows]))
    base = chead["start_monotonic_s"]
    known = chead.get("summary", {}).get("t0_monotonic_s")
    if cam[0].sum() >= 2:
        off, r, r_far = motion_match(mrows, mhead, cam, base, a.search)
        print(f"motion match: first frame {off:.3f} s after the camera log start, r = {r:.3f} "
              f"(best r more than 0.25 s away: {r_far:.3f})")
    else:
        off = None
        print("motion match: the ball was never seen in two frames in a row")
    if known is not None:
        first, source = known, "camera summary t0_monotonic_s"
    elif a.offset is not None:
        first, source = base + a.offset, "--offset"
    elif off is not None:
        first, source = base + off, "motion match (includes the servo lag)"
    else:
        print("no way to place the camera frames on the mover clock", file=sys.stderr)
        return 1
    if off is not None:
        print(f"first frame used: {first - base:.3f} s after the camera log start ({source}); "
              f"motion match minus that = {(off - (first - base)) * 1e3:+.0f} ms")
    table = point_table(mrows, mhead, cam, first, a.settle)
    if not table:
        print("no scan_hold rows in the mover log", file=sys.stderr)
        return 1
    print(f"hold points: {len(table)}, settled frames per point: "
          f"{min(r['frames'] for r in table)}..{max(r['frames'] for r in table)}, "
          f"seen (rate >= {a.seen:g}): {sum(r['rate'] >= a.seen for r in table)}")
    print("\n".join(rate_map(table, a.seen)))
    box = largest_box(table, a.seen)
    print("largest fully seen box: " + ("none" if box is None else
          f"q1 {box[0][0]:g}..{box[0][1]:g}, q2 {box[1][0]:g}..{box[1][1]:g} ({box[2]} points)"))
    if a.out:
        with open(a.out, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(table[0]))
            w.writeheader()
            w.writerows(table)
        print(f"table: {a.out}")
    return 0 if all(r["frames"] > 0 for r in table) else 1


if __name__ == "__main__":
    sys.exit(main())
