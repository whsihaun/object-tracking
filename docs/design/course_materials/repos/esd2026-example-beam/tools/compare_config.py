#!/usr/bin/env python3
"""Field-level comparison of a reference JSON and a new JSON (AGENTS.md 5-6).

    python3 tools/compare_config.py refs/day10/std_base/run_config.json new/run_config.json

Rules (fixed before looking at any result):
  - a key in both files with different values      -> FAIL
  - a key only in the reference (field lost)        -> FAIL
  - a key only in the new file                      -> allowed ONLY if it is listed
    in INACTIVE_DEFAULTS with exactly that value; anything else -> FAIL
The report always states how many common fields were compared. Never make a
difference go away by regenerating the reference.
"""

import argparse
import json
import math
import sys

# New fields that are allowed when they carry their inactive default.
# Evidence (read the source before adding a line here):
#   anti_windup "off": ctrl/pid.py integrates unconditionally when anti_windup == "off",
#                      which is the behaviour before the field existed.
#   ff_velocity False: ctrl/pid.py adds the feed-forward term only under `if self.ff_velocity:`.
INACTIVE_DEFAULTS = {"anti_windup": "off", "ff_velocity": False}


def same(a, b, tol=1e-9):
    if isinstance(a, float) or isinstance(b, float):
        try:
            return math.isclose(float(a), float(b), rel_tol=tol, abs_tol=tol)
        except (TypeError, ValueError):
            return False
    return a == b


def compare(ref, new):
    """Return (n_common, problems, allowed_new)."""
    problems, allowed = [], []
    common = sorted(set(ref) & set(new))
    for k in common:
        if not same(ref[k], new[k]):
            problems.append(f"common field '{k}': ref={ref[k]!r} new={new[k]!r}")
    for k in sorted(set(ref) - set(new)):
        problems.append(f"field lost: '{k}' (ref={ref[k]!r})")
    for k in sorted(set(new) - set(ref)):
        if k in INACTIVE_DEFAULTS and new[k] == INACTIVE_DEFAULTS[k]:
            allowed.append(f"{k}={new[k]!r}")
        else:
            problems.append(f"new field '{k}'={new[k]!r} is not a known inactive default")
    return len(common), problems, allowed


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("ref")
    ap.add_argument("new")
    args = ap.parse_args()
    with open(args.ref) as f:
        ref = json.load(f)
    with open(args.new) as f:
        new = json.load(f)
    n, problems, allowed = compare(ref, new)
    status = "FAIL" if problems else "OK"
    print(f"{status}  {args.new}: {n} common fields compared, {len(problems)} problem(s), "
          f"new inactive fields allowed: {', '.join(allowed) or 'none'}")
    for p in problems:
        print(f"      - {p}")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
