#!/usr/bin/env python3
"""Regression against frozen reference runs, field by field (AGENTS.md 5-6).

    python3 tools/regress.py                 # refs/day17 (current references)
    python3 tools/regress.py --refs refs/day10   # older set; each config records its own limit

Re-runs every reference config with the current code and compares
run_config.json and summary.json field by field (tools/compare_config.py).
Reports how many common fields were compared. Exit 1 on any problem.
Never "fix" a failure by regenerating the reference: that is a separate,
approved step that writes a NEW directory (refs/day17 did not overwrite refs/day10).
"""

import argparse
import json
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from sim.config import RunConfig, config_dict      # noqa: E402
from sim.run import simulate, summarize            # noqa: E402
from tools.compare_config import compare           # noqa: E402

SUMMARY_KEYS = ["settle_s", "overshoot_pct", "recovery_mean_s", "travel_deg", "sat_s", "collisions",
                "max_abs_x_mm", "deriv_window", "rows"]


def current_summary(cfg):
    s = summarize(simulate(cfg), cfg, 0.05)
    out = {}
    for k in SUMMARY_KEYS:
        v = s[k]
        if isinstance(v, float):
            v = None if v != v else round(v, 6)
        out[k] = v
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--refs", default=os.path.join(ROOT, "refs", "day17"))
    args = ap.parse_args()
    bad = 0
    for name in sorted(os.listdir(args.refs)):
        d = os.path.join(args.refs, name)
        with open(os.path.join(d, "run_config.json")) as f:
            ref_cfg = json.load(f)
        with open(os.path.join(d, "summary.json")) as f:
            ref_sum = json.load(f)
        cfg = RunConfig(**ref_cfg)
        nc, pc, ac = compare(ref_cfg, config_dict(cfg))
        ns, ps, _ = compare(ref_sum, current_summary(cfg))
        ok = not pc and not ps
        bad += not ok
        print(f"{'OK  ' if ok else 'FAIL'} {name}: config {nc} common fields ({len(pc)} problems"
              f"{', new inactive: ' + ', '.join(ac) if ac else ''}), summary {ns} common fields ({len(ps)} problems)")
        for p in pc + ps:
            print(f"      - {p}")
    print(f"{bad} of {len(os.listdir(args.refs))} references failed")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
