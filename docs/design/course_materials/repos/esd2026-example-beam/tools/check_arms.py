#!/usr/bin/env python3
"""Check that the arms of a comparison really ran with the same common settings.

    python3 tools/check_arms.py --self-test        # positive control, run it first
    python3 tools/check_arms.py results/day08/run_metas.jsonl

Reads run meta files (.json = one run, .jsonl = one run per line; config +
realised values, as written by sim/reproduce.py).
The arm comes from the `arm` field inside the file, never from the file path
(Day 8: a path containing "improved" mislabelled a baseline run). A realised
value that is missing is a FAIL, not a pass (Day 8: a grep for a key the driver
never writes found nothing and printed a tick).
"""

import argparse
import json
import sys

# common setting -> realised value that must also match
COMMON = {
    "tof_budget_ms": "budget_us",
    "pwm_hz": "pwm_hz_realised",
    "servo_limit_deg": None,
    "deadband_comp": None,
    "noise_scale": None,
}


def check(metas):
    """metas: list of (name, dict). Returns list of problems."""
    problems, seen = [], {}
    for name, m in metas:
        cfg, real = m.get("config", {}), m.get("realised", {})
        arm = cfg.get("arm")
        if arm is None:
            problems.append(f"{name}: no 'arm' field")
            continue
        for key, real_key in COMMON.items():
            if key not in cfg:
                problems.append(f"{name}: config has no '{key}'")
                continue
            value = (cfg[key], real.get(real_key, "MISSING")) if real_key else (cfg[key],)
            if real_key and real_key not in real:
                problems.append(f"{name}: realised '{real_key}' missing")
            seen.setdefault(key, {}).setdefault(value, set()).add(arm)
    for key, values in seen.items():
        if len(values) > 1:
            desc = "; ".join(f"{v} in {sorted(arms)}" for v, arms in sorted(values.items(), key=str))
            problems.append(f"'{key}' differs between runs: {desc}")
    return problems


def self_test():
    a = {"config": {"arm": "baseline", "tof_budget_ms": 33.0, "pwm_hz": 50, "servo_limit_deg": 35.0,
                    "deadband_comp": False, "noise_scale": 1.0},
         "realised": {"budget_us": 33000, "pwm_hz_realised": 50.0}}
    b = json.loads(json.dumps(a))
    b["config"]["arm"] = "improved"
    b["config"]["tof_budget_ms"] = 20.0
    b["realised"]["budget_us"] = 20000
    caught = check([("a", a), ("b", b)])
    clean = check([("a", a), ("a2", a)])
    ok = bool(caught) and not clean
    print(f"self-test {'PASS' if ok else 'FAIL'}: known mismatch caught={bool(caught)}, identical pair clean={not clean}")
    return 0 if ok else 1


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("files", nargs="*")
    ap.add_argument("--self-test", action="store_true")
    args = ap.parse_args()
    if args.self_test:
        return self_test()
    metas = []
    for path in args.files:
        with open(path) as f:
            if path.endswith(".jsonl"):
                metas += [(f"{path}:{i}", json.loads(line)) for i, line in enumerate(f, start=1) if line.strip()]
            else:
                metas.append((path, json.load(f)))
    problems = check(metas)
    arms = sorted({m["config"].get("arm") for _, m in metas})
    print(f"{'FAIL' if problems else 'OK'}  {len(metas)} runs, arms {arms}, "
          f"{len(COMMON)} common settings checked")
    for p in problems:
        print(f"      - {p}")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
