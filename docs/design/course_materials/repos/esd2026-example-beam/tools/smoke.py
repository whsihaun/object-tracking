#!/usr/bin/env python3
"""Smoke test: ten quick checks, guarded by structural invariants (AGENTS.md 5-4).

    python3 tools/smoke.py                       # sim backend, config/smoke.json
    python3 tools/smoke.py --config other.json

Day 2: the first version of this script printed PASS=7 FAIL=3 while the
control loop had never started. The seven PASSes were checks that a ball lying
still on a level beam satisfies anyway. Since r1, the invariants below run
FIRST and any failure stops the script with exit 1 before a single item is
counted:

  I1 config file exists and its hash is recorded  (no silent defaults)
  I2 control-loop ticks > 0 in every run
  I3 the servo command changed during every run that should move the ball
  I4 positive control: the hold check FAILS on a run where the beam is tilted
     open-loop (a check that cannot fail tells us nothing)

Only the sim backend exists in this repository.
"""

import argparse
import hashlib
import json
import math
import os
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from hw import limits                                  # noqa: E402
from sim import metrics                                # noqa: E402
from sim.config import RunConfig                       # noqa: E402
from sim.run import simulate                           # noqa: E402

DEFAULT_CONFIG = os.path.join(ROOT, "config", "smoke.json")


def load_config(path):
    """Return (RunConfig, sha256 of the file). Missing file -> SystemExit, never defaults."""
    if not os.path.isfile(path):
        sys.exit(f"FAIL  I1 config not found: {path} (refusing to fall back to defaults)")
    with open(path, "rb") as f:
        blob = f.read()
    return RunConfig(**json.loads(blob)), hashlib.sha256(blob).hexdigest()[:12]


def scenarios(cfg):
    """The runs the ten items look at. Each is (name, RunConfig, should_move)."""
    from dataclasses import replace
    hold = replace(cfg, x0_mm=0.0, step_to_mm=0.0, duration_s=10.0)
    return [
        ("hold", hold, False),
        ("step_plus", replace(cfg, x0_mm=0.0, step_to_mm=50.0, duration_s=5.0), True),
        ("step_minus", replace(cfg, x0_mm=0.0, step_to_mm=-50.0, duration_s=5.0), True),
        ("kick", replace(hold, kick_deg=15.0, kick_count=1, kick_first_s=2.0), True),
        ("hold_offset", replace(cfg, x0_mm=0.0, step_to_mm=80.0, step_at_s=0.5, duration_s=6.0), True),
    ]


def run_items(runs, budget_ms, limit_deg):
    """Ten pass/fail items over the scenario logs. Returns list of (item, ok, detail)."""
    lg = {name: log for name, log, _ in runs}
    items = []
    xs = lg["hold"]["x_mm"]
    items.append(("hold centre +/-5 mm for 10 s", max(abs(v) for v in xs) <= 5.0, f"max |x| {max(abs(v) for v in xs):.1f} mm"))
    peak = max(max(abs(v) for v in log["x_mm"]) for log in lg.values())
    items.append(("never beyond the soft limit", peak < limits.BALL_SOFT_MM, f"max |x| {peak:.1f} mm"))
    finite = all(math.isfinite(v) for log in lg.values() for c in ("x_mm", "u_deg") for v in log[c])
    items.append(("no NaN in logs", finite, ""))
    u_peak = max(max(abs(v) for v in log["u_deg"]) for log in lg.values())
    items.append(("command within servo limits", u_peak <= limit_deg + 1e-9, f"max |u| {u_peak:.1f} deg"))
    dt = lg["hold"]["t"][1] - lg["hold"]["t"][0]
    streak = longest = 0
    for log in lg.values():
        for s in log["sat"]:
            streak = streak + 1 if s else 0
            longest = max(longest, streak)
    items.append(("no stall at a limit", longest * dt < limits.STALL_TIMEOUT_S, f"longest {longest * dt:.2f} s"))
    t = lg["hold"]["t"]
    rate = (len(t) - 1) / (t[-1] - t[0])
    nominal = 1000.0 / (round(budget_ms) + 2)
    items.append(("sample rate within 10 %", abs(rate - nominal) / nominal < 0.10, f"{rate:.1f} Hz"))
    for name, target in (("step_plus", 50.0), ("step_minus", -50.0)):
        st = metrics.settling_time(lg[name], 1.0, target, 0.05 * 50.0)
        items.append((f"{name} settles within 3 s", st is not None and st <= 3.0,
                      "never" if st is None else f"{st:.2f} s"))
    rec = metrics.recovery_times(lg["kick"])
    ok = bool(rec) and rec[0] is not None and rec[0] <= 3.0
    items.append(("kick recovered within 3 s", ok, "no kick" if not rec else
                  ("never" if rec[0] is None else f"{rec[0]:.2f} s")))
    tail = [abs(x - 80.0) for tt, x in zip(lg["hold_offset"]["t"], lg["hold_offset"]["x_mm"]) if tt >= 4.0]
    mae = sum(tail) / len(tail)
    items.append(("hold +80 mm, mean |err| <= 3 mm", mae <= 3.0, f"{mae:.1f} mm"))
    return items


def check_invariants(cfg_hash, runs, cfg, limit_max=None):
    """Return a list of failure strings (empty = all invariants hold)."""
    fails = []
    limit_max = limits.SERVO_MAX_DEG if limit_max is None else limit_max
    if cfg.servo_limit_deg > limit_max:
        fails.append(f"I1 config servo limit {cfg.servo_limit_deg} exceeds hw.limits {limit_max}")
    if not cfg_hash:
        fails.append("I1 config hash not recorded")
    for name, log, should_move in runs:
        if log["loop_ticks"] <= 0:
            fails.append(f"I2 control loop never ticked in '{name}' (loop_ticks={log['loop_ticks']})")
        if should_move and len(set(log["u_deg"])) <= 1:
            fails.append(f"I3 servo command never changed in '{name}'")
    # I4 positive control: open-loop tilt must make the hold check fail
    from dataclasses import replace
    tilt = simulate(replace(cfg, x0_mm=0.0, step_to_mm=0.0, duration_s=10.0, kp=0.0, ki=0.0, kd=0.0,
                            kick_deg=3.0, kick_len_s=10.0, kick_count=1, kick_first_s=0.0))
    if max(abs(v) for v in tilt["x_mm"]) <= 5.0:
        fails.append("I4 positive control: hold check passed on a tilted beam")
    return fails


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", default=DEFAULT_CONFIG)
    args = ap.parse_args()
    cfg, cfg_hash = load_config(args.config)
    print(f"config {os.path.relpath(args.config, ROOT)} sha256 {cfg_hash}")
    runs = [(name, simulate(c), move) for name, c, move in scenarios(cfg)]
    fails = check_invariants(cfg_hash, runs, cfg)
    if fails:
        for f in fails:
            print(f"FAIL  {f}")
        print("invariants failed -- no item counted")
        return 1
    items = run_items(runs, cfg.tof_budget_ms, cfg.servo_limit_deg)
    for name, ok, detail in items:
        print(f"{'PASS' if ok else 'FAIL'}  {name}  {detail}")
    n_pass = sum(ok for _, ok, _ in items)
    print(f"PASS={n_pass} FAIL={len(items) - n_pass}  (loop ticks {[log['loop_ticks'] for _, log, _ in runs]})")
    return 0 if n_pass == len(items) else 1


if __name__ == "__main__":
    sys.exit(main())
