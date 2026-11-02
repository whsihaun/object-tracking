#!/usr/bin/env python3
"""Regenerate every simulator number quoted in docs/ and report/.

    python3 sim/reproduce.py --day 07      # one Day
    python3 sim/reproduce.py --all         # everything

Each Day writes results/dayNN/summary.txt (and small CSV/JSON files). The
simulator is deterministic, so a re-run must leave `git status results/ refs/`
clean. Wall-clock timings go to stdout only, never into files.

Conditions that changed during the project are pinned per Day, not taken from
today's defaults: the servo limit was 35 deg until Day 17 and 30 deg after.
"""

import argparse
import csv
import hashlib
import json
import os
import random
import subprocess
import sys
import time
from dataclasses import replace
from decimal import ROUND_HALF_UP, Decimal

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from hw import tof                                      # noqa: E402
from sim import legacy, metrics                         # noqa: E402
from sim.config import RunConfig, config_dict, improved  # noqa: E402
from sim.run import simulate, summarize, write_csv      # noqa: E402

LIMIT_BEFORE_DAY17 = 35.0
LIMIT_FROM_DAY17 = 30.0
N_REP = 10
WINDOW_S = 16.0          # standard-coordinate run length; "not settled" is counted, not capped


def std(limit=LIMIT_BEFORE_DAY17, **kw):
    """Standard coordinate (fixed on Day 5): 200 mm step + three 20 deg pulses."""
    base = RunConfig(name="std", x0_mm=-100.0, step_to_mm=100.0, duration_s=WINDOW_S,
                     kick_deg=20.0, kick_count=3, kick_first_s=6.0, kick_interval_s=3.5,
                     servo_limit_deg=limit)
    return replace(base, **kw)


def rep(cfg, i):
    """Replicate i (1..N): change noise seed, initial position and disturbance phase only."""
    r = random.Random(1000 + i)
    return replace(cfg, seed=cfg.seed + i, x0_mm=cfg.x0_mm + r.uniform(-5.0, 5.0),
                   kick_phase_s=r.uniform(0.0, 0.5))


def summ(cfg, band=0.05, **kw):
    return summarize(simulate(cfg, **kw), cfg, band)


RAW = []          # (condition, metric, rep, value) of every replicate, written per Day


def envelope(cfg, key, band=0.05, n=N_REP, label=None):
    vals = [summ(rep(cfg, i), band)[key] for i in range(1, n + 1)]
    vals = [None if (v is None or v != v) else v for v in vals]     # NaN = no pulse recovered
    if label:
        for i, v in enumerate(vals, start=1):
            RAW.append((label, f"{key}@{int(round(band * 100))}%" if key == "settle_s" else key, i, v))
    m, sd, k = metrics.mean_sd(vals)
    what = "not settled" if key == "settle_s" else "not recovered"
    return {"mean": m, "sd": sd, "n": k, "none": sum(v is None for v in vals), "values": vals, "what": what}


def num(v, nd=2):
    """Round half up in decimal (1.345 -> 1.35), so printed values match hand rounding of the CSVs."""
    q = Decimal(1).scaleb(-nd)
    return str(Decimal(repr(float(v))).quantize(q, rounding=ROUND_HALF_UP))


def fmt(v, nd=2):
    if v is None:
        return "not settled"
    if isinstance(v, float):
        return num(v, nd)
    return str(v)


def env_str(e, nd=2):
    total = e["n"] + e["none"]
    if e["n"] == 0:
        return f"{e['what']} {e['none']}/{total}"
    if e["n"] == 1:
        s = f"{num(e['mean'], nd)} (n=1)"
    else:
        s = f"{num(e['mean'], nd)} ± {num(e['sd'], nd)} (n={e['n']})"
    return s + (f", {e['what']} {e['none']}/{total}" if e["none"] else "")


class Out:
    def __init__(self, day):
        self.dir = os.path.join(ROOT, "results", f"day{day:02d}")
        os.makedirs(self.dir, exist_ok=True)
        self.lines = [f"# results/day{day:02d} -- python3 sim/reproduce.py --day {day:02d}", ""]

    def __call__(self, line=""):
        self.lines.append(line)
        print(line)

    def path(self, name):
        return os.path.join(self.dir, name)

    def close(self):
        with open(self.path("summary.txt"), "w") as f:
            f.write("\n".join(self.lines) + "\n")
        if RAW:
            write_rows(self.path("replicates.csv"), ["condition", "metric", "rep", "value"], RAW)
            RAW.clear()


def write_rows(path, header, rows):
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        for r in rows:
            w.writerow(["" if v is None or (isinstance(v, float) and v != v) else
                        (fmt(v, 4) if isinstance(v, float) else v) for v in r])


# --------------------------------------------------------------------- Day 01
def day01():
    o = Out(1)
    c = RunConfig(name="std100", servo_limit_deg=LIMIT_BEFORE_DAY17)
    s5, s2 = summ(c, 0.05), summ(c, 0.02)
    o("Day-1 standard test: 100 mm step (-50 -> +50 mm), no disturbance, baseline PID, n=1 (scout)")
    o(f"gains kp={c.kp} ki={c.ki} kd={c.kd} fc={c.deriv_fc_hz} Hz, ToF budget {c.tof_budget_ms} ms, servo limit {c.servo_limit_deg} deg")
    o(f"settling time (5 % band = 5 mm): {fmt(s5['settle_s'])} s")
    o(f"settling time (2 % band = 2 mm): {fmt(s2['settle_s'])} (8 s run)")
    o(f"overshoot: {s5['overshoot_pct']:.1f} %   saturation time: {s5['sat_s']:.2f} s   servo travel: {s5['travel_deg']:.0f} deg")
    o(f"loop rate {s5['fs_hz']:.2f} Hz, derivative window {s5['deriv_window']} samples, rows {s5['rows']}")
    o.close()


# --------------------------------------------------------------------- Day 02
def day02():
    from tools import smoke
    o = Out(2)
    pinned = dict(servo_limit_deg=LIMIT_BEFORE_DAY17)
    # What the Day-2 script saw under sudo: config not found -> zero gains, control thread dead.
    dead_cfg = RunConfig(kp=0.0, ki=0.0, kd=0.0, **pinned)
    dead = [(n, simulate(c, controller_alive=False), m) for n, c, m in smoke.scenarios(dead_cfg)]
    items = smoke.run_items(dead, dead_cfg.tof_budget_ms, dead_cfg.servo_limit_deg)
    o("A. Replica of the Day-2 run (controller never started, zero-gain defaults), items only:")
    for name, ok, detail in items:
        o(f"   {'PASS' if ok else 'FAIL'}  {name}  {detail}")
    o(f"   PASS={sum(ok for _, ok, _ in items)} FAIL={sum(not ok for _, ok, _ in items)}")
    o(f"   loop ticks per scenario: {[log['loop_ticks'] for _, log, _ in dead]}")
    o(f"   distinct servo commands per scenario: {[len(set(log['u_deg'])) for _, log, _ in dead]}")
    o(f"   log rows per scenario (sensor kept logging): {[len(log['t']) for _, log, _ in dead]}")
    o("")
    o("B. Same run through the r1 invariants:")
    fails = smoke.check_invariants("", dead, dead_cfg, limit_max=LIMIT_BEFORE_DAY17)
    for f in fails:
        o(f"   FAIL  {f}")
    o(f"   -> {len(fails)} invariant failures, script exits 1 before counting items")
    o("")
    cfg, h = smoke.load_config(smoke.DEFAULT_CONFIG)
    cfg = replace(cfg, **pinned)
    live = [(n, simulate(c), m) for n, c, m in smoke.scenarios(cfg)]
    fails = smoke.check_invariants(h, live, cfg, limit_max=LIMIT_BEFORE_DAY17)
    items = smoke.run_items(live, cfg.tof_budget_ms, cfg.servo_limit_deg)
    o("C. Normal run (config/smoke.json, servo limit pinned to 35 deg as on Day 2):")
    o(f"   invariant failures: {len(fails)}")
    o(f"   PASS={sum(ok for _, ok, _ in items)} FAIL={sum(not ok for _, ok, _ in items)}")
    o(f"   loop ticks per scenario: {[log['loop_ticks'] for _, log, _ in live]}")
    tilt = simulate(replace(cfg, x0_mm=0.0, step_to_mm=0.0, duration_s=10.0, kp=0.0, ki=0.0, kd=0.0,
                            kick_deg=3.0, kick_len_s=10.0, kick_count=1, kick_first_s=0.0))
    o("")
    o(f"D. Positive control (I4): open-loop tilt, max |x_mm| = {max(abs(v) for v in tilt['x_mm']):.1f} mm "
      f"-> the hold check fails as it must")
    o.close()


# --------------------------------------------------------------------- Day 03
def collision_cfg(seed=1):
    return RunConfig(name="endstop", x0_mm=-100.0, step_to_mm=140.0, duration_s=6.0,
                     servo_limit_deg=LIMIT_BEFORE_DAY17, kick_deg=20.0, kick_len_s=0.5,
                     kick_count=1, kick_first_s=3.5, kick_seed=3, seed=seed)


def day03():
    o = Out(3)
    o("A. End-stop scenario: step -100 -> +140 mm, then a 20 deg x 0.5 s pulse toward the far end at 3.5 s")
    o("   baseline PID, servo limit 35 deg, guard soft limit 150 mm")
    o("   | guard position source | collisions | impact speed [mm/s] | max x_true [mm] | guard engaged at x_true [mm] |")
    o("   |---|---|---|---|---|")
    for label, kw, gflag in (("no guard", {}, False),
                             ("linear formula (pre-audit)", {"guard_conv": legacy.linear_guard_mm}, True),
                             ("hw.tof.to_mm (after fix)", {}, True)):
        c = replace(collision_cfg(), guard=gflag)
        log = simulate(c, **kw)
        first = next((i for i, g in enumerate(log["guard"]) if g), None)
        at = f"{log['x_true_mm'][first]:.1f}" if first is not None else "-"
        imp = ", ".join(f"{v:.0f}" for _, v in log["collisions"]) or "-"
        o(f"   | {label} | {len(log['collisions'])} | {imp} | {max(log['x_true_mm']):.1f} | {at} |")
    o("")
    counts = {"linear formula (pre-audit)": 0, "hw.tof.to_mm (after fix)": 0}
    for s in range(1, 11):
        counts["linear formula (pre-audit)"] += bool(simulate(collision_cfg(s), guard_conv=legacy.linear_guard_mm)["collisions"])
        counts["hw.tof.to_mm (after fix)"] += bool(simulate(collision_cfg(s))["collisions"])
    o("   same scenario, noise seeds 1..10 -> runs with a collision: "
      + ", ".join(f"{k} {v}/10" for k, v in counts.items()))
    o("")
    o("B. Range sweep, raw 25..370 mm in 0.5 mm steps (tests/test_conversion.py does the same)")
    day1 = tof.load_calib(os.path.join(ROOT, "sim", "data", "calib_tof_day01.csv"))
    day3 = tof.load_calib()
    worst = {"linear": (0.0, 0), "uniform-index, Day-1 table": (0.0, 0), "uniform-index, Day-3 table": (0.0, 0)}
    raw = 25.0
    while raw <= 370.0:
        ref = tof.to_mm(raw)
        for k, v in (("linear", legacy.linear_guard_mm(raw)),
                     ("uniform-index, Day-1 table", legacy.to_mm_uniform_index(raw, day1)),
                     ("uniform-index, Day-3 table", legacy.to_mm_uniform_index(raw, day3))):
            err = v - ref
            if abs(err) > abs(worst[k][0]):
                worst[k] = (err, raw)
        raw += 0.5
    for k, (err, r) in worst.items():
        o(f"   {k:28s} worst error {err:+.1f} mm at raw {r:.1f} (x = {tof.to_mm(r):.1f} mm)")
    o(f"   linear formula at the far stopper (x_true 185 mm): reads {legacy.linear_guard_mm(370.0):.1f} mm")
    from sim.plant import tof_raw_from_dist
    worst_model = 0.0
    d = 25.0
    while d <= 400.0:
        r = tof_raw_from_dist(d)
        worst_model = max(worst_model, abs(tof.to_mm(r) - (d - tof.BEAM_HALF_MM - tof.MOUNT_OFFSET_MM)))
        d += 0.5
    o(f"   after the fix (bisect lookup, Day-3 table) vs the sensor model, d 25..400 mm: worst |error| {worst_model:.2f} mm")
    o.close()


# --------------------------------------------------------------------- Day 04
def day04():
    o = Out(4)
    grid = [(kp, kd) for kp in (0.3, 0.4, 0.5, 0.6, 0.7) for kd in (0.10, 0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.45)]
    t0 = time.perf_counter()
    rows = []
    for kp, kd in grid:
        c = RunConfig(kp=kp, kd=kd, servo_limit_deg=LIMIT_BEFORE_DAY17)
        s = summ(c)
        rows.append((kp, kd, s["settle_s"], s["overshoot_pct"]))
    wall = time.perf_counter() - t0
    write_rows(o.path("gain_grid.csv"), ["kp", "kd", "settle5_s", "overshoot_pct"], rows)
    o(f"Gain grid {len(grid)} points x 8 s simulated = {len(grid) * 8} s of simulated time (100 mm step, ki=0.03)")
    o("Wall time is machine-dependent and printed to stdout only.")
    ok = [r for r in rows if r[2] is not None]
    o(f"points that settle within the 8 s run (5 % band): {len(ok)}/{len(rows)}")
    print(f"[stdout only] wall time for the grid on this machine: {wall:.1f} s")
    o.close()


# --------------------------------------------------------------------- Day 05
def day05():
    o = Out(5)
    a = RunConfig(name="anchor", servo_limit_deg=LIMIT_BEFORE_DAY17)
    s = summ(a)
    o("A. Anchor (same gains as the rig run): 100 mm step, sim n=1")
    o(f"   sim settling 5 %: {fmt(s['settle_s'])} s, overshoot {s['overshoot_pct']:.1f} %")
    o("")
    o("B. Room map: step size x pulse size, baseline vs improved (anti-windup clamp), servo limit 35 deg, n=1")
    rows = []
    o("   | step [mm] | pulse [deg] | settle 5 % base | settle 5 % impr | recovery base | recovery impr | collisions base/impr |")
    o("   |---|---|---|---|---|---|---|")
    for step in (50, 100, 150, 200, 250):
        for kick in (0, 10, 20, 30):
            b = RunConfig(name=f"map_s{step}_k{kick}", x0_mm=-step / 2, step_to_mm=step / 2, duration_s=WINDOW_S,
                          kick_deg=kick, kick_count=3 if kick else 0, kick_first_s=6.0, kick_interval_s=3.5,
                          servo_limit_deg=LIMIT_BEFORE_DAY17)
            i = improved(b)
            sb, si = summ(b), summ(i)
            rows.append((step, kick, sb["settle_s"], si["settle_s"], sb["recovery_mean_s"], si["recovery_mean_s"],
                         sb["collisions"], si["collisions"]))
            rb = "-" if not kick else fmt(sb["recovery_mean_s"])
            ri = "-" if not kick else fmt(si["recovery_mean_s"])
            o(f"   | {step} | {kick} | {fmt(sb['settle_s'])} | {fmt(si['settle_s'])} | {rb} | {ri} | {sb['collisions']}/{si['collisions']} |")
    write_rows(o.path("room_map.csv"),
               ["step_mm", "pulse_deg", "settle5_base_s", "settle5_impr_s", "recovery_base_s", "recovery_impr_s",
                "collisions_base", "collisions_impr"], rows)
    o("")
    o("C. Velocity feed-forward scout at the standard coordinate (n=1): reference shaped as a cosine profile")
    o("   | arm | settle 5 % [s] | overshoot [%] | recovery [s] |")
    o("   |---|---|---|---|")
    for label, c in (("baseline (step)", std()),
                     ("anti-windup only (step)", improved(std())),
                     ("anti-windup + velocity FF, 200 mm/s profile", improved(std(), ff_velocity=True, ref_rate_mm_s=200.0)),
                     ("anti-windup + velocity FF, 400 mm/s profile", improved(std(), ff_velocity=True, ref_rate_mm_s=400.0))):
        r = summ(c)
        o(f"   | {label} | {fmt(r['settle_s'])} | {r['overshoot_pct']:.1f} | {fmt(r['recovery_mean_s'])} |")
    o.close()


# --------------------------------------------------------------------- Day 07
def day07():
    o = Out(7)
    o("A. Derivative cut-off sweep at the standard coordinate (baseline, n=1)")
    o("   | fc [Hz] | fs/fc | realised window | settle 5 % [s] | overshoot [%] | recovery [s] | travel [deg] |")
    o("   |---|---|---|---|---|---|---|")
    outs = {}
    for fc in (6, 7, 8, 9, 10, 11, 12, 14):
        c = std(deriv_fc_hz=float(fc))
        log = simulate(c)
        s = summarize(log, c, 0.05)
        outs[fc] = (s["deriv_window"], tuple(log["u_deg"]))
        o(f"   | {fc} | {s['fs_hz'] / fc:.2f} | {s['deriv_window']} | {fmt(s['settle_s'])} | {s['overshoot_pct']:.2f} | "
          f"{fmt(s['recovery_mean_s'], 3)} | {s['travel_deg']:.1f} |")
    groups = {}
    for fc, (w, u) in outs.items():
        groups.setdefault(u, []).append(fc)
    o(f"   distinct command sequences among 8 cut-offs: {len(groups)} -> identical groups "
      + ", ".join("{" + ",".join(map(str, g)) + "}" for g in groups.values() if len(g) > 1))
    o("")
    g1 = std(name="G1")
    g2 = std(name="G2", kp=0.6, kd=0.25)
    o("B. Two gain candidates at the standard coordinate: G1 (kp 0.5, kd 0.2) vs G2 (kp 0.6, kd 0.25)")
    for label, c in (("G1", g1), ("G2", g2)):
        reruns = [summ(c)["recovery_mean_s"] for _ in range(3)]
        m, sd, n = metrics.mean_sd(reruns)
        o(f"   {label} nominal: settle 5 % {fmt(summ(c)['settle_s'])} s, recovery {summ(c)['recovery_mean_s']:.3f} s; "
          f"same config re-run x3: recovery {m:.3f} ± {sd:.3f}")
    o("   replicated (noise seed + start +/-5 mm + pulse phase 0-0.5 s), n=10:")
    for key in ("settle_s", "recovery_mean_s"):
        for label, c in (("G1", g1), ("G2", g2)):
            o(f"     {label} {key}: {env_str(envelope(c, key, label=label), 3)}")
    o("   power control: same replication with sensor noise x5:")
    for key in ("settle_s", "recovery_mean_s"):
        for label, c in (("G1", g1), ("G2", g2)):
            o(f"     {label} {key}: {env_str(envelope(replace(c, noise_scale=5.0), key, label=label + ' noise x5'), 3)}")
    o("")
    o("C. Direction check for 'noise always lengthens settling': 27 points (kp x kd x fc),")
    o("   mean settling (5 %) over replicates 1..5 with noise x1 vs x0; a run that does not settle counts as 16 s")
    worse = better = tie = 0
    rows = []
    for kp in (0.4, 0.5, 0.6):
        for kd in (0.15, 0.2, 0.25):
            for fc in (6.0, 10.0, 14.0):
                c = std(kp=kp, kd=kd, deriv_fc_hz=fc)
                def mean_settle(ns):
                    vals = [summ(replace(rep(c, i), noise_scale=ns))["settle_s"] for i in range(1, 6)]
                    return sum(WINDOW_S if v is None else v for v in vals) / len(vals)
                a0, a1 = mean_settle(0.0), mean_settle(1.0)
                d = "worse" if a1 > a0 + 1e-9 else ("better" if a1 < a0 - 1e-9 else "tie")
                worse += d == "worse"
                better += d == "better"
                tie += d == "tie"
                rows.append((kp, kd, fc, a0, a1, d))
    write_rows(o.path("noise_direction.csv"), ["kp", "kd", "fc_hz", "settle_noise0_s", "settle_noise1_s", "direction"], rows)
    o(f"   noise lengthens settling at {worse}, shortens at {better}, no change at {tie} of {len(rows)} points")
    o.close()


# --------------------------------------------------------------------- Day 08
def run_meta(cfg, log):
    return {"config": config_dict(cfg),
            "realised": {"budget_us": log["budget_us"], "pwm_hz_realised": log["pwm_hz_realised"],
                         "fs_hz": log["fs_hz"], "deriv_window": log["deriv_window"]}}


def day08():
    from tools import check_arms
    o = Out(8)
    a33 = std(name="A")
    b20 = improved(std(name="B"), tof_budget_ms=20.0)
    b33 = improved(std(name="B"))
    o("A. Arm A = baseline, arm B = improved (anti-windup). Standard coordinate, n=10 replicates")
    o("   | comparison | metric | A | B | B/A |")
    o("   |---|---|---|---|---|")
    for label, b, bl in (("as run: A 33 ms vs B 20 ms budget", b20, "B20"), ("matched: both 33 ms", b33, "B33")):
        for key in ("settle_s", "overshoot_pct", "recovery_mean_s"):
            ea, eb = envelope(a33, key, label="A33" if bl == "B20" else None), envelope(b, key, label=bl)
            o(f"   | {label} | {key} | {env_str(ea)} | {env_str(eb)} | {eb['mean'] / ea['mean']:.3f} |")
    o("")
    metas = []
    with open(o.path("run_metas.jsonl"), "w") as f:
        for name, c in [("A33_nominal", a33), ("B20_nominal", b20), ("B33_nominal", b33)] + \
                [(f"{n}_rep{i:02d}", rep(c, i)) for n, c in (("A33", a33), ("B20", b20), ("B33", b33))
                 for i in range(1, N_REP + 1)]:
            meta = run_meta(c, simulate(c))
            meta["name"] = name
            f.write(json.dumps(meta, sort_keys=True) + "\n")
            metas.append((name, meta))
    as_run = [m for m in metas if m[0] in ("A33_nominal", "B20_nominal")]
    driver_log = [f"vl53 start budget_us={m['realised']['budget_us']}" for _, m in as_run]
    o("B. Condition checks on the two nominal runs")
    o(f"   old check (grep 'timing_budget' in driver log): {legacy.grep_budget_check(driver_log)}")
    o(f"   driver log actually says: {driver_log}")
    problems = check_arms.check(as_run)
    o(f"   tools/check_arms.py on A33 + B20: {'FAIL' if problems else 'OK'}" + "".join(f"\n      - {p}" for p in problems))
    problems = check_arms.check([m for m in metas if m[0].startswith(("A33", "B33"))])
    o(f"   tools/check_arms.py on A33 + B33 (all 22 runs): {'FAIL' if problems else 'OK'}")
    path = "runs/improved-vs-baseline/baseline_s01.json"
    o(f"   arm from path '{path}': {legacy.arm_from_path(path)} (meta says: baseline)")
    o("")
    n_cfg = len(metas)
    n_on = sum(bool(m["config"]["deadband_comp"]) for _, m in metas)
    o(f"C. deadband_comp in the {n_cfg} run configs of this comparison (results/day08/run_metas.jsonl): ON in {n_on}")
    o.close()


# --------------------------------------------------------------------- Day 09
def day09():
    o = Out(9)
    hold = RunConfig(x0_mm=0.0, step_to_mm=0.0, kick_deg=30.0, kick_len_s=0.5, servo_limit_deg=LIMIT_BEFORE_DAY17)
    win = replace(hold, name="60s", duration_s=60.0, kick_count=60, kick_mode="settle", kick_first_s=1.0)
    mat = replace(hold, name="k12", duration_s=1.0 + 12 * 5.0 + 2.0, kick_count=12, kick_mode="grid",
                  kick_first_s=1.0, kick_interval_s=5.0)
    o("Hold at 0 mm, pulses 30 deg x 0.5 s (sizes 0.8-1.0 x, signs from kick_seed 7). A = baseline, B = improved")
    o("")
    o("A. 'Each arm 60 s', next pulse 2 s after the ball settles (n=1)")
    o("   | arm | pulses received | mean abs error 60 s [mm] | recovery [s] | servo travel [deg] | time at limit [s] |")
    o("   |---|---|---|---|---|---|")
    for label, c in (("A", win), ("B", improved(win))):
        s = summ(c)
        o(f"   | {label} | {s['kicks']} | {s['mean_abs_err_mm']:.2f} | {s['recovery_mean_s']:.2f} | {s['travel_deg']:.0f} | {s['sat_s']:.2f} |")
    o("")
    o("B. Matched: the same 12 pulses at fixed times (every 5 s) for both arms (n=1, then n=10)")
    o("   | arm | pulses | recovery mean [s] | not recovered | mean abs error [mm] | servo travel [deg] | time at limit [s] |")
    o("   |---|---|---|---|---|---|---|")
    for label, c in (("A", mat), ("B", improved(mat))):
        s = summ(c)
        o(f"   | {label} | {s['kicks']} | {s['recovery_mean_s']:.2f} | {s['recovery_unrecovered']} | {s['mean_abs_err_mm']:.2f} | {s['travel_deg']:.0f} | {s['sat_s']:.2f} |")
    for label, c in (("A", mat), ("B", improved(mat))):
        o(f"   {label} recovery at k=12, n=10: {env_str(envelope(c, 'recovery_mean_s', label=label))}")
    o.close()


# --------------------------------------------------------------------- Day 10
REFS = [("base_s100_k0", 100, 0, "baseline"), ("base_s100_k20", 100, 20, "baseline"),
        ("base_s150_k0", 150, 0, "baseline"), ("base_s150_k20", 150, 20, "baseline"),
        ("base_s200_k0", 200, 0, "baseline"), ("base_s200_k20", 200, 20, "baseline"),
        ("impr_s150_k20", 150, 20, "improved"), ("impr_s200_k20", 200, 20, "improved")]


def ref_cfg(name, step, kick, arm, limit):
    c = std(limit=limit, name=name, x0_mm=-step / 2, step_to_mm=step / 2, kick_deg=float(kick),
            kick_count=3 if kick else 0)
    return improved(c) if arm == "improved" else c


SUMMARY_KEYS = ["settle_s", "overshoot_pct", "recovery_mean_s", "travel_deg", "sat_s", "collisions", "max_abs_x_mm",
                "deriv_window", "rows"]


def ref_summary(cfg):
    s = summ(cfg)
    out = {}
    for k in SUMMARY_KEYS:
        v = s[k]
        if isinstance(v, float):
            v = None if v != v else round(v, 6)      # NaN (no pulses) -> null
        out[k] = v
    return out


def write_ref(dirpath, cfg_dict, summary):
    os.makedirs(dirpath, exist_ok=True)
    with open(os.path.join(dirpath, "run_config.json"), "w") as f:
        json.dump(cfg_dict, f, indent=1, sort_keys=True)
    with open(os.path.join(dirpath, "summary.json"), "w") as f:
        json.dump(summary, f, indent=1, sort_keys=True)


def day10():
    o = Out(10)
    c = std(name="std_base")
    log = simulate(c)
    full = o.path("std_base_full.csv")
    write_csv(log, full)
    t = log["t"]
    drop_from, drop_to = 1.90, 2.40
    keep = [i for i, ti in enumerate(t) if not (drop_from <= ti < drop_to)]
    gapped = {k: ([v[i] for i in keep] if isinstance(v, list) and len(v) == len(t) else v) for k, v in log.items()}
    gap = o.path("std_base_gapped.csv")
    write_csv(gapped, gap)
    o(f"A. Standard-coordinate baseline log, then rows {drop_from:.2f}-{drop_to:.2f} s removed "
      f"({len(t) - len(keep)} of {len(t)} rows) as a stalled buffered writer would")
    for label, lg in (("full", log), ("gapped", gapped)):
        o(f"   {label:7s} settle 5 %: {fmt(metrics.step_settling(lg, c, 0.05))} s, "
          f"overshoot {metrics.overshoot_pct(lg, c):.1f} %, rows {len(lg['t'])}")
    o("   tools/check_log.py --rate 28.5714:")
    for p in (full, gap):
        r = subprocess.run([sys.executable, os.path.join(ROOT, "tools", "check_log.py"), os.path.relpath(p, ROOT),
                            "--rate", "28.5714"], cwd=ROOT, capture_output=True, text=True)
        for line in r.stdout.strip().splitlines():
            o(f"     {line}")
    o("")
    o("B. Reference runs frozen for the report (refs/day10/, servo limit 35 deg, run_config schema of Day 10)")
    for name, step, kick, arm in REFS:
        rc = ref_cfg(name, step, kick, arm, LIMIT_BEFORE_DAY17)
        s = ref_summary(rc)
        write_ref(os.path.join(ROOT, "refs", "day10", name), legacy.config_dict_v1(rc), s)
        rec = "-" if s["recovery_mean_s"] is None else f"{s['recovery_mean_s']:.2f} s"
        o(f"   {name}: settle 5 % {fmt(s['settle_s'])} s, overshoot {s['overshoot_pct']:.2f} %, recovery {rec}")
    o.close()


# --------------------------------------------------------------------- Day 12
def sha(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def day12():
    from tools import compare_config
    o = Out(12)
    new_root = os.path.join(o.dir, "new")
    differ = 0
    o("Regression: the 8 refs/day10 runs regenerated with the current code (anti_windup / ff_velocity fields now always written)")
    o("   | ref | hash of run_config.json | config: common fields compared | config problems | new fields (inactive) | summary: common fields | summary problems |")
    o("   |---|---|---|---|---|---|---|")
    for name, step, kick, arm in REFS:
        rc = ref_cfg(name, step, kick, arm, LIMIT_BEFORE_DAY17)
        write_ref(os.path.join(new_root, name), config_dict(rc), ref_summary(rc))
        ref_dir = os.path.join(ROOT, "refs", "day10", name)
        same_hash = sha(os.path.join(ref_dir, "run_config.json")) == sha(os.path.join(new_root, name, "run_config.json"))
        differ += not same_hash
        loaded = []
        for fn in ("run_config.json", "summary.json"):
            with open(os.path.join(ref_dir, fn)) as f:
                r = json.load(f)
            with open(os.path.join(new_root, name, fn)) as f:
                n = json.load(f)
            loaded.append(compare_config.compare(r, n))
        (nc, pc, ac), (ns, ps, _) = loaded
        o(f"   | {name} | {'same' if same_hash else 'DIFFER'} | {nc} | {len(pc)} | {', '.join(ac) or '-'} | {ns} | {len(ps)} |")
    o(f"   hash comparison: {differ}/{len(REFS)} DIFFER")
    o.close()


# --------------------------------------------------------------------- Day 17
def day17():
    o = Out(17)
    o("A. Standard coordinate under the two servo limits, n=10 replicates")
    o("   | arm | limit [deg] | settle 5 % [s] | overshoot [%] | recovery [s] | time at limit [s] |")
    o("   |---|---|---|---|---|---|")
    for arm in ("baseline", "improved"):
        for lim in (LIMIT_BEFORE_DAY17, LIMIT_FROM_DAY17):
            c = std(limit=lim)
            c = improved(c) if arm == "improved" else c
            lb = f"{arm} {lim:.0f}deg"
            o(f"   | {arm} | {lim:.0f} | {env_str(envelope(c, 'settle_s', label=lb))} | "
              f"{env_str(envelope(c, 'overshoot_pct', label=lb), 1)} | "
              f"{env_str(envelope(c, 'recovery_mean_s', label=lb))} | {env_str(envelope(c, 'sat_s', label=lb))} |")
    o("")
    o("Log integrity of the four nominal logs (written to a temporary folder, tools/check_log.py --rate 28.5714):")
    import tempfile
    with tempfile.TemporaryDirectory() as tmp:
        for arm in ("baseline", "improved"):
            for lim in (LIMIT_BEFORE_DAY17, LIMIT_FROM_DAY17):
                c = std(limit=lim, name=f"{arm}_{lim:.0f}deg")
                c = improved(c) if arm == "improved" else c
                p = os.path.join(tmp, f"{c.name}.csv")
                write_csv(simulate(c), p)
                r = subprocess.run([sys.executable, os.path.join(ROOT, "tools", "check_log.py"), p, "--rate", "28.5714"],
                                   cwd=ROOT, capture_output=True, text=True)
                o("   " + r.stdout.strip().splitlines()[0].replace(tmp + os.sep, ""))
    o("")
    o("B. References regenerated under 30 deg (approved), written to refs/day17/ (refs/day10/ kept)")
    for name, step, kick, arm in REFS:
        rc = ref_cfg(name, step, kick, arm, LIMIT_FROM_DAY17)
        s = ref_summary(rc)
        write_ref(os.path.join(ROOT, "refs", "day17", name), config_dict(rc), s)
        rec = "-" if s["recovery_mean_s"] is None else f"{s['recovery_mean_s']:.2f} s"
        o(f"   {name}: settle 5 % {fmt(s['settle_s'])} s, overshoot {s['overshoot_pct']:.2f} %, recovery {rec}")
    o.close()


# --------------------------------------------------------------------- Day 22
def day22():
    o = Out(22)
    base = std(limit=LIMIT_FROM_DAY17, name="final_base")
    impr = improved(std(limit=LIMIT_FROM_DAY17, name="final_impr"))
    o("Final comparison (report table 1): standard coordinate, servo limit 30 deg, ToF 33 ms, PWM 50 Hz, both arms")
    o("nominal = the unperturbed run; envelope = replicates 1..10 (noise seed, start +/-5 mm, pulse phase)")
    o("")
    o("   | metric | baseline nominal | improved nominal | baseline n=10 | improved n=10 |")
    o("   |---|---|---|---|---|")
    rows = [("settling 5 % [s]", "settle_s", 0.05), ("settling 2 % [s]", "settle_s", 0.02),
            ("overshoot [%]", "overshoot_pct", 0.05), ("recovery after pulse [s]", "recovery_mean_s", 0.05),
            ("servo travel [deg]", "travel_deg", 0.05), ("time at limit [s]", "sat_s", 0.05)]
    for label, key, band in rows:
        nb, ni = summ(base, band)[key], summ(impr, band)[key]
        eb, ei = envelope(base, key, band, label="baseline"), envelope(impr, key, band, label="improved")
        nd = 1 if key in ("overshoot_pct", "travel_deg") else 2
        o(f"   | {label} | {fmt(nb, nd)} | {fmt(ni, nd)} | {env_str(eb, nd)} | {env_str(ei, nd)} |")
    o("")
    o("Log integrity of the two nominal logs (tools/check_log.py --rate 28.5714):")
    for c in (base, impr):
        p = o.path(f"{c.name}.csv")
        write_csv(simulate(c), p)
        r = subprocess.run([sys.executable, os.path.join(ROOT, "tools", "check_log.py"), os.path.relpath(p, ROOT),
                            "--rate", "28.5714"], cwd=ROOT, capture_output=True, text=True)
        o("   " + r.stdout.strip().splitlines()[0])
    o("")
    o("Power control: same replication with sensor noise x5")
    for label, key, band in rows[:4]:
        eb = envelope(replace(base, noise_scale=5.0), key, band, label="baseline noise x5")
        ei = envelope(replace(impr, noise_scale=5.0), key, band, label="improved noise x5")
        o(f"   {label}: baseline {env_str(eb)} | improved {env_str(ei)}")
    o.close()


DAYS = {
    1: day01,
    2: day02,
    3: day03,
    4: day04,
    5: day05,
    7: day07,
    8: day08,
    9: day09,
    10: day10,
    12: day12,
    17: day17,
    22: day22,
}


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--day", type=int, choices=sorted(DAYS))
    ap.add_argument("--all", action="store_true")
    args = ap.parse_args()
    if not args.all and args.day is None:
        ap.error("give --day N or --all")
    for d in (sorted(DAYS) if args.all else [args.day]):
        print(f"===== Day {d:02d}")
        DAYS[d]()


if __name__ == "__main__":
    main()
