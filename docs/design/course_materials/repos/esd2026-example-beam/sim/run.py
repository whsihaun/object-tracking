"""Run one closed-loop simulation and return its log.

    python3 sim/run.py                      # default config, prints a summary
    python3 sim/run.py --csv out.csv        # also write the log

The loop runs once per ToF sample (event-driven, like the rig): read -> to_mm
-> PID -> end-zone guard -> servo. The plant integrates at 1 ms in between.
"""

import argparse
import csv
import json
import math
import os
import random
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from ctrl.pid import PID                       # noqa: E402
from ctrl.safety import EndGuard               # noqa: E402
from hw.servo import Servo                     # noqa: E402
from hw.tof import ToF, to_mm                  # noqa: E402
from sim import metrics                        # noqa: E402
from sim.config import RunConfig, config_hash  # noqa: E402
from sim.disturbance import grid_times, kick_sequence  # noqa: E402
from sim.plant import BeamPlant, PlantParams, tof_period_ms  # noqa: E402

COLUMNS = ["t", "tick", "raw", "x_mm", "x_true_mm", "ref_mm", "u_deg", "theta_deg",
           "sat", "guard", "kick_deg"]
SETTLE_HOLD_S = 2.0


def reference(cfg, t):
    """Hold x0, then move to step_to along a cosine profile whose average speed
    is ref_rate (0 = jump). Returns (ref, ref_rate). The profile starts and ends
    with zero speed, so a velocity feed-forward term cannot kick."""
    if t < cfg.step_at_s:
        return cfg.x0_mm, 0.0
    span = cfg.step_to_mm - cfg.x0_mm
    if cfg.ref_rate_mm_s <= 0 or span == 0:
        return cfg.step_to_mm, 0.0
    dur = abs(span) / cfg.ref_rate_mm_s
    tau = (t - cfg.step_at_s) / dur
    if tau >= 1.0:
        return cfg.step_to_mm, 0.0
    ref = cfg.x0_mm + span * (1.0 - math.cos(math.pi * tau)) / 2.0
    rate = span * math.pi * math.sin(math.pi * tau) / (2.0 * dur)
    return ref, rate


def simulate(cfg, controller_alive=True, guard_conv=None, params=None):
    """Return a log dict (columns + run facts).

    controller_alive=False reproduces a loop that never started (Day 2): the
    sensor keeps logging, nothing commands the servo.
    guard_conv(raw) -> mm overrides the guard's position source (Day 3 replica).
    """
    rng = random.Random(cfg.seed)
    plant = BeamPlant(rng, x0_mm=cfg.x0_mm, budget_ms=cfg.tof_budget_ms,
                      noise_scale=cfg.noise_scale, pwm_hz=cfg.pwm_hz,
                      servo_enabled=controller_alive, params=params)
    tof = ToF("sim", plant, budget_ms=cfg.tof_budget_ms)
    servo = Servo("sim", plant, limit_deg=cfg.servo_limit_deg, pwm_hz=cfg.pwm_hz)
    period_ms = tof_period_ms(cfg.tof_budget_ms)
    fs = 1000.0 / period_ms
    pid = PID(cfg.kp, cfg.ki, cfg.kd, fs, cfg.deriv_fc_hz, cfg.servo_limit_deg,
              anti_windup=cfg.anti_windup, ff_velocity=cfg.ff_velocity)
    guard = EndGuard(u_limit=cfg.servo_limit_deg)
    deadband = (params or PlantParams()).servo_deadband_deg

    seq = kick_sequence(cfg)
    planned = grid_times(cfg) if cfg.kick_mode == "grid" else []
    kick_starts, kick_sizes = [], []
    pulse_until, pulse = -1.0, 0.0
    settled_since = None

    log = {c: [] for c in COLUMNS}
    n_ticks = int(cfg.duration_s * 1000) // period_ms + 1
    loop_ticks = 0
    for k in range(n_ticks):
        t = k * period_ms / 1000.0
        raw = tof.read_raw()
        x = to_mm(raw)
        ref, ref_rate = reference(cfg, t)

        # disturbance schedule
        n_done = len(kick_starts)
        if n_done < len(seq) and t >= pulse_until:
            start = False
            if cfg.kick_mode == "grid":
                start = t >= planned[n_done]
            else:
                if t >= cfg.kick_first_s and abs(plant.x - ref) <= metrics.RECOVER_BAND_MM:
                    settled_since = t if settled_since is None else settled_since
                    start = t - settled_since >= SETTLE_HOLD_S
                else:
                    settled_since = None
            if start:
                pulse, pulse_until = seq[n_done], t + cfg.kick_len_s
                kick_starts.append(t)
                kick_sizes.append(pulse)
                settled_since = None
        active_pulse = pulse if t < pulse_until else 0.0

        sat = engaged = 0
        if controller_alive:
            u, sat = pid.update(ref, x, ref_rate)
            if cfg.guard:
                xg = x if guard_conv is None else guard_conv(raw)
                u, engaged = guard.apply(xg, u)
            if cfg.deadband_comp:
                du = u - servo.last_cmd
                if 0 < abs(du) < deadband:
                    u = servo.last_cmd + (deadband if du > 0 else -deadband)
            sent, clipped = servo.set_angle(u + active_pulse)
            sat = int(sat or clipped)
            loop_ticks += 1
        row = (t, k, raw, x, plant.x, ref, servo.last_cmd, plant.theta,
               int(sat), int(engaged), active_pulse)
        for c, v in zip(COLUMNS, row):
            log[c].append(v)
        plant.advance(period_ms)

    log.update({
        "kick_starts": kick_starts,
        "kick_sizes": kick_sizes,
        "travel_deg": plant.travel_deg,
        "collisions": plant.collisions,
        "loop_ticks": loop_ticks,
        "fs_hz": fs,
        "deriv_window": pid.window,
        "budget_us": int(round(cfg.tof_budget_ms * 1000)),   # realised value, as a rig driver reports it
        "pwm_hz_realised": 1000.0 / plant.latch_ms,
        "guard_engagements": guard.engaged_count,
        "config_hash": config_hash(cfg),
    })
    return log


def summarize(log, cfg, band_frac=0.02):
    rec = metrics.recovery_times(log)
    rec_m, rec_sd, rec_n = metrics.mean_sd(rec)
    travel, sat_s = metrics.effort(log)
    return {
        "settle_s": metrics.step_settling(log, cfg, band_frac),
        "overshoot_pct": metrics.overshoot_pct(log, cfg),
        "kicks": len(log["kick_starts"]),
        "recovery_mean_s": rec_m,
        "recovery_unrecovered": sum(1 for r in rec if r is None),
        "mean_abs_err_mm": metrics.mean_abs_error(log),
        "travel_deg": travel,
        "sat_s": sat_s,
        "collisions": len(log["collisions"]),
        "max_abs_x_mm": max(abs(v) for v in log["x_true_mm"]),
        "deriv_window": log["deriv_window"],
        "fs_hz": log["fs_hz"],
        "budget_us": log["budget_us"],
        "loop_ticks": log["loop_ticks"],
        "rows": len(log["t"]),
    }


def write_csv(log, path, columns=COLUMNS):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(columns)
        for i in range(len(log["t"])):
            w.writerow([_fmt(log[c][i]) for c in columns])


def _fmt(v):
    return f"{v:.4f}" if isinstance(v, float) else v


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", help="JSON file with RunConfig fields to override")
    ap.add_argument("--csv", help="write the log here")
    ap.add_argument("--band", type=float, default=0.02, help="settling band as a fraction of the step")
    args = ap.parse_args()
    cfg = RunConfig()
    if args.config:
        with open(args.config) as f:
            cfg = RunConfig(**json.load(f))
    log = simulate(cfg)
    if args.csv:
        write_csv(log, args.csv)
    print(json.dumps(summarize(log, cfg, args.band), indent=1))


if __name__ == "__main__":
    main()
