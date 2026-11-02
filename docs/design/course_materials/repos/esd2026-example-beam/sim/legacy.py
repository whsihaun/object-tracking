"""Replicas of code paths that were found wrong, kept ONLY so that
sim/reproduce.py can regenerate the numbers quoted in the meeting notes.

Nothing in ctrl/, hw/ or tools/ imports this module. Each function names the
Day on which the original was replaced; `git log -p` shows the original.
"""

from hw import tof

# Day 3: ctrl/safety.py converted the raw reading on its own, linearly.
# Correct near the sensor; reads short at the far end (sensor compression).
def linear_guard_mm(raw):
    return raw - (tof.BEAM_HALF_MM + tof.MOUNT_OFFSET_MM)


# Day 3: hw/tof.py looked rows up by index, assuming the calibration table is
# evenly spaced in raw reading. True for the Day 1 table (taken at even raw
# readings), false for the Day 3 table (taken at even ruler distances).
def to_mm_uniform_index(raw, table):
    xs, ys = table
    step = xs[1] - xs[0]
    i = int((raw - xs[0]) // step)
    i = max(0, min(len(xs) - 2, i))
    frac = (raw - (xs[0] + i * step)) / step
    dist = ys[i] + frac * (ys[i + 1] - ys[i])
    return dist - (tof.BEAM_HALF_MM + tof.MOUNT_OFFSET_MM)


# Day 8: the condition check grepped the driver log for a key that the driver
# never writes. No match -> nothing to compare -> it printed a tick.
def grep_budget_check(driver_log_lines):
    found = [ln for ln in driver_log_lines if "timing_budget" in ln]
    values = {ln.split("=")[1].strip() for ln in found}
    return "✓ budgets match" if len(values) <= 1 else "✗ budgets differ"


# Day 8: the arm was taken from the file path, so a baseline run stored under
# runs/improved-vs-baseline/ was counted as "improved".
def arm_from_path(path):
    return "improved" if "improved" in path else "baseline"


# Day 12: before the refactor, run_config.json carried the anti-windup and
# feed-forward fields only for the improved arm.
def config_dict_v1(cfg):
    from sim.config import config_dict
    d = config_dict(cfg)
    if cfg.arm != "improved":
        d.pop("anti_windup")
        d.pop("ff_velocity")
    return d
