"""Metrics computed from a run log (docs/design/metrics.md).

A log is a dict of equal-length column lists. Simulator logs carry the true
position `x_true_mm`, and the metrics use it when present; a rig log only has
the measured `x_mm`. Every metric is computed from the rows that are IN the log:
if rows are missing, the metric is wrong without saying so -- check the log
first (tools/check_log.py, AGENTS.md 4-5).
"""

import math

RECOVER_BAND_MM = 5.0


def _pos(log):
    return log["x_true_mm"] if "x_true_mm" in log else log["x_mm"]


def settling_time(log, t0, target, band_mm, t_end=None):
    """Time from t0 until x stays within target +/- band_mm (up to t_end). None if never."""
    t, x = log["t"], _pos(log)
    t_end = t[-1] if t_end is None else t_end
    idx = [i for i, ti in enumerate(t) if t0 <= ti <= t_end]
    if not idx:
        return None
    last_out = None
    for i in idx:
        if abs(x[i] - target) > band_mm:
            last_out = i
    if last_out is None:
        return 0.0
    if last_out == idx[-1]:
        return None
    return t[last_out + 1] - t0


def step_settling(log, cfg, band_frac):
    """Settling time after the reference starts to move, band = band_frac * |step|."""
    step = abs(cfg.step_to_mm - cfg.x0_mm)
    return settling_time(log, cfg.step_at_s, cfg.step_to_mm, band_frac * step,
                         t_end=_first_kick(log, cfg))


def overshoot_pct(log, cfg):
    t, x = log["t"], _pos(log)
    t_end = _first_kick(log, cfg)
    direction = 1.0 if cfg.step_to_mm >= cfg.x0_mm else -1.0
    beyond = [direction * (xi - cfg.step_to_mm) for ti, xi in zip(t, x)
              if cfg.step_at_s <= ti <= t_end]
    step = abs(cfg.step_to_mm - cfg.x0_mm)
    return max(0.0, max(beyond)) / step * 100.0 if beyond and step else 0.0


def _first_kick(log, cfg):
    starts = log.get("kick_starts", [])
    return starts[0] if starts else log["t"][-1]


def recovery_times(log, band_mm=RECOVER_BAND_MM):
    """Per kick: time from pulse start until x stays within ref +/- band (until the next kick)."""
    t, x, ref = log["t"], _pos(log), log["ref_mm"]
    starts = log.get("kick_starts", [])
    out = []
    for k, t0 in enumerate(starts):
        t1 = starts[k + 1] if k + 1 < len(starts) else t[-1]
        idx = [i for i, ti in enumerate(t) if t0 <= ti < t1]
        last_out = None
        for i in idx:
            if abs(x[i] - ref[i]) > band_mm:
                last_out = i
        if last_out is None:
            out.append(0.0)
        elif last_out == idx[-1]:
            out.append(None)
        else:
            out.append(t[last_out + 1] - t0)
    return out


def mean_abs_error(log, t_from=0.0, t_to=None):
    t, x, ref = log["t"], _pos(log), log["ref_mm"]
    t_to = t[-1] if t_to is None else t_to
    errs = [abs(xi - ri) for ti, xi, ri in zip(t, x, ref) if t_from <= ti <= t_to]
    return sum(errs) / len(errs) if errs else float("nan")


def effort(log):
    """Input effort: servo travel [deg] and time spent at the command limit [s]."""
    t = log["t"]
    dt = (t[-1] - t[0]) / max(1, len(t) - 1)
    return log.get("travel_deg", float("nan")), sum(log["sat"]) * dt


def mean_sd(values):
    vals = [v for v in values if v is not None and not math.isnan(v)]
    if not vals:
        return float("nan"), float("nan"), 0
    m = sum(vals) / len(vals)
    sd = math.sqrt(sum((v - m) ** 2 for v in vals) / (len(vals) - 1)) if len(vals) > 1 else 0.0
    return m, sd, len(vals)
