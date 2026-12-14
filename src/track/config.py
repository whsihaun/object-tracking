"""Tuning values of the tracking loop (docs/design/17). These are NOT limits: every angle limit and safety
threshold stays in hw/limits.py and is read from there. Values marked ASSUMED are not measured yet."""

from __future__ import annotations

import math
from dataclasses import dataclass, asdict, replace

from hw import limits as L
from src import kalman as K

MODES = ("p", "ff", "kf", "kf_lag", "learned")
# Kalman in px, the same as tools/laser_gate_run.py (agent assumptions 2026-12-12, see there). One copy for the
# tracker at run time and the offline replay that builds the training samples (train/dataset.py).
KALMAN_PX = K.KalmanConfig(jerk_psd=1e10, meas_var=2.0, init_vel_std=500.0, init_acc_std=5000.0)


def check_ramp_limits(speed_deg_s: float, acc_deg_s2: float) -> None:
    """Raise ValueError if the servo ramp would exceed hw/limits.py LASER_TRACK_MAX_* (read at call time)."""
    for name, v, lim in (("speed", speed_deg_s, L.LASER_TRACK_MAX_SPEED_DEG_S),
                         ("acceleration", acc_deg_s2, L.LASER_TRACK_MAX_ACC_DEG_S2)):
        if not (isinstance(v, (int, float)) and math.isfinite(v) and 0 < v <= lim):
            raise ValueError(f"servo {name} {v!r} must be in (0, {lim:g}] (hw/limits.py LASER_TRACK_MAX_*)")


@dataclass(frozen=True)
class TrackConfig:
    mode: str = "kf_lag"
    feedback: bool = False               # laser spot PI on top of the feedforward (modes ff..learned)
    latency_ms: float = 60.0             # the value abl6 / hs1 ran with. The measured command -> laser spot L50 is
                                         # 77.1 +- 0.4 ms (tools/latency_run.py 2026-12-14 14:33-14:35, n = 3 runs x 40
                                         # steps, logs/experiments/2026-12-14-latency.md), but kf_lag on hold_sweep with
                                         # 77 was worse (err RMS 8.36 vs 7.26 mm, n = 1) and cut the fast lag by only
                                         # 1.9 mm (< the preregistered 2 mm), so 60 stays the common condition
    control_hz: float = 100.0
    servo_write_hz: float = 50.0         # the PCA9685 runs at 50 Hz: a faster write changes nothing
    # servo ramp (07 section 6, Ruckig substitute): at most hw/limits.py LASER_TRACK_MAX_* (a limit, not tuning)
    max_speed_deg_s: float = L.LASER_TRACK_MAX_SPEED_DEG_S
    max_acc_deg_s2: float = L.LASER_TRACK_MAX_ACC_DEG_S2
    # P centering baseline and spot feedback, in angle space through the aim map Jacobian
    kp: float = 4.0                      # [1/s]: angle error -> angle rate (mode p)
    ki: float = 2.0                      # [1/s]: integral of the spot error (feedback)
    kfb: float = 0.3                     # proportional share of the spot error added to the feedforward
    i_max_deg: float = 4.0               # anti-windup clamp of the integral [deg]
    # Hold the integral on an axis whose ramp lags its target by more than this [deg] (or that is clipped).
    # Agent assumption (2026-12-12): above the ramp's own lag behind a target moving at the speed limit,
    # v^2 / (2 a) = 20^2 / (2 * 200) = 1.0 deg then, 45^2 / (2 * 800) = 1.27 deg with the limits of
    # 2026-12-13 (hw/limits.py); a larger lag means the servo is not following.
    i_freeze_lag_deg: float = 1.5
    spot_max_age_s: float = 0.1          # spot older than this -> no feedback this tick
    # spot detector
    spot_roi_px: int = 80
    mask_spot: bool = True
    # learned predictor fallback
    # Residual larger than this many ball diameters -> CA. ASSUMED margin over a measurement (2026-12-12,
    # models/pred.npz on the val run 2228 sweep_a_x2, |z| <= 6 samples): max |residual| 0.43 / 0.91 / 1.80 /
    # 3.40 / 4.82 D at h = 20 / 50 / 80 / 120 / 150 ms (h_max of the model); 4.82 x 1.25 = 6.0. The earlier
    # 0.5 sent 8.5 % / 33.6 % of the test run (2207 wide_x2) back to CA at h = 80 / 120 ms.
    # train/evaluate.py and Predictor take their default from here.
    learned_max_residual_ball: float = 6.0
    learned_max_z: float = 6.0               # normalised input outside +/- this -> CA

    def __post_init__(self) -> None:
        if self.mode not in MODES:
            raise ValueError(f"mode {self.mode!r} not in {MODES}")
        if self.mode == "p" and self.feedback:
            raise ValueError("mode p is feedback only; --feedback applies to ff .. learned")
        for k, v in asdict(self).items():
            if isinstance(v, float) and not (math.isfinite(v) and v >= 0):
                raise ValueError(f"{k} must be a finite number >= 0, got {v!r}")
        for k in ("control_hz", "servo_write_hz", "max_speed_deg_s", "max_acc_deg_s2"):
            if getattr(self, k) <= 0:
                raise ValueError(f"{k} must be > 0")
        check_ramp_limits(self.max_speed_deg_s, self.max_acc_deg_s2)

    def with_(self, **kw) -> "TrackConfig":
        return replace(self, **kw)

    def as_dict(self) -> dict:
        return asdict(self)
