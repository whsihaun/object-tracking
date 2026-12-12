"""Tuning values of the tracking loop (docs/design/17). These are NOT limits: every angle limit and safety
threshold stays in hw/limits.py and is read from there. Values marked ASSUMED are not measured yet."""

from __future__ import annotations

import math
from dataclasses import dataclass, asdict, replace

from src import kalman as K

MODES = ("p", "ff", "kf", "kf_lag", "learned")
# Kalman in px, the same as tools/laser_gate_run.py (agent assumptions 2026-12-12, see there). One copy for the
# tracker at run time and the offline replay that builds the training samples (train/dataset.py).
KALMAN_PX = K.KalmanConfig(jerk_psd=1e10, meas_var=2.0, init_vel_std=500.0, init_acc_std=5000.0)


@dataclass(frozen=True)
class TrackConfig:
    mode: str = "kf_lag"
    feedback: bool = False               # laser spot PI on top of the feedforward (modes ff..learned)
    latency_ms: float = 60.0             # ASSUMED command -> servo response (L_act, 07 section 4); measure (09 stage 2)
    control_hz: float = 100.0
    servo_write_hz: float = 50.0         # the PCA9685 runs at 50 Hz: a faster write changes nothing
    # servo ramp (07 section 6, Ruckig substitute). ASSUMED: MG90S no-load ~600 deg/s; start well below
    max_speed_deg_s: float = 250.0
    max_acc_deg_s2: float = 4000.0
    # P centering baseline and spot feedback, in angle space through the aim map Jacobian
    kp: float = 4.0                      # [1/s]: angle error -> angle rate (mode p)
    ki: float = 2.0                      # [1/s]: integral of the spot error (feedback)
    kfb: float = 0.3                     # proportional share of the spot error added to the feedforward
    i_max_deg: float = 4.0               # anti-windup clamp of the integral [deg]
    spot_max_age_s: float = 0.1          # spot older than this -> no feedback this tick
    # spot detector
    spot_roi_px: int = 80
    mask_spot: bool = True
    # learned predictor fallback
    learned_max_residual_ball: float = 0.5   # residual larger than this many ball diameters -> CA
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

    def with_(self, **kw) -> "TrackConfig":
        return replace(self, **kw)

    def as_dict(self) -> dict:
        return asdict(self)
