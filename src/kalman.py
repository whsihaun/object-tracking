"""Constant-acceleration (CA) Kalman tracker for the target position, one filter per axis
(docs/design/07 sections 3-4, docs/design/09 stage 4).

Adapted from third_party/aegis/src/aegis/kalman.py `CVKalman1D` / `TargetKalman3D`
(MikeBertin/aegis @ aac9e3a, MIT License, Copyright (c) 2026 Mike Bertin -- full text in
third_party/aegis/LICENSE).

Kept from the original: F and Q are rebuilt at every step from the actual time step (variable
frame rate), the textbook predict / update equations, and one independent filter per axis.
Changes:
  - state [position, velocity, acceleration] per axis (CA, 07 section 3) instead of
    [position, velocity]; Q is the continuous white-jerk model with one spectral density q
  - steps take the frame capture time t [s] (Frame.t_ns / 1e9), not a dt: dt = t - previous t, so
    dropped frames and timing jitter enter the model (07: "dt = timestamp difference")
  - gating: a measurement whose normalised innovation squared (NIS = squared Mahalanobis distance,
    summed over the axes) exceeds gate_chi2 is rejected (07 section 3)
  - coasting: a missing or rejected measurement only predicts; once the last accepted measurement is
    older than max_coast_s the track is dropped and the next measurement starts a new one
  - predict_at(t): pure extrapolation to a later time for the latency compensation (07 section 4:
    aim at the state predicted to now + L) and for the control ticks between frames
  - Joseph-form covariance update (P stays symmetric and positive definite)
  - every setting is checked (finite, > 0); a non-increasing or non-finite time raises

Units: one length unit throughout -- pixels until src/sensing/calib.py exists (docs/frames.md, D2),
then mm. jerk_psd q [unit^2/s^5], meas_var R [unit^2] (07: the variance of the static-target jitter,
measured at stage 1), init_vel_std [unit/s], init_acc_std [unit/s^2].

Safety (docs/design/08) reads `consecutive_hits`, `pos_std` and `last_hit_t` from the TrackState;
it keeps its own thresholds (hw/limits.py SAFETY_*), this module does not decide the laser.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional, Sequence

import numpy as np

LOST, TRACKING, COASTING = "lost", "tracking", "coasting"
GATE_CHI2_2DOF_999 = 13.8155     # chi-square, 2 degrees of freedom, 99.9 % quantile


def _check_positive(name: str, v) -> None:
    if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or v <= 0:
        raise ValueError(f"{name} must be a finite number > 0, got {v!r}")


@dataclass(frozen=True)
class KalmanConfig:
    jerk_psd: float                  # q [unit^2/s^5] -- tuning value
    meas_var: float                  # R [unit^2] -- measured static-target jitter variance
    init_vel_std: float              # spread of the velocity at a new track [unit/s]
    init_acc_std: float              # spread of the acceleration at a new track [unit/s^2]
    gate_chi2: Optional[float] = GATE_CHI2_2DOF_999   # assumption; None = no gating (ablation only)
    max_coast_s: float = 0.25        # assumption: predict-only time before the track is dropped

    def __post_init__(self) -> None:
        for name in ("jerk_psd", "meas_var", "init_vel_std", "init_acc_std", "max_coast_s"):
            _check_positive(name, getattr(self, name))
        if self.gate_chi2 is not None:
            _check_positive("gate_chi2", self.gate_chi2)


def transition(dt: float) -> np.ndarray:
    """F for one axis, state [p, v, a]."""
    return np.array([[1.0, dt, 0.5 * dt * dt],
                     [0.0, 1.0, dt],
                     [0.0, 0.0, 1.0]])


def white_jerk_q(q: float, dt: float) -> np.ndarray:
    """Process noise of a continuous white jerk with spectral density q, integrated over dt."""
    d2, d3, d4, d5 = dt ** 2, dt ** 3, dt ** 4, dt ** 5
    return q * np.array([[d5 / 20, d4 / 8, d3 / 6],
                         [d4 / 8, d3 / 3, d2 / 2],
                         [d3 / 6, d2 / 2, dt]])


@dataclass(frozen=True)
class Prediction:
    t: float
    pos: tuple                       # per axis [unit]
    vel: tuple                       # [unit/s]
    acc: tuple                       # [unit/s^2]
    pos_std: tuple                   # sqrt of the position variance per axis [unit]


@dataclass(frozen=True)
class TrackState:
    t: float                         # time of the last step (frame capture time) [s]
    status: str                      # LOST / TRACKING (measurement accepted now) / COASTING
    estimate: Optional[Prediction]   # None when LOST
    consecutive_hits: int            # accepted measurements in a row, 0 after a miss or rejection
    last_hit_t: Optional[float]      # time of the last accepted measurement in this track
    accepted: Optional[bool]         # None: no measurement this step
    nis: Optional[float]             # normalised innovation squared of this step's measurement


class TargetTracker:
    """One CA Kalman filter per axis with shared gating, coasting and track loss."""

    def __init__(self, cfg: KalmanConfig, axes: int = 2) -> None:
        if not isinstance(cfg, KalmanConfig):
            raise TypeError("cfg must be a KalmanConfig")
        self.cfg = cfg
        self.axes = axes
        self.stats = {"steps": 0, "accepted": 0, "rejected": 0, "missing": 0,
                      "tracks_started": 0, "tracks_lost": 0}
        self.reset()

    def reset(self) -> None:
        self._x: Optional[np.ndarray] = None       # (axes, 3)
        self._P: Optional[np.ndarray] = None       # (axes, 3, 3)
        self._t: Optional[float] = None
        self._last_hit: Optional[float] = None
        self._hits = 0
        self._state = TrackState(math.nan, LOST, None, 0, None, None, None)

    @property
    def state(self) -> TrackState:
        return self._state

    # ---------------------------------------------------------------- helpers
    def _check_time(self, t) -> float:
        if isinstance(t, bool) or not isinstance(t, (int, float)) or not math.isfinite(t):
            raise ValueError(f"time must be a finite number of seconds, got {t!r}")
        return float(t)

    def _check_z(self, z) -> np.ndarray:
        arr = np.asarray(z, dtype=float)
        if arr.shape != (self.axes,) or not np.all(np.isfinite(arr)):
            raise ValueError(f"measurement must be {self.axes} finite numbers (or None), got {z!r}")
        return arr

    def _start(self, z: np.ndarray, t: float) -> None:
        c = self.cfg
        self._x = np.zeros((self.axes, 3))
        self._x[:, 0] = z
        self._P = np.tile(np.diag([c.meas_var, c.init_vel_std ** 2, c.init_acc_std ** 2]), (self.axes, 1, 1))
        self._last_hit, self._hits = t, 1
        self.stats["tracks_started"] += 1

    def _extrapolate(self, dt: float):
        F, Q = transition(dt), white_jerk_q(self.cfg.jerk_psd, dt)
        x = self._x @ F.T                                   # each row: F @ x_axis
        P = F @ self._P @ F.T + Q                           # broadcasts over the axes
        return x, P

    @staticmethod
    def _prediction(t: float, x: np.ndarray, P: np.ndarray) -> Prediction:
        return Prediction(t, tuple(x[:, 0]), tuple(x[:, 1]), tuple(x[:, 2]), tuple(np.sqrt(P[:, 0, 0])))

    # ---------------------------------------------------------------- public
    def step(self, t, z: Optional[Sequence[float]] = None) -> TrackState:
        """Advance to frame time t [s] with the detection z (one value per axis) or None."""
        t = self._check_time(t)
        if self._t is not None and t <= self._t:
            raise ValueError(f"time must increase: {t!r} after {self._t!r}")
        zz = None if z is None else self._check_z(z)
        self.stats["steps"] += 1
        if zz is None:
            self.stats["missing"] += 1

        if self._x is not None and t - self._last_hit > self.cfg.max_coast_s:
            self._x = self._P = None                        # coasted too long: drop the track
            self._hits = 0
            self.stats["tracks_lost"] += 1

        if self._x is None:
            self._t = t
            if zz is None:
                self._state = TrackState(t, LOST, None, 0, None, None, None)
                return self._state
            self._start(zz, t)
            self.stats["accepted"] += 1
            self._state = TrackState(t, TRACKING, self._prediction(t, self._x, self._P),
                                     self._hits, t, True, None)
            return self._state

        x, P = self._extrapolate(t - self._t)
        accepted, nis = None, None
        if zz is not None:
            y = zz - x[:, 0]                                # innovation per axis
            S = P[:, 0, 0] + self.cfg.meas_var
            nis = float(np.sum(y * y / S))
            accepted = self.cfg.gate_chi2 is None or nis <= self.cfg.gate_chi2
            if accepted:
                H = np.array([1.0, 0.0, 0.0])
                eye = np.eye(3)
                for i in range(self.axes):
                    K = P[i][:, 0] / S[i]                   # P H^T S^-1
                    x[i] = x[i] + K * y[i]
                    A = eye - np.outer(K, H)
                    P[i] = A @ P[i] @ A.T + np.outer(K, K) * self.cfg.meas_var   # Joseph form
                self._last_hit = t
                self._hits += 1
                self.stats["accepted"] += 1
            else:
                self._hits = 0
                self.stats["rejected"] += 1
        else:
            self._hits = 0
        self._x, self._P, self._t = x, P, t
        status = TRACKING if accepted else COASTING
        self._state = TrackState(t, status, self._prediction(t, x, P), self._hits, self._last_hit, accepted, nis)
        return self._state

    def posterior(self):
        """Copies of the state (axes x 3) and covariance (axes x 3 x 3) at the last step; None when LOST."""
        if self._x is None:
            return None
        return self._x.copy(), self._P.copy()

    def predict_at(self, t) -> Optional[Prediction]:
        """State extrapolated to time t >= the last step (no change to the filter); None when LOST.

        For the latency compensation call it with now + L (07 section 4). Whether the track is still
        usable is the caller's decision from `state` (status, last_hit_t), not this function's.
        """
        t = self._check_time(t)
        if self._x is None:
            return None
        if t < self._t:
            raise ValueError(f"cannot predict backwards: {t!r} before {self._t!r}")
        x, P = self._extrapolate(t - self._t)
        return self._prediction(t, x, P)
