"""Pan / tilt command from the predicted target (docs/design/17 section 4, 07 section 6).

  p        P centering baseline: cmd += kp * J @ (target - spot) * dt, only while the spot is seen
  ff ..    feedforward cmd = aim_map(target) [+ feedback]
  feedback spot PI: e = J @ (ball - spot) of the same frame [deg]; cmd = ff + kfb * e + I,
           I += ki * e * dt only while the spot is fresh, |I| <= i_max (anti-windup clamp); I is kept
           (not reset) while the spot is missing, so a short miss does not throw away the bias.
           Anti-windup by axis: I is also held (kept, not reset) on an axis that the servo stage clipped at
           its angle limit, or whose ramp lagged its target by more than i_freeze_lag_deg, on the last tick
           (sync): there the spot error comes from the stage not following, not from an aim bias
No D term (image noise, 07 section 6). Angles are not limited here: servo_cmd.py does it (hw/limits.py).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np

from src.sensing.calib import AimMap
from src.track.config import TrackConfig


@dataclass(frozen=True)
class SpotObs:
    t: float                     # frame time of the spot
    uv: tuple                    # spot (u, v) [px]
    ball_uv: Optional[tuple]     # ball detection of the same frame, None if missed


class Controller:
    def __init__(self, cfg: TrackConfig, aim: AimMap, start_deg: tuple) -> None:
        self.cfg, self.aim = cfg, aim
        self.cmd = np.array(start_deg, float)
        self.integral = np.zeros(2)
        self.i_hold = np.zeros(2, bool)          # per axis: the servo stage did not deliver (set by sync)
        self.last_err_deg: Optional[np.ndarray] = None

    def _spot_err_deg(self, spot: Optional[SpotObs], now: float, target_uv=None) -> Optional[np.ndarray]:
        if spot is None or now - spot.t > self.cfg.spot_max_age_s:
            return None
        ref = target_uv if target_uv is not None else spot.ball_uv
        if ref is None:
            return None
        e_px = np.array(ref, float) - np.array(spot.uv, float)
        return self.aim.jacobian(*spot.uv) @ e_px

    def step(self, now: float, dt: float, target_uv, spot: Optional[SpotObs]) -> np.ndarray:
        """Returns the desired (pan, tilt) [deg] before the servo limits and ramp."""
        c = self.cfg
        if c.mode == "p":
            e = self._spot_err_deg(spot, now, target_uv) if target_uv is not None else None
            self.last_err_deg = e
            if e is not None:
                self.cmd = self.cmd + c.kp * e * dt
            return self.cmd.copy()
        if target_uv is None:
            self.last_err_deg = None
            return self.cmd.copy()              # nothing to aim at: hold (the gate is OFF: occluded)
        ff = np.array(self.aim.angles(*target_uv))
        out = ff
        if c.feedback:
            e = self._spot_err_deg(spot, now)
            self.last_err_deg = e
            if e is not None:
                step = np.where(self.i_hold, 0.0, c.ki * e * dt)
                self.integral = np.clip(self.integral + step, -c.i_max_deg, c.i_max_deg)
                out = ff + c.kfb * e + self.integral
            else:
                out = ff + self.integral
        self.cmd = out
        return out.copy()

    def sync(self, actual_deg, clipped_axes=(False, False), lag_deg=(0.0, 0.0)) -> None:
        """After the servo stage (servo_cmd.ServoCommander.step): mode p follows the limited, ramped angle
        (its command does not wind past the limit); the feedback integral is held on the next tick on each
        axis that was clipped or whose ramp lag (limited target - ramped angle) exceeds i_freeze_lag_deg."""
        if self.cfg.mode == "p":
            self.cmd = np.array(actual_deg, float)
        self.i_hold = (np.asarray(clipped_axes, bool)
                       | (np.abs(np.asarray(lag_deg, float)) > self.cfg.i_freeze_lag_deg))
