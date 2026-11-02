"""PID position controller, run once per ToF sample.

    u = Kp*e + I - Kd*dy/dt + [Kd*dr/dt if ff_velocity]

- Derivative on measurement (y), not on error: a setpoint change does not kick u.
- dy/dt is a moving average of first differences over `window` samples, which
  equals (y[k] - y[k-window]) / (window * Ts). window = round(fs / fc) is an
  INTEGER: cut-off values that round to the same window give identical output
  (Day 7). The realised window is logged with every run.
- anti_windup="clamp": conditional integration -- the integrator does not grow
  while the output is saturated in the direction of the error.
- ff_velocity: adds Kd times the reference velocity, so the derivative term
  does not brake the ball while the reference ramps. Scouted on Day 5: it
  raised overshoot on this plant, so the improved arm leaves it off.

Gains live in run configs, never here. They are values for the fictional plant
in sim/ and must be re-tuned on every real rig.
"""

from collections import deque

from hw import limits


def derivative_window(fs_hz, fc_hz):
    return max(1, int(round(fs_hz / fc_hz)))


class PID:
    def __init__(self, kp, ki, kd, fs_hz, fc_hz, u_limit,
                 anti_windup="off", ff_velocity=False):
        if anti_windup not in ("off", "clamp"):
            raise ValueError(f"anti_windup must be 'off' or 'clamp', not {anti_windup!r}")
        self.kp, self.ki, self.kd = kp, ki, kd
        self.ts = 1.0 / fs_hz
        self.window = derivative_window(fs_hz, fc_hz)
        self.u_limit = u_limit
        self.anti_windup = anti_windup
        self.ff_velocity = ff_velocity
        self.hist = deque(maxlen=self.window + 1)
        self.integ = 0.0

    def reset_integrator(self):
        self.integ = 0.0

    def update(self, ref, y, ref_rate=0.0):
        """Return (u, saturated). ref, y in mm; ref_rate in mm/s; u in deg."""
        e = ref - y
        self.hist.append(y)
        n = len(self.hist) - 1
        dy = (self.hist[-1] - self.hist[0]) / (n * self.ts) if n > 0 else 0.0
        u_raw = self.kp * e + self.integ - self.kd * dy
        if self.ff_velocity:
            u_raw += self.kd * ref_rate
        u, sat = limits.clamp(u_raw, -self.u_limit, self.u_limit, "pid")
        pushing_out = sat and (e > 0) == (u_raw > 0)
        if self.anti_windup == "off" or not pushing_out:
            self.integ += self.ki * e * self.ts
        return u, sat
