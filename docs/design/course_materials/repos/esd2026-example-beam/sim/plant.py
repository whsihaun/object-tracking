"""Ball-on-beam plant, servo and ToF sensor models (docs/design/plant-model.md).

Every parameter is an assumed value for a fictional rig. The model is meant to
be simple enough to read in one sitting, not to match any real hardware.

    ball:    r'' = (5/7) g sin(alpha) - c r'          (rolling ball, light damping)
    linkage: alpha = (d / L) * theta                  (small-angle linkage)
    servo:   latch command every PWM frame, deadband, first-order lag, rate limit
    ToF:     reading = distance one sample ago (+ far-end compression) + noise, 1 mm steps
"""

import math
from dataclasses import dataclass

from hw import tof as tofmod


@dataclass
class PlantParams:
    g: float = 9.81
    k_roll: float = 5.0 / 7.0          # solid sphere rolling without slip
    link_ratio: float = 0.20           # d / L: 30 mm servo arm, 150 mm lever (assumed)
    roll_damping: float = 0.10         # 1/s (assumed)
    servo_tau_s: float = 0.035         # first-order lag (assumed)
    servo_rate_dps: float = 450.0      # slew limit (assumed)
    servo_trim_deg: float = 0.3        # beam is not level at command 0 (assumed)
    servo_deadband_deg: float = 0.3    # stock servo, no compensation (assumed)
    stop_mm: float = 185.0             # end stoppers
    restitution: float = 0.3
    tof_sd_mm_33ms: float = 1.0        # noise sd at a 33 ms timing budget (assumed)
    tof_knee_mm: float = 300.0         # far-end compression starts here (assumed)
    tof_curv: float = 0.003            # 1/mm (assumed)


def tof_raw_from_dist(dist_mm, p=PlantParams()):
    """Noise-free sensor reading for a true distance (far end reads short)."""
    over = max(0.0, dist_mm - p.tof_knee_mm)
    return dist_mm - p.tof_curv * over * over


def tof_period_ms(budget_ms):
    """Sample period [ms] for a timing budget: budget + 2 ms overhead (assumed)."""
    return int(round(budget_ms)) + 2


def tof_sd_mm(budget_ms, p=PlantParams(), scale=1.0):
    """Noise falls with a longer budget: sd ~ 1/sqrt(budget)."""
    return p.tof_sd_mm_33ms * math.sqrt(33.0 / budget_ms) * scale


class BeamPlant:
    """Integrates at 1 ms. Units: mm, mm/s, deg."""

    DT = 0.001

    def __init__(self, rng, x0_mm=0.0, budget_ms=33.0, noise_scale=1.0,
                 pwm_hz=50, servo_enabled=True, params=None):
        self.p = params or PlantParams()
        self.rng = rng
        self.x = float(x0_mm)
        self.v = 0.0
        self.theta = 0.0                    # actual servo angle [deg]
        self.cmd = 0.0                      # last command written by the controller
        self.latched = 0.0                  # command the servo is acting on
        self.servo_enabled = servo_enabled  # False = no PWM: servo holds where it is
        self.latch_ms = max(1, int(round(1000.0 / pwm_hz)))
        self.budget_ms = budget_ms
        self.period_ms = tof_period_ms(budget_ms)
        self.sd = tof_sd_mm(budget_ms, self.p, noise_scale)
        self.ms = 0
        self.hist = [self.x]                # true x at every ms, for the sensor delay
        self.collisions = []                # (t_s, impact speed mm/s)
        self.travel_deg = 0.0

    # --- actuator side -------------------------------------------------
    def command_servo(self, deg):
        self.cmd = deg

    def kick(self, dv_mm_s):
        """Disturbance: an impulse on the ball (a reproducible flick)."""
        self.v += dv_mm_s

    # --- integration ---------------------------------------------------
    def advance(self, n_ms):
        p = self.p
        for _ in range(n_ms):
            if self.servo_enabled:
                if self.ms % self.latch_ms == 0 and abs(self.cmd - self.latched) >= p.servo_deadband_deg:
                    self.latched = self.cmd
                target = self.latched + p.servo_trim_deg
                step = (target - self.theta) * self.DT / p.servo_tau_s
                lim = p.servo_rate_dps * self.DT
                step = max(-lim, min(lim, step))
                self.theta += step
                self.travel_deg += abs(step)
            alpha = p.link_ratio * math.radians(self.theta)
            acc = p.k_roll * p.g * 1000.0 * math.sin(alpha) - p.roll_damping * self.v
            self.v += acc * self.DT
            self.x += self.v * self.DT
            if abs(self.x) > p.stop_mm:
                side = 1.0 if self.x > 0 else -1.0
                self.collisions.append((self.ms * self.DT, abs(self.v)))
                self.x = side * p.stop_mm
                self.v = -p.restitution * self.v
            self.ms += 1
            self.hist.append(self.x)

    # --- sensor side ---------------------------------------------------
    def read_tof_raw(self):
        """Reading delivered now = position one sample period ago, through the sensor model."""
        i = max(0, len(self.hist) - 1 - self.period_ms)
        dist = self.hist[i] + tofmod.BEAM_HALF_MM + tofmod.MOUNT_OFFSET_MM
        raw = tof_raw_from_dist(dist, self.p) + self.rng.gauss(0.0, self.sd)
        return float(round(raw))            # 1 mm quantisation
