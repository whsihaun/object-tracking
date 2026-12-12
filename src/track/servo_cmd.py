"""Laser pan / tilt servo commands for the tracking loop (docs/design/17 section 4).

desired angles -> clip into hw/limits.py LASER_PAN_DEG / LASER_TILT_DEG (logged as clipped)
-> speed / acceleration ramp (07 section 6, the Ruckig substitute: the speed that can still stop at the
target, about sqrt(2 a |e|), capped at max_speed) -> src/sensing/calib.laser_us -> PCA9685Servos (which clips
the pulse into LASER_SERVO_FIRST_RUN_US once more and reads every write back), at most servo_write_hz.
The ramped angle is what the servo is told now; it is the angle the safety gate checks.
"""

from __future__ import annotations

import math
from typing import Optional

import numpy as np

from hw import limits as L
from src.sensing import calib as CAL

AXES = ("pan", "tilt")


def angle_limits():
    """((pan min, max), (tilt min, max)) from hw/limits.py at call time; raises if not set."""
    if L.LASER_PAN_DEG is None or L.LASER_TILT_DEG is None:
        raise RuntimeError("hw/limits.py LASER_PAN_DEG / LASER_TILT_DEG are not set: the tracker does not drive")
    return (tuple(L.LASER_PAN_DEG), tuple(L.LASER_TILT_DEG))


def ramp_axis(pos: float, vel: float, target: float, dt: float, vmax: float, amax: float):
    """One tick of a speed / acceleration limited approach; returns (pos, vel)."""
    e = target - pos
    # largest speed that still stops at the target with ticks of dt (discrete form of sqrt(2 a e))
    half = 0.5 * amax * dt
    v_stop = -half + math.sqrt(half * half + 2.0 * amax * abs(e))
    v_des = math.copysign(min(vmax, v_stop, abs(e) / dt), e)
    dv = max(-amax * dt, min(amax * dt, v_des - vel))
    vel = vel + dv
    step = vel * dt
    if (e > 0 and step > e) or (e < 0 and step < e):    # never pass the target in one tick
        step, vel = e, 0.0
    return pos + step, vel


class ServoCommander:
    def __init__(self, servos, calib: dict, start_deg, max_speed: float, max_acc: float, write_hz: float,
                 pan_ch: int = L.LASER_PAN_CH, tilt_ch: int = L.LASER_TILT_CH) -> None:
        self.servos, self.calib = servos, calib
        self.limits = angle_limits()
        self.pos = np.array(start_deg, float)
        self.vel = np.zeros(2)
        self.vmax, self.amax = max_speed, max_acc
        self.write_period = 1.0 / write_hz
        self.ch = (pan_ch, tilt_ch)
        self.last_write_t: Optional[float] = None
        self.clipped_ticks = 0
        self.writes = 0
        self.last_us = [None, None]

    def written_deg(self):
        """Angles of the pulses on the chip now: the applied pulse rounded to whole PCA9685 counts (one count
        = ~4.9 us = ~0.44 deg at 50 Hz, so this differs from the ramped angle by up to ~0.2 deg)."""
        if None in self.last_us:
            return None
        return tuple(CAL.laser_deg(axis, self.servos.counts_for(us) * self.servos.tick_us, self.calib)
                     for axis, us in zip(AXES, self.last_us))

    def clip(self, desired) -> tuple:
        out, clipped = [], False
        for i in range(2):
            v, c = L.clamp(float(desired[i]), *self.limits[i], name=f"laser {AXES[i]}")
            out.append(v)
            clipped |= c
        return np.array(out), clipped

    def step(self, now: float, dt: float, desired) -> dict:
        target, clipped = self.clip(desired)
        self.clipped_ticks += clipped
        for i in range(2):
            self.pos[i], self.vel[i] = ramp_axis(self.pos[i], self.vel[i], target[i], dt, self.vmax, self.amax)
        wrote = False
        if self.last_write_t is None or now - self.last_write_t >= self.write_period - 1e-4:
            for i, axis in enumerate(AXES):
                us = CAL.laser_us(axis, float(self.pos[i]), self.calib)
                r = self.servos.set_pulse_us(self.ch[i], us)
                self.last_us[i] = r["applied_us"]
            self.last_write_t, wrote = now, True
            self.writes += 1
        return {"pan_deg": float(self.pos[0]), "tilt_deg": float(self.pos[1]), "clipped": clipped, "wrote": wrote,
                "cmd_pan_us": self.last_us[0], "cmd_tilt_us": self.last_us[1],
                "des_pan_deg": float(target[0]), "des_tilt_deg": float(target[1])}
