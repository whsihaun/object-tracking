"""Laser pan / tilt servo commands for the tracking loop (docs/design/17 section 4).

desired angles -> clip into hw/limits.py LASER_PAN_DEG / LASER_TILT_DEG, or a narrower box inside them,
and then into the work area (hw/limits.py LASER_WORK_AREA_MM: the tilt range whose calib.laser_aim_mm point
lies inside it at this pan, calib.WORK_AREA_MARGIN_MM in; the gate checks the same model), all logged as
clipped. Without the work-area cut the box let the aim point leave the work area (pan 15.3, tilt -20 aims
at y 49.1 < 50): the gate switched the laser OFF and P centering, which needs the spot, froze there
(scout run 2026-12-13 00:55) -> speed / acceleration ramp, at most hw/limits.py LASER_TRACK_MAX_* (07 section 6, the Ruckig substitute: the speed that can still stop at the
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
from src.track.config import check_ramp_limits

AXES = ("pan", "tilt")


def angle_limits(pan=None, tilt=None):
    """((pan min, max), (tilt min, max)) from hw/limits.py at call time; raises if not set.

    pan / tilt = (lo, hi) narrow the box for a run (AGENTS.md 3-3: first runs in a narrow range). They must
    lie inside LASER_PAN_DEG / LASER_TILT_DEG (ValueError otherwise: a range is never widened or cut silently).
    """
    if L.LASER_PAN_DEG is None or L.LASER_TILT_DEG is None:
        raise RuntimeError("hw/limits.py LASER_PAN_DEG / LASER_TILT_DEG are not set: the tracker does not drive")
    out = []
    for name, full, want in (("pan", L.LASER_PAN_DEG, pan), ("tilt", L.LASER_TILT_DEG, tilt)):
        lo, hi = (float(full[0]), float(full[1])) if want is None else (float(want[0]), float(want[1]))
        if not (math.isfinite(lo) and math.isfinite(hi) and lo < hi and full[0] <= lo and hi <= full[1]):
            raise ValueError(f"{name} range ({lo:g}, {hi:g}) must have lo < hi inside hw/limits.py "
                             f"LASER_{name.upper()}_DEG ({full[0]:g}, {full[1]:g})")
        out.append((lo, hi))
    return tuple(out)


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
                 pan_ch: int = L.LASER_PAN_CH, tilt_ch: int = L.LASER_TILT_CH, limits=None) -> None:
        check_ramp_limits(max_speed, max_acc)          # hw/limits.py LASER_TRACK_MAX_*: never faster
        self.servos, self.calib = servos, calib
        self.limits = angle_limits() if limits is None else angle_limits(*limits)
        self.work_area = L.LASER_WORK_AREA_MM          # None: no cut here (the gate keeps the laser OFF)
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
        """(angles inside the limits and the work area, per-axis clipped flags (pan, tilt)). Pan first, then
        tilt inside the work area's tilt range at that pan; an empty range raises (the run stops, laser OFF)."""
        (plo, phi), (tlo, thi) = self.limits
        if self.work_area is not None:
            (wplo, wphi), _ = CAL.work_area_angle_range(0.0, self.work_area)
            plo, phi = max(plo, wplo), min(phi, wphi)
        pan, cp = L.clamp(float(desired[0]), plo, phi, name="laser pan")
        if self.work_area is not None:
            _, (wtlo, wthi) = CAL.work_area_angle_range(pan, self.work_area)
            tlo, thi = max(tlo, wtlo), min(thi, wthi)
        tilt, ct = L.clamp(float(desired[1]), tlo, thi, name="laser tilt")
        return np.array([pan, tilt]), (bool(cp), bool(ct))

    def step(self, now: float, dt: float, desired) -> dict:
        target, clipped_axes = self.clip(desired)
        clipped = any(clipped_axes)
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
        # clipped_axes / lag_deg (limited target - ramped angle) tell the controller where the stage did not
        # deliver its command this tick (anti-windup, controller.Controller.sync)
        return {"pan_deg": float(self.pos[0]), "tilt_deg": float(self.pos[1]), "clipped": clipped, "wrote": wrote,
                "clipped_axes": clipped_axes,
                "lag_deg": (float(target[0] - self.pos[0]), float(target[1] - self.pos[1])),
                "cmd_pan_us": self.last_us[0], "cmd_tilt_us": self.last_us[1],
                "des_pan_deg": float(target[0]), "des_tilt_deg": float(target[1])}
