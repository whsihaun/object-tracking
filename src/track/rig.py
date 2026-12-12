"""What a tracking tool runs on: the real rig, or a closed-loop simulation (docs/design/17 section 7).

SimRig = a FakeBus PCA9685 + a camera backend that reads the commanded ch0 / ch1 pulses from that bus,
delays them like a servo (dead time + first-order lag), maps the actual angles to a pixel with a known
"true" map, and draws the laser spot there whenever ch15 is ON in the registers. So a --fake run goes
through the same driver, gate, switch and detector code as the rig, and the truth is known per frame.
"""

from __future__ import annotations

import math
import time
from collections import deque
from dataclasses import dataclass
from typing import Callable, Optional

import cv2
import numpy as np

from src import camera as C
from src import pca9685 as P
from src.sensing import calib as CAL

SPOT_BGR = (200, 210, 255)        # nearly white core, red rim below
SPOT_RIM_BGR = (40, 40, 255)
SIM_WIDTH, SIM_HEIGHT = 1280, 720   # the image size fake_aim_samples assumes


def true_pixel(pan: float, tilt: float, w: int = SIM_WIDTH, h: int = SIM_HEIGHT) -> tuple:
    """The simulated rig's angle -> pixel (mildly non-linear, tilt + = up = smaller v)."""
    return (w / 2 + 22.0 * pan + 0.08 * pan * pan + 0.05 * pan * tilt,
            h / 2 - 22.0 * tilt + 0.06 * tilt * tilt - 0.03 * pan * tilt)


@dataclass
class ServoSim:
    dead_s: float = 0.04
    tau_s: float = 0.03


class SimBackend(C.Backend):
    def __init__(self, bus: P.FakeBus, calib: dict, *, width=1280, height=720, fps=60.0,
                 ball_path: Optional[Callable[[float], tuple]] = None, ball_radius_px=45.0, noise_std=2.0,
                 servo: ServoSim = ServoSim(), seed=0) -> None:
        self.bus, self.calib, self.w, self.h, self.fps = bus, calib, width, height, fps
        self.path = ball_path or (lambda t: (width / 2 + 160 * math.cos(2 * math.pi * t / 4),
                                             height / 2 + 90 * math.sin(2 * math.pi * t / 4)))
        self.r, self.noise_std, self.servo, self.seed = ball_radius_px, noise_std, servo, seed
        self.truth: list = []             # (t, ball_u, ball_v, spot_u or None, spot_v or None)
        self._cmd: deque = deque()        # (t, pan, tilt) commanded
        self._act = None
        self._k = 0

    def _commanded(self):
        regs = self.bus.regs
        out = []
        for ch, axis in ((P.PAN_CH, "pan"), (P.TILT_CH, "tilt")):
            st = P.decode_channel(regs[P.led_reg(ch):P.led_reg(ch) + 4])
            if st["full_off"] or st["full_on"] or st["off"] == 0:
                return None
            tick_us = (regs[P.PRE_SCALE] + 1) / P.OSC_HZ * 1e6
            out.append(CAL.laser_deg(axis, st["off"] * tick_us, self.calib))
        return out

    def _laser_on(self) -> bool:
        st = P.decode_channel(self.bus.regs[P.led_reg(P.LASER_CH):P.led_reg(P.LASER_CH) + 4])
        return st["full_on"] and not st["full_off"] and not self.bus.regs[P.MODE1] & P.MODE1_SLEEP

    def open(self) -> dict:
        self._board = np.full((self.h, self.w, 3), C.BOARD_BGR, np.uint8)
        rng = np.random.default_rng(self.seed)
        self._noise = [np.clip(rng.normal(0, self.noise_std, self._board.shape), -255, 255).astype(np.int16)
                       for _ in range(4)] if self.noise_std > 0 else []
        self._t0 = time.monotonic()
        return {"backend": "sim", "width": self.w, "height": self.h, "fps": self.fps, "ball_radius_px": self.r,
                "servo_dead_s": self.servo.dead_s, "servo_tau_s": self.servo.tau_s, "noise_std": self.noise_std}

    def read(self):
        t = self._k / self.fps
        time.sleep(max(0.0, self._t0 + t - time.monotonic()))
        now = time.monotonic() - self._t0
        cmd = self._commanded()
        if cmd is not None:
            self._cmd.append((now, cmd[0], cmd[1]))
        while len(self._cmd) > 1 and self._cmd[1][0] <= now - self.servo.dead_s:
            self._cmd.popleft()
        if self._cmd:
            _, cp, ct = self._cmd[0]
            if self._act is None:
                self._act = [cp, ct]
            a = 1.0 - math.exp(-(1.0 / self.fps) / self.servo.tau_s)
            self._act = [self._act[0] + a * (cp - self._act[0]), self._act[1] + a * (ct - self._act[1])]
        bu, bv = self.path(t)
        img = self._board.copy()
        cv2.circle(img, (round(bu * 16), round(bv * 16)), round(self.r * 16), C.BALL_BGR, -1, cv2.LINE_AA, 4)
        su = sv = None
        if self._act is not None and self._laser_on():
            su, sv = true_pixel(*self._act, self.w, self.h)
            cv2.circle(img, (round(su * 16), round(sv * 16)), 5 * 16, SPOT_RIM_BGR, -1, cv2.LINE_AA, 4)
            cv2.circle(img, (round(su * 16), round(sv * 16)), 3 * 16, SPOT_BGR, -1, cv2.LINE_AA, 4)
        if self._noise:
            img = np.clip(img.astype(np.int16) + self._noise[self._k % len(self._noise)], 0, 255).astype(np.uint8)
        self.truth.append((t, bu, bv, su, sv))
        self._k += 1
        return img


def sim_bus() -> P.FakeBus:
    """A FakeBus at power-on (asleep, every channel full OFF): the servo driver owns it on start()."""
    return P.FakeBus()


def fake_aim_samples(calib_unused=None, pan=(-20, 20), tilt=(-15, 5), n=7):
    """(uv, angles) pairs from the simulated rig's true map, for a fake hw/aim_map.json in tests."""
    ps, ts = np.linspace(*pan, n), np.linspace(*tilt, n)
    ang = np.array([(p, t) for p in ps for t in ts])
    uv = np.array([true_pixel(p, t) for p, t in ang])
    return uv, ang
