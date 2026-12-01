"""Actuator interfaces and in-memory fakes for the Jetson side (laser pan / tilt servos, laser on/off).

Adapted from third_party/aegis/src/aegis/hardware/base.py and mock.py
(MikeBertin/aegis @ aac9e3a, MIT License, Copyright (c) 2026 Mike Bertin -- full text in
third_party/aegis/LICENSE).

Changes from the original:
  - The Nerf `Trigger` interface (spin_up / fire) is replaced by `LaserOutput` (on / off only).
  - `ServoCalibration` / `to_servo_angle` are left out: every angle conversion lives in one module
    (AGENTS.md 5-5, section 8), written with the calibration step. Angles here are the laser
    (pan, tilt) command in degrees, already inside hw/limits.py.
  - The real drivers (PCA9685 ch0 / ch1 servos, ch15 laser) come after the library decision (D3);
    aegis' third_party/aegis/src/aegis/hardware/pca9685.py is the starting point.

Only src/safety.py may switch the laser (docs/design/08_safety.md section 3).
"""

from __future__ import annotations

from abc import ABC, abstractmethod


class ServoDriver(ABC):
    """Drives the laser pan / tilt servos."""

    @abstractmethod
    def set_angles(self, pan_deg: float, tilt_deg: float) -> None:
        ...

    def close(self) -> None:  # optional cleanup
        pass


class LaserOutput(ABC):
    """Switches the laser. Default state is OFF; call set() only through src/safety.py."""

    @abstractmethod
    def set(self, on: bool) -> None:
        ...

    def close(self) -> None:
        pass


class MockServoDriver(ServoDriver):
    """Records every command; lets the control and safety code run without hardware."""

    def __init__(self) -> None:
        self.last: tuple[float, float] = (0.0, 0.0)
        self.history: list[tuple[float, float]] = []

    def set_angles(self, pan_deg: float, tilt_deg: float) -> None:
        self.last = (pan_deg, tilt_deg)
        self.history.append(self.last)


class MockLaser(LaserOutput):
    """Records every write. `on` is the state the real output would be in after the last write."""

    def __init__(self) -> None:
        self.on = False
        self.history: list[bool] = []

    def set(self, on: bool) -> None:
        self.on = bool(on)
        self.history.append(self.on)
