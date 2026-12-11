"""Arm switch reading (Jetson header pin 31): the person's ON for the laser (docs/design/08 section 2).

The switch itself is the laser YwRobot power button: it cuts the laser supply in hardware and, on its
other rail, pulls pin 31 HIGH through 440 ohm (a ~70 kohm pull-down holds it LOW when off). This module
only reads the pin: armed() is True after hw/limits.py ARM_STABLE_READS HIGH reads in a row and False
at the first LOW read or on any read error (a bounce or a fault never counts as armed).

Jetson.GPIO (system package, visible in the .venv) needs the user in the gpio group, no sudo
(AGENTS.md 3-4). The pin is set up as an input only; nothing is ever driven on it.
"""

from __future__ import annotations

from hw import limits as L


class ArmSwitch:
    def __init__(self, pin: int = L.ARM_SENSE_PIN, stable_reads: int = L.ARM_STABLE_READS, gpio=None) -> None:
        if gpio is None:
            import Jetson.GPIO as gpio      # imported here: tests and other boards load this module without it
        if not (isinstance(stable_reads, int) and stable_reads >= 1):
            raise ValueError(f"stable_reads must be an int >= 1, got {stable_reads!r}")
        self.gpio, self.pin, self.need = gpio, pin, stable_reads
        gpio.setwarnings(False)
        gpio.setmode(gpio.BOARD)
        gpio.setup(pin, gpio.IN)
        self.highs = 0
        self.reads = 0
        self.errors = 0

    def raw(self):
        """One pin read: True (HIGH), False (LOW) or None (read failed)."""
        try:
            v = self.gpio.input(self.pin)
        except Exception:
            self.errors += 1
            return None
        self.reads += 1
        return True if v == self.gpio.HIGH else False if v == self.gpio.LOW else None

    def armed(self) -> bool:
        if self.raw() is True:
            self.highs += 1
        else:
            self.highs = 0
        return self.highs >= self.need

    def close(self) -> None:
        try:
            self.gpio.cleanup(self.pin)
        except Exception:
            pass


class FakeGPIO:
    """Stand-in for Jetson.GPIO in tests: `level` is what input() returns (or an exception to raise)."""
    BOARD, IN, HIGH, LOW = "BOARD", "IN", 1, 0

    def __init__(self, level=0) -> None:
        self.level = level
        self.setup_calls: list = []
        self.cleaned = False

    def setwarnings(self, flag) -> None:
        pass

    def setmode(self, mode) -> None:
        self.mode = mode

    def setup(self, pin, direction) -> None:
        self.setup_calls.append((pin, direction))

    def input(self, pin):
        if isinstance(self.level, Exception):
            raise self.level
        return self.level

    def cleanup(self, pin=None) -> None:
        self.cleaned = True
