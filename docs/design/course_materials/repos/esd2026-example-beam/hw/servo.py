"""Hobby servo that tilts the beam through a linkage.

Every command passes through hw.limits.clamp(); no other module clamps angles.
AGENTS.md section 3: the agent never runs the Pi backend itself -- a person
next to the rig does, with the power switch in reach.
"""

from hw import limits


class Servo:
    """backend="sim": commands go to a sim.plant.BeamPlant. backend="pi": UNTESTED skeleton."""

    def __init__(self, backend="sim", plant=None, limit_deg=None, pwm_hz=50):
        self.limit_deg = limits.SERVO_MAX_DEG if limit_deg is None else limit_deg
        if backend == "pi" and self.limit_deg > limits.SERVO_MAX_DEG:
            # The sim may replay an older limit (run configs record it); the rig may not.
            raise ValueError(f"limit {self.limit_deg} exceeds hw.limits ({limits.SERVO_MAX_DEG})")
        self.pwm_hz = pwm_hz
        if backend == "sim":
            if plant is None:
                raise ValueError("sim backend needs a plant")
            self._write = plant.command_servo
        elif backend == "pi":
            self._write = PiServo(pwm_hz).write_deg
        else:
            raise ValueError(f"unknown backend {backend!r}")
        self.last_cmd = 0.0

    def set_angle(self, deg):
        """Clamp, send, and return (sent_deg, was_clipped)."""
        sent, clipped = limits.clamp(deg, -self.limit_deg, self.limit_deg, "servo")
        self._write(sent)
        self.last_cmd = sent
        return sent, clipped


class PiServo:
    """UNTESTED skeleton: servo signal on GPIO 18 (hardware PWM pin) via the pigpio daemon.

    Target board: Raspberry Pi 4 (4 GB), Raspberry Pi OS 64-bit. Not run on a
    rig in this repository. The student enables the daemon once by hand
    (`sudo systemctl enable --now pigpiod`); the agent never does (AGENTS.md 3-4).
    Pulse width: 1500 us at neutral, about 11 us per degree (assumed -- check
    your servo's datasheet, and see Day 17 before writing "not specified").
    """

    def __init__(self, pwm_hz, pin=18):
        import pigpio
        self._pi = pigpio.pi()
        if not self._pi.connected:
            raise RuntimeError("pigpio daemon not running -- the student starts it (AGENTS.md 3-4)")
        self._pin = pin
        self._pi.set_PWM_frequency(pin, pwm_hz)

    def write_deg(self, deg):
        self._pi.set_servo_pulsewidth(self._pin, 1500 + 11.0 * deg)
