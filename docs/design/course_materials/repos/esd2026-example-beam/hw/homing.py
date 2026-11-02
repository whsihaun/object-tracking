"""Start-up homing: roll the ball to the beam centre with a slow, P-only tilt.

Runs before the controller takes over. Position comes from hw.tof.to_mm()
like everywhere else (until Day 3 this file had its own linear formula).
On the rig a person starts this, next to the power switch (AGENTS.md 3-1).
"""

from hw.tof import to_mm

HOME_GAIN_DEG_PER_MM = 0.05
HOME_LIMIT_DEG = 4.0
HOME_TOL_MM = 10.0


def homing_command(raw):
    """One homing step: (servo command in deg, done?)."""
    x = to_mm(raw)
    if abs(x) <= HOME_TOL_MM:
        return 0.0, True
    u = max(-HOME_LIMIT_DEG, min(HOME_LIMIT_DEG, -HOME_GAIN_DEG_PER_MM * x))
    return u, False
