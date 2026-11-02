"""Actuator and travel limits -- the only place these numbers live (AGENTS.md section 3-2).

Changing any value here needs an approved plan and a `hw:` commit that says
which value moved from what to what. The mechanical stops sit slightly outside
these software limits so the software limit is hit first.

All values are assumptions for the fictional rig in this repository
(see docs/design/plant-model.md). Measure your own rig and replace them.
"""

# Servo command limits [deg], measured from servo neutral.
# Day 16: 35 -> 30 after the linkage touched the frame at about 33 deg (Student B).
SERVO_MIN_DEG = -30.0
SERVO_MAX_DEG = 30.0

# Ball travel [mm], 0 = beam centre, + = away from the sensor.
BALL_STOP_MM = 185.0        # end stoppers (mechanical)
BALL_SOFT_MM = 150.0        # end-zone guard engages beyond this
BALL_RELEASE_MM = 120.0     # end-zone guard releases inside this

# Seconds a command may sit at a limit before the output returns to neutral (stall guard)
STALL_TIMEOUT_S = 2.0


def clamp(value, low, high, name="command"):
    """Clip a command into [low, high] and report whether it was clipped.

    Returns (clipped_value, was_clipped). Log was_clipped: a controller that
    keeps hitting its limits is saturating, and the log should show it.
    """
    if low > high:
        raise ValueError(f"{name}: low limit {low} is above high limit {high}")
    if value < low:
        return low, True
    if value > high:
        return high, True
    return value, False
