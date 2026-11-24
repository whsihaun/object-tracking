"""
Target mover: swing the two servos back and forth (based on servo_demo.py)
--------------------------------------------------------------------------
Hardware : same as pca-tutorial (Raspberry Pi + PCA9685 0x40 + 2x MG90S)
           servo 1 (lower) = channel 0, servo 2 (upper) = channel 1
Run      : python3 target_mover.py              (sweep_first, for the first run)
           python3 target_mover.py sweep_a
Stop     : Ctrl-C -> goes back slowly to the start pose
           Emergency stop = power module switch (servo power)

Each servo follows  angle = center + amplitude * cos(2*pi*t / period).
Values are from 16_target_mover_code.md (servo angles: lower = q1, upper = q2 + 180).
"""

import math
import sys
import time
from adafruit_servokit import ServoKit

# ---------------- Settings ----------------
LOWER = 0                 # servo 1 (lower) channel
UPPER = 1                 # servo 2 (upper) channel
I2C_ADDRESS = 0x40

# Pulse range for 0~180 degrees (md section 2: MG90S 500~2500 us).
MIN_PULSE = 500
MAX_PULSE = 2500

# Allowed servo angles (md section 2). Anything outside is cut to these.
LOWER_RANGE = (70, 155)
UPPER_RANGE = (70, 160)

# name: (lower center, amplitude, period s,  upper center, amplitude, period s,  repeats)
PATTERNS = {
    "sweep_first": (90.0, 8, 6,   90.0, 8, 4,   5),    # first run: both stay in 82~98
    "sweep_a":     (92.0, 20, 6,  92.0, 20, 4,  5),
    "sweep_a_x2":  (92.0, 20, 3,  92.0, 20, 2,  10),
    "wide":        (112.5, 40, 12, 115.0, 42, 8, 3),
    "wide_x2":     (112.5, 40, 6, 115.0, 42, 4,  5),
}

DT = 0.02                 # 50 Hz, same as the PCA9685 output
SLOW_SPEED = 30           # deg/s when moving to / back to the start pose
# ------------------------------------------

kit = ServoKit(channels=16, address=I2C_ADDRESS)

for ch in (LOWER, UPPER):
    kit.servo[ch].set_pulse_width_range(MIN_PULSE, MAX_PULSE)


def clamp(angle, limits):
    return max(limits[0], min(limits[1], angle))


def set_angles(lower, upper):
    kit.servo[LOWER].angle = clamp(lower, LOWER_RANGE)
    kit.servo[UPPER].angle = clamp(upper, UPPER_RANGE)


def glide_to(lower, upper):
    """Move slowly from the current angles, so the servos don't jump."""
    cur_l, cur_u = kit.servo[LOWER].angle, kit.servo[UPPER].angle
    if cur_l is None or cur_u is None:      # no pulse yet (just powered on)
        set_angles(lower, upper)
        time.sleep(1)
        return
    steps = max(1, math.ceil(max(abs(lower - cur_l), abs(upper - cur_u)) / (SLOW_SPEED * DT)))
    for i in range(1, steps + 1):
        set_angles(cur_l + (lower - cur_l) * i / steps, cur_u + (upper - cur_u) * i / steps)
        time.sleep(DT)


def play(pattern):
    """Play the pattern from t = 0. Ends at the start pose."""
    lc, la, lt, uc, ua, ut, repeats = pattern
    n_l, n_u = round(lt / DT), round(ut / DT)          # period in 20 ms ticks
    ticks = math.lcm(n_l, n_u) * repeats               # the pattern closes every lcm
    start = time.monotonic()
    for k in range(ticks + 1):
        # wait for the k-th 20 ms mark (absolute time, so delays don't add up)
        time.sleep(max(0.0, start + k * DT - time.monotonic()))
        set_angles(lc + la * math.cos(2 * math.pi * (k % n_l) / n_l),
                   uc + ua * math.cos(2 * math.pi * (k % n_u) / n_u))


if __name__ == "__main__":
    name = sys.argv[1] if len(sys.argv) > 1 else "sweep_first"
    if name not in PATTERNS:
        print(f"Unknown pattern {name!r}. Choose from: {', '.join(PATTERNS)}")
        sys.exit(1)
    lc, la, lt, uc, ua, ut, repeats = PATTERNS[name]
    start_pose = (lc + la, uc + ua)
    total = math.lcm(round(lt / DT), round(ut / DT)) * repeats * DT

    try:
        print(f"{name}: moving to the start pose {start_pose}")
        glide_to(*start_pose)
        time.sleep(2)
        print(f"Playing for {total:.0f} s (Ctrl-C to stop)")
        play(PATTERNS[name])
        print("Done, holding the start pose")
    except KeyboardInterrupt:
        print("Stopped by user, going back to the start pose")
        glide_to(*start_pose)
    # No release at the end: the servos keep holding the pose.
