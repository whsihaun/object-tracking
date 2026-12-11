"""
Target mover geometry: joint angles -> ball position on the board. The only place for this
conversion (AGENTS.md 5-5); tests/test_mover.py and the scan in target_mover.py use it.

Joint convention (docs/design/04_target_mover.md section 3, seen from the camera):
    q1 = stick 1 from horizontal (90 = vertical, 180 = lying left), q2 = stick 2 relative to stick 1
    (0 = in line, -90 = right angle). Board frame: h [mm] to the camera's right, z [mm] up, origin =
    centre of the board's bottom edge.

ASSUMED (cad/rig_sketch_v4.py, not measured on the rig yet): both sticks 140 mm (axis to axis and
elbow axis to ball centre), shoulder axis 30 mm above the board's bottom edge, on its centre line.
Replace with the student's measurements when they exist; every check below moves with them.
"""

import math

L1_MM = 140.0          # shoulder axis -> elbow axis (ASSUMED)
L2_MM = 140.0          # elbow axis -> ball centre (ASSUMED)
SHOULDER_MM = (0.0, 30.0)   # (h, z) of the shoulder axis (ASSUMED)


def elbow_mm(q1):
    a = math.radians(q1)
    return SHOULDER_MM[0] + L1_MM * math.cos(a), SHOULDER_MM[1] + L1_MM * math.sin(a)


def ball_mm(q1, q2):
    """(h, z) of the ball centre for joint angles q1, q2 [deg]."""
    eh, ez = elbow_mm(q1)
    b = math.radians(q1 + q2)
    return eh + L2_MM * math.cos(b), ez + L2_MM * math.sin(b)


def shoulder_distance_mm(q1, q2):
    h, z = ball_mm(q1, q2)
    return math.hypot(h - SHOULDER_MM[0], z - SHOULDER_MM[1])
