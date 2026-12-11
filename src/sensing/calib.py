"""Conversions between raw values and physical quantities (AGENTS.md 5-5 and section 8: only here).

So far: laser servo pulse [us] <-> laser angle (pan, tilt) [deg], from hw/laser_calib.json written by
tools/laser_align.py; a ball-scale px -> mm (the 40 mm ball's own diameter in the image); and a
provisional laser angle -> aim point on the board [mm] from the tape-measured rig geometry below.
Still to come here: camera intrinsics / distortion, px <-> mm on the board, camera-laser parallax,
and the measured mm -> laser angle map (docs/design/09 stages 2-3), which replaces laser_aim_mm.

Board frame (ASSUMED until D2 / docs/frames.md, same origin as hw/limits.py MOVER_BALL_AREA_MM):
origin = centre of the board's bottom edge, x to the right and y up as seen from the camera / laser
side, [mm], on the board surface.

Laser angle convention (ASSUMED until decision D2 / docs/frames.md): seen from behind the laser,
looking at the board, pan 0 / tilt 0 = the beam square to the board, pan + = the beam turns right,
tilt + = the beam turns up. One reference pulse per axis is measured (the boresight, by eye) and the
direction is asked on the rig; the slope is the design one (2000 us / 180 deg) until the stage-3
laser grid measures it. Both are rough: the grid map replaces them for aiming.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

from hw import limits as L

ROOT = Path(__file__).resolve().parent.parent.parent
LASER_CALIB_PATH = ROOT / "hw" / "laser_calib.json"
DESIGN_US_PER_DEG = 2000.0 / 180.0          # MG90S 500..2500 us = 0..180 deg assumed (docs/design/03)
AXES = ("pan", "tilt")


def make_laser_calib(data: dict) -> dict:
    """Check hw/laser_calib.json contents; return {axis: {us_ref, deg_ref, us_per_deg}} or raise ValueError.

    Each axis needs "boresight_us" (the pulse at pan / tilt 0) inside LASER_SERVO_FIRST_RUN_US and
    "direction" +1 (more pulse = right / up) or -1."""
    lo, hi = L.LASER_SERVO_FIRST_RUN_US
    out = {}
    for axis in AXES:
        a = data.get(axis)
        if not isinstance(a, dict):
            raise ValueError(f"{axis}: missing")
        us, sign = a.get("boresight_us"), a.get("direction")
        if not (isinstance(us, (int, float)) and math.isfinite(us) and lo <= us <= hi):
            raise ValueError(f"{axis}: boresight_us {us!r} is not a pulse inside {lo:g}..{hi:g} us")
        if sign not in (1, -1):
            raise ValueError(f"{axis}: direction {sign!r} must be 1 or -1")
        out[axis] = {"us_ref": float(us), "deg_ref": 0.0, "us_per_deg": sign * DESIGN_US_PER_DEG}
    return out


def load_laser_calib(path=LASER_CALIB_PATH):
    """The checked map from the file, or None if there is no file (raises ValueError if it is unusable)."""
    p = Path(path)
    if not p.exists():
        return None
    return make_laser_calib(json.loads(p.read_text()))


def laser_us(axis: str, deg: float, calib: dict) -> float:
    """Laser angle [deg] -> servo pulse [us] (not clipped: hw/limits.py and the driver clip)."""
    c = calib[axis]
    return c["us_ref"] + c["us_per_deg"] * (deg - c["deg_ref"])


def laser_deg(axis: str, us: float, calib: dict) -> float:
    """Servo pulse [us] -> laser angle [deg] (inverse of laser_us)."""
    c = calib[axis]
    return c["deg_ref"] + (us - c["us_ref"]) / c["us_per_deg"]


# --- ball-scale px -> mm --------------------------------------------------------------------------
BALL_DIAMETER_MM = 40.0          # table-tennis ball (AGENTS.md section 0: r = 20 mm)


def ball_px_to_mm(px: float, diameter_px: float):
    """A length in px near the ball -> mm, using the ball's detected diameter as the scale (at the
    ball's depth only, no lens model). None if the diameter is not a positive finite number."""
    if not (isinstance(diameter_px, (int, float)) and math.isfinite(diameter_px) and diameter_px > 0):
        return None
    return px * BALL_DIAMETER_MM / diameter_px


# --- provisional laser angle -> aim point on the board ---------------------------------------------
# Tape-measured by the student (message on 2026-12-12; clock read 02:22 after it): laser to board 400 mm,
# ball to laser 300 mm, board 300 x 500 mm. Board 500 wide x 300 tall, laser set on the board's centre
# line left-right, 200 mm high (student's message; clock read 02:57 after it; "높이" taken as above the
# board's bottom edge). None for the pivot would mean no aim point (the gate keeps the laser OFF).
LASER_TO_BOARD_MM = 400.0        # perpendicular distance from the pan / tilt pivot to the board
LASER_PIVOT_XY_MM = (0.0, 200.0)  # (x, y) of the pivot's foot point on the board, board frame


def laser_aim_mm(pan_deg, tilt_deg, pivot_xy=None, distance_mm=None):
    """Where the beam meets the board, board frame [mm]: pan turns about the vertical axis first,
    tilt about the turned horizontal axis (pan servo below the tilt servo, ch0 lower):
        x = x0 + D tan(pan),  y = y0 + D tan(tilt) / cos(pan)
    Uses the boresight of hw/laser_calib.json as pan = tilt = 0 (square to the board, set by eye) and
    ignores the beam's offset from the pivot. None if any input is missing or the beam misses the
    board plane (|pan| or |tilt| >= 80 deg)."""
    pivot_xy = LASER_PIVOT_XY_MM if pivot_xy is None else pivot_xy
    d = LASER_TO_BOARD_MM if distance_mm is None else distance_mm
    vals = (pan_deg, tilt_deg, d) + (tuple(pivot_xy) if pivot_xy is not None else (None,))
    if pivot_xy is None or not all(isinstance(v, (int, float)) and math.isfinite(v) for v in vals):
        return None
    if d <= 0 or abs(pan_deg) >= 80.0 or abs(tilt_deg) >= 80.0:
        return None
    p, t = math.radians(pan_deg), math.radians(tilt_deg)
    return (pivot_xy[0] + d * math.tan(p), pivot_xy[1] + d * math.tan(t) / math.cos(p))
