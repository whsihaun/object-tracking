"""Conversions between raw values and physical quantities (AGENTS.md 5-5 and section 8: only here).

So far: laser servo pulse [us] <-> laser angle (pan, tilt) [deg], from hw/laser_calib.json written by
tools/laser_align.py. Still to come here: camera intrinsics / distortion, px <-> mm on the board,
camera-laser parallax, and the mm -> laser angle map (docs/design/09 stages 2-3).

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
