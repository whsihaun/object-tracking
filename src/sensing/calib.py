"""Conversions between raw values and physical quantities (AGENTS.md 5-5 and section 8: only here).

So far: laser servo pulse [us] <-> laser angle (pan, tilt) [deg], from hw/laser_calib.json written by
tools/laser_align.py; a ball-scale px -> mm (the 40 mm ball's own diameter in the image); and a
provisional laser angle -> aim point on the board [mm] from the tape-measured rig geometry below; and
the aim map, image (u, v) [px] <-> laser angle (pan, tilt) [deg] on the board plane, from the stage-3
laser grid (tools/aim_calib.py -> hw/aim_map.json). The safety gate still checks the work area with
laser_aim_mm (angle -> board mm); the aim map has no mm.
Still to come here: camera intrinsics / distortion, px <-> mm on the board, camera-laser parallax.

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
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from hw import limits as L

ROOT = Path(__file__).resolve().parent.parent.parent
LASER_CALIB_PATH = ROOT / "hw" / "laser_calib.json"
AIM_MAP_PATH = ROOT / "hw" / "aim_map.json"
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


def ball_px_to_mm_array(px, diameter_px) -> np.ndarray:
    """ball_px_to_mm for arrays (train/evaluate.py): px (n,) or (n, k), diameter_px (n,) or (n, 1).
    NaN where the diameter is not a positive finite number."""
    d = np.asarray(diameter_px, float)
    d = np.where(np.isfinite(d) & (d > 0), d, np.nan)
    return np.asarray(px, float) * BALL_DIAMETER_MM / d


HIT_RADIUS_MM = BALL_DIAMETER_MM / 2     # AGENTS.md section 0: a hit = within r = 20 mm (the ball radius)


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


# --- image (u, v) [px] <-> laser angle (pan, tilt) [deg]: the aim map ---------------------------------
# Moved here from src/track/aim_map.py (2026-12-12, AGENTS.md 5-5 / section 8: conversions only here).
# Fitted on the board plane by tools/aim_calib.py (laser grid -> detected spot, docs/design/17 section 3,
# 07 section 2 item 3). Both directions are full quadratic polynomials fitted by least squares; inputs are
# centred and scaled (u - u0) / s so the normal equations stay well conditioned. The Jacobian
# d(pan, tilt)/d(u, v) of the forward map turns image errors into angle errors (P centering, spot feedback).
MIN_PAIRS = 9          # 6 coefficients per output; ask for a margin


def _terms(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return np.stack([np.ones_like(a), a, b, a * a, a * b, b * b], axis=-1)


@dataclass(frozen=True)
class Poly2:
    """out = T((x - c) / s) @ coef, x = (x0, x1), out = (y0, y1)."""
    c: tuple
    s: float
    coef: np.ndarray        # (6, 2)

    @classmethod
    def fit(cls, x: np.ndarray, y: np.ndarray) -> "Poly2":
        x, y = np.asarray(x, float), np.asarray(y, float)
        if x.ndim != 2 or x.shape[1] != 2 or y.shape != x.shape:
            raise ValueError("x and y must be (n, 2) arrays")
        if len(x) < MIN_PAIRS or not (np.all(np.isfinite(x)) and np.all(np.isfinite(y))):
            raise ValueError(f"need >= {MIN_PAIRS} finite pairs, got {len(x)}")
        c = x.mean(axis=0)
        s = float(np.max(np.abs(x - c))) or 1.0
        z = (x - c) / s
        A = _terms(z[:, 0], z[:, 1])
        if np.linalg.matrix_rank(A) < 6:
            raise ValueError("the pairs do not span a 2-D quadratic (points on a line?)")
        coef, *_ = np.linalg.lstsq(A, y, rcond=None)
        return cls((float(c[0]), float(c[1])), s, coef)

    def __call__(self, x0, x1):
        a, b = (np.asarray(x0, float) - self.c[0]) / self.s, (np.asarray(x1, float) - self.c[1]) / self.s
        out = _terms(a, b) @ self.coef
        return out[..., 0], out[..., 1]

    def jacobian(self, x0: float, x1: float) -> np.ndarray:
        """[[dy0/dx0, dy0/dx1], [dy1/dx0, dy1/dx1]] at (x0, x1)."""
        a, b = (x0 - self.c[0]) / self.s, (x1 - self.c[1]) / self.s
        da = np.array([0, 1, 0, 2 * a, b, 0])
        db = np.array([0, 0, 1, 0, a, 2 * b])
        return np.stack([da @ self.coef, db @ self.coef], axis=1) / self.s

    def to_json(self) -> dict:
        return {"c": list(self.c), "s": self.s, "coef": self.coef.tolist()}

    @classmethod
    def from_json(cls, d: dict) -> "Poly2":
        coef = np.asarray(d["coef"], float)
        if coef.shape != (6, 2) or not np.all(np.isfinite(coef)):
            raise ValueError("coef must be 6 x 2 finite numbers")
        return cls((float(d["c"][0]), float(d["c"][1])), float(d["s"]), coef)


@dataclass(frozen=True)
class AimMap:
    to_angle: Poly2         # (u, v) -> (pan, tilt)
    to_pixel: Poly2         # (pan, tilt) -> (u, v)
    meta: dict

    @classmethod
    def fit(cls, uv, angles, meta=None) -> "AimMap":
        uv, angles = np.asarray(uv, float), np.asarray(angles, float)
        m = cls(Poly2.fit(uv, angles), Poly2.fit(angles, uv), dict(meta or {}))
        m.meta.update(m.residuals(uv, angles, "fit"))
        return m

    def angles(self, u: float, v: float) -> tuple:
        p, t = self.to_angle(u, v)
        return float(p), float(t)

    def pixel(self, pan: float, tilt: float) -> tuple:
        u, v = self.to_pixel(pan, tilt)
        return float(u), float(v)

    def jacobian(self, u: float, v: float) -> np.ndarray:
        """d(pan, tilt) / d(u, v) [deg / px]."""
        return self.to_angle.jacobian(u, v)

    def residuals(self, uv, angles, name: str) -> dict:
        uv, angles = np.asarray(uv, float), np.asarray(angles, float)
        p, t = self.to_angle(uv[:, 0], uv[:, 1])
        u, v = self.to_pixel(angles[:, 0], angles[:, 1])
        deg = np.hypot(p - angles[:, 0], t - angles[:, 1])
        px = np.hypot(u - uv[:, 0], v - uv[:, 1])
        return {f"{name}_n": int(len(uv)), f"{name}_rms_deg": float(np.sqrt(np.mean(deg ** 2))),
                f"{name}_max_deg": float(deg.max()), f"{name}_rms_px": float(np.sqrt(np.mean(px ** 2))),
                f"{name}_max_px": float(px.max())}

    def save(self, path=AIM_MAP_PATH) -> None:
        Path(path).write_text(json.dumps({"to_angle": self.to_angle.to_json(), "to_pixel": self.to_pixel.to_json(),
                                          "meta": self.meta}, indent=1))

    @classmethod
    def load(cls, path=AIM_MAP_PATH):
        p = Path(path)
        if not p.exists():
            return None
        d = json.loads(p.read_text())
        return cls(Poly2.from_json(d["to_angle"]), Poly2.from_json(d["to_pixel"]), d.get("meta", {}))


AIM_MAP_CAMERA_KEYS = ("width", "height", "sensor_mode", "flip")     # flip: nvvidconv flip-method (src/camera.py)


def aim_map_problems(meta: dict, *, fake: bool, laser_calib: dict, camera: dict) -> list:
    """Why an aim map must not be used for this run; [] = usable. Compared field by field (AGENTS.md 5-6),
    11 fields: made on the simulated or the real rig (meta "fake"), with which laser calibration (meta
    "laser_calib": us_ref / deg_ref / us_per_deg per axis, as make_laser_calib returns it: the map's angles
    are relative to that boresight), and in which camera mode (meta "camera": width, height, sensor_mode,
    flip: its pixels belong to that image). A map without a field is refused (made before these checks)."""
    out = []
    if not isinstance(meta, dict):
        return ["map meta is not a dict"]
    if meta.get("fake") is not bool(fake):
        out.append(f"map made {'on the simulated rig' if meta.get('fake') else 'on the real rig' if meta.get('fake') is False else 'without a fake flag'}"
                   f", this run is {'--fake' if fake else 'on the real rig'}")
    mc = meta.get("laser_calib")
    for axis in AXES:
        for key in ("us_ref", "deg_ref", "us_per_deg"):
            try:
                a, b = float(mc[axis][key]), float(laser_calib[axis][key])
            except (TypeError, KeyError, ValueError):
                out.append(f"laser_calib {axis}.{key}: missing in the map or in hw/laser_calib.json")
                continue
            if not abs(a - b) <= 1e-9:
                out.append(f"laser_calib {axis}.{key}: map {a!r}, hw/laser_calib.json now {b!r} (re-run tools/aim_calib.py)")
    cam = meta.get("camera")
    for key in AIM_MAP_CAMERA_KEYS:
        if not isinstance(cam, dict) or key not in cam:
            out.append(f"camera.{key}: missing in the map")
        elif cam[key] != camera.get(key):
            out.append(f"camera.{key}: map {cam[key]!r}, this run {camera.get(key)!r}")
    return out
