"""Image (u, v) [px] <-> laser angle (pan, tilt) [deg], fitted on the board plane (docs/design/17 section 3,
07 section 2 item 3). Both directions are full quadratic polynomials fitted by least squares on the pairs
tools/aim_calib.py collects (laser grid -> detected spot). The Jacobian d(pan, tilt)/d(u, v) of the forward
map turns image errors into angle errors for the P centering baseline and the spot feedback.

Inputs are centred and scaled before the fit (u - u0) / s so the normal equations stay well conditioned.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent.parent
AIM_MAP_PATH = ROOT / "hw" / "aim_map.json"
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


def grid(pan_range, tilt_range, n_pan=5, n_tilt=5, margin_deg=1.0):
    """Grid of (pan, tilt) inside the ranges, `margin_deg` in from each edge, row by row (serpentine)."""
    ps = np.linspace(pan_range[0] + margin_deg, pan_range[1] - margin_deg, n_pan)
    ts = np.linspace(tilt_range[0] + margin_deg, tilt_range[1] - margin_deg, n_tilt)
    out = []
    for i, t in enumerate(ts):
        row = ps if i % 2 == 0 else ps[::-1]
        out += [(float(p), float(t)) for p in row]
    return out


def check_points(pan_range, tilt_range, n=4, margin_deg=1.0):
    """Validation points between the grid nodes (off-grid, 07 section 2)."""
    pm = np.mean(pan_range); tm = np.mean(tilt_range)
    dp = (pan_range[1] - pan_range[0]) / 2 - margin_deg
    dt = (tilt_range[1] - tilt_range[0]) / 2 - margin_deg
    pts = [(pm + dp * a, tm + dt * b) for a, b in ((-0.37, -0.41), (0.43, -0.29), (-0.21, 0.47), (0.33, 0.39))]
    return [(float(p), float(t)) for p, t in pts[:n]]
