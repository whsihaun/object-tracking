"""Calibration grid planning for tools/aim_calib.py (docs/design/17 section 3): which (pan, tilt) points
to visit. Not a conversion: the fitted aim map itself is src/sensing/calib.AimMap (AGENTS.md 5-5)."""

from __future__ import annotations

import numpy as np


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
