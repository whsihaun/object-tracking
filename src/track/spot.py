"""Laser spot detection near a predicted position (docs/design/17 section 5, 15 section 5, first version).

white top-hat of the grey image inside the ROI (removes the board / ball shading wider than the kernel)
-> threshold max(mean + k * std, min_peak) -> the brightest connected blob -> brightness-weighted centroid
(sub-pixel). Returns None ("no spot") when nothing passes: the caller then uses the feedforward only.
Never forces the brightest pixel to be a spot.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, asdict
from typing import Optional

import cv2
import numpy as np


@dataclass(frozen=True)
class SpotConfig:
    kernel_px: int = 15            # top-hat kernel diameter: wider than the spot, narrower than the ball
    k_sigma: float = 6.0
    min_peak: float = 40.0         # top-hat value the brightest pixel must reach [grey levels]
    min_area_px: int = 3
    max_area_px: int = 400

    def as_dict(self) -> dict:
        return asdict(self)


@dataclass(frozen=True)
class Spot:
    u: float
    v: float
    peak: float
    area_px: int


def _roi(center, r, w, h):
    cu, cv_ = center
    x0, y0 = max(0, int(cu - r)), max(0, int(cv_ - r))
    x1, y1 = min(w, int(cu + r) + 1), min(h, int(cv_ + r) + 1)
    return x0, y0, x1, y1


def detect_spot(img: np.ndarray, center, radius_px: int, cfg: SpotConfig = SpotConfig()) -> Optional[Spot]:
    if center is None or not all(math.isfinite(c) for c in center):
        return None
    h, w = img.shape[:2]
    x0, y0, x1, y1 = _roi(center, radius_px, w, h)
    if x1 - x0 < cfg.kernel_px or y1 - y0 < cfg.kernel_px:
        return None
    patch = img[y0:y1, x0:x1]
    # two cues, each a top-hat (keeps only what is smaller than the kernel, so the ball itself and the
    # board shading drop out): brightness (a saturated white core, also on the orange ball) and
    # redness R - max(G, B) (the red rim, and the whole spot on the white board). Their maximum.
    grey = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)
    b, g, r = cv2.split(patch)
    red = cv2.subtract(r, cv2.max(g, b))
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (cfg.kernel_px, cfg.kernel_px))
    th = np.maximum(cv2.morphologyEx(grey, cv2.MORPH_TOPHAT, k),
                    cv2.morphologyEx(red, cv2.MORPH_TOPHAT, k)).astype(np.float32)
    peak = float(th.max())
    if peak < cfg.min_peak:
        return None
    thr = max(float(th.mean() + cfg.k_sigma * th.std()), 0.5 * peak)
    mask = (th >= thr).astype(np.uint8)
    n, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    best, best_peak = None, -1.0
    for i in range(1, n):
        area = int(stats[i, cv2.CC_STAT_AREA])
        if not (cfg.min_area_px <= area <= cfg.max_area_px):
            continue
        sel = labels == i
        pk = float(th[sel].max())
        if pk > best_peak:
            best, best_peak = (i, area), pk
    if best is None:
        return None
    sel = labels == best[0]
    wgt = np.where(sel, th - thr + 1.0, 0.0)
    ys, xs = np.mgrid[0:th.shape[0], 0:th.shape[1]]
    s = wgt.sum()
    return Spot(u=float((wgt * xs).sum() / s + x0), v=float((wgt * ys).sum() / s + y0), peak=best_peak, area_px=best[1])


WHOLE_FINE_R_PX = 64     # full-resolution window around the coarse hit; a 24 px window failed (the spot
                         # filled it, so mean + k * std rose above its own peak)


def detect_spot_whole(img: np.ndarray, cfg: SpotConfig = SpotConfig()) -> Optional[Spot]:
    """The spot anywhere in the frame (no aim map yet, tools/aim_calib.py): detect_spot on a half-size copy
    (kernel, areas and min_peak scaled down), then detect_spot at full size in a WHOLE_FINE_R_PX window
    around that hit, so the result has the full-size centroid, peak and area. Measured 2026-12-12 on a rig
    frame (1280 x 720) with a drawn spot at 4 places: 58-60 ms for the whole frame at full size, 10 ms
    this way, same centroid to 0.01 px; the 17:52 / 18:38 calibration runs spent 68 / 59 ms a frame on
    the whole-frame search and lost about 3 of every 4 camera frames."""
    h, w = img.shape[:2]
    small = cv2.resize(img, (w // 2, h // 2), interpolation=cv2.INTER_AREA)
    coarse = SpotConfig(kernel_px=(cfg.kernel_px // 2) | 1, k_sigma=cfg.k_sigma, min_peak=cfg.min_peak / 2,
                        min_area_px=1, max_area_px=max(1, cfg.max_area_px // 4))
    c = detect_spot(small, (small.shape[1] / 2, small.shape[0] / 2), max(small.shape[:2]), coarse)
    if c is None:
        return None
    return detect_spot(img, (2 * c.u + 0.5, 2 * c.v + 0.5), WHOLE_FINE_R_PX, cfg)


def paint_out(img: np.ndarray, spot: Spot, ball_center, ball_d_px, radius_px: int = 8) -> np.ndarray:
    """A copy of img with the spot disk painted in the ball's median colour, so a spot on the ball does
    not punch a hole into the ball mask (docs/design/17 section 4). Only when the spot is on the ball."""
    if spot is None or ball_center is None or ball_d_px is None:
        return img
    if math.hypot(spot.u - ball_center[0], spot.v - ball_center[1]) > 0.5 * ball_d_px + radius_px:
        return img
    h, w = img.shape[:2]
    r = max(4, int(0.25 * ball_d_px))
    x0, y0, x1, y1 = _roi(ball_center, r, w, h)
    if x1 <= x0 or y1 <= y0:
        return img
    colour = np.median(img[y0:y1, x0:x1].reshape(-1, 3), axis=0)
    out = img.copy()
    cv2.circle(out, (int(round(spot.u)), int(round(spot.v))), radius_px, tuple(float(c) for c in colour), -1)
    return out
