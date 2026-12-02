"""Orange ping-pong ball detection on the white board (docs/design/06 section 2).

Adapted from third_party/jetson-rlgl/vision.py `LineDetector` (RichardPu/jetson-rlgl @ 10896d8,
MIT License for the source code, Copyright (c) 2026 Richard Pu -- full text in
third_party/jetson-rlgl/LICENSE).

Kept from the original: BGR -> HSV, `cv2.inRange` with a low / high HSV bound, external contours,
an area threshold, and the largest contour as the answer.
Changes:
  - the shape is a ball, not a tape line: each external contour is replaced by its convex hull,
    which must pass an area range, a circularity 4*pi*A / P^2 and a solidity (contour area / hull
    area); the answer is the sub-pixel centroid of the filled hull and its equal-area diameter
    (instead of cv2.fitLine)
  - saturated pixels (V = 255) never count as ball: hsv_high V must be <= 254. A laser spot on the
    ball leaves a hole; filling the hull closes it even when the spot sits on the ball's edge and the
    hole opens outwards (agent choice, 2026-12-02: without the hull such a ball read as a "C" with
    circularity 0.3 and was missed; solidity still rejects real C / ring shapes)
  - the hue range is meant to stop short of red so the laser spot and its glow stay out
  - ignore_rects blank fixed regions (the sync LED, 06 section 2) in full-frame coordinates
  - optional ROI (x0, y0, x1, y1); the result is always in full-frame pixels (06 section 2)
  - no locked / remembered answer: a frame without a ball returns None, and the Kalman tracker
    (src/kalman.py) decides what to do with a miss

Every threshold is a setting. ASSUMED below is a starting point only: the HSV bounds, areas and
circularity are set from the first real frames of the ball, the stick and the board (handoff step 12)
and written into each run header.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional, Sequence

import cv2
import numpy as np


def _check_triplet(name: str, t) -> tuple:
    if not (isinstance(t, (tuple, list)) and len(t) == 3
            and all(isinstance(x, int) and not isinstance(x, bool) for x in t)):
        raise ValueError(f"{name} must be three ints (H, S, V), got {t!r}")
    h, s, v = t
    if not (0 <= h <= 179 and 0 <= s <= 255 and 0 <= v <= 255):
        raise ValueError(f"{name} out of range (H 0..179, S and V 0..255): {t!r}")
    return tuple(t)


@dataclass(frozen=True)
class TargetConfig:
    hsv_low: tuple                    # (H, S, V) inclusive, OpenCV scale (H 0..179)
    hsv_high: tuple                   # (H, S, V) inclusive; V <= 254 (saturated pixels excluded)
    min_area_px: float                # filled area range of an accepted blob [px^2]
    max_area_px: float
    min_circularity: float            # 4*pi*A/P^2 of the convex hull, 1.0 = perfect circle
    min_solidity: float               # contour area / hull area (a ring or "C" is low)
    ignore_rects: tuple = ()          # ((x0, y0, x1, y1), ...) full-frame px, half-open

    def __post_init__(self) -> None:
        lo, hi = _check_triplet("hsv_low", self.hsv_low), _check_triplet("hsv_high", self.hsv_high)
        if any(a > b for a, b in zip(lo, hi)):
            raise ValueError(f"hsv_low {lo} must not exceed hsv_high {hi} (no hue wrap-around for orange)")
        if hi[2] > 254:
            raise ValueError("hsv_high V must be <= 254: saturated pixels never count as ball (06 section 2)")
        for name in ("min_area_px", "max_area_px", "min_circularity", "min_solidity"):
            v = getattr(self, name)
            if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or v <= 0:
                raise ValueError(f"{name} must be a finite number > 0, got {v!r}")
        if self.min_area_px >= self.max_area_px:
            raise ValueError("min_area_px must be < max_area_px")
        if self.min_circularity > 1.0 or self.min_solidity > 1.0:
            raise ValueError("min_circularity and min_solidity must be <= 1")
        for r in self.ignore_rects:
            if not (isinstance(r, (tuple, list)) and len(r) == 4 and all(isinstance(x, int) for x in r)
                    and r[0] < r[2] and r[1] < r[3]):
                raise ValueError(f"ignore_rects entries must be (x0, y0, x1, y1) ints with x0 < x1, y0 < y1: {r!r}")
        object.__setattr__(self, "hsv_low", tuple(lo))
        object.__setattr__(self, "hsv_high", tuple(hi))
        object.__setattr__(self, "ignore_rects", tuple(tuple(r) for r in self.ignore_rects))

    def as_dict(self) -> dict:
        return {"hsv_low": list(self.hsv_low), "hsv_high": list(self.hsv_high), "min_area_px": self.min_area_px,
                "max_area_px": self.max_area_px, "min_circularity": self.min_circularity,
                "min_solidity": self.min_solidity, "ignore_rects": [list(r) for r in self.ignore_rects]}


# Assumption until the first real frames (handoff step 12): orange hue 8..25 stops short of the red
# laser (hue 0..5 / 170..179); S >= 120 keeps the white board (S ~ 0) and the bare wood stick
# (S ~ 85, typical value) out; ball diameter at 720p is about 29..82 px depending on the lens and D.
# Circularity 0.9 (synthetic balls 0.97+, a 2:1 ellipse 0.84), solidity 0.6 (a ball with the laser
# spot on its edge 0.73+, a "C" ring 0.35) -- synthetic values, 2026-12-02.
ASSUMED = TargetConfig(hsv_low=(8, 120, 60), hsv_high=(25, 255, 254), min_area_px=150.0,
                       max_area_px=20000.0, min_circularity=0.9, min_solidity=0.6)


@dataclass(frozen=True)
class Detection:
    u: float                          # full-frame px, sub-pixel centroid of the filled blob
    v: float
    diameter_px: float                # equal-area diameter 2 * sqrt(A / pi)
    area_px: float                    # filled pixel count
    circularity: float                # of the convex hull
    solidity: float                   # contour area / hull area
    candidates: int                   # blobs that passed every check (the largest is returned)


def _clip(rect: Sequence[int], w: int, h: int) -> tuple:
    x0, y0, x1, y1 = (int(round(x)) for x in rect)
    return max(0, x0), max(0, y0), min(w, x1), min(h, y1)


def ball_mask(img: np.ndarray, cfg: TargetConfig, roi: Optional[Sequence[int]] = None):
    """Colour mask of the (clipped) ROI and the ROI origin; ignore_rects already blanked."""
    h, w = img.shape[:2]
    x0, y0, x1, y1 = (0, 0, w, h) if roi is None else _clip(roi, w, h)
    if x1 <= x0 or y1 <= y0:
        return None, (x0, y0)
    hsv = cv2.cvtColor(img[y0:y1, x0:x1], cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, cfg.hsv_low, cfg.hsv_high)
    for rx0, ry0, rx1, ry1 in cfg.ignore_rects:
        a0, b0, a1, b1 = max(rx0, x0) - x0, max(ry0, y0) - y0, min(rx1, x1) - x0, min(ry1, y1) - y0
        if a1 > a0 and b1 > b0:
            mask[b0:b1, a0:a1] = 0
    return mask, (x0, y0)


def detect(img: np.ndarray, cfg: TargetConfig, roi: Optional[Sequence[int]] = None) -> Optional[Detection]:
    """The ball in a BGR frame (or in roi = (x0, y0, x1, y1)), or None."""
    if not isinstance(img, np.ndarray) or img.ndim != 3 or img.shape[2] != 3 or img.dtype != np.uint8:
        raise ValueError("img must be an HxWx3 uint8 BGR array")
    mask, (ox, oy) = ball_mask(img, cfg, roi)
    if mask is None:
        return None
    # SIMPLE drops the middle points of straight runs: same polygon, same area and hull, fewer points
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    best, n = None, 0
    min_own_area = 0.5 * cfg.min_solidity * cfg.min_area_px
    for c in contours:
        own_area = cv2.contourArea(c)
        # skip what cannot pass before the hull (a dark, busy frame had 1100 contours, 2026-12-02):
        # hull >= contour, so own_area > max_area fails the hull area check; solidity >= min_solidity
        # with hull >= 0.5 * min_area needs own_area >= 0.5 * min_solidity * min_area
        if own_area > cfg.max_area_px or own_area < min_own_area:
            continue
        hull = cv2.convexHull(c)
        hull_area = cv2.contourArea(hull)
        # cheap pre-filter on the polygon area (it runs through boundary pixel centres, so it is a
        # little smaller than the pixel count); the exact area check is on the filled pixel count
        if hull_area <= 0 or hull_area > cfg.max_area_px or hull_area < 0.5 * cfg.min_area_px:
            continue
        perimeter = cv2.arcLength(hull, True)
        circ = 4.0 * math.pi * hull_area / (perimeter * perimeter)
        solidity = own_area / hull_area
        if circ < cfg.min_circularity or solidity < cfg.min_solidity:
            continue
        x, y, bw, bh = cv2.boundingRect(hull)
        filled = np.zeros((bh, bw), np.uint8)
        cv2.drawContours(filled, [hull], -1, 255, thickness=cv2.FILLED, offset=(-x, -y))   # closes holes and dents
        m = cv2.moments(filled, binaryImage=True)
        area = m["m00"]
        if not (cfg.min_area_px <= area <= cfg.max_area_px):
            continue
        n += 1
        if best is None or area > best[0]:
            best = (area, x + m["m10"] / area, y + m["m01"] / area, circ, solidity)
    if best is None:
        return None
    area, cu, cv_, circ, solidity = best
    return Detection(u=cu + ox, v=cv_ + oy, diameter_px=2.0 * math.sqrt(area / math.pi), area_px=area,
                     circularity=circ, solidity=solidity, candidates=n)
