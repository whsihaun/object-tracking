#!/usr/bin/env python3
"""Hardware-free tests for src/detect_target.py (docs/design/06 section 2). Synthetic frames only.

    python3 tests/test_detect_target.py          (or: python3 -m pytest tests/test_detect_target.py)

Exit status 1 on any failure. Positive controls: a truth shifted by 3 px must fail the centre check;
a red blob is found once the hue range reaches red; the stick merges into the ball once S drops to 60;
a disc of the same size as the rejected shapes is found; the LED blob is found without ignore_rects.
The last test checks the preconditions (detections and misses both seen, every control ran).

Scenes: white board (camera.BOARD_BGR), orange ball (camera.BALL_BGR) drawn with 1/16 px precision,
bare wood stick behind the ball, laser spot = saturated white core + red glow, camera noise 3 grey
levels. Colours are typical values, not measured (handoff step 12 measures them).
"""

import dataclasses
import math
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src import camera as C                # noqa: E402
from src import detect_target as D         # noqa: E402

WOOD_BGR = (140, 180, 210)                 # HSV 17 / 85 / 210
LASER_GLOW_BGR = (60, 60, 255)             # HSV 0 / 195 / 255
WHITE = (255, 255, 255)
SEEN = {"detections": 0, "misses": 0, "controls": set()}
CONTROLS = {"shifted_truth", "red_with_red_hue", "saturated_in_v255_mask", "stick_low_s", "same_size_disc",
            "led_without_ignore", "notch_without_hull"}


def disc(img, u, v, r, colour):
    s = 4
    cv2.circle(img, (round(u * 2 ** s), round(v * 2 ** s)), round(r * 2 ** s), colour, -1, cv2.LINE_AA, s)


def scene(balls=(), dots=(), stick=None, shapes=(), noise=3.0, seed=0, w=1280, h=720):
    img = np.empty((h, w, 3), np.uint8)
    img[:] = C.BOARD_BGR
    if stick is not None:
        cv2.rectangle(img, stick[:2], stick[2:], WOOD_BGR, -1)        # behind the ball
    for draw in shapes:
        draw(img)
    for u, v, r in balls:
        disc(img, u, v, r, C.BALL_BGR)
    for u, v, r in dots:
        disc(img, u, v, r + 2, LASER_GLOW_BGR)
        disc(img, u, v, r, WHITE)
    if noise:
        rng = np.random.default_rng(seed)
        img = np.clip(np.rint(img + rng.normal(0.0, noise, img.shape)), 0, 255).astype(np.uint8)
    return img


def run(img, cfg=D.ASSUMED, roi=None):
    d = D.detect(img, cfg, roi)
    SEEN["detections" if d else "misses"] += 1
    return d


def err(d, u, v):
    return math.hypot(d.u - u, d.v - v)


def test_centre_and_diameter_over_sizes_and_positions():
    worst, worst_shift, diam_ratio = 0.0, math.inf, []
    for r in (8.0, 12.0, 20.0, 30.0, 40.0):
        for k in range(8):
            u, v = 150.3 + 131.7 * k, 120.7 + 61.9 * k
            d = run(scene(balls=[(u, v, r)], seed=k))
            assert d is not None, (r, k)
            worst = max(worst, err(d, u, v))
            worst_shift = min(worst_shift, err(d, u + 3.0, v))             # positive control
            diam_ratio.append(d.diameter_px / (2 * r))
    assert worst < 0.5, worst
    assert worst_shift > 0.5, worst_shift
    SEEN["controls"].add("shifted_truth")
    # OpenCV draws anti-aliased discs about 0.5 px wider in radius (tests/test_camera.py: +10 % area at r = 12)
    assert all(0.97 < q < 1.10 for q in diam_ratio), (min(diam_ratio), max(diam_ratio))
    print(f"    r 8..40 px, 40 balls: max centre error {worst:.3f} px (3 px shifted truth: >= {worst_shift:.2f} px), "
          f"diameter / true {min(diam_ratio):.3f}..{max(diam_ratio):.3f}")


def spot_case(r, f, i):
    """Ball radius r with the spot at f * r from its centre; returns (error, error along the spot direction)."""
    a, u, v = 0.9 * i, 640.4, 360.6
    du, dv = f * r * math.cos(a), f * r * math.sin(a)
    d = run(scene(balls=[(u, v, r)], dots=[(u + du, v + dv, 3.0)], seed=i))
    assert d is not None, (r, f)
    along = ((d.u - u) * du + (d.v - v) * dv) / math.hypot(du, dv) if f else 0.0
    return err(d, u, v), along


def test_laser_spot_anywhere_on_the_ball():
    # Expected ball radius at 720p is about 15..41 px (130 or 77 deg lens, board 80..94 cm).
    worst, n = 0.0, 0
    for r in (15.0, 20.0, 30.0):
        for i, f in enumerate((0.0, 0.5, 0.75, 1.0, 1.25)):
            worst, n = max(worst, spot_case(r, f, i)[0]), n + 1
    assert worst < 0.5, worst
    # Known limit below that range: a spot glow (10 px) eating the edge of a 24 px ball is bridged by a
    # straight hull edge, so the centre moves away from the spot (measured 0.51 px, 2026-12-02).
    small, small_along = spot_case(12.0, 0.75, 2)
    assert small < 1.0 and small_along < 0, (small, small_along)
    # why the hull: the same ball with the spot half way out reads as a "C" without it
    img = scene(balls=[(640.4, 360.6, 12.0)], dots=[(646.4, 360.6, 3.0)])
    contours, _ = cv2.findContours(D.ball_mask(img, D.ASSUMED)[0], cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    c = max(contours, key=cv2.contourArea)
    raw_circ = 4 * math.pi * cv2.contourArea(c) / cv2.arcLength(c, True) ** 2
    assert raw_circ < D.ASSUMED.min_circularity, raw_circ
    SEEN["controls"].add("notch_without_hull")
    print(f"    r 15..30 px, {n} spots from the centre to beyond the edge: max centre error {worst:.3f} px; "
          f"r 12 spot at 0.75 r: {small:.2f} px away from the spot; raw contour circularity "
          f"without the hull {raw_circ:.2f}")


def test_laser_spot_and_saturated_orange_alone_are_not_targets():
    assert run(scene(dots=[(640.0, 360.0, 3.0)])) is None
    red = scene(shapes=[lambda im: disc(im, 640.0, 360.0, 10.0, (60, 60, 240))])   # unsaturated red blob
    assert run(red) is None
    assert run(red, dataclasses.replace(D.ASSUMED, hsv_low=(0, 120, 60))) is not None      # positive control
    SEEN["controls"].add("red_with_red_hue")
    sat = scene(shapes=[lambda im: disc(im, 640.0, 360.0, 12.0, (0, 140, 255))], noise=0)  # V = 255 orange
    assert run(sat) is None
    hsv = cv2.cvtColor(sat, cv2.COLOR_BGR2HSV)
    assert cv2.countNonZero(cv2.inRange(hsv, D.ASSUMED.hsv_low, (25, 255, 255))) > 300     # only V excludes it
    SEEN["controls"].add("saturated_in_v255_mask")


def test_wood_stick_behind_the_ball():
    u, v = 640.4, 360.6
    img = scene(balls=[(u, v, 20.0)], stick=(632, 360, 648, 700))
    d = run(img)
    assert d is not None and err(d, u, v) < 0.5, d
    assert run(scene(stick=(632, 360, 648, 700))) is None                  # the stick alone
    low_s = dataclasses.replace(D.ASSUMED, hsv_low=(8, 60, 60))
    d2 = run(img, low_s)
    assert d2 is None or err(d2, u, v) > 2.0, d2                          # positive control: stick merges
    SEEN["controls"].add("stick_low_s")
    print(f"    ball on the stick: centre error {err(d, u, v):.3f} px; with S >= 60 the stick merges "
          f"({'no detection' if d2 is None else f'error {err(d2, u, v):.1f} px'})")


def test_board_noise_and_small_specks_give_nothing():
    for seed in range(30):
        assert run(scene(seed=seed, stick=(100, 400, 116, 719))) is None, seed
    assert run(scene(balls=[(640.0, 360.0, 3.0)])) is None                 # 28 px^2 < min area


def test_non_ball_orange_shapes_are_rejected():
    shapes = {"ellipse 2:1": lambda im: cv2.ellipse(im, (640, 360), (40, 20), 0, 0, 360, C.BALL_BGR, -1),
              "bar 100x30": lambda im: cv2.rectangle(im, (590, 345), (690, 375), C.BALL_BGR, -1),
              "C ring": lambda im: cv2.ellipse(im, (640, 360), (30, 30), 0, 40, 320, C.BALL_BGR, 8)}
    for name, draw in shapes.items():
        assert run(scene(shapes=[draw])) is None, name
    assert run(scene(balls=[(640.0, 360.0, 28.0)])) is not None             # positive control: a disc
    SEEN["controls"].add("same_size_disc")


def test_roi_and_ignore_rects():
    u, v = 640.4, 360.6
    img = scene(balls=[(u, v, 20.0)])
    full = run(img)
    for roi in ((560, 280, 720, 440), (-50, -50, 700, 400)):
        d = run(img, roi=roi)
        assert d is not None and abs(d.u - full.u) < 1e-9 and abs(d.v - full.v) < 1e-9, (roi, d, full)
    assert run(img, roi=(0, 0, 300, 300)) is None
    assert run(img, roi=(100, 100, 100, 200)) is None                      # empty ROI
    led = scene(shapes=[lambda im: disc(im, 1200.0, 680.0, 9.0, C.BALL_BGR)])
    assert run(led) is not None                                              # positive control
    SEEN["controls"].add("led_without_ignore")
    masked = dataclasses.replace(D.ASSUMED, ignore_rects=((1180, 660, 1221, 701),))
    assert run(led, masked) is None
    d = run(img, masked)                                                     # the ball elsewhere is untouched
    assert d is not None and abs(d.u - full.u) < 1e-9


def test_largest_of_several_candidates():
    d = run(scene(balls=[(300.0, 300.0, 12.0), (900.0, 400.0, 20.0)]))
    assert d is not None and err(d, 900.0, 400.0) < 0.5 and d.candidates == 2, d


def test_frames_from_the_camera_module():
    backend = C.FakeBackend(fps=60.0, n_frames=30, pace=False, noise_std=3.0, seed=4, radius_px=15.0,
                            path=lambda t: (200.3 + 1500 * t, 150.6 + 600 * t))
    cam = C.Camera(backend)
    frames, last = [], 0
    try:
        while (f := cam.read_latest(newer_than=last, timeout=1.0)) is not None:
            frames.append(f)
            last = f.seq
    finally:
        cam.close()
    assert frames and not frames[0].image.flags.writeable                  # read-only frames work
    worst = max(err(run(f.image), *backend.truth[f.seq - 1][1:]) for f in frames)
    assert worst < 0.5, worst
    print(f"    {len(frames)} read-only frames from src/camera.py: max centre error {worst:.3f} px")


def test_rejects_bad_settings_and_inputs():
    base = dict(hsv_low=(8, 120, 60), hsv_high=(25, 255, 254), min_area_px=150.0, max_area_px=20000.0,
                min_circularity=0.9, min_solidity=0.6)
    D.TargetConfig(**base)                                                   # the base itself is valid
    bad = [dict(hsv_high=(25, 255, 255)), dict(hsv_low=(30, 120, 60)), dict(hsv_low=(8, 120)),
           dict(hsv_low=(8.0, 120, 60)), dict(hsv_high=(180, 255, 254)), dict(hsv_low=(-1, 120, 60)),
           dict(min_area_px=0), dict(min_area_px=30000.0), dict(max_area_px=math.inf),
           dict(min_circularity=1.5), dict(min_circularity=math.nan), dict(min_solidity=0.0),
           dict(min_solidity=True), dict(ignore_rects=((10, 10, 5, 20),)), dict(ignore_rects=((1, 2, 3),))]
    for change in bad:
        try:
            D.TargetConfig(**{**base, **change})
            raise AssertionError(f"{change} accepted")
        except ValueError:
            pass
    for img in (np.zeros((720, 1280), np.uint8), np.zeros((720, 1280, 3), np.float32), [[0, 0, 0]]):
        try:
            D.detect(img, D.ASSUMED)
            raise AssertionError(f"input {type(img).__name__} accepted")
        except ValueError:
            pass


def reference_detect(img, cfg):
    """The detector without its speed-ups (every contour gets a hull, CHAIN_APPROX_NONE)."""
    mask, _ = D.ball_mask(img, cfg)
    best, n = None, 0
    for c in cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)[0]:
        hull = cv2.convexHull(c)
        ha = cv2.contourArea(hull)
        if ha <= 0 or ha > cfg.max_area_px or ha < 0.5 * cfg.min_area_px:
            continue
        circ, sol = 4 * math.pi * ha / cv2.arcLength(hull, True) ** 2, cv2.contourArea(c) / ha
        if circ < cfg.min_circularity or sol < cfg.min_solidity:
            continue
        x, y, bw, bh = cv2.boundingRect(hull)
        filled = np.zeros((bh, bw), np.uint8)
        cv2.drawContours(filled, [hull], -1, 255, cv2.FILLED, offset=(-x, -y))
        m = cv2.moments(filled, binaryImage=True)
        if cfg.min_area_px <= m["m00"] <= cfg.max_area_px:
            n += 1
            if best is None or m["m00"] > best[0]:
                best = (m["m00"], x + m["m10"] / m["m00"], y + m["m01"] / m["m00"], circ, sol)
    return best, n


def test_speed_ups_do_not_change_results():
    rng = np.random.default_rng(42)
    cfgs = (D.ASSUMED, dataclasses.replace(D.ASSUMED, min_area_px=20.0, min_solidity=0.3))
    compared = found = 0
    for k in range(120):
        img = np.empty((360, 640, 3), np.uint8)
        img[:] = C.BOARD_BGR
        for _ in range(int(rng.integers(0, 4))):
            disc(img, rng.uniform(0, 640), rng.uniform(0, 360), rng.uniform(1, 45), C.BALL_BGR)
        for _ in range(int(rng.integers(0, 3))):
            disc(img, rng.uniform(0, 640), rng.uniform(0, 360), rng.uniform(2, 6), LASER_GLOW_BGR)
        for _ in range(int(rng.integers(0, 200))):
            cv2.circle(img, (int(rng.integers(0, 640)), int(rng.integers(0, 360))), int(rng.integers(0, 3)), C.BALL_BGR, -1)
        img = np.clip(np.rint(img + rng.normal(0.0, 3.0, img.shape)), 0, 255).astype(np.uint8)
        for cfg in cfgs:
            d, (ref, n) = run(img, cfg), reference_detect(img, cfg)
            assert (d is None) == (ref is None), (k, d, ref)
            if d is not None:
                assert (d.area_px, d.u, d.v, d.candidates) == (ref[0], ref[1], ref[2], n), (k, d, ref, n)
                assert abs(d.circularity - ref[3]) < 1e-9 and abs(d.solidity - ref[4]) < 1e-9, (k, d, ref)
                found += 1
            compared += 1
    assert found > 50, found
    print(f"    {compared} random scenes: speed-ups give identical results ({found} with a ball, exact floats)")


def test_busy_scene_with_many_small_blobs():
    rng = np.random.default_rng(0)
    def specks(im):
        for _ in range(1500):
            cv2.circle(im, (int(rng.integers(0, 1280)), int(rng.integers(0, 720))), int(rng.integers(1, 3)), C.BALL_BGR, -1)
    img = scene(balls=[(640.4, 360.6, 20.0)], shapes=[specks])
    times = []
    for _ in range(30):
        t0 = time.perf_counter()
        d = D.detect(img, D.ASSUMED)
        times.append((time.perf_counter() - t0) * 1e3)
    # specks touching the ball's edge widen its hull (0.47 px here); accuracy is checked by the tests above
    assert d is not None and err(d, 640.4, 360.6) < 1.0 and d.candidates == 1, d
    assert np.mean(times) < 1000 / 60, np.mean(times)
    print(f"    1500 orange specks + a ball: found the ball ({err(d, 640.4, 360.6):.3f} px), "
          f"mean {np.mean(times):.2f} ms, max {np.max(times):.2f} ms")


def test_detection_time_at_720p():
    img = scene(balls=[(640.4, 360.6, 20.0)])
    for roi, n in ((None, 100), ((540, 260, 740, 460), 300)):
        times = []
        for _ in range(n):
            t0 = time.perf_counter()
            D.detect(img, D.ASSUMED, roi)
            times.append((time.perf_counter() - t0) * 1e3)
        label = "full 1280x720" if roi is None else "ROI 200x200"
        print(f"    {label}: mean {np.mean(times):.2f} ms, max {np.max(times):.2f} ms")
        if roi is None:
            assert np.mean(times) < 1000 / 60, np.mean(times)                # within one 60 Hz frame


def test_zz_preconditions():
    assert SEEN["detections"] > 0 and SEEN["misses"] > 0, SEEN
    assert SEEN["controls"] == CONTROLS, CONTROLS - SEEN["controls"]
    print(f"    detections {SEEN['detections']}, misses {SEEN['misses']}, positive controls {len(SEEN['controls'])}")


if __name__ == "__main__":
    tests = [(n, f) for n, f in sorted(globals().items()) if n.startswith("test_") and callable(f)]
    failed = 0
    for name, fn in tests:
        try:
            fn()
            print(f"PASS  {name}")
        except Exception as e:                            # report every test, then exit 1
            failed += 1
            print(f"FAIL  {name}: {type(e).__name__}: {e}")
    print(f"{len(tests) - failed}/{len(tests)} passed")
    sys.exit(1 if failed or not tests else 0)
