#!/usr/bin/env python3
"""Hardware-free tests for src/camera.py (docs/design/06 section 1). No camera is opened.

The fake backend draws a white board and an orange ball at a known pixel position; the real
GStreamer backend is checked only through its pipeline string and a fake cv2.VideoCapture.
Standard library + system numpy / OpenCV:

    python3 tests/test_camera.py          (or: python3 -m pytest tests/test_camera.py)

Exit status 1 on any failure. Positive control: the ball-centre check must fail against a truth
shifted by 3 px. The last test checks the preconditions (frames > 0, reads > 0, the ball moved).
"""

import math
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src import camera as C                # noqa: E402

SEEN = {"frames": 0, "reads": 0, "ball_positions": set()}


def ball_centre(img):
    """Test helper (not the project's detector): centroid of the orange pixels."""
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    mask = cv2.inRange(hsv, (5, 120, 120), (25, 255, 255))
    m = cv2.moments(mask, binaryImage=True)
    return (m["m10"] / m["m00"], m["m01"] / m["m00"], m["m00"]) if m["m00"] else (math.nan, math.nan, 0)


def max_centre_error(frames, truth):
    errs = []
    for f in frames:
        u, v, _ = ball_centre(f.image)
        _, tu, tv = truth[f.seq - 1]
        errs.append(math.hypot(u - tu, v - tv))
    return max(errs)


def test_slow_consumer_gets_the_newest_frame_and_drops_are_counted():
    fps, n = 100.0, 60
    cam = C.Camera(C.FakeBackend(fps=fps, n_frames=n, pace=True, width=320, height=240,
                                 path=lambda t: (100 + 200 * t, 120.0)))
    got, last = [], 0
    try:
        while True:
            before = cam.frames
            f = cam.read_latest(newer_than=last, timeout=1.0)
            if f is None:
                break
            assert f.seq >= before, (f.seq, before)               # never older than what existed
            got.append(f)
            last = f.seq
            time.sleep(3 / fps)                                    # a consumer 3x slower than the camera
    finally:
        cam.close()
    seqs = [f.seq for f in got]
    times = [f.t_ns for f in got]
    assert cam.ended and cam.frames == n, (cam.ended, cam.frames)
    assert seqs == sorted(set(seqs)) and all(b > a for a, b in zip(times, times[1:])), "not in order"
    assert seqs[-1] == n and len(got) + cam.dropped == n, (len(got), cam.dropped, n)
    assert cam.dropped >= n // 2, cam.dropped                     # most frames were skipped, not queued
    gaps = [(b - a) / 1e6 for a, b in zip(times, times[1:])]
    print(f"    {n} frames at {fps:g} Hz, consumer read {len(got)}, dropped {cam.dropped}; "
          f"read gaps {min(gaps):.1f}~{max(gaps):.1f} ms")
    SEEN["frames"] += cam.frames
    SEEN["reads"] += len(got)


def test_synthetic_ball_centre_matches_truth():
    path = lambda t: (300.3 + 900 * t, 200.7 + 300 * t)           # noqa: E731 -- sub-pixel, moving
    backend = C.FakeBackend(fps=60.0, n_frames=30, pace=False, path=path, radius_px=12.0, noise_std=3.0, seed=1)
    cam = C.Camera(backend)
    frames, last = [], 0
    try:
        while (f := cam.read_latest(newer_than=last, timeout=1.0)) is not None:
            frames.append(f)
            last = f.seq
    finally:
        cam.close()
    assert len(frames) > 0
    err = max_centre_error(frames, backend.truth)
    areas = [ball_centre(f.image)[2] for f in frames]
    disc = math.pi * 12.0 ** 2
    assert err < 0.5, err
    assert all(abs(a - disc) < 0.15 * disc for a in areas), (min(areas), max(areas), disc)   # board not in mask
    shifted = [(t, u + 3.0, v) for t, u, v in backend.truth]       # positive control
    assert max_centre_error(frames, shifted) > 0.5
    print(f"    {len(frames)} frames, max centre error {err:.3f} px (shifted truth: "
          f"{max_centre_error(frames, shifted):.2f} px), ball area {min(areas):.0f}~{max(areas):.0f} px "
          f"vs disc {disc:.0f}")
    SEEN["ball_positions"].update((round(u, 1), round(v, 1)) for _, u, v in backend.truth)
    SEEN["frames"] += cam.frames


def test_frames_are_read_only():
    cam = C.Camera(C.FakeBackend(n_frames=2, pace=False, width=64, height=48))
    try:
        f = cam.read_latest(timeout=1.0)
    finally:
        cam.close()
    assert f is not None and not f.image.flags.writeable
    try:
        f.image[0, 0] = 0
        raise AssertionError("a captured frame could be modified")
    except ValueError:
        pass


def test_pipeline_locks_exposure_gain_and_white_balance():
    p = C.gstreamer_pipeline(width=1280, height=720, fps=60, exposure_ns=2_000_000, gain=4.0)
    for part in ("nvarguscamerasrc", "aelock=true", "awblock=true", 'exposuretimerange="2000000 2000000"',
                 'gainrange="4 4"', 'ispdigitalgainrange="1 1"', "framerate=60/1", "drop=true", "max-buffers=1"):
        assert part in p, (part, p)
    assert "aelock=false" not in p and "awblock=false" not in p
    bad = [dict(exposure_ns=0), dict(exposure_ns=2.5e6), dict(fps=-60), dict(width=True), dict(gain=0.5),
           dict(gain=math.nan), dict(flip=9)]
    good = dict(width=1280, height=720, fps=60, exposure_ns=2_000_000, gain=4.0)
    for change in bad:
        try:
            C.gstreamer_pipeline(**{**good, **change})
            raise AssertionError(f"{change} accepted")
        except ValueError:
            pass


def test_no_silent_fallback_when_the_pipeline_does_not_open():
    calls = []

    class NotOpening:
        def __init__(self, *args):
            calls.append(args)

        def isOpened(self):
            return False

        def release(self):
            pass

    saved = C.cv2.VideoCapture
    C.cv2.VideoCapture = NotOpening
    try:
        C.Camera(C.GStreamerBackend(width=1280, height=720, fps=60, exposure_ns=2_000_000, gain=4.0))
        raise AssertionError("Camera started without a camera")
    except RuntimeError as e:
        assert "no fallback" in str(e)
    finally:
        C.cv2.VideoCapture = saved
    assert len(calls) == 1 and calls[0][1] == cv2.CAP_GSTREAMER, calls      # no V4L2 / index-0 retry


def test_zz_preconditions():
    assert SEEN["frames"] > 0 and SEEN["reads"] > 0 and len(SEEN["ball_positions"]) > 1, SEEN
    print(f"    frames {SEEN['frames']}, reads {SEEN['reads']}, distinct ball positions {len(SEEN['ball_positions'])}")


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
