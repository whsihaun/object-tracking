#!/usr/bin/env python3
"""Hardware-free tests for src/camera.py (docs/design/06 section 1). No camera is opened.

The fake backend draws a white board and an orange ball at a known pixel position. The real
GStreamer backend is checked through its pipeline string, its white-balance settle rule on synthetic
R/G traces, and its Gst plumbing on a videotestsrc pipeline (system python3-gi, no camera).
Standard library + system numpy / OpenCV / python3-gi:

    python3 tests/test_camera.py          (or: python3 -m pytest tests/test_camera.py)

Exit status 1 on any failure. Positive controls: the ball-centre check must fail against a truth
shifted by 3 px; a white balance still moving (R/G or B/G alone) must never count as settled; a naive
unpadded decode must give wrong pixels. The last test checks the preconditions.
"""

import json
import math
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src import camera as C                # noqa: E402

SEEN = {"frames": 0, "reads": 0, "ball_positions": set(), "settled": 0, "not_settled": 0, "gst_frames": 0}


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


def test_pipeline_locks_exposure_and_gain_and_starts_with_white_balance_free():
    p = C.gstreamer_pipeline(width=1280, height=720, fps=60, exposure_ns=2_000_000, gain=4.0)
    for part in ("nvarguscamerasrc name=src", "aelock=true", "awblock=false", 'exposuretimerange="2000000 2000000"',
                 'gainrange="4 4"', 'ispdigitalgainrange="1 1"', "framerate=60/1", "appsink name=sink",
                 "drop=true", "max-buffers=1"):
        assert part in p, (part, p)
    assert "aelock=false" not in p and "awblock=true" not in p      # locked at runtime, after settling
    assert C.RIG_FLIP_METHOD == 2 and "flip-method=2 " in p, p      # the rig camera is upside down (180 deg)
    raw = C.gstreamer_pipeline(width=1280, height=720, fps=60, exposure_ns=2_000_000, gain=4.0, flip=0)
    assert "flip-method=0 " in raw and "flip-method=2" not in raw, raw     # positive control: the value is used
    b = C.GStreamerBackend(width=1280, height=720, fps=60, exposure_ns=2_000_000, gain=4.0)      # not opened
    assert b._args["flip"] == C.RIG_FLIP_METHOD and "flip-method=2 " in b.pipeline     # reaches open()'s settings
    b0 = C.GStreamerBackend(width=1280, height=720, fps=60, exposure_ns=2_000_000, gain=4.0, flip=0)
    assert b0._args["flip"] == 0 and "flip-method=0 " in b0.pipeline
    bad = [dict(exposure_ns=0), dict(exposure_ns=2.5e6), dict(fps=-60), dict(width=True), dict(gain=0.5),
           dict(gain=math.nan), dict(flip=9)]
    good = dict(width=1280, height=720, fps=60, exposure_ns=2_000_000, gain=4.0)
    for change in bad:
        try:
            C.gstreamer_pipeline(**{**good, **change})
            raise AssertionError(f"{change} accepted")
        except ValueError:
            pass


def settle_trace(rg, bg, fps=60.0, seconds=8.0, cfg=C.AwbSettleConfig()):
    """Feed rg(t), bg(t) at fps; (settled time, result) or (None, error text) on timeout."""
    s = C.AwbSettle(cfg)
    for k in range(int(seconds * fps)):
        t = k / fps
        try:
            if s.add(100.0 + t, rg(t), bg(t)):
                return t, s.result()
        except RuntimeError as e:
            return None, str(e)
    raise AssertionError("trace ended before settling or timing out")


def test_white_balance_settles_only_once_the_colour_stops_moving():
    final_rg, final_bg = 1.055, 0.98
    rows = []
    for seed in range(5):
        rng = np.random.default_rng(seed)
        noise = lambda: 1 + 0.02 * rng.standard_normal()           # noqa: E731 -- 2 % per frame, as measured
        # converging like the camera did (R/G 1.69 -> 1.055 within ~0.5-1 s)
        true_rg = lambda t: final_rg + 0.64 * math.exp(-t / 0.2)    # noqa: E731
        true_bg = lambda t: final_bg - 0.32 * math.exp(-t / 0.2)    # noqa: E731
        t_set, r = settle_trace(lambda t: true_rg(t) * noise(), lambda t: true_bg(t) * noise())
        assert t_set is not None and 1.0 <= t_set < 2.0, (seed, t_set, r)
        # locked after convergence: the noise-free balance at the lock is within 1 % of the final one;
        # the recorded value is a 0.25 s mean of 2 %-noisy frames (sd ~0.5 %), so it gets 2 %
        assert abs(true_rg(t_set) / final_rg - 1) < 0.01 and abs(true_bg(t_set) / final_bg - 1) < 0.01, (seed, t_set)
        assert abs(r["rg_at_lock"] / final_rg - 1) < 0.02 and abs(r["bg_at_lock"] / final_bg - 1) < 0.02, r
        assert r["rg_first"] > 1.5 and r["change_at_lock"] < 0.02, r
        rows.append((t_set, r["rg_at_lock"]))
        # already converged: settles as soon as min_s allows
        t_flat, _ = settle_trace(lambda t: final_rg * noise(), lambda t: final_bg * noise())
        assert t_flat is not None and t_flat < 1.2, (seed, t_flat)
        SEEN["settled"] += 2
    # positive controls: a balance still moving 10 %/s, in R/G alone or in B/G alone, never settles
    for name, rg, bg in (("R/G ramp", lambda t: 1.7 - 0.1 * t, lambda t: 0.98),
                         ("B/G ramp", lambda t: 1.055, lambda t: 0.66 + 0.06 * t),
                         ("black frames", lambda t: math.nan, lambda t: math.nan)):
        t_set, err = settle_trace(rg, bg)
        assert t_set is None and "did not settle within 5.0 s" in err, (name, t_set, err)
        SEEN["not_settled"] += 1
    for bad in (dict(min_s=0.5), dict(tol=0), dict(timeout_s=1.0), dict(window_s=math.inf), dict(min_frames=0)):
        try:
            C.AwbSettleConfig(**bad)
            raise AssertionError(f"{bad} accepted")
        except ValueError:
            pass
    print(f"    converging traces settle at {min(t for t, _ in rows):.2f}~{max(t for t, _ in rows):.2f} s with R/G "
          f"{min(r for _, r in rows):.3f}~{max(r for _, r in rows):.3f} (final 1.055); ramps and black frames time out")


def test_channel_ratios():
    img = np.empty((48, 64, 3), np.uint8)
    img[:] = (98, 100, 105)                                          # B, G, R
    assert C.channel_ratios(img) == (1.05, 0.98), C.channel_ratios(img)
    assert all(math.isnan(x) for x in C.channel_ratios(np.zeros((48, 64, 3), np.uint8)))


def test_padded_rows_are_decoded():
    rng = np.random.default_rng(3)
    for w in (642, 640, 7):
        img = rng.integers(0, 256, (5, w, 3), dtype=np.uint8)
        stride = (3 * w + 3) // 4 * 4
        buf = np.full((5, stride), 0xEE, np.uint8)
        buf[:, :3 * w] = img.reshape(5, -1)
        out = C._to_array(buf.tobytes(), w, 5)
        assert out.shape == (5, w, 3) and np.array_equal(out, img), w
        if stride != 3 * w:                                          # positive control: a naive decode is wrong
            naive = np.frombuffer(buf.tobytes(), np.uint8)[:5 * w * 3].reshape(5, w, 3)
            assert not np.array_equal(naive, img), w
    for size in (5 * 1926 - 1, 5 * 1900):
        try:
            C._to_array(bytes(size), 642, 5)
            raise AssertionError(f"{size} bytes accepted")
        except RuntimeError:
            pass


TEST_SRC = ("videotestsrc name=src is-live=true pattern=solid-color foreground-color=0xff2050c0 {extra}"
            "! video/x-raw, format=BGR, width=642, height=8, framerate=60/1 "
            "! appsink name=sink drop=true max-buffers=1 sync=false")


class TestSourceBackend(C.GStreamerBackend):
    """The real backend on a videotestsrc stand-in; videotestsrc has no awblock, so the lock is recorded."""
    locks = 0

    def _lock_awb(self, src):
        TestSourceBackend.locks += 1


def test_gst_backend_settles_locks_and_delivers_frames_on_a_test_source():
    backend = TestSourceBackend(width=642, height=8, fps=60, exposure_ns=2_000_000, gain=4.0)
    backend.pipeline = TEST_SRC.format(extra="")
    cam = C.Camera(backend)
    try:
        frames, last = [], 0
        while len(frames) < 10:
            f = cam.read_latest(newer_than=last, timeout=2.0)
            assert f is not None, "no frame from the test source"
            frames.append(f)
            last = f.seq
    finally:
        cam.close()
    awb = cam.settings["awb"]
    assert TestSourceBackend.locks == 1 and cam.settings["backend"] == "gstreamer-gi", cam.settings
    assert 1.0 <= awb["settle_s"] < 1.5 and abs(awb["rg_at_lock"] - 0x20 / 0x50) < 1e-9, awb   # R 0x20, G 0x50
    for f in frames:
        assert f.image.shape == (8, 642, 3) and (f.image == (0xC0, 0x50, 0x20)).all() and not f.image.flags.writeable
    json.dumps(cam.settings)                                         # goes into the run header as is
    SEEN["gst_frames"] += len(frames)
    print(f"    test source: settled after {awb['settle_s']:.2f} s ({awb['frames']} frames), lock called once, "
          f"{len(frames)} frames 8x642 decoded exactly (rows padded to 1928 bytes)")


def test_no_silent_fallback_when_the_pipeline_does_not_open_or_gives_no_frames():
    cases = {"no such element": "nosuchelement name=src ! appsink name=sink",
             "elements not named": "videotestsrc ! appsink",
             "no frames": TEST_SRC.format(extra="num-buffers=0 ")}
    for name, pipe in cases.items():
        backend = C.GStreamerBackend(width=642, height=8, fps=60, exposure_ns=2_000_000, gain=4.0)
        backend.pipeline = pipe
        t0 = time.monotonic()
        try:
            C.Camera(backend)
            raise AssertionError(f"{name}: Camera started without a camera")
        except RuntimeError as e:
            assert "no fallback" in str(e), (name, e)
        assert backend._pipe is None and time.monotonic() - t0 < 6.5, name   # torn down, no endless retry
    # the real awblock lock must read back; a source that ignores it fails
    class Ignores:
        def set_property(self, k, v):
            pass

        def get_property(self, k):
            return False
    try:
        C.GStreamerBackend._lock_awb(Ignores())
        raise AssertionError("an ignored lock passed")
    except RuntimeError:
        pass


def test_zz_preconditions():
    assert SEEN["frames"] > 0 and SEEN["reads"] > 0 and len(SEEN["ball_positions"]) > 1, SEEN
    assert SEEN["settled"] > 0 and SEEN["not_settled"] > 0 and SEEN["gst_frames"] > 0, SEEN
    print(f"    frames {SEEN['frames']}, reads {SEEN['reads']}, distinct ball positions {len(SEEN['ball_positions'])}, "
          f"settled traces {SEEN['settled']}, unsettled controls {SEEN['not_settled']}, Gst frames {SEEN['gst_frames']}")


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
