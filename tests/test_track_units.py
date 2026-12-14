#!/usr/bin/env python3
"""Hardware-free unit tests for src/track/ (docs/design/17 section 7). No training here.

    .venv/bin/python tests/test_track_units.py
"""
from __future__ import annotations

import json
import math
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

from src import kalman as K                       # noqa: E402
from src import pca9685 as P                      # noqa: E402
from src.sensing import calib as AM              # noqa: E402  (aim map lives in calib.py)
from src.track import calib_grid as CG            # noqa: E402
from src.track import predictor as PR             # noqa: E402
from src.track import rig as R                    # noqa: E402
from src.track import spot as SP                  # noqa: E402
from src.track.config import KALMAN_PX, TrackConfig  # noqa: E402
from src.track.controller import Controller, SpotObs  # noqa: E402
from src.track.servo_cmd import ServoCommander, ramp_axis  # noqa: E402
import _runner                                    # noqa: E402

CALIB = {"pan": {"us_ref": 2000.0, "deg_ref": 0.0, "us_per_deg": 11.11}, "tilt": {"us_ref": 1500.0, "deg_ref": 0.0, "us_per_deg": -11.11}}


# ---- aim map
def test_aim_map_exact_quadratic_and_roundtrip():
    uv, ang = R.fake_aim_samples(n=6)
    m = AM.AimMap.fit(uv, ang)
    # forward (angle -> px) is exactly quadratic; its inverse is only near-quadratic
    assert m.meta["fit_rms_px"] < 0.01 and m.meta["fit_rms_deg"] < 0.1, m.meta
    for p, t in ((3.0, -2.0), (-12.0, 1.0), (8.0, -9.0)):
        u, v = R.true_pixel(p, t)
        p2, t2 = m.angles(u, v)
        assert abs(p2 - p) < 0.1 and abs(t2 - t) < 0.1, (p, t, p2, t2)


def test_aim_map_noise_raises_residual():          # positive control
    uv, ang = R.fake_aim_samples(n=6)
    clean = AM.AimMap.fit(uv, ang).meta["fit_rms_px"]
    noisy = AM.AimMap.fit(uv + np.random.default_rng(1).normal(0, 5, uv.shape), ang).meta["fit_rms_px"]
    assert noisy > 10 * max(clean, 0.01), (clean, noisy)


def test_aim_map_jacobian_matches_finite_difference():
    uv, ang = R.fake_aim_samples(n=6)
    m = AM.AimMap.fit(uv, ang)
    u, v, e = 700.0, 300.0, 0.5
    J = m.jacobian(u, v)
    fd = np.array([[(m.angles(u + e, v)[i] - m.angles(u - e, v)[i]) / (2 * e),
                    (m.angles(u, v + e)[i] - m.angles(u, v - e)[i]) / (2 * e)] for i in range(2)])
    assert np.allclose(J, fd, atol=1e-6), (J, fd)
    assert J[0, 0] > 0 and J[1, 1] < 0           # pan right = u up; tilt up = v down


def test_aim_map_save_load_and_bad_input():
    uv, ang = R.fake_aim_samples(n=4)
    m = AM.AimMap.fit(uv, ang, {"x": 1})
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "m.json"
        m.save(p)
        m2 = AM.AimMap.load(p)
        assert np.allclose(m2.angles(640, 360), m.angles(640, 360))
    try:
        AM.AimMap.fit(uv[:5], ang[:5]); raise AssertionError("5 pairs accepted")
    except ValueError:
        pass
    line = np.array([[i, i] for i in range(12)], float)
    try:
        AM.Poly2.fit(line, line); raise AssertionError("collinear accepted")
    except ValueError:
        pass


def _sweep_max_err_deg(m, n_pan=51, n_tilt=28):
    from hw import limits as L
    errs, signs_ok = [], True
    for p in np.linspace(*L.LASER_PAN_DEG, n_pan):
        for t in np.linspace(*L.LASER_TILT_DEG, n_tilt):
            u, v = R.true_pixel(p, t)
            pp, tt = m.angles(u, v)
            errs.append(math.hypot(pp - p, tt - t))
            J = m.jacobian(u, v)
            signs_ok &= bool(J[0, 0] > 0 and J[1, 1] < 0)
    return max(errs), signs_ok, len(errs)


def test_aim_map_sweep_whole_limit_box():
    """AGENTS.md 5-5: the moved conversion swept over the whole LASER_PAN_DEG x LASER_TILT_DEG box (simulated
    rig). Bound 0.5 deg = 2 x the 0.253 deg seen 2026-12-12 with a 7 x 7 fit; positive control: a map with
    pan and tilt swapped must fail it."""
    from hw import limits as L
    uv, ang = R.fake_aim_samples(pan=L.LASER_PAN_DEG, tilt=L.LASER_TILT_DEG, n=7)
    worst, signs_ok, n = _sweep_max_err_deg(AM.AimMap.fit(uv, ang))
    assert n > 1000 and worst < 0.5 and signs_ok, (n, worst, signs_ok)
    bad_worst, _, _ = _sweep_max_err_deg(AM.AimMap.fit(uv, ang[:, ::-1]))
    assert bad_worst > 0.5, bad_worst


def test_aim_map_problems_field_by_field():
    import copy
    cam = {"width": 1280, "height": 720, "sensor_mode": 4, "flip": 2}
    good = {"fake": False, "laser_calib": copy.deepcopy(CALIB), "camera": dict(cam)}
    assert AM.aim_map_problems(good, fake=False, laser_calib=CALIB, camera=cam) == []
    assert len(AM.aim_map_problems({}, fake=False, laser_calib=CALIB, camera=cam)) == 11      # every field missing
    changes = [("fake", None, True)] + [("laser_calib", (ax, k), None) for ax in ("pan", "tilt")
                                         for k in ("us_ref", "deg_ref", "us_per_deg")] + \
              [("camera", k, None) for k in ("width", "height", "sensor_mode", "flip")]
    for top, key, val in changes:                  # positive control: each of the 11 fields alone is caught
        m = copy.deepcopy(good)
        if top == "fake":
            m["fake"] = val
        elif top == "laser_calib":
            m["laser_calib"][key[0]][key[1]] += 0.5
        else:
            m["camera"][key] = {"sensor_mode": 2, "flip": 0}.get(key, 640)     # flip 0: before the 180 deg turn
        probs = AM.aim_map_problems(m, fake=False, laser_calib=CALIB, camera=cam)
        assert len(probs) == 1, (top, key, probs)
    assert AM.aim_map_problems(good, fake=True, laser_calib=CALIB, camera=cam)      # a real map in a --fake run


def test_grid_serpentine_inside():
    g = CG.grid((-10, 10), (-5, 5), 3, 2)
    assert len(g) == 6 and g[0][0] < g[2][0] and g[3][0] > g[5][0]
    assert all(-9 <= p <= 9 and -4 <= t <= 4 for p, t in g)


# ---- spot
def _scene(spot=(500.3, 300.7), ball=None):
    img = np.full((720, 1280, 3), 235, np.uint8)
    if ball:
        import cv2
        cv2.circle(img, ball, 45, (20, 110, 230), -1)
    if spot:
        import cv2
        c = (round(spot[0] * 16), round(spot[1] * 16))
        cv2.circle(img, c, 5 * 16, R.SPOT_RIM_BGR, -1, cv2.LINE_AA, 4)
        cv2.circle(img, c, 3 * 16, R.SPOT_BGR, -1, cv2.LINE_AA, 4)
    return img


def test_spot_found_subpixel():
    s = SP.detect_spot(_scene(), (520, 290), 80)
    assert s is not None and math.hypot(s.u - 500.3, s.v - 300.7) < 0.5, s


def test_spot_on_ball_found():
    s = SP.detect_spot(_scene(spot=(610.0, 405.0), ball=(600, 400)), (600, 400), 80)
    assert s is not None and math.hypot(s.u - 610, s.v - 405) < 0.7, s


def test_no_spot_is_none():
    assert SP.detect_spot(_scene(spot=None), (500, 300), 80) is None
    assert SP.detect_spot(_scene(spot=None, ball=(500, 300)), (500, 300), 80) is None
    assert SP.detect_spot(_scene(), (900, 600), 80) is None          # spot outside the ROI


def test_spot_whole_frame_coarse_to_fine_equals_full_search():
    """aim_calib's whole-frame search (half size, then a full-size window) finds what a full-size search of
    the whole frame finds, anywhere in the frame, on the ball too, and nothing without a spot."""
    for spot, ball in (((500.3, 300.7), None), ((37.6, 680.2), None), ((1240.1, 22.9), None),
                       ((610.0, 405.0), (600, 400))):
        img = _scene(spot=spot, ball=ball)
        full = SP.detect_spot(img, (640, 360), 1280)
        fast = SP.detect_spot_whole(img)
        assert full is not None and fast is not None, (spot, full, fast)
        assert math.hypot(fast.u - full.u, fast.v - full.v) < 0.05 and fast.peak == full.peak, (spot, full, fast)
    assert SP.detect_spot_whole(_scene(spot=None, ball=(600, 400))) is None
    # a small reddish fixed feature (top-hat peak 60, like the 43..73 of the 17:52 run): found when it is
    # the only thing in the frame (why aim_calib filters points by peak), passed over when the beam is there
    import cv2
    feature = _scene(spot=None)
    cv2.circle(feature, (900, 200), 3, (175, 175, 235), -1)
    alone = SP.detect_spot_whole(feature)
    assert alone is not None and math.hypot(alone.u - 900, alone.v - 200) < 1.0 and alone.peak < 100, alone
    both = feature.copy()
    c = (300 * 16, 500 * 16)
    cv2.circle(both, c, 5 * 16, R.SPOT_RIM_BGR, -1, cv2.LINE_AA, 4)
    cv2.circle(both, c, 3 * 16, R.SPOT_BGR, -1, cv2.LINE_AA, 4)
    s = SP.detect_spot_whole(both)
    assert s is not None and math.hypot(s.u - 300.0, s.v - 500.0) < 0.5 and s.peak >= 100, s


def test_aim_calib_point_filter_and_map_quality():
    """tools/aim_calib.py: a point's spots make a pair only if enough, tight and bright; a map is saved only
    if fit and >= 2 check residuals are small. Numbers from the 17:52 (bad) and 18:38 (good) runs."""
    from types import SimpleNamespace
    sys.path.insert(0, str(ROOT / "tools"))
    import aim_calib as AC
    a = SimpleNamespace(min_spots=5, max_spot_sd_px=3.0, min_spot_peak=100.0, max_fit_rms_px=15.0, max_check_rms_px=30.0)
    assert AC.reject_reason(8, [0.1, 0.1], 202.0, a) is None                 # 17:52 point 17, a beam spot
    assert AC.reject_reason(8, [1.55, 0.11], 212.0, a) is None               # 18:38 point 24, the widest kept
    assert "sd" in AC.reject_reason(8, [51.6, 20.0], 49.0, a)                # 17:52 point 0, a fixed feature
    assert "sd" in AC.reject_reason(8, [5.0, 0.1], 200.0, a)                 # each criterion alone
    assert "peak" in AC.reject_reason(8, [0.1, 0.1], 60.0, a)
    assert "min-spots" in AC.reject_reason(4, [0.1, 0.1], 200.0, a)
    good = {"fit_rms_px": 7.55, "check_n": 4, "check_rms_px": 17.1}           # 18:38
    assert AC.quality_problem(good, a) is None
    assert "fit residual" in AC.quality_problem({**good, "fit_rms_px": 162.4}, a)    # 17:52
    assert "check pairs" in AC.quality_problem({**good, "check_n": 1}, a)
    assert "check residual" in AC.quality_problem({**good, "check_rms_px": 165.1}, a)


def test_preview_draws_at_the_given_pixels():
    """src/track/preview.annotate draws the ball / spot where the run found them (image pixels), on a copy."""
    from src.track import preview as PV
    img = np.full((720, 1280, 3), 40, np.uint8)
    img.setflags(write=False)                                  # camera frames are read-only
    ov = {"ball": (400.0, 300.0, 60.0), "spot": (900.0, 200.0), "kf": None, "roi": ((900.0, 200.0), 80),
          "laser_on": False, "reasons": ("disarmed",), "src": "pt3", "cmd_deg": (1.0, -2.0), "t": 1.5, "cmd_px": None}
    out = PV.annotate(img, ov, gain=2.0)
    assert out is not img and int(img[0, 0, 0]) == 40 and int(out[0, 0, 0]) == 80    # brightened copy
    g = np.argwhere((out[:, :, 1] == 255) & (out[:, :, 0] == 0) & (out[:, :, 2] == 0))
    r = np.argwhere((out[:, :, 2] == 255) & (out[:, :, 0] == 0) & (out[:, :, 1] == 0))
    assert abs(g[:, 1].mean() - 400) < 1 and abs(g[:, 0].mean() - 300) < 1, g.mean(axis=0)   # (row, col)
    assert abs(np.hypot(g[:, 1] - 400, g[:, 0] - 300).mean() - 30) < 1.5                      # radius = d / 2
    assert abs(r[:, 1].mean() - 900) < 1 and abs(r[:, 0].mean() - 200) < 1, r.mean(axis=0)
    moved = PV.annotate(img, {**ov, "ball": (500.0, 300.0, 60.0)})                            # positive control
    g2 = np.argwhere((moved[:, :, 1] == 255) & (moved[:, :, 0] == 0) & (moved[:, :, 2] == 0))
    assert abs(g2[:, 1].mean() - 500) < 1


def test_paint_out_only_on_ball():
    img = _scene(spot=(610.0, 405.0), ball=(600, 400))
    s = SP.detect_spot(img, (600, 400), 80)
    out = SP.paint_out(img, s, (600, 400), 90)
    assert out is not img and SP.detect_spot(out, (600, 400), 80) is None
    far = SP.paint_out(img, SP.Spot(900, 600, 100, 20), (600, 400), 90)
    assert far is img


# ---- servo commands
def test_ramp_reaches_without_overshoot():
    for target in (10.0, -3.3, 0.7):
        pos, vel, xs = 0.0, 0.0, [0.0]
        for _ in range(300):
            pos, vel = ramp_axis(pos, vel, target, 0.01, 200.0, 3000.0)
            xs.append(pos)
        xs = np.array(xs) * np.sign(target)
        assert abs(xs[-1] - abs(target)) < 1e-9 and xs.max() <= abs(target) + 1e-9
        v = np.diff(xs) / 0.01
        a = np.diff(v) / 0.01
        assert v.max() <= 200.0 + 1e-6
        # the acceleration limit holds except the one tick that snaps onto the target (bounded at 2 a)
        assert np.sum(np.abs(a) > 3000.0 * 1.0001) <= 1 and np.abs(a).max() <= 2 * 3000.0 + 1e-6, np.abs(a).max()


def _servos():
    bus = P.FakeBus()
    s = P.PCA9685Servos(bus, channels=(P.PAN_CH, P.TILT_CH))
    s.start()
    return bus, s


def test_commander_clips_to_limits_and_writes_pulses():
    from hw import limits as L
    bus, s = _servos()
    c = ServoCommander(s, CALIB, (0.0, 0.0), L.LASER_TRACK_MAX_SPEED_DEG_S, L.LASER_TRACK_MAX_ACC_DEG_S2, 50.0)
    out = None
    for i in range(500):                         # 26 deg at <= 20 deg/s: ~1.4 s of 10 ms ticks
        out = c.step(i * 0.01, 0.01, (999.0, -999.0))
    wa_tilt_lo = AM.work_area_angle_range(L.LASER_PAN_DEG[1], L.LASER_WORK_AREA_MM)[1][0]   # above the box's -20 at pan 26
    assert wa_tilt_lo > L.LASER_TILT_DEG[0]
    assert out["clipped"] and abs(out["pan_deg"] - L.LASER_PAN_DEG[1]) < 1e-6 and abs(out["tilt_deg"] - wa_tilt_lo) < 1e-6, out
    us = s.last_us[P.PAN_CH]
    assert abs(us - min(L.LASER_SERVO_FIRST_RUN_US[1], 2000 + 11.11 * L.LASER_PAN_DEG[1])) < 1.0
    assert c.writes <= 251                       # 50 Hz writes at 100 Hz ticks
    assert not any(P.led_reg(P.LASER_CH) <= r < P.led_reg(P.LASER_CH) + 4 for r, _ in bus.writes)   # ch15 untouched


def test_commander_reports_clipped_axes_and_ramp_lag():
    from hw import limits as L
    _, s = _servos()
    c = ServoCommander(s, CALIB, (0.0, 0.0), L.LASER_TRACK_MAX_SPEED_DEG_S, L.LASER_TRACK_MAX_ACC_DEG_S2, 50.0)
    out = c.step(0.0, 0.01, (5.0, -999.0))                    # tilt beyond its limit, pan inside
    assert out["clipped_axes"] == (False, True) and out["clipped"], out
    assert abs(out["lag_deg"][0] - (5.0 - out["pan_deg"])) < 1e-9, out
    assert abs(out["lag_deg"][1] - (L.LASER_TILT_DEG[0] - out["tilt_deg"])) < 1e-9, out
    assert out["lag_deg"][0] > 4.5 and out["lag_deg"][1] < -15.0, out    # first tick: far behind on both
    for i in range(1, 300):                                   # 3 s: both reach their (limited) targets
        out = c.step(i * 0.01, 0.01, (5.0, -999.0))
    assert out["clipped_axes"] == (False, True) and max(abs(x) for x in out["lag_deg"]) < 1e-9, out


def test_commander_never_faster_than_the_limit():
    from hw import limits as L
    _, s = _servos()
    for speed, acc in ((L.LASER_TRACK_MAX_SPEED_DEG_S + 0.1, L.LASER_TRACK_MAX_ACC_DEG_S2),
                       (L.LASER_TRACK_MAX_SPEED_DEG_S, L.LASER_TRACK_MAX_ACC_DEG_S2 + 1), (0.0, 1.0), (math.nan, 1.0)):
        try:
            ServoCommander(s, CALIB, (0.0, 0.0), speed, acc, 50.0)
            raise AssertionError(f"speed {speed} / acc {acc} accepted")
        except ValueError:
            pass
        try:
            TrackConfig(max_speed_deg_s=speed, max_acc_deg_s2=acc)
            raise AssertionError(f"TrackConfig speed {speed} / acc {acc} accepted")
        except ValueError:
            pass
    c = ServoCommander(s, CALIB, (0.0, 0.0), L.LASER_TRACK_MAX_SPEED_DEG_S, L.LASER_TRACK_MAX_ACC_DEG_S2, 50.0)
    pans = [c.step(i * 0.01, 0.01, (20.0, 0.0))["pan_deg"] for i in range(200)]
    v = np.diff([0.0] + pans) / 0.01
    assert v.max() > 0.9 * L.LASER_TRACK_MAX_SPEED_DEG_S, v.max()          # premise: the ramp reached the cap
    assert v.max() <= L.LASER_TRACK_MAX_SPEED_DEG_S + 1e-6, v.max()


def test_commander_keeps_the_aim_inside_the_work_area():
    """Every clipped command aims inside hw/limits.py LASER_WORK_AREA_MM (safety's own polygon test), and a
    command already inside is not touched. The 2026-12-13 00:55 p-run command (15.31, -20) aimed at y 49.1:
    the box alone lets it through (positive control), the work-area cut raises its tilt."""
    from hw import limits as L
    from src import safety as S
    _, s = _servos()
    c = ServoCommander(s, CALIB, (0.0, 0.0), L.LASER_TRACK_MAX_SPEED_DEG_S, L.LASER_TRACK_MAX_ACC_DEG_S2, 50.0)
    n_cut = n_kept = 0
    for pan in np.arange(-35.0, 35.1, 1.0):
        for tilt in np.arange(-35.0, 15.1, 0.5):
            (p, t), flags = c.clip((pan, tilt))
            assert S._inside_polygon(AM.laser_aim_mm(p, t), L.LASER_WORK_AREA_MM), (pan, tilt, p, t)
            box_inside = L.LASER_PAN_DEG[0] <= pan <= L.LASER_PAN_DEG[1] and L.LASER_TILT_DEG[0] <= tilt <= L.LASER_TILT_DEG[1]
            (wplo, wphi), (wtlo, wthi) = AM.work_area_angle_range(pan, L.LASER_WORK_AREA_MM)
            if box_inside and wplo <= pan <= wphi and wtlo <= tilt <= wthi:
                assert (p, t) == (pan, tilt) and flags == (False, False), (pan, tilt, p, t)
                n_kept += 1
            else:
                assert any(flags), (pan, tilt)
                n_cut += 1
    assert n_cut > 1000 and n_kept > 1000, (n_cut, n_kept)
    box_only = (15.31, max(-20.0, L.LASER_TILT_DEG[0]))
    assert not S._inside_polygon(AM.laser_aim_mm(*box_only), L.LASER_WORK_AREA_MM)     # the old cut: outside
    (p, t), flags = c.clip((15.31, -22.7))
    assert flags == (False, True) and t > -20.0 and S._inside_polygon(AM.laser_aim_mm(p, t), L.LASER_WORK_AREA_MM), (p, t)


def test_narrow_range_inside_limits_only():
    from hw import limits as L
    from src.track.servo_cmd import angle_limits
    assert angle_limits((-5, 5), None) == ((-5.0, 5.0), tuple(map(float, L.LASER_TILT_DEG)))
    for pan, tilt in (((L.LASER_PAN_DEG[0] - 1, 0), None), (None, (0, L.LASER_TILT_DEG[1] + 1)), ((3, 3), None), ((5, -5), None)):
        try:
            angle_limits(pan, tilt)
            raise AssertionError(f"{pan} / {tilt} accepted")
        except ValueError:
            pass
    _, s = _servos()
    c = ServoCommander(s, CALIB, (0.0, 0.0), L.LASER_TRACK_MAX_SPEED_DEG_S, L.LASER_TRACK_MAX_ACC_DEG_S2, 50.0,
                       limits=((-5, 5), (-3, 2)))
    for i in range(300):
        out = c.step(i * 0.01, 0.01, (50.0, 50.0))
    assert out["clipped"] and abs(out["pan_deg"] - 5.0) < 1e-9 and abs(out["tilt_deg"] - 2.0) < 1e-9, out


# ---- controller
def _aim():
    uv, ang = R.fake_aim_samples(n=6)
    return AM.AimMap.fit(uv, ang)


def test_ff_aims_at_target():
    aim = _aim()
    c = Controller(TrackConfig(mode="ff"), aim, (0, 0))
    u, v = R.true_pixel(5.0, -3.0)
    d = c.step(0.0, 0.01, (u, v), None)
    assert abs(d[0] - 5.0) < 0.1 and abs(d[1] + 3.0) < 0.1


def test_feedback_integral_removes_bias_and_clamps():
    aim = _aim()
    cfg = TrackConfig(mode="ff", feedback=True, ki=5.0, kfb=0.0, i_max_deg=2.0)
    c = Controller(cfg, aim, (0, 0))
    ball = R.true_pixel(2.0, 0.0)
    bias = np.array([1.0, 0.0])                   # the laser lands 1 deg right of where the map says
    for k in range(400):
        cmd = c.step(k * 0.01, 0.01, ball, SpotObs(k * 0.01, R.true_pixel(*(np.array(c.cmd) + bias)), ball))
    assert abs(cmd[0] + bias[0] - 2.0) < 0.05, cmd
    c2 = Controller(cfg, aim, (0, 0))
    for k in range(2000):                          # spot stuck far away: the integral stops at i_max
        c2.step(k * 0.01, 0.01, ball, SpotObs(k * 0.01, R.true_pixel(-15, 0), ball))
    assert np.all(np.abs(c2.integral) <= 2.0 + 1e-9) and abs(c2.integral[0]) == 2.0


def _fixed_err_steps(c, n, err_deg, clipped_axes=(False, False), lag_deg=(0.0, 0.0)):
    """n ticks with the spot err_deg [deg] away from the ball; sync() reports the given servo stage state,
    already before the first of them (the runner calls sync after each tick: the hold acts on the next)."""
    ball = R.true_pixel(0.0, -5.0)
    spot = R.true_pixel(0.0 - err_deg[0], -5.0 - err_deg[1])
    c.sync(tuple(c.cmd), clipped_axes, lag_deg)
    for k in range(n):
        c.step(k * 0.01, 0.01, ball, SpotObs(k * 0.01, spot, ball))
        c.sync(tuple(c.cmd), clipped_axes, lag_deg)


def test_feedback_integral_held_on_a_clipped_axis():
    cfg = TrackConfig(mode="ff", feedback=True, ki=2.0, kfb=0.0)
    c = Controller(cfg, _aim(), (0, 0))
    _fixed_err_steps(c, 1, (1.0, 1.0))                       # first tick: nothing reported yet, both integrate
    i0 = c.integral.copy()
    assert np.all(np.abs(i0) > 0.005), i0                    # premise: the error reaches the integral
    _fixed_err_steps(c, 100, (1.0, 1.0), clipped_axes=(False, True))
    assert abs(c.integral[1] - i0[1]) < 1e-12, (i0, c.integral)              # tilt clipped: held, not reset
    assert c.integral[0] > i0[0] + 0.5, (i0, c.integral)                     # pan: keeps integrating


def test_feedback_integral_held_while_the_ramp_lags():
    cfg = TrackConfig(mode="ff", feedback=True, ki=2.0, kfb=0.0)
    lag = cfg.i_freeze_lag_deg
    c = Controller(cfg, _aim(), (0, 0))
    _fixed_err_steps(c, 1, (1.0, 1.0))
    i0 = c.integral.copy()
    _fixed_err_steps(c, 100, (1.0, 1.0), lag_deg=(lag + 0.1, -(lag - 0.1)))  # pan lags past it, tilt just inside
    assert abs(c.integral[0] - i0[0]) < 1e-12 and c.integral[1] > i0[1] + 0.5, (i0, c.integral)
    _fixed_err_steps(c, 100, (1.0, 1.0), lag_deg=(-(lag + 0.1), 0.0))       # the sign of the lag does not matter
    i1 = c.integral.copy()
    _fixed_err_steps(c, 50, (1.0, 1.0))                                       # caught up: integrates again
    assert c.integral[0] > i1[0] + 0.5, (i1, c.integral)


def test_feedback_holds_integral_when_spot_missing():
    c = Controller(TrackConfig(mode="ff", feedback=True), _aim(), (0, 0))
    c.integral[:] = (0.5, -0.2)
    c.step(10.0, 0.01, (640, 360), SpotObs(9.0, (600, 300), (640, 360)))   # 1 s old: no update
    assert np.allclose(c.integral, (0.5, -0.2))


def test_p_mode_converges_and_needs_spot():
    aim = _aim()
    c = Controller(TrackConfig(mode="p", kp=8.0), aim, (0, 0))
    ball = R.true_pixel(4.0, -2.0)
    for k in range(300):
        c.step(k * 0.01, 0.01, ball, SpotObs(k * 0.01, R.true_pixel(*c.cmd), ball))
    assert np.allclose(c.cmd, (4.0, -2.0), atol=0.1), c.cmd
    before = c.cmd.copy()
    c.step(5.0, 0.01, (100, 100), None)
    assert np.allclose(c.cmd, before)


# ---- predictor
def _tracker_run(fn, n=120, fps=60.0):
    tr = K.TargetTracker(KALMAN_PX)
    out = []
    for k in range(n):
        t = 1.0 + k / fps
        tr.step(t, fn(t))
        out.append(t)
    return tr, out


def _tiny_model(window=4, hidden=3, bias=(0.1, -0.05)):
    rng = np.random.default_rng(0)
    H, F = hidden, len(PR.FEATURES)
    a = {"w_ih": rng.normal(0, .3, (3 * H, F)), "w_hh": rng.normal(0, .3, (3 * H, H)), "b_ih": np.zeros(3 * H),
         "b_hh": np.zeros(3 * H), "h1_w": np.zeros((5, H + 1)), "h1_b": np.zeros(5), "h2_w": np.zeros((2, 5)),
         "h2_b": np.array(bias), "x_mean": np.zeros(F), "x_std": np.ones(F), "h_mean": np.array(0.0),
         "h_std": np.array(1.0), "y_std": np.array([1.0, 1.0])}
    return PR.GRUModel(a, {"window": window, "h_min_s": 0.0, "h_max_s": 0.5})


def test_gru_numpy_matches_reference_equations():
    m = _tiny_model()
    x = np.random.default_rng(2).normal(0, 1, (4, 6))
    a, H = m.a, m.hidden
    h = np.zeros(H)
    for xt in x:                                   # written out once more, gate by gate
        r = 1 / (1 + np.exp(-(a["w_ih"][:H] @ xt + a["w_hh"][:H] @ h)))
        z = 1 / (1 + np.exp(-(a["w_ih"][H:2*H] @ xt + a["w_hh"][H:2*H] @ h)))
        nn = np.tanh(a["w_ih"][2*H:] @ xt + r * (a["w_hh"][2*H:] @ h))
        h = (1 - z) * nn + z * h
    assert np.allclose(m.encode(x), h)
    assert np.allclose(m.head(h, 0.05), (0.1, -0.05))     # zero head weights -> the bias


def test_model_npz_roundtrip():
    m = _tiny_model()
    with tempfile.TemporaryDirectory() as d:
        p = Path(d) / "m.npz"
        np.savez(p, meta=np.array(json.dumps(m.meta)), **m.a)
        m2 = PR.GRUModel.load(p)
        x = np.ones((4, 6))
        assert np.allclose(m2.head(m2.encode(x), 0.1), m.head(m.encode(x), 0.1))


def test_kf_lag_leads_constant_velocity():
    tr, ts = _tracker_run(lambda t: (300 + 200 * t, 200.0))
    p = PR.Predictor("kf_lag", 0.06)
    p.observe(ts[-1], (300 + 200 * ts[-1], 200.0), 90.0, tr)
    now = ts[-1] + 0.01
    (u, v), info = p.target(now)
    want = 300 + 200 * (now + 0.06)
    assert abs(u - want) < 1.0 and info["src"] == "ca", (u, want)
    pk = PR.Predictor("kf", 0.06)
    pk.observe(ts[-1], None, 90.0, tr)
    assert abs(pk.target(now)[0][0] - (300 + 200 * ts[-1])) < 1.0


def test_learned_adds_residual_and_falls_back():
    tr = K.TargetTracker(KALMAN_PX)
    p = PR.Predictor("learned", 0.05, _tiny_model(bias=(0.1, 0.0)))
    for k in range(10):
        t = 1 + k / 60
        tr.step(t, (400.0, 300.0))
        p.observe(t, (400.0, 300.0), 80.0, tr)
    (u, _), info = p.target(t + 0.01)
    assert info["src"] == "learned" and abs(u - (400 + 0.1 * 80)) < 0.5, (u, info)
    gate = TrackConfig.learned_max_residual_ball                        # the default the Predictor takes
    # just inside the gate -> used (2.0 D was cut by the old 0.5 gate); just past it -> implausible -> CA
    for bias, src, want_u, want_fb in ((gate - 0.5, "learned", 400 + (gate - 0.5) * 80, 0), (gate + 0.5, "ca", 400, 1)):
        pb = PR.Predictor("learned", 0.05, _tiny_model(bias=(bias, 0.0)))
        tr2 = K.TargetTracker(KALMAN_PX)
        for k in range(10):
            t = 1 + k / 60
            tr2.step(t, (400.0, 300.0))
            pb.observe(t, (400.0, 300.0), 80.0, tr2)
        (u2, _), info2 = pb.target(t + 0.01)
        assert info2["src"] == src and abs(u2 - want_u) < 0.5 and pb.fallbacks == want_fb, (bias, u2, info2)


def test_ff_target_goes_stale():
    tr, ts = _tracker_run(lambda t: (300.0, 200.0), n=5)
    p = PR.Predictor("ff", 0.0)
    p.observe(ts[-1], (300.0, 200.0), 80.0, tr)
    assert p.target(ts[-1] + 0.1)[0] == (300.0, 200.0)
    assert p.target(ts[-1] + 1.0)[0] is None


def test_dataset_features_equal_runtime_features():
    """train/dataset.py replay builds the same window as Predictor.observe (one definition of the input)."""
    from train import dataset as DS
    fps, n = 60.0, 80
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "r-cam-orin.csv"
        rows = ["frame_ts,u_px,v_px,detected,diameter_px"]
        for k in range(n):
            t = k / fps
            det = k % 17 != 5
            rows.append(f"{t},{400 + 100 * math.sin(t * 3)},{300 + 50 * math.cos(t * 2)},{int(det)},{90 + 0.1 * k}" if det else f"{t},,,0,")
        path.write_text("\n".join(rows) + "\n")
        run = DS.load_run(path)
        ds_windows = {k: w for k, _, w, _, _ in DS.replay(run, 4) if w is not None}
        m = _tiny_model(window=4)
        tr = K.TargetTracker(KALMAN_PX)
        p = PR.Predictor("learned", 0.0, m)
        for k in range(n):
            z = None if np.isnan(run["u"][k]) else (run["u"][k], run["v"][k])
            tr.step(run["t"][k], z)
            p.observe(run["t"][k], z, None if np.isnan(run["d"][k]) else run["d"][k], tr)
            if k in ds_windows:
                assert np.allclose(np.array(p._rows), ds_windows[k]), k
        data = DS.build([path], window=4, per_frame=2)
        assert data is not None and data["X"].shape[1:] == (4, 6) and np.all(np.isfinite(data["Y"]))


class _PinholeRig:
    """Exact geometry for the parallax tests: a pinhole camera (y up -> v down) and the laser pivot `h` mm
    above it, both at depth 0 on x = 0; the beam follows calib.laser_aim_mm's model at any depth."""
    def __init__(self, h=60.0, yc=140.0, board=400.0, f=1000.0, c=(640.0, 360.0)):
        self.h, self.yc, self.yl, self.board, self.f, self.c = h, yc, yc + h, board, f, c
        self.meta = {"source": "exact pinhole board map (test)"}

    def cam_px(self, x, y, z):
        return self.c[0] + self.f * x / z, self.c[1] - self.f * (y - self.yc) / z

    def beam(self, pan, tilt, z):
        p, t = math.radians(pan), math.radians(tilt)
        return z * math.tan(p), self.yl + z * math.tan(t) / math.cos(p)

    # the exact board-plane aim map (what tools/aim_calib.py fits on the rig)
    def angles(self, u, v):
        x = (u - self.c[0]) * self.board / self.f
        y = self.yc - (v - self.c[1]) * self.board / self.f
        p = math.atan(x / self.board)
        return math.degrees(p), math.degrees(math.atan((y - self.yl) * math.cos(p) / self.board))

    def pixel(self, pan, tilt):
        return self.cam_px(*self.beam(pan, tilt, self.board), self.board)

    def jacobian(self, u, v, eps=1e-3):
        a = lambda du, dv: np.array(self.angles(u + du, v + dv))
        return np.stack([(a(eps, 0) - a(-eps, 0)) / (2 * eps), (a(0, eps) - a(0, -eps)) / (2 * eps)], axis=1)


def test_parallax_drop_from_the_rig_geometry():
    assert abs(AM.parallax_drop_mm(60.0, 300.0, 400.0) - 20.0) < 1e-12           # h (D / Z - 1)
    assert AM.parallax_drop_mm(0.0, 300.0, 400.0) == 0.0
    assert abs(AM.parallax_drop_mm() - AM.LASER_ABOVE_CAMERA_MM * (AM.LASER_TO_BOARD_MM / AM.BALL_TO_LASER_MM - 1)) < 1e-12
    for p, t in ((0.0, 0.0), (20.0, -15.0), (-24.0, 6.0)):                       # the tilt shift moves the board point
        y0 = AM.laser_aim_mm(p, t)[1]
        y1 = AM.laser_aim_mm(p, AM.tilt_for_board_drop(p, t, 20.0))[1]
        assert abs((y0 - y1) - 20.0) < 1e-9, (p, t, y0 - y1)
        assert abs(AM.tilt_for_board_drop(p, AM.tilt_for_board_drop(p, t, 20.0), -20.0) - t) < 1e-9


def test_ball_plane_aim_puts_the_beam_through_the_ball():
    """Sweep the ball plane (z = 300 mm) over the work area: the beam from BallPlaneAim.angles passes through
    the ball the camera sees; the board map alone misses by h / 4 = 15 mm (the positive control)."""
    rig = _PinholeRig(h=60.0)
    z = 300.0
    ba = AM.BallPlaneAim(rig, AM.parallax_drop_mm(rig.h, z, rig.board))
    n = 0
    for x in np.arange(-150.0, 151.0, 25.0):
        for y in np.arange(60.0, 241.0, 20.0):
            u, v = rig.cam_px(x, y, z)
            bx, by = rig.beam(*ba.angles(u, v), z)
            assert math.hypot(bx - x, by - y) < 1e-6, (x, y, bx, by)
            rx, ry = rig.beam(*rig.angles(u, v), z)                        # no correction
            assert abs(math.hypot(rx - x, ry - y) - rig.h / 4) < 1e-6, (x, y, rx, ry)
            assert np.allclose(ba.pixel(*ba.angles(u, v)), (u, v), atol=1e-6)  # where the spot on the ball is seen
            n += 1
    assert n == 13 * 10
    assert ba.meta["parallax"]["drop_mm"] == ba.drop_mm and ba.meta["source"] == rig.meta["source"]


def test_ball_plane_aim_jacobian_matches_finite_differences():
    rig = _PinholeRig(h=60.0)
    ba = AM.BallPlaneAim(rig, 20.0)
    for u, v in ((640.0, 360.0), (200.0, 600.0), (1100.0, 150.0)):
        eps = 1e-3
        a = lambda du, dv: np.array(ba.angles(u + du, v + dv))
        jn = np.stack([(a(eps, 0) - a(-eps, 0)) / (2 * eps), (a(0, eps) - a(0, -eps)) / (2 * eps)], axis=1)
        assert np.allclose(ba.jacobian(u, v), jn, rtol=1e-5, atol=1e-8), (u, v)
    zero = AM.BallPlaneAim(rig, 0.0)                                           # drop 0 = the board map itself
    assert np.allclose(zero.angles(300.0, 200.0), rig.angles(300.0, 200.0))
    assert np.allclose(zero.jacobian(300.0, 200.0), rig.jacobian(300.0, 200.0))


# ---- streaming predictor (stream kind: one GRU step a frame, hidden state carried)
def _tiny_stream(hidden=3, bias=(0.1, -0.05), warmup=5, x_mean=None, x_std=None, seed=0):
    rng = np.random.default_rng(seed)
    H, F = hidden, len(PR.STREAM_FEATURES)
    xm = np.array([0, 0, 0, 0, 0, 0, 1 / 60, 1, 400, 300]) if x_mean is None else np.asarray(x_mean)
    xs = np.array([1, 1, 10, 10, 100, 100, 0.004, 0.5, 1000, 1000]) if x_std is None else np.asarray(x_std)
    a = {"w_ih": rng.normal(0, .3, (3 * H, F)), "w_hh": rng.normal(0, .3, (3 * H, H)), "b_ih": rng.normal(0, .1, 3 * H),
         "b_hh": rng.normal(0, .1, 3 * H), "h1_w": np.zeros((5, H + 1)), "h1_b": np.zeros(5), "h2_w": np.zeros((2, 5)),
         "h2_b": np.array(bias), "x_mean": xm, "x_std": xs, "h_mean": np.array(0.0),
         "h_std": np.array(1.0), "y_std": np.array([1.0, 1.0])}
    return PR.StreamGRUModel(a, {"kind": "stream", "warmup": warmup, "clip_z": 6.0, "h_min_s": 0.0, "h_max_s": 0.5})


def test_stream_step_matches_gate_equations_and_clips():
    m = _tiny_stream(hidden=4)
    rng = np.random.default_rng(3)
    a, H = {k: v.astype(np.float64) for k, v in m.a.items()}, m.hidden
    h = np.zeros(H)
    hm = m.zero()
    for _ in range(20):
        x = rng.normal(0, 2, len(PR.STREAM_FEATURES))
        x[0] = 9.0                                        # beyond clip_z: the step sees 6
        xc = np.clip(x, -6, 6)
        r = 1 / (1 + np.exp(-(a["w_ih"][:H] @ xc + a["b_ih"][:H] + a["w_hh"][:H] @ h + a["b_hh"][:H])))
        z = 1 / (1 + np.exp(-(a["w_ih"][H:2*H] @ xc + a["b_ih"][H:2*H] + a["w_hh"][H:2*H] @ h + a["b_hh"][H:2*H])))
        nn = np.tanh(a["w_ih"][2*H:] @ xc + a["b_ih"][2*H:] + r * (a["w_hh"][2*H:] @ h + a["b_hh"][2*H:]))
        h = (1 - z) * nn + z * h
        hm = m.step(x.astype(np.float32), hm)
        assert hm.dtype == np.float32
        assert np.allclose(hm, h, atol=1e-5), (hm, h)
    x2 = x.copy(); x2[0] = 12.0                           # clipped: the same step
    x3 = x.copy(); x3[1] += 1.0                           # positive control: an unclipped change moves it
    assert np.allclose(m.step(x2.astype(np.float32), hm), m.step(x.astype(np.float32), hm))
    assert not np.allclose(m.step(x3.astype(np.float32), hm), m.step(x.astype(np.float32), hm))
    assert np.allclose(m.head(h.astype(np.float32), 0.05), (0.1, -0.05))   # zero head weights -> the bias


def test_load_model_dispatches_on_kind():
    ms, mw = _tiny_stream(), _tiny_model()
    assert ms.a["h_mean"].ndim == 0 and ms.a["h_std"].ndim == 0
    with tempfile.TemporaryDirectory() as d:
        ps, pw, pbad = Path(d) / "s.npz", Path(d) / "w.npz", Path(d) / "bad.npz"
        np.savez(ps, meta=np.array(json.dumps(ms.meta)), **ms.a)
        np.savez(pw, meta=np.array(json.dumps(mw.meta)), **mw.a)         # no "kind": an old window file
        np.savez(pbad, meta=np.array(json.dumps({**ms.meta, "kind": "lstm"})), **ms.a)
        s2, w2 = PR.load_model(ps), PR.load_model(pw)
        assert s2.kind == "stream" and w2.kind == "window"
        with np.load(ps) as z:                            # 0-d stays 0-d (numpy 2 refuses float() of a (1,) array)
            assert all(s2.a[k].shape == z[k].shape for k in s2.KEYS) and s2.a["h_mean"].ndim == 0
        x = np.ones(len(PR.STREAM_FEATURES), np.float32)
        assert np.array_equal(s2.step(x, s2.zero()), ms.step(x, ms.zero()))
        try:
            PR.load_model(pbad)
            raise AssertionError("an unknown kind loaded")
        except ValueError:
            pass
    try:
        PR.StreamGRUModel({**_tiny_model().a}, ms.meta)                  # 6 window features, not 10
        raise AssertionError("a window-shaped model loaded as a stream model")
    except ValueError:
        pass


def test_stream_predictor_warms_up_resets_and_falls_back():
    m = _tiny_stream(bias=(0.1, 0.0), warmup=5)
    tr = K.TargetTracker(KALMAN_PX)
    p = PR.Predictor("learned", 0.05, m)
    srcs = []
    t = 1.0
    for k in range(8):
        t = 1 + k / 60
        tr.step(t, (400.0, 300.0))
        p.observe(t, (400.0, 300.0), 80.0, tr)
        (u, _), info = p.target(t + 0.01)
        srcs.append(info["src"])
    assert srcs == ["ca"] * 4 + ["learned"] * 4, srcs                 # used from the 5th frame of the track
    assert abs(u - (400 + 0.1 * 80)) < 0.5 and p.fallbacks == 4, (u, p.fallbacks)
    for k in range(30):                                               # 0.5 s without the ball: track dropped
        t += 1 / 60
        tr.step(t, None)
        p.observe(t, None, None, tr)
    assert tr.stats["tracks_lost"] == 1 and p.snap.hidden is None and p._h is None
    t += 1 / 60
    tr.step(t, (500.0, 300.0))
    p.observe(t, (500.0, 300.0), 80.0, tr)
    assert tr.stats["tracks_started"] == 2 and p._sin.n == 1
    first = PR.StreamInput()
    first.reset(None)
    row = first.row(t, tr.posterior()[0], True, 80.0)
    assert np.allclose(p._h, m.step(m.normalise(row), m.zero()))     # restarted from a zero hidden state
    assert p.target(t + 0.01)[1]["src"] == "ca"                       # warming up again
    # every row out of range (u 400 px against mean 0, std 1): stepped with clipped input, never used
    mz = _tiny_stream(x_mean=np.zeros(10), x_std=np.ones(10), warmup=1)
    pz, trz = PR.Predictor("learned", 0.05, mz), K.TargetTracker(KALMAN_PX)
    for k in range(10):
        t = 1 + k / 60
        trz.step(t, (400.0, 300.0))
        pz.observe(t, (400.0, 300.0), 80.0, trz)
        assert pz.target(t + 0.01)[1]["src"] == "ca"
    assert pz.fallbacks == 10 and pz.learned_used == 0 and np.all(np.isfinite(pz._h))


def _synthetic_log(path, n, fn, miss=lambda k: False, d=lambda k: 90.0):
    rows = ["frame_ts,u_px,v_px,detected,diameter_px"]
    for k in range(n):
        t = k / 60.0
        if miss(k):
            rows.append(f"{t},,,0,")
        else:
            u, v = fn(t)
            rows.append(f"{t},{u},{v},1,{d(k)}")
    Path(path).write_text("\n".join(rows) + "\n")


def test_dataset_stream_rows_equal_runtime_rows():
    """train/dataset.py stream_replay builds the rows Predictor.observe steps on, resets included."""
    from train import dataset as DS
    n = 200
    miss = lambda k: k % 17 == 5 or 80 <= k < 110                    # single misses and a 0.5 s loss
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "r-orin.csv"
        _synthetic_log(path, n, lambda t: (400 + 100 * math.sin(t * 3), 300 + 50 * math.cos(t * 2)), miss,
                       lambda k: 90 + 0.1 * k)
        run = DS.load_run(path)
        ds = [(k, row, nn) for k, _, row, _, _, nn in DS.stream_replay(run) if row is not None]
        m = _tiny_stream()
        seen = []
        norm = m.normalise
        m.normalise = lambda row: (seen.append(np.array(row)), norm(row))[1]
        tr = K.TargetTracker(KALMAN_PX)
        p = PR.Predictor("learned", 0.0, m)
        for k in range(n):
            z = None if np.isnan(run["u"][k]) else (run["u"][k], run["v"][k])
            tr.step(run["t"][k], z)
            p.observe(run["t"][k], z, None if np.isnan(run["d"][k]) else run["d"][k], tr)
        assert tr.stats["tracks_started"] == 2, tr.stats                 # the test's premise: one loss
        assert len(seen) == len(ds) and np.allclose(np.array(seen), np.array([r for _, r, _ in ds]))
        hit = PR.STREAM_FEATURES.index("hit")
        assert any(r[hit] == 0 for _, r, _ in ds)                        # premise: missed frames are in it
        starts = [k for k, _, nn in ds if nn == 1]
        assert len(starts) == 2 and starts[1] >= 110, starts
        h = None                                                           # hidden from the dataset rows
        for _, r, nn in ds:
            h = m.step(norm(r), m.zero() if nn == 1 else h)
        assert np.allclose(h, p._h)
        runs = DS.build_streams([path], per_frame=3, seed=1)
        r = runs[0]
        assert r["rows"].shape == (len(ds), 10) and r["Y"].shape == (len(ds), 3, 2) and r["H"].shape == (len(ds), 3)
        lab = ~np.isnan(r["Y"]).any(-1)
        assert 0.5 < lab.mean() < 1.0, lab.mean()                        # labels dropped next to the misses only
        assert np.all(np.isfinite(r["E_hold"][lab]))


def test_evaluate_applies_the_model_positive_control():
    """train/evaluate.py: a stream model with a constant residual b moves its error to |b| D, CA stays."""
    from train import evaluate as EV
    n, D, b = 300, 80.0, 0.25
    m = _tiny_stream(bias=(b, 0.0), warmup=5)
    with tempfile.TemporaryDirectory() as d:
        path = Path(d) / "c-orin.csv"
        _synthetic_log(path, n, lambda t: (200 + 300 * t, 300.0), d=lambda k: D)   # 300 px/s = 150 mm/s
        mp, js = Path(d) / "m.npz", Path(d) / "out.json"
        np.savez(mp, meta=np.array(json.dumps(m.meta)), **m.a)
        assert EV.main(["--logs", str(path), "--model", f"b={mp}", "--h-ms", "60", "--json", str(js)]) == 0
        out = json.loads(js.read_text())
    rows = {r["subset"]: r for r in out["rows"]}
    a = rows["all"]
    assert a["n"] > 280 and a["ca_px"] < 5.0, a
    assert abs(a["b_px"] - b * D) < 2.0, a                            # 20 px: the model was applied
    assert rows["fast"]["n"] > 250 and "play" not in rows, rows       # 150 mm/s counts as fast; no mover log
    t = out["timing"]["b"]
    assert t["kind"] == "stream" and t["fallbacks"] >= 4 and t["observe_ms_p50_p99"][1] > 0, t


if __name__ == "__main__":
    _runner.run(globals())
