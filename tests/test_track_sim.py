#!/usr/bin/env python3
"""Closed-loop simulation tests of tools/track_run.py and tools/aim_calib.py (--fake: FakeBus chip, fake arm,
a camera that draws the spot where the simulated servos point while ch15 is ON). Nothing on the rig.

    .venv/bin/python tests/test_track_sim.py        (~40 s, 1280x720 frames on the CPU)
"""
from __future__ import annotations

import io
import json
import sys
import tempfile
from contextlib import redirect_stdout
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "tests"))

import aim_calib                                  # noqa: E402
import track_run                                  # noqa: E402
import _runner                                    # noqa: E402

TMP = Path(tempfile.mkdtemp(prefix="track-sim-"))


def _run(mod, args):
    buf = io.StringIO()
    with redirect_stdout(buf):
        rc = mod.main(args)
    out = buf.getvalue()
    return rc, out


def _summary(run_id, kind="ctrl"):
    return json.loads((TMP / f"{run_id}-{kind}-orin.json").read_text())["summary"]


def _sim(run_id, *extra, seconds="6"):
    rc, out = _run(track_run, ["--run-id", run_id, "--fake", "--seconds", seconds, "--out", str(TMP), "--beam", "on", *extra])
    return rc, out, _summary(run_id)


# The servos start at pan = tilt = 0 and slew to the ball at <= LASER_TRACK_MAX_SPEED_DEG_S (20 deg/s): with
# the laser already ON that start dominates a whole-run RMS (--fake runs 2026-12-12, clock read 17:10: 0-0.5 s ~90 px, after 1.5 s
# 7.5 px kf_lag + feedback). The tracking comparisons below use the frames after SETTLE_S only.
SETTLE_S = 1.5


def _err_rms_after(run_id, t_from=SETTLE_S):
    """RMS of the logged spot-ball error [px] over the cam-log frames with frame_ts >= t_from, and their count."""
    import csv
    import math
    with open(TMP / f"{run_id}-cam-orin.csv") as f:
        e = [float(r["err_px"]) for r in csv.DictReader(f) if r["err_px"] and float(r["frame_ts"]) >= t_from]
    return (math.sqrt(sum(x * x for x in e) / len(e)) if e else None), len(e)


def test_beam_off_moves_servos_keeps_ch15_off():
    rc, out, s = _sim("off", "--mode", "kf_lag", "--beam", "off", seconds="3")
    assert rc == 0, out
    assert s["control_on_ticks"] == 0 and s["off_events"] is not None and s["servo_writes"] > 50, s
    assert s["ch15_at_exit"] == "OFF" and s["servo_at_exit"] == {"0": "OFF", "1": "OFF"}, s


def test_kf_lag_with_feedback_beats_plain_ff():
    rc1, out1, ff = _sim("ff", "--mode", "ff", "--latency-ms", "0")
    rc2, out2, kl = _sim("kfl", "--mode", "kf_lag", "--feedback", "--latency-ms", "70")
    assert rc1 == 0 and rc2 == 0, (out1, out2)
    assert ff["sim_truth_pairs"] > 100 and kl["sim_truth_pairs"] > 100, (ff, kl)
    (e_ff, n_ff), (e_kl, n_kl) = _err_rms_after("ff"), _err_rms_after("kfl")
    assert n_ff > 200 and n_kl > 200, (n_ff, n_kl)
    assert e_kl < 0.7 * e_ff, (e_ff, e_kl)
    assert kl["readback_disagreements"] == 0 and kl["control_on_ticks"] > 0


def test_angle_limits_hold_and_ch15_never_outside():
    import csv
    from hw import limits as L
    _sim("lim", "--mode", "kf_lag", "--sim-ball-path", "jerky", seconds="4")
    with open(TMP / "lim-ctrl-orin.csv") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        p, t = float(r["pan_deg"]), float(r["tilt_deg"])
        assert L.LASER_PAN_DEG[0] - 1e-6 <= p <= L.LASER_PAN_DEG[1] + 1e-6 and L.LASER_TILT_DEG[0] - 1e-6 <= t <= L.LASER_TILT_DEG[1] + 1e-6
        assert (r["ch15_on"] in ("1", "True")) == (r["decision_on"] in ("1", "True"))


def test_aim_calib_fake_then_track_with_that_map():
    m = TMP / "aim_map.json"
    rc, out = _run(aim_calib, ["--run-id", "cal", "--fake", "--beam", "on", "--out", str(TMP), "--out-map", str(m),
                               "--pan", "-12", "12", "--tilt", "-8", "4", "--settle-s", "0.2", "--hold-s", "0.25", "--seconds", "60"])
    assert rc == 0 and m.exists(), out
    meta = json.loads(m.read_text())["meta"]
    assert meta["fit_n"] >= 9 and meta["fit_rms_px"] < 2.0 and meta.get("check_rms_px", 0) < 3.0, meta
    rc, out, s = _sim("withmap", "--mode", "kf_lag", "--feedback", "--latency-ms", "70", "--aim-map", str(m))
    e, n = _err_rms_after("withmap")
    assert rc == 0 and n > 200 and e < 25, (out, e, n)


def _direct(run_id, make_policy, *, seconds, spot_lag_s=0.0, servo_dead_s=None, args=()):
    """A --fake run through RU.Runner with the test's own policy / settings (what track_run.main wires up).
    Returns (runner summary, sim truth, rig close result)."""
    from src import safety as S
    from src.logger import RunLogger
    from src.sensing import calib as CAL
    from src.track import build as B
    from src.track import runner as RU
    from src.track.config import TrackConfig
    from src.track.predictor import Predictor
    from src.track.rig import ServoSim
    from src.track.servo_cmd import ServoCommander
    a = track_run.parse_args(["--run-id", run_id, "--fake", "--beam", "on", "--seconds", str(seconds), "--out", str(TMP), *args])
    calib = CAL.load_laser_calib()
    aim = track_run.load_aim_map(a, calib)
    cfg = TrackConfig(mode=a.mode, feedback=a.feedback, latency_ms=a.latency_ms)
    rig = B.Rig(a, calib)
    logs = []
    try:
        if servo_dead_s is not None:
            rig.backend.servo = ServoSim(dead_s=servo_dead_s)
        cmdr = ServoCommander(rig.servos, calib, rig.start_deg, cfg.max_speed_deg_s, cfg.max_acc_deg_s2, cfg.servo_write_hz)
        pred = Predictor(cfg.mode, cfg.latency_ms / 1e3)
        policy = make_policy(cfg, pred, aim, rig)
        with S.LaserGuard(rig.gate):
            logs = [RunLogger(f"{run_id}-cam", out_dir=TMP, extra_fields=RU.CAM_FIELDS),
                    RunLogger(f"{run_id}-ctrl", out_dir=TMP, extra_fields=RU.CTRL_FIELDS)]
            runner = RU.Runner(cam=rig.cam, det_cfg=B.det_config(a), gate=rig.gate, switch=rig.switch, arm=rig.arm,
                               commander=cmdr, policy=policy, predictor=pred, cam_log=logs[0], ctrl_log=logs[1],
                               beam=True, aim_map=aim, spot_lag_s=spot_lag_s, on_change=lambda m: None)
            res = runner.run(seconds)
    finally:
        closed = rig.close(False)
        truth = rig.sim_truth()
        for lg in logs:
            lg.close()
    return res, truth, closed


def _track_policy(cfg, pred, aim, rig):
    from src.track.controller import Controller
    return track_run.TrackPolicy(cfg, pred, Controller(cfg, aim, rig.start_deg))


def test_spot_roi_follows_the_delayed_command():
    """Slow simulated servo (dead time 0.5 s): the spot trails the current command by several degrees.
    Positive control: the plain ROI around the current command (spot_lag_s = 0, the old search) loses the
    spot in many laser-on frames; the ROI that also covers the command of L earlier keeps it, and the logged
    error then matches the simulator's truth. No feedback, so the spot search does not change the motion."""
    args = ("--mode", "kf_lag", "--latency-ms", "530")
    plain, t_plain, _ = _direct("roi-plain", _track_policy, seconds=6, spot_lag_s=0.0, servo_dead_s=0.5, args=args)
    lag, t_lag, _ = _direct("roi-lag", _track_policy, seconds=6, spot_lag_s=0.53, servo_dead_s=0.5, args=args)
    print("plain", {k: plain[k] for k in ("spot_missed_on_ball", "laser_on_ball_frames", "err_rms_px")}, t_plain)
    print("lag  ", {k: lag[k] for k in ("spot_missed_on_ball", "laser_on_ball_frames", "err_rms_px")}, t_lag)
    assert plain["laser_on_ball_frames"] > 200 and lag["laser_on_ball_frames"] > 200, (plain, lag)
    assert plain["spot_missed_on_ball"] > 0.2 * plain["laser_on_ball_frames"], plain
    assert lag["spot_missed_on_ball"] <= 0.02 * lag["laser_on_ball_frames"], lag
    assert abs(lag["err_rms_px"] - t_lag["sim_truth_err_rms_px"]) <= 0.1 * t_lag["sim_truth_err_rms_px"], (lag, t_lag)


def test_aim_calib_fake_never_writes_the_rig_map():
    try:
        aim_calib.parse_args(["--run-id", "x", "--fake", "--beam", "on"])        # --out-map default = hw/aim_map.json
        raise AssertionError("--fake with the default --out-map accepted")
    except SystemExit as e:
        assert e.code == 2


def test_aim_calib_unfinished_saves_no_map():
    m = TMP / "aim_map_unfinished.json"
    rc, out = _run(aim_calib, ["--run-id", "calshort", "--fake", "--beam", "on", "--out", str(TMP), "--out-map", str(m),
                               "--pan", "-12", "12", "--tilt", "-8", "4", "--settle-s", "0.2", "--hold-s", "0.25",
                               "--seconds", "20"])         # ~1.4 s a point (sim): ~14 of 29 points
    s = _summary("calshort")
    assert rc == 1 and not m.exists() and s["stop"] == "time", (rc, out)
    assert isinstance(s["aim_map"], dict) and s["aim_map"]["fit_n"] >= 9, s["aim_map"]      # premise: it did fit
    assert isinstance(s["aim_map"], dict) and s["aim_map"]["path"] is None and "not_saved" in s["aim_map"], s["aim_map"]


def test_track_run_refuses_a_map_of_the_other_rig():
    from src.sensing import calib as CAL
    from src.track import rig as R
    uv, ang = R.fake_aim_samples()
    calib = CAL.load_laser_calib()
    cam = {"width": 1280, "height": 720, "sensor_mode": None}
    real = TMP / "aim_map_real.json"
    CAL.AimMap.fit(uv, ang, {"fake": False, "laser_calib": calib, "camera": cam}).save(real)
    rc, out, = _run(track_run, ["--run-id", "refused", "--fake", "--seconds", "2", "--out", str(TMP), "--aim-map", str(real)])
    assert rc == 1 and "aim map refused" in out and not (TMP / "refused-ctrl-orin.csv").exists(), out
    sim = TMP / "aim_map_sim.json"                 # the same map marked as made on the simulated rig: used
    CAL.AimMap.fit(uv, ang, {"fake": True, "laser_calib": calib, "camera": cam}).save(sim)
    rc, out, s = _sim("accepted", "--mode", "ff", "--aim-map", str(sim), seconds="2")
    assert rc == 0 and s["frames"] > 50, out


if __name__ == "__main__":
    _runner.run(globals())
