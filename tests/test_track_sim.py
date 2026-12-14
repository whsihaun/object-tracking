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


# The servos start at pan = tilt = 0 and slew to the ball at <= LASER_TRACK_MAX_SPEED_DEG_S (20 deg/s then): with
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


def test_free_marks_the_header_target_hand_and_keeps_the_gate():
    rc, out = _run(track_run, ["--run-id", "free", "--fake", "--free", "--seconds", "3", "--out", str(TMP), "--beam", "on",
                               "--mode", "kf_lag", "--feedback"])
    assert rc == 0 and "FREE mode" in out, out
    j = json.loads((TMP / "free-ctrl-orin.json").read_text())
    assert j["settings"]["target"] == "hand" and j["settings"]["safety"] is not None, j["settings"].get("target")
    assert j["summary"]["control_on_ticks"] > 0 and j["summary"]["ch15_at_exit"] == "OFF", j["summary"]
    rc2, out2 = _run(track_run, ["--run-id", "notfree", "--fake", "--seconds", "1", "--out", str(TMP), "--mode", "kf_lag"])
    assert rc2 == 0 and "FREE" not in out2, out2                       # positive control: the default is the mover
    assert json.loads((TMP / "notfree-ctrl-orin.json").read_text())["settings"]["target"] == "mover"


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


def _rows(run_id, kind="ctrl"):
    import csv
    with open(TMP / f"{run_id}-{kind}-orin.csv") as f:
        return list(csv.DictReader(f))


def _true(x):
    return x in ("1", "True")


def _check_gate_rows(rows):
    """Every ctrl-log row: angles inside hw/limits.py, ch15 read back = the gate's decision, and OFF with the
    reason outside_work_area whenever calib.laser_aim_mm of the command is outside LASER_WORK_AREA_MM.
    Returns (rows clipped, rows with the aim outside the work area, rows ON)."""
    from hw import limits as L
    from src import safety as S
    clipped = outside = on = 0
    for r in rows:
        p, t = float(r["pan_deg"]), float(r["tilt_deg"])
        assert L.LASER_PAN_DEG[0] - 1e-6 <= p <= L.LASER_PAN_DEG[1] + 1e-6, r
        assert L.LASER_TILT_DEG[0] - 1e-6 <= t <= L.LASER_TILT_DEG[1] + 1e-6, r
        assert _true(r["ch15_on"]) == _true(r["decision_on"]), r
        clipped += _true(r["clipped"])
        on += _true(r["decision_on"])
        # the log rounds the aim point to 0.1 mm: a row is judged only if every point within the rounding
        # (+/- 0.06 mm) is outside (2026-12-12: logged y 250.0 was 249.973, inside, gate ON correctly)
        x, y = float(r["aim_x_mm"]), float(r["aim_y_mm"])
        near = [(x + dx, y + dy) for dx in (-0.06, 0.0, 0.06) for dy in (-0.06, 0.0, 0.06)]
        if not any(S._inside_polygon(q, L.LASER_WORK_AREA_MM) for q in near):
            outside += 1
            assert not _true(r["decision_on"]) and "outside_work_area" in r["reasons"], r
    return clipped, outside, on


def test_angle_limits_hold_and_ch15_never_outside():
    """The ball runs along the top of the image (edge path): the tracker asks for tilt beyond LASER_TILT_DEG.
    Premise: commands were clipped and the gate was ON in the same run. Since 2026-12-13 the servo stage also
    cuts commands into the work area, so the aim never leaves it here (outside == 0; before, the clipped edge
    aimed outside and the gate switched OFF there). The gate's own OFF outside the work area is tested with
    that cut switched off (test_gate_off_when_the_aim_leaves_the_work_area)."""
    rc, out, s = _sim("lim", "--mode", "kf_lag", "--sim-ball-path", "edge", seconds="6")
    assert rc == 0, out
    clipped, outside, on = _check_gate_rows(_rows("lim"))
    assert s["servo_clipped_ticks"] > 50 and clipped > 50 and outside == 0 and on > 10, (s["servo_clipped_ticks"], clipped, outside, on)


def test_feedback_integral_held_while_clipped():
    """Edge path with spot feedback: tilt is clipped at its upper limit nearly all run and the spot sits below
    the ball, so the tilt spot error stays one-signed. The tilt integral must stay where it was before the
    clipping (0) instead of winding up to i_max (before the fix it reached +4.0 deg within 0.4 s: --fake run
    2026-12-12, log file time 21:49). Premise: clipped ticks, fresh tilt errors > 1 deg, and the pan integral
    moving in the same run (the feedback ran)."""
    rc, out, s = _sim("iwu", "--mode", "kf_lag", "--feedback", "--sim-ball-path", "edge", seconds="6")
    assert rc == 0, out
    rows = _rows("iwu")
    clipped = sum(_true(r["clipped"]) for r in rows)
    e_tilt_big = sum(float(r["fb_e_tilt"]) > 1.0 for r in rows if r["fb_e_tilt"])
    i_pan = max(abs(float(r["i_pan"])) for r in rows)
    i_tilt = max(abs(float(r["i_tilt"])) for r in rows)
    assert clipped > 500 and e_tilt_big > 50 and i_pan > 0.1, (clipped, e_tilt_big, i_pan)
    assert i_tilt < 0.05, i_tilt


class _Schedule:
    """Policy: hold each (pan, tilt) target from its start time [s after the first tick]."""
    phase = "schedule"

    def __init__(self, steps):
        self.steps, self.t0 = steps, None

    def desired(self, now, dt, runner):
        self.t0 = now if self.t0 is None else self.t0
        tgt = self.steps[0][1]
        for t, a in self.steps:
            if now - self.t0 >= t:
                tgt = a
        return tgt

    def info(self):
        return {}

    def done(self, now):
        return False


def test_gate_off_when_the_aim_leaves_the_work_area():
    """Commands inside the angle box but with the aim point below the work area (pan 23, tilt -19.8:
    calib.laser_aim_mm y ~ 44 mm < 50): ch15 must go OFF there for that reason, after being ON at (0, 0).
    The gate is the second layer: the servo stage's work-area cut (2026-12-13) is switched off here so the
    command reaches it."""
    _direct("wa", lambda cfg, pred, aim, rig: _Schedule([(0.0, (0.0, 0.0)), (2.0, (23.0, -19.8))]), seconds=6,
            args=("--mode", "kf_lag"), work_area_cut=False)
    rows = _rows("wa")
    clipped, outside, on = _check_gate_rows(rows)
    last = rows[-1]
    assert on > 20 and outside > 50 and clipped == 0, (on, outside, clipped)
    assert abs(float(last["pan_deg"]) - 23.0) < 1e-6 and abs(float(last["tilt_deg"]) + 19.8) < 1e-6, last


def test_p_mode_keeps_the_laser_on_at_the_work_area_edge():
    """Scout run 2026-12-13 00:55: P centering froze with the laser OFF once a clipped command aimed outside the
    work area (no spot, so no correction, for the remaining 79 s). Edge path, mode p: with the servo stage's
    work-area cut the laser stays ON; with the cut switched off (the old stage, positive control) the gate holds
    it OFF most of the run (--fake runs 2026-12-13, clock read 02:16: ON 794 / 801 vs 81 / 800 ticks)."""
    args = ("--mode", "p", "--sim-ball-path", "edge")
    new, _, _ = _direct("pdl-new", _track_policy, seconds=8, args=args)
    old, _, _ = _direct("pdl-old", _track_policy, seconds=8, args=args, work_area_cut=False)
    assert new["control_on_ticks"] > 0.9 * new["control_ticks"], new
    assert old["control_on_ticks"] < 0.3 * old["control_ticks"], old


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


def _direct(run_id, make_policy, *, seconds, spot_lag_s=0.0, servo_dead_s=None, args=(), work_area_cut=True,
            rig_hook=None):
    """A --fake run through RU.Runner with the test's own policy / settings (what track_run.main wires up).
    work_area_cut=False: the servo stage clips to the angle box only (to test the gate's own work-area OFF).
    rig_hook(rig): called on the built rig before the run (to wrap its parts).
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
        if rig_hook is not None:
            rig_hook(rig)
        cmdr = ServoCommander(rig.servos, calib, rig.start_deg, cfg.max_speed_deg_s, cfg.max_acc_deg_s2, cfg.servo_write_hz)
        if not work_area_cut:
            cmdr.work_area = None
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


def test_gate_closed_between_decision_and_read_back_is_not_a_disagreement():
    """The run end (main thread) closes the gate after a control tick decided ON and before its ch15 read-back
    (rig run 2026-12-13 0331 abl3-learned-s1: 1 disagreement at the last tick, so track_run printed FAIL).
    That tick is counted apart (closed_mid_tick), as in tools/laser_gate_run.py; a real disagreement still counts.
    Positive control: before the fix the same race gave readback_disagreements == 1."""
    import time
    plan = {"at": None}

    def hook(rig):
        orig = rig.gate.update                         # called once per control tick, by the runner only

        def update(state):
            d = orig(state)
            if plan["at"] is None:
                plan["at"] = time.monotonic() + 2.0
            if d.on and time.monotonic() > plan["at"] and rig.gate.closed is None:
                rig.gate.close("test: run end")         # after this tick decided ON, before its read-back
            return d
        rig.gate.update = update
    keys = ("control_ticks", "control_on_ticks", "readback_disagreements", "closed_mid_tick")
    res, _, _ = _direct("midclose", _track_policy, seconds=3, args=("--mode", "kf_lag"), rig_hook=hook)
    print("closed mid-tick ", {k: res.get(k) for k in keys})
    assert res["control_ticks"] > 0 and res["control_on_ticks"] > 0, res       # the laser was ON before the close
    assert res["closed_mid_tick"] == 1 and res["readback_disagreements"] == 0, res

    # control: ch15 switched OFF behind the open gate's back is still a disagreement, not a run-end close
    plan2 = {"at": None, "done": False}

    def hook_behind(rig):
        orig = rig.gate.update

        def update(state):
            d = orig(state)
            if plan2["at"] is None:
                plan2["at"] = time.monotonic() + 2.0
            if d.on and time.monotonic() > plan2["at"] and not plan2["done"]:
                plan2["done"] = True
                rig.switch._off()                       # not through the gate: gate.closed stays None
            return d
        rig.gate.update = update
    bad, _, _ = _direct("behind", _track_policy, seconds=3, args=("--mode", "kf_lag"), rig_hook=hook_behind)
    print("OFF behind gate ", {k: bad.get(k) for k in keys})
    assert plan2["done"] and bad["readback_disagreements"] >= 1 and bad["closed_mid_tick"] == 0, bad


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
    cam = {"width": 1280, "height": 720, "sensor_mode": None, "flip": None}     # a --fake run's camera mode
    real = TMP / "aim_map_real.json"
    CAL.AimMap.fit(uv, ang, {"fake": False, "laser_calib": calib, "camera": cam}).save(real)
    rc, out, = _run(track_run, ["--run-id", "refused", "--fake", "--seconds", "2", "--out", str(TMP), "--aim-map", str(real)])
    assert rc == 1 and "aim map refused" in out and not (TMP / "refused-ctrl-orin.csv").exists(), out
    sim = TMP / "aim_map_sim.json"                 # the same map marked as made on the simulated rig: used
    CAL.AimMap.fit(uv, ang, {"fake": True, "laser_calib": calib, "camera": cam}).save(sim)
    rc, out, s = _sim("accepted", "--mode", "ff", "--aim-map", str(sim), seconds="2")
    assert rc == 0 and s["frames"] > 50, out



def _free_port():
    import socket
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def test_preview_streams_the_run_and_is_off_by_default():
    """--preview PORT: an MJPEG stream on 127.0.0.1 while the run goes; its settings in the log header and
    what it did in the summary. Without it nothing listens (positive control of the client below)."""
    import threading
    import time
    import urllib.request
    port = _free_port()
    got = {"jpegs": 0, "html": None}

    def client():
        deadline = time.monotonic() + 8
        while time.monotonic() < deadline and got["jpegs"] < 5:
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/", timeout=2) as r:
                    got["html"] = r.read()
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/stream", timeout=2) as r:
                    buf = b""
                    while time.monotonic() < deadline and got["jpegs"] < 5:
                        chunk = r.read(32768)
                        if not chunk:
                            break
                        buf += chunk
                        got["jpegs"] = buf.count(b"Content-Type: image/jpeg")
            except OSError:
                time.sleep(0.1)

    th = threading.Thread(target=client, daemon=True)
    th.start()
    rc, out, s = _sim("preview", "--mode", "ff", "--preview", str(port), seconds="3")
    th.join(10)
    assert rc == 0 and f"http://localhost:{port}" in out, out
    assert got["jpegs"] >= 5 and b"/stream" in got["html"], got
    pv = s["preview"]
    assert pv["port"] == port and pv["bind"] == "127.0.0.1" and pv["gain"] == 1.0 and pv["encoded"] >= 5, pv
    assert pv["clients"] >= 1 and pv["offered"] >= pv["encoded"], pv
    head = json.loads((TMP / "preview-cam-orin.json").read_text())
    assert head["settings"]["preview"]["port"] == port, head["settings"]["preview"]
    rc, out, s = _sim("nopreview", "--mode", "ff", seconds="1")
    assert rc == 0 and s.get("preview") is None and json.loads(
        (TMP / "nopreview-cam-orin.json").read_text())["settings"]["preview"] is None
    try:
        urllib.request.urlopen(f"http://127.0.0.1:{port}/", timeout=1)
        raise AssertionError("something answers on the preview port after the run")
    except OSError:
        pass


if __name__ == "__main__":
    _runner.run(globals())
