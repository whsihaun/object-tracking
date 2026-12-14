#!/usr/bin/env python3
"""Tests of tools/latency_run.py (command -> laser spot delay). Nothing on the rig.

    .venv/bin/python tests/test_latency_run.py        (~35 s: two closed-loop --fake runs)

Positive controls (AGENTS.md 4-4, 4-6, 5-4): synthetic logs with a known pure delay must give it back, and
the --fake rig with its servo dead time raised by 60 ms must show L50 about 60 ms larger.
"""
from __future__ import annotations

import csv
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

import latency_run as LR                          # noqa: E402
import _runner                                    # noqa: E402
from src.track.servo_cmd import ramp_axis         # noqa: E402

TMP = Path(tempfile.mkdtemp(prefix="latency-"))
HOLD, N, SETTLE, FPS = 0.61, 10, 1.0, 60.0     # 0.61 s = 36.6 frames: the frame phase moves step to step


def synth_logs(tag, delay_s, drop_spots_in=None, frame_phase=0.0037):
    """ctrl / cam CSVs of a step schedule: ramped command written every 20 ms (1500 us + 10 us/deg), the spot
    at a linear pixel map of the written angles delay_s earlier, frames at FPS. drop_spots_in: a step name
    whose frames show no spot."""
    pol = LR.StepPolicy((5.0, -12.0), 4.0, HOLD, N, SETTLE)
    pos, vel = [0.0 + 3.0, -12.0 - 2.0], [0.0, 0.0]          # start off the first point (it slews there)
    ctrl, writes, t, last_w = [], [], 0.0, None
    while not pol.done(t) or t == 0.0:
        tgt = pol.desired(t, 0.01, None)
        for i in range(2):
            pos[i], vel[i] = ramp_axis(pos[i], vel[i], tgt[i], 0.01, 45.0, 800.0)
        wrote = last_w is None or t - last_w >= 0.02 - 1e-9
        if wrote:
            last_w = t
            writes.append((t, pos[0], pos[1]))
        ctrl.append({"t": round(t, 6), "phase": pol.phase, "wrote": wrote,
                     "cmd_pan_us": round(1500 + 10 * writes[-1][1], 3), "cmd_tilt_us": round(1500 + 10 * writes[-1][2], 3)})
        t += 0.01
    cam, k = [], 0
    while True:
        ft = frame_phase + k / FPS
        if ft > t:
            break
        src = [w for w in writes if w[0] <= ft - delay_s]
        phase = next((r["phase"] for r in reversed(ctrl) if r["t"] <= ft), ctrl[0]["phase"])
        if src and phase != drop_spots_in:
            p, q = src[-1][1], src[-1][2]
            cam.append({"frame_ts": round(ft, 6), "spot_u": 640 + 24 * p, "spot_v": 360 - 24 * q, "spot_detected": True})
        else:
            cam.append({"frame_ts": round(ft, 6), "spot_u": "", "spot_v": "", "spot_detected": False})
        k += 1
    paths = []
    for name, rows in (("ctrl", ctrl), ("cam", cam)):
        path = TMP / f"{tag}-{name}.csv"
        with open(path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        paths.append(path)
    return paths


def test_synthetic_known_delay_comes_back():
    got = {}
    for d_ms in (0.0, 50.0, 120.0):
        c, m = synth_logs(f"d{d_ms:g}", d_ms / 1000)
        res = LR.analyze(c, m, HOLD, FPS)
        assert res["pan"]["n"] == N and res["tilt"]["n"] == N and not res["skipped"], (d_ms, res["skipped"])
        for q in ("L10_ms", "L50_ms", "L90_ms"):
            mean = res["all"][q]["mean"]
            assert abs(mean - d_ms) <= 4.2, (d_ms, q, mean)          # frame sampling: within a quarter frame on average
        got[d_ms] = res["all"]["L50_ms"]["mean"]
    # different delays give different results (AGENTS.md 4-6): the settings really reach the result
    assert got[120.0] - got[50.0] > 60 and got[50.0] - got[0.0] > 40, got
    print(f"    synthetic L50: {got}")


def test_steps_without_spots_are_skipped_with_a_reason():
    c, m = synth_logs("drop", 0.05, drop_spots_in="pan03")
    res = LR.analyze(c, m, HOLD, FPS)
    assert res["pan"]["n"] == N - 2 and res["tilt"]["n"] == N, (res["pan"]["n"], res["skipped"])   # pan03 and pan04 (its "before")
    assert {s["step"] for s in res["skipped"]} == {"pan03", "pan04"}, res["skipped"]
    assert all("spot" in s["why"] for s in res["skipped"]), res["skipped"]
    lines, ok = LR.report(res, N)
    assert ok and any("skipped pan03" in ln for ln in lines)


def _fake(run_id, dead_ms):
    buf = io.StringIO()
    with redirect_stdout(buf):
        rc = LR.main(["--run-id", run_id, "--fake", "--beam", "on", "--out", str(TMP), "--n-steps", "6",
                      "--hold-s", "0.5", "--sim-servo-dead-ms", str(dead_ms)])
    res = json.loads((TMP / f"{run_id}-latency.json").read_text())
    head = json.loads((TMP / f"{run_id}-ctrl-orin.json").read_text())
    return rc, buf.getvalue(), res, head


def test_fake_rig_dead_time_shows_up():
    rc1, out1, r1, h1 = _fake("sim40", 40)
    rc2, out2, r2, h2 = _fake("sim100", 100)
    # preconditions: both runs finished, the laser was ON, steps were measured, ch15 OFF at the end
    for rc, out, r, h in ((rc1, out1, r1, h1), (rc2, out2, r2, h2)):
        assert rc == 0 and "PASS" in out, out[-600:]
        s = h["summary"]
        assert s["control_on_ticks"] > 0 and s["spots"] > 0 and s["ch15_at_exit"] == "OFF", s
        assert r["pan"]["n"] >= 5 and r["tilt"]["n"] >= 5, (r["pan"]["n"], r["tilt"]["n"])
    assert h1["settings"]["sim_servo_dead_ms"] == 40 and h2["settings"]["sim_servo_dead_ms"] == 100
    a, b = r1["all"]["L50_ms"]["mean"], r2["all"]["L50_ms"]["mean"]
    assert 40 < a < 120, a                                     # dead 40 ms + lag 30 ms + 60 Hz sampling
    assert 45 <= b - a <= 75, (a, b)                           # the 60 ms more dead time is found
    print(f"    --fake L50: dead 40 ms -> {a:.1f} ms, dead 100 ms -> {b:.1f} ms (difference {b - a:.1f}, expected 60)")
    # the logs alone give the same numbers (--analyze)
    buf = io.StringIO()
    with redirect_stdout(buf):
        assert LR.main(["--analyze", "sim40", "--out", str(TMP)]) == 0
    assert f"latency_ms (L50, all steps): {a:.1f}" in buf.getvalue(), buf.getvalue()


def test_refusals():
    for argv in (["--run-id", "x", "--fake"],                                        # --beam off
                 ["--run-id", "x", "--fake", "--beam", "on", "--center", "-23", "-12"],   # past the pan limit
                 ["--run-id", "x", "--fake", "--beam", "on", "--center", "5", "5"],       # tilt 7 is not 1 deg inside
                 ["--run-id", "x", "--beam", "on", "--exposure-us", "2000", "--gain", "8", "--sim-servo-dead-ms", "40"],
                 ["--fake", "--beam", "on"]):                                          # no --run-id
        err = io.StringIO()
        try:
            from contextlib import redirect_stderr
            with redirect_stderr(err):
                LR.parse_args(argv)
        except SystemExit as e:
            assert e.code == 2, argv
        else:
            raise AssertionError(f"accepted {argv}")
    a = LR.parse_args(["--run-id", "x", "--fake", "--beam", "on"])           # control: the defaults are accepted
    assert a.seconds >= 2 * a.n_steps * a.hold_s + 2 * a.settle_s
    # the work-area check is live: inside the angle limits the work area is wider, so narrow it for a moment
    from hw import limits as L
    saved = L.LASER_WORK_AREA_MM
    try:
        L.LASER_WORK_AREA_MM = ((-200.0, 150.0), (200.0, 150.0), (200.0, 250.0), (-200.0, 250.0))
        err = io.StringIO()
        try:
            from contextlib import redirect_stderr
            with redirect_stderr(err):
                LR.parse_args(["--run-id", "x", "--fake", "--beam", "on"])
        except SystemExit:
            assert "outside the work area" in err.getvalue(), err.getvalue()
        else:
            raise AssertionError("a step point outside a narrowed work area was accepted")
    finally:
        L.LASER_WORK_AREA_MM = saved


if __name__ == "__main__":
    _runner.run(globals())
