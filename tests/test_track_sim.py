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
    assert kl["sim_truth_err_rms_px"] < 0.7 * ff["sim_truth_err_rms_px"], (ff["sim_truth_err_rms_px"], kl["sim_truth_err_rms_px"])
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
    assert rc == 0 and s["sim_truth_err_rms_px"] < 25, (out, s.get("sim_truth_err_rms_px"))


if __name__ == "__main__":
    _runner.run(globals())
