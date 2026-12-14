#!/usr/bin/env python3
"""demo.sh / free.sh (project root): with DRY=1 they only print their commands; every printed command must
parse with the real argument parsers (track_with_mover's own options and track_run's), unknown names and bad
run lengths are refused before anything starts. Nothing touches the rig here."""

from __future__ import annotations

import os
import shlex
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "tests"))

import _runner                                     # noqa: E402
import track_run                                   # noqa: E402


def _sh(script, *args, **env):
    e = {**os.environ, "DRY": "1", **env}
    return subprocess.run(["bash", str(ROOT / script), *args], cwd=ROOT, env=e, capture_output=True, text=True, timeout=30)


def _track_args(line):
    w = shlex.split(line)
    return w[w.index("--") + 1:] if "--" in w else w[w.index("tools/track_run.py") + 1:]


def test_demo_runs_new77_once_by_default():
    r = _sh("demo.sh")
    lines = [l for l in r.stdout.splitlines() if "track_with_mover.py" in l]
    assert r.returncode == 0 and len(lines) == 1 and r.stdout.strip().endswith("result: OK (1 run(s), dry)"), r.stdout
    a = track_run.parse_args(_track_args(lines[0]))
    assert a.run_id.endswith("-demo-new77-s201") and (a.mode, a.model, a.gru_backend, a.latency_ms, a.feedback, a.beam) == \
        ("learned", "models/pred_rs_h512.npz", "trt", 77.0, True, "on")


def test_demo_prints_the_rs2_loop_and_every_command_parses():
    r = _sh("demo.sh", "p", "kf_lag", "old", "new60", "new77")
    lines = [l for l in r.stdout.splitlines() if "track_with_mover.py" in l]
    assert r.returncode == 0 and len(lines) == 5 and r.stdout.strip().endswith("result: OK (5 run(s), dry)"), r.stdout
    rep = [l for l in r.stdout.splitlines() if "tools/run_report.py" in l]           # the report of the same runs
    assert len(rep) == 1 and shlex.split(rep[0])[2:] == [shlex.split(l)[shlex.split(l).index("--run-id") + 1] for l in lines], rep
    for c, line in zip(("p", "kf_lag", "old", "new60", "new77"), lines):
        w = shlex.split(line)
        assert w[w.index("--seed") + 1] == "201" and w[w.index("--mover-delay") + 1] == "10", line
        a = track_run.parse_args(_track_args(line))
        assert a.run_id.endswith(f"-demo-{c}-s201") and a.beam == "on" and a.seconds == 150 and not a.free, line
    a77 = track_run.parse_args(_track_args(lines[4]))
    assert (a77.mode, a77.model, a77.gru_backend, a77.latency_ms, a77.feedback) == \
        ("learned", "models/pred_rs_h512.npz", "trt", 77.0, True)


def test_demo_refuses_an_unknown_condition_before_starting():
    r = _sh("demo.sh", "new77", "bogus")
    assert r.returncode == 2 and "track_with_mover" not in r.stdout, r.stdout
    r2 = _sh("demo.sh", "old", SEED="202")                       # positive control: a known one runs
    assert r2.returncode == 0 and "--seed 202" in r2.stdout and r2.stdout.count("track_with_mover.py") == 1, r2.stdout


def test_free_modes_parse_and_mark_the_run_free():
    expect = {"new77": ("learned", "on", True), "check": ("learned", "off", False), "kf_lag": ("kf_lag", "on", True)}
    for mode, (m, beam, fb) in expect.items():
        r = _sh("free.sh", mode)
        assert r.returncode == 0, r.stdout + r.stderr
        cmd, rep = r.stdout.strip().splitlines()
        a = track_run.parse_args(_track_args(cmd))
        assert shlex.split(rep)[1:] == ["tools/run_report.py", a.run_id], rep
        assert a.free and a.mode == m and a.beam == beam and a.feedback == fb and a.seconds == 300, (mode, r.stdout)
    a = track_run.parse_args(_track_args(_sh("free.sh").stdout.splitlines()[0]))   # the default is new77
    assert a.model == "models/pred_rs_h512.npz" and a.gru_backend == "trt" and a.latency_ms == 77.0
    r = _sh("free.sh", "new77", "--preview", "8080", DUR="120")
    a = track_run.parse_args(_track_args(r.stdout.splitlines()[0]))
    assert a.preview == 8080 and a.seconds == 120, r.stdout


def test_free_refuses_unknown_modes_and_bad_lengths():
    for args, env in ((("nope",), {}), ((), {"DUR": "900"}), ((), {"DUR": "0"}), ((), {"DUR": "abc"})):
        r = _sh("free.sh", *args, **env)
        assert r.returncode == 2 and "track_run.py" not in r.stdout, (args, env, r.stdout)


if __name__ == "__main__":
    _runner.run(globals())
