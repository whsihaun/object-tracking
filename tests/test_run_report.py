#!/usr/bin/env python3
"""tools/run_report.py: on the committed rs2 runs it gives the track_eval values and PASS; a ctrl log with a
hole is VOID and the report FAILED (positive control); a --fake --free run is judged over the whole run."""

from __future__ import annotations

import contextlib
import io
import shutil
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
sys.path.insert(0, str(ROOT / "tests"))

import _runner                                     # noqa: E402
import run_report as RR                            # noqa: E402
import track_eval as TE                            # noqa: E402
import track_run                                   # noqa: E402

RUNS = ROOT / "logs" / "runs"
P, NEW77 = "2026-12-14-1921-rs2-p-s201", "2026-12-14-1933-rs2-new77-s201"
MOVERS = {P: "2026-12-14-1922-mover-rand_sweep-s201-orin", NEW77: "2026-12-14-1933-mover-rand_sweep-s201-orin"}


def _quiet(fn, *a):
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        rc = fn(*a)
    return rc, buf.getvalue()


def test_rs2_runs_match_track_eval_and_pass():
    for rid, mov in MOVERS.items():
        r = RR.report(rid, RUNS)
        assert r["mover_log"].endswith(mov + ".csv") and r["window"] == "mover play", r["mover_log"]
        ref = TE.evaluate(RUNS / f"{rid}-cam-orin.csv", RUNS / f"{mov}.csv")
        for k in ("err_rms_mm", "err_p95_mm", "hit", "hit_all", "pairs"):
            assert r["accuracy"][k] == ref[k], (rid, k, r["accuracy"][k], ref[k])
        assert r["integrity"] == {"ctrl": "PASS", "cam": "PASS", "mover": "PASS"} and r["problems"] == [], r
        assert r["vision"]["dropped_frames"] == 0 and r["control"]["watchdog_trips"] == 0
    new = RR.report(NEW77, RUNS)
    assert abs(new["accuracy"]["fast_err_rms_mm"] - 6.09) < 0.01 and abs(new["accuracy"]["fast_along_mm"] + 4.56) < 0.01   # the record's values
    assert new["backend"] == "trt" and new["sync"] == "spin" and new["blas_threads"] == 1 and new["latency"]["compensation_ms"] == 77
    rc, out = _quiet(RR.main, [P, NEW77])
    assert rc == 0 and out.strip().endswith("report: OK") and "error RMS [mm]" in out, out[-300:]


def test_a_hole_in_the_ctrl_log_makes_it_void_and_the_report_failed():
    with tempfile.TemporaryDirectory() as d:
        d = Path(d)
        for f in RUNS.glob(f"{NEW77}-*-orin.*"):
            shutil.copy(f, d / f.name)
        for ext in (".csv", ".json"):
            shutil.copy(RUNS / (MOVERS[NEW77] + ext), d / (MOVERS[NEW77] + ext))
        assert RR.report(NEW77, d)["problems"] == []                      # the copy alone still passes
        lines = (d / f"{NEW77}-ctrl-orin.csv").read_text().splitlines(keepends=True)
        (d / f"{NEW77}-ctrl-orin.csv").write_text("".join(lines[:5000] + lines[5003:]))   # 3 ticks gone: a 40 ms gap
        r = RR.report(NEW77, d)
        assert r["integrity"]["ctrl"] == "VOID" and r["problems"] == ["ctrl log VOID"], r["integrity"]
        rc, out = _quiet(RR.main, [NEW77, "--dir", str(d)])
        assert rc == 1 and "report: FAILED" in out, out[-300:]


def test_free_fake_run_uses_the_whole_run():
    with tempfile.TemporaryDirectory() as d:
        rc, _ = _quiet(track_run.main, ["--run-id", "free-x", "--fake", "--free", "--seconds", "3", "--out", d,
                                        "--beam", "on", "--mode", "kf_lag", "--feedback"])
        assert rc == 0
        r = RR.report("free-x", Path(d))
    assert r["target"] == "hand" and r["window"] == "whole run" and r["integrity"]["mover"] == "n/a (free)", r
    assert r["accuracy"]["pairs"] > 50 and r["control"]["ticks"] > 250, (r["accuracy"], r["control"])


if __name__ == "__main__":
    _runner.run(globals())
