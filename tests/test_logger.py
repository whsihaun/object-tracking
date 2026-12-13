#!/usr/bin/env python3
"""Hardware-free tests for src/logger.py (AGENTS.md 4-5, section 8; docs/design/09 log fields).

Writes only into a temporary folder (nothing under logs/). Standard library only:

    python3 tests/test_logger.py          (or: python3 -m pytest tests/test_logger.py)

Exit status 1 on any failure. Positive controls: tools/check_log.py must call a log with one row
removed VOID, and the field-by-field comparison must find a value changed on purpose.
"""

import csv
import json
import math
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src import logger as G                # noqa: E402

RATE = 100
N = 1001                                   # 10 s at 100 Hz, both ends included
EXTRA = ("x_mm", "laser_off_reason")
SEEN = {"rows": 0, "pan_values": set(), "check_pass": 0, "check_void": 0}


def make_row(k):
    t = k / RATE                                           # virtual clock: no sleeping
    detected = k % 7 != 0
    return {"t": t, "tick": k, "frame_ts": round(t - 0.004, 6), "u_px": 640.0 + 0.5 * k if detected else None,
            "v_px": 360.25 if detected else None, "detected": detected, "pan_deg": math.sin(t),
            "tilt_deg": -2.5, "laser_on": False, "proc_ms": 3.0 + (k % 5) * 0.1,
            "x_mm": 12.5 * k, "laser_off_reason": "limits_unset"}


def expected_cell(v):
    if v is None:
        return ""
    if isinstance(v, bool):
        return str(int(v))
    return str(v)


def write_run(folder, run_id="test-r01", n=N):
    log = G.RunLogger(run_id, out_dir=folder, extra_fields=EXTRA,
                      settings={"control_hz": RATE, "exposure_us": None, "note": "synthetic test"})
    rows = [make_row(k) for k in range(n)]
    for r in rows:
        assert log.log(r)
    log.close({"laser_off_events": {"limits_unset": 1}})
    return log, rows


def check_log(path):
    p = subprocess.run([sys.executable, str(ROOT / "tools" / "check_log.py"), str(path), "--rate", str(RATE)],
                       capture_output=True, text=True)
    return p.returncode, p.stdout.strip()


def compare(rows, csv_path):
    """Field-by-field comparison; returns (fields compared, list of mismatches)."""
    with open(csv_path, newline="") as f:
        got = list(csv.DictReader(f))
    mismatches, n = [], 0
    if len(got) != len(rows):
        mismatches.append(f"row count {len(got)} vs {len(rows)}")
    for i, (want, have) in enumerate(zip(rows, got)):
        for field in G.MIN_FIELDS + EXTRA:
            n += 1
            if expected_cell(want[field]) != have[field]:
                mismatches.append(f"row {i} {field}: {have[field]!r} vs {expected_cell(want[field])!r}")
    return n, mismatches


def test_100hz_run_passes_check_log_and_a_cut_run_is_void():
    with tempfile.TemporaryDirectory() as d:
        log, rows = write_run(d)
        rc, out = check_log(log.csv_path)
        assert rc == 0 and out.startswith("PASS"), out
        SEEN["check_pass"] += 1
        print(f"    {out.split(': ', 1)[1]}")
        cut = Path(d, "cut.csv")                           # positive control: one row removed
        lines = log.csv_path.read_text().splitlines(keepends=True)
        cut.write_text("".join(lines[:500] + lines[501:]))
        rc, out = check_log(cut)
        assert rc == 1 and out.startswith("VOID"), out
        SEEN["check_void"] += 1
        SEEN["rows"] += log.rows_written
        SEEN["pan_values"].update(r["pan_deg"] for r in rows)


def test_values_round_trip_field_by_field():
    with tempfile.TemporaryDirectory() as d:
        log, rows = write_run(d)
        n, bad = compare(rows, log.csv_path)
        assert n == N * (len(G.MIN_FIELDS) + len(EXTRA)) and not bad, (n, bad[:3])
        print(f"    {n} fields compared ({N} rows x {len(G.MIN_FIELDS) + len(EXTRA)}), 0 mismatches")
        changed = list(rows)                               # positive control: one value changed
        changed[123] = {**rows[123], "tilt_deg": -2.0}
        n, bad = compare(changed, log.csv_path)
        assert len(bad) == 1 and "row 123 tilt_deg" in bad[0], bad
        header = Path(log.csv_path).read_text().splitlines()[0].split(",")
        assert header[:len(G.MIN_FIELDS)] == list(G.MIN_FIELDS), header   # section 8 fields first


def test_header_records_actual_values():
    with tempfile.TemporaryDirectory() as d:
        log, _ = write_run(d)
        h = json.loads(Path(log.json_path).read_text())
        assert h["run_id"] == "test-r01" and h["status"] == "closed", h
        assert h["rows_written"] == N and h["rows_dropped"] == 0, h
        assert h["fields"] == list(G.MIN_FIELDS + EXTRA)
        assert h["settings"] == {"control_hz": RATE, "exposure_us": None, "note": "synthetic test"}
        assert h["summary"] == {"laser_off_events": {"limits_unset": 1}}
        assert len(h["git_sha"]) == 40 and h["git_dirty"] in (True, False), h["git_sha"]
        if shutil.which("nvpmodel"):
            assert h["nvpmodel"].startswith("NV Power Mode"), h["nvpmodel"]
        else:
            assert h["nvpmodel"].startswith("unavailable"), h["nvpmodel"]
        if shutil.which("tegrastats"):
            assert "RAM" in h["tegrastats"], h["tegrastats"]
        print(f"    nvpmodel: {h['nvpmodel'].splitlines()[0]} / tegrastats: {h['tegrastats'][:40]}...")
        for key in ("cpu_clocks", "cpu_clocks_end"):                 # start and close (AGENTS.md 4-4)
            c = h[key]
            if G.CPUFREQ.is_dir():
                assert c["policies"] and c["fixed"] in (True, False), c
                for name, e in c["policies"].items():
                    assert isinstance(e["min_khz"], int) and isinstance(e["max_khz"], int), (name, e)
            else:
                assert c["fixed"] is None and "error" in c, c
        print(f"    cpu_clocks: fixed={h['cpu_clocks']['fixed']} "
              + ", ".join(f"{n} {e['governor']} {e['min_khz']}-{e['max_khz']}"
                          for n, e in h["cpu_clocks"]["policies"].items()))


def _fake_cpufreq(d, min_khz, max_khz=1728000):
    for name, cpus in (("policy0", "0 1 2 3"), ("policy4", "4 5")):
        p = Path(d) / name
        p.mkdir()
        for f, v in (("related_cpus", cpus), ("scaling_governor", "schedutil"), ("scaling_min_freq", min_khz),
                     ("scaling_max_freq", max_khz), ("cpuinfo_max_freq", max_khz), ("scaling_cur_freq", max_khz)):
            (p / f).write_text(f"{v}\n")


def test_cpu_clocks_tells_fixed_from_free():
    with tempfile.TemporaryDirectory() as free, tempfile.TemporaryDirectory() as fixed:
        _fake_cpufreq(free, 729600)                        # positive control: the 0358 run's free clock
        c = G.cpu_clocks(free)
        assert c["fixed"] is False, c
        assert c["policies"]["policy0"] == {"cpus": "0 1 2 3", "governor": "schedutil", "min_khz": 729600,
                                            "max_khz": 1728000, "hw_max_khz": 1728000, "cur_khz": 1728000}, c
        assert c["policies"]["policy4"]["cpus"] == "4 5", c
        _fake_cpufreq(fixed, 1728000)                      # after jetson_clocks: min raised to max
        assert G.cpu_clocks(fixed)["fixed"] is True
        (Path(fixed) / "policy4" / "scaling_min_freq").write_text("729600\n")   # one cluster left free
        assert G.cpu_clocks(fixed)["fixed"] is False
        (Path(fixed) / "policy4" / "scaling_min_freq").unlink()                 # unreadable -> unknown
        c = G.cpu_clocks(fixed)
        assert c["fixed"] is None and c["policies"]["policy4"]["min_khz"].startswith("unavailable"), c
        missing = G.cpu_clocks(Path(free) / "absent")
        assert missing["fixed"] is None and missing["policies"] == {} and "error" in missing, missing


def test_full_queue_drops_and_counts_without_blocking():
    class SlowLogger(G.RunLogger):
        def _write_row(self, cells):
            import time
            time.sleep(0.01)                               # a stalled disk
            super()._write_row(cells)
    with tempfile.TemporaryDirectory() as d:
        log = SlowLogger("slow", out_dir=d, queue_size=5)
        accepted = sum(log.log({f: make_row(k)[f] for f in G.MIN_FIELDS}) for k in range(50))
        log.close()
        h = json.loads(Path(log.json_path).read_text())
        assert log.rows_dropped > 0 and accepted + log.rows_dropped == 50, (accepted, log.rows_dropped)
        assert h["rows_written"] == accepted and h["rows_dropped"] == log.rows_dropped, h
        print(f"    queue 5, 50 rows offered: {accepted} written, {log.rows_dropped} dropped and counted")


def test_refuses_overwrite_bad_run_id_and_unknown_field():
    with tempfile.TemporaryDirectory() as d:
        log, _ = write_run(d, n=3)
        try:
            G.RunLogger("test-r01", out_dir=d)
            raise AssertionError("an existing run was overwritten")
        except FileExistsError:
            pass
        for bad in ("../escape", "", "a b", "-r01"):
            try:
                G.RunLogger(bad, out_dir=d)
                raise AssertionError(f"run_id {bad!r} accepted")
            except ValueError:
                pass
        log2 = G.RunLogger("r02", out_dir=d)
        try:
            log2.log({"t": 0.0, "tick": 0, "typo_feild": 1})
            raise AssertionError("unknown field accepted")
        except ValueError:
            pass
        finally:
            log2.close()


def test_zz_preconditions():
    assert SEEN["rows"] > 0 and len(SEEN["pan_values"]) > 1, SEEN
    assert SEEN["check_pass"] > 0 and SEEN["check_void"] > 0, SEEN
    print(f"    rows logged {SEEN['rows']}, distinct pan values {len(SEEN['pan_values'])}, "
          f"check_log PASS {SEEN['check_pass']} / VOID {SEEN['check_void']}")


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
