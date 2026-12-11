#!/usr/bin/env python3
"""Hardware-free tests for tools/vision_run.py (docs/design/09 stage 1). Synthetic camera only.

Writes only into temporary folders (nothing under logs/). Standard library + system numpy / OpenCV:

    python3 tests/test_vision_run.py          (or: python3 -m pytest tests/test_vision_run.py)

Exit status 1 on any failure. Positive controls: a detector slower than one frame must leave dropped
frames and a log that tools/check_log.py calls VOID; the logged centres must fail against a truth
shifted by 3 px. The last test checks the preconditions (rows logged, detections and misses seen).
"""

import csv
import json
import math
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

import vision_run as V                     # noqa: E402
from src import camera as C                # noqa: E402
from src import detect_target as D         # noqa: E402
from src.logger import RunLogger           # noqa: E402

SEEN = {"rows": 0, "detected": 0, "missed": 0, "void": 0}
FPS = 60


def circle_path(t):
    return 640.0 + 150 * math.cos(2 * math.pi * t / 3), 360.0 + 150 * math.sin(2 * math.pi * t / 3)


def fake_run(folder, run_id, seconds=3.0, detector=D.detect, path=circle_path):
    backend = C.FakeBackend(fps=float(FPS), radius_px=15.0, noise_std=3.0, path=path, seed=1)
    cam = C.Camera(backend)
    log = RunLogger(run_id, out_dir=folder, extra_fields=V.EXTRA_FIELDS, settings={"camera": cam.settings})
    try:
        summary = V.run(cam, D.ASSUMED, log, seconds, detector=detector)
    finally:
        cam.close()
    summary.pop("last_image")
    log.close(summary)
    with open(log.csv_path, newline="") as f:
        rows = list(csv.DictReader(f))
    SEEN["rows"] += len(rows)
    return log, rows, summary, backend


def check_log(path, col="t"):
    p = subprocess.run([sys.executable, str(ROOT / "tools" / "check_log.py"), str(path), "--rate", str(FPS),
                        "--time-col", col], capture_output=True, text=True)
    return p.returncode, p.stdout.strip()


def test_fake_run_passes_check_log_and_matches_the_truth():
    with tempfile.TemporaryDirectory() as d:
        log, rows, s, backend = fake_run(d, "fake-r01")
        for col in ("t", "frame_ts"):
            rc, out = check_log(log.csv_path, col)
            assert rc == 0 and out.startswith("PASS"), (col, out)
        assert s["rows"] + s["dropped"] == s["frames_captured"], s
        assert s["dropped"] == 0 and s["detected"] == s["rows"] and abs(s["processed_fps"] - FPS) < 1, s
        n, worst, worst_shift = 0, 0.0, math.inf
        for r in rows:
            _, tu, tv = backend.truth[int(r["seq"]) - 1]
            u, v = float(r["u_px"]), float(r["v_px"])
            worst = max(worst, math.hypot(u - tu, v - tv))
            worst_shift = min(worst_shift, math.hypot(u - tu - 3.0, v - tv))   # positive control
            assert r["laser_on"] == "0" and r["pan_deg"] == "" and r["tilt_deg"] == "", r
            n += 1
        assert worst < 0.5 < worst_shift, (worst, worst_shift)
        h = json.loads(Path(log.json_path).read_text())
        assert h["status"] == "closed" and h["summary"]["rows"] == len(rows) and h["settings"]["camera"]["backend"] == "fake"
        SEEN["detected"] += s["detected"]
        print(f"    {len(rows)} rows in {s['rows'] / FPS:.1f} s: check_log PASS (t and frame_ts), dropped {s['dropped']}, "
              f"{n} centres vs truth max {worst:.3f} px (3 px shifted: >= {worst_shift:.2f}), "
              f"detection {s['proc_ms_mean']:.2f} ms mean / {s['proc_ms_max']:.2f} max")


def test_a_slow_detector_shows_up_as_dropped_frames_and_a_void_log():
    def slow(img, cfg):
        time.sleep(0.030)                                  # longer than one 60 Hz frame
        return D.detect(img, cfg)
    with tempfile.TemporaryDirectory() as d:
        log, rows, s, _ = fake_run(d, "slow-r01", seconds=2.0, detector=slow)
        rc, out = check_log(log.csv_path, "frame_ts")
        assert s["dropped"] > 0 and s["rows"] + s["dropped"] == s["frames_captured"], s
        assert rc == 1 and out.startswith("VOID"), out
        SEEN["void"] += 1
        print(f"    30 ms detector: {s['rows']} rows, {s['dropped']} frames dropped and counted; check_log: {out[:60]}...")


def test_no_ball_logs_empty_cells_and_still_passes():
    with tempfile.TemporaryDirectory() as d:
        log, rows, s, _ = fake_run(d, "empty-r01", seconds=1.0, path=lambda t: (-500.0, -500.0))
        rc, out = check_log(log.csv_path)
        assert rc == 0 and s["detected"] == 0 and all(r["detected"] == "0" and r["u_px"] == "" for r in rows), out
        SEEN["missed"] += len(rows)


def test_command_line():
    with tempfile.TemporaryDirectory() as d:
        cmd = [sys.executable, str(ROOT / "tools" / "vision_run.py"), "--run-id", "cli-r01", "--seconds", "1",
               "--fake", "--out", d, "--snapshot"]
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
        assert p.returncode == 0, p.stdout + p.stderr
        names = sorted(x.name for x in Path(d).iterdir())
        assert names == ["cli-r01-last.jpg", "cli-r01-mask.png", "cli-r01-orin.csv", "cli-r01-orin.json"], names
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=60)          # same run id again
        assert p.returncode != 0 and "FileExistsError" in p.stderr, p.stderr[-300:]
        p = subprocess.run([sys.executable, str(ROOT / "tools" / "vision_run.py"), "--run-id", "x", "--out", d],
                           capture_output=True, text=True, timeout=60)               # real camera without exposure
        assert p.returncode == 2 and "--exposure-us and --gain are required" in p.stderr, p.stderr[-300:]


def test_frames_are_saved_every_interval_and_join_the_log_by_seq():
    with tempfile.TemporaryDirectory() as d:
        frames = Path(d, "frames")
        cmd = [sys.executable, str(ROOT / "tools" / "vision_run.py"), "--run-id", "fr-01", "--seconds", "2",
               "--fake", "--out", d, "--frames-dir", str(frames), "--save-every", "0.5"]
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=60)
        assert p.returncode == 0, p.stdout + p.stderr
        names = sorted(x.stem for x in frames.iterdir())
        with open(Path(d, "fr-01-orin.csv"), newline="") as f:
            rows = {r["seq"]: float(r["frame_ts"]) for r in csv.DictReader(f)}
        assert 4 <= len(names) <= 5, names                              # 0, 0.5, 1.0, 1.5 (2.0) s
        ts = [rows[str(int(n))] for n in names]                         # every saved frame is a logged row
        assert ts[0] == 0.0 and all(0.45 <= b - a <= 0.55 for a, b in zip(ts, ts[1:])), ts
        summary = json.loads(Path(d, "fr-01-orin.json").read_text())["summary"]
        assert summary["frames_saved"] == len(names), summary
        head = json.loads(Path(d, "fr-01-orin.json").read_text())
        assert head["start_monotonic_s"] < summary["t0_monotonic_s"] < head["end_monotonic_s"], (head, summary)
        SEEN["rows"] += len(rows)
        p = subprocess.run(cmd[:-1] + ["0"], capture_output=True, text=True, timeout=60)   # control: 0 s refused
        assert p.returncode == 2 and "--save-every must be > 0" in p.stderr, p.stderr[-200:]


def test_a_slow_disk_does_not_stall_the_loop_and_full_queues_are_counted():
    real_imwrite = V.cv2.imwrite

    def slow_imwrite(path, image):                                      # ~8 writes/s, 20 asked for
        time.sleep(0.12)
        return real_imwrite(path, image)

    class SyncSaver(V.FrameSaver):                                      # control: the old in-loop write
        def put(self, seq, image):
            slow_imwrite(str(self.dir / f"{seq:06d}.jpg"), image)
            self.written += 1

    def go(d, run_id, saver_cls):
        frames = Path(d, run_id)
        frames.mkdir()
        cam = C.Camera(C.FakeBackend(fps=float(FPS), radius_px=15.0, noise_std=3.0, path=circle_path, seed=1))
        log = RunLogger(run_id, out_dir=d, extra_fields=V.EXTRA_FIELDS, settings={"camera": cam.settings})
        old_cls, V.FrameSaver = V.FrameSaver, saver_cls
        try:
            s = V.run(cam, D.ASSUMED, log, 2.0, frames_dir=frames, save_every_s=0.05)
        finally:
            V.FrameSaver = old_cls
            cam.close()
        s.pop("last_image")
        log.close(s)
        SEEN["rows"] += s["rows"]
        return s, len(list(frames.iterdir())), check_log(log.csv_path)

    V.cv2.imwrite = slow_imwrite
    try:
        with tempfile.TemporaryDirectory() as d:
            s, files, (rc, out) = go(d, "slowdisk", V.FrameSaver)
            assert rc == 0, out                                         # row times stay at 60 Hz
            assert s["frames_save_skipped"] > 0 and s["frames_saved"] == files > 0, (s, files)
            assert 39 <= s["frames_saved"] + s["frames_save_skipped"] <= 41, s   # one save point per 0.05 s
            s2, files2, (rc2, out2) = go(d, "syncdisk", SyncSaver)
            assert rc2 != 0 and "VOID" in out2, out2                    # the control does stall the loop
            SEEN["void"] += 1
    finally:
        V.cv2.imwrite = real_imwrite
    print(f"    0.12 s writes: {s['frames_saved']} saved + {s['frames_save_skipped']} skipped, check_log PASS; "
          f"in-loop control: {out2[:5]}, {s2['rows']} rows")


def test_zz_preconditions():
    assert SEEN["rows"] > 0 and SEEN["detected"] > 0 and SEEN["missed"] > 0 and SEEN["void"] > 0, SEEN
    print(f"    rows {SEEN['rows']}, detected {SEEN['detected']}, missed {SEEN['missed']}, VOID controls {SEEN['void']}")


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
