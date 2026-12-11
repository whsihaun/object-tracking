#!/usr/bin/env python3
"""Stage-1 vision run: camera -> ball detector -> run log, one row per processed frame
(docs/design/09 stage 1, docs/design/06 sections 1-2).

Camera only: no servo or laser module is imported; pan_deg / tilt_deg stay empty and laser_on is 0.

    python3 tools/vision_run.py --run-id 2026-12-02-v01 --seconds 10 --exposure-us 2000 --gain 4 --sensor-mode 4
    python3 tools/vision_run.py --run-id fake-01 --seconds 3 --fake          (synthetic camera, no device)

Rows (src/logger.py): t = time the row was made, frame_ts = capture time (both s since the first
frame, monotonic), u_px / v_px / detected from src/detect_target.py, proc_ms = detection time.
Extra fields: seq (camera frame number), dropped (frames replaced before they were read, so far),
diameter_px, circularity, candidates. The run header keeps the camera pipeline, exposure, gain,
sensor mode and every detector threshold as given; the summary at close keeps the counts.

Check the log before using it (AGENTS.md 4-5):
    python3 tools/check_log.py <csv> --rate <fps>                   (row times)
    python3 tools/check_log.py <csv> --rate <fps> --time-col frame_ts   (capture times)
"""

from __future__ import annotations

import argparse
import math
import queue
import sys
import threading
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src import camera as C                # noqa: E402
from src import detect_target as D         # noqa: E402
from src.logger import RunLogger           # noqa: E402

EXTRA_FIELDS = ("seq", "dropped", "diameter_px", "circularity", "candidates")
FIRST_FRAME_TIMEOUT_S = 5.0
STALL_TIMEOUT_S = 1.0


def run(cam: C.Camera, cfg: D.TargetConfig, log: RunLogger, seconds: float, detector=D.detect,
        frames_dir=None, save_every_s=None) -> dict:
    """Process the newest frame until `seconds` after the first frame; returns the summary.

    frames_dir / save_every_s: also write a processed frame as <seq>.jpg every save_every_s of
    capture time (the log's seq column joins them), e.g. to check misses by eye afterwards."""
    first = cam.read_latest(timeout=FIRST_FRAME_TIMEOUT_S)
    if first is None:
        raise RuntimeError(f"no frame within {FIRST_FRAME_TIMEOUT_S} s")
    t0 = first.t_ns
    end = t0 + int(seconds * 1e9)
    dropped0 = cam.dropped_at_read                 # frames replaced before the run started do not count
    next_save = t0 if frames_dir else None
    saver = FrameSaver(frames_dir) if frames_dir else None
    try:
        result = _loop(cam, cfg, log, detector, first, t0, end, dropped0, saver, next_save, save_every_s)
    finally:
        if saver is not None:
            saver.close()                          # after the loop: the wait does not touch the log
    if saver is not None:                          # counted after close: every queued frame is written by now
        result.update(frames_saved=saver.written, frames_save_skipped=saver.skipped)
    result["t0_monotonic_s"] = t0 / 1e9            # frame_ts 0 on the monotonic clock: joins other logs (mover)
    return result


class FrameSaver:
    """Writes JPEGs on a worker thread: a synchronous cv2.imwrite stalled the loop ~30 ms per save
    and dropped the frame after the first save (2026-12-11 19:26 camtest). A full queue skips the
    frame and counts it rather than blocking the loop."""

    def __init__(self, frames_dir, depth: int = 8):
        self.dir = Path(frames_dir)
        self.q: queue.Queue = queue.Queue(maxsize=depth)
        self.queued = self.skipped = self.written = 0
        self.thread = threading.Thread(target=self._work, daemon=True)
        self.thread.start()

    def put(self, seq: int, image) -> None:
        try:
            self.q.put_nowait((seq, image))
            self.queued += 1
        except queue.Full:
            self.skipped += 1

    def _work(self) -> None:
        while (item := self.q.get()) is not None:
            seq, image = item
            if cv2.imwrite(str(self.dir / f"{seq:06d}.jpg"), image):
                self.written += 1

    def close(self) -> None:
        if self.thread.is_alive():
            self.q.put(None)
            self.thread.join()


def _loop(cam, cfg, log, detector, first, t0, end, dropped0, saver, next_save, save_every_s) -> dict:
    f, tick, detected, proc, frame_ts, last_img = first, 0, 0, [], [], None
    while True:
        if next_save is not None and f.t_ns >= next_save:
            saver.put(f.seq, f.image)
            next_save += int(save_every_s * 1e9)
        p0 = time.perf_counter()
        d = detector(f.image, cfg)
        ms = (time.perf_counter() - p0) * 1e3
        now = time.monotonic_ns()
        log.log({"t": (now - t0) / 1e9, "tick": tick, "frame_ts": (f.t_ns - t0) / 1e9,
                 "u_px": d.u if d else None, "v_px": d.v if d else None, "detected": d is not None,
                 "pan_deg": None, "tilt_deg": None, "laser_on": False, "proc_ms": round(ms, 3),
                 "seq": f.seq, "dropped": cam.dropped_at_read - dropped0, "diameter_px": d.diameter_px if d else None,
                 "circularity": d.circularity if d else None, "candidates": d.candidates if d else 0})
        tick += 1
        detected += d is not None
        proc.append(ms)
        frame_ts.append(f.t_ns)
        last_img = f.image
        if now >= end:
            break
        nxt = cam.read_latest(newer_than=f.seq, timeout=STALL_TIMEOUT_S)
        if nxt is None:
            if cam.ended:
                break
            raise RuntimeError(f"camera stalled: no new frame for {STALL_TIMEOUT_S} s after seq {f.seq}")
        f = nxt
    gaps = np.diff(frame_ts) / 1e6
    span = (frame_ts[-1] - frame_ts[0]) / 1e9
    # frames first.seq..f.seq were each either processed (a row) or replaced unread (dropped)
    return {"rows": tick, "frames_captured": f.seq - first.seq + 1, "dropped": cam.dropped_at_read - dropped0,
            "read_failures": cam.failures,
            "detected": detected, "detect_rate": detected / tick,
            "proc_ms_mean": float(np.mean(proc)), "proc_ms_max": float(np.max(proc)),
            "processed_fps": (tick - 1) / span if span > 0 else math.nan,
            "frame_gap_ms_max": float(gaps.max()) if len(gaps) else math.nan,
            "last_image": last_img}


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--run-id", required=True)
    p.add_argument("--seconds", type=float, default=10.0)
    p.add_argument("--out", default=None, help="log folder (default logs/runs)")
    p.add_argument("--fake", action="store_true", help="synthetic camera (src/camera.py FakeBackend)")
    p.add_argument("--width", type=int, default=1280)
    p.add_argument("--height", type=int, default=720)
    p.add_argument("--fps", type=int, default=60)
    p.add_argument("--exposure-us", type=int, help="fixed exposure [us] (required with the real camera)")
    p.add_argument("--gain", type=float, help="fixed analog gain, >= 1 (required with the real camera)")
    p.add_argument("--sensor-mode", type=int, default=None, help="IMX219 mode (4 = 1280x720 up to 60 fps here)")
    p.add_argument("--hsv-low", type=int, nargs=3, default=list(D.ASSUMED.hsv_low))
    p.add_argument("--hsv-high", type=int, nargs=3, default=list(D.ASSUMED.hsv_high))
    p.add_argument("--min-area", type=float, default=D.ASSUMED.min_area_px)
    p.add_argument("--max-area", type=float, default=D.ASSUMED.max_area_px)
    p.add_argument("--min-circularity", type=float, default=D.ASSUMED.min_circularity)
    p.add_argument("--min-solidity", type=float, default=D.ASSUMED.min_solidity)
    p.add_argument("--ignore", type=int, nargs=4, action="append", default=[], metavar=("X0", "Y0", "X1", "Y1"),
                   help="blank a region (e.g. the sync LED); repeatable")
    p.add_argument("--snapshot", action="store_true", help="save the last frame and its ball mask next to the log")
    p.add_argument("--frames-dir", default=None, help="also save frames here as <seq>.jpg (not under logs/: size)")
    p.add_argument("--save-every", type=float, default=0.5, help="seconds of capture time between saved frames")
    a = p.parse_args(argv)
    if a.frames_dir is not None and not (a.save_every > 0 and math.isfinite(a.save_every)):
        p.error("--save-every must be > 0")
    if not a.fake and (a.exposure_us is None or a.gain is None):
        p.error("--exposure-us and --gain are required with the real camera (no automatic exposure, 06 section 1)")
    if not (a.seconds > 0 and math.isfinite(a.seconds)):
        p.error("--seconds must be > 0")
    return a


def main(argv=None) -> int:
    a = parse_args(argv)
    cfg = D.TargetConfig(hsv_low=tuple(a.hsv_low), hsv_high=tuple(a.hsv_high), min_area_px=a.min_area,
                         max_area_px=a.max_area, min_circularity=a.min_circularity, min_solidity=a.min_solidity,
                         ignore_rects=tuple(tuple(r) for r in a.ignore))
    if a.fake:
        cx, cy = a.width / 2, a.height / 2
        backend = C.FakeBackend(width=a.width, height=a.height, fps=float(a.fps), radius_px=15.0, noise_std=3.0,
                                path=lambda t: (cx + 150 * math.cos(2 * math.pi * t / 3), cy + 150 * math.sin(2 * math.pi * t / 3)))
    else:
        backend = C.GStreamerBackend(width=a.width, height=a.height, fps=a.fps, exposure_ns=a.exposure_us * 1000,
                                     gain=a.gain, sensor_mode=a.sensor_mode)
    cam = C.Camera(backend)
    log = None
    summary = {"exit": "error"}
    try:
        log = RunLogger(a.run_id, out_dir=a.out, extra_fields=EXTRA_FIELDS,
                        settings={"tool": "tools/vision_run.py", "seconds": a.seconds, "camera": cam.settings,
                                  "frames_dir": a.frames_dir, "save_every_s": a.save_every if a.frames_dir else None,
                                  "detector": cfg.as_dict()})
        if a.frames_dir:
            Path(a.frames_dir).mkdir(parents=True, exist_ok=True)
        result = run(cam, cfg, log, a.seconds, frames_dir=a.frames_dir, save_every_s=a.save_every)
        last = result.pop("last_image")
        summary = {**result, "exit": "normal"}
        if a.snapshot and last is not None:
            img_path = log.csv_path.with_name(f"{a.run_id}-last.jpg")
            cv2.imwrite(str(img_path), last)
            cv2.imwrite(str(log.csv_path.with_name(f"{a.run_id}-mask.png")), D.ball_mask(last, cfg)[0])
            summary["snapshot"] = img_path.name
    except KeyboardInterrupt:
        summary = {"exit": "interrupted"}
    finally:
        cam.close()
        if log is not None:
            log.close(summary)
    if log is not None:
        print(f"{log.csv_path}")
    print("  " + ", ".join(f"{k} {v:.3g}" if isinstance(v, float) else f"{k} {v}" for k, v in summary.items()))
    return 0 if summary.get("exit") == "normal" else 1


if __name__ == "__main__":
    sys.exit(main())
