#!/usr/bin/env python3
"""Laser gate run: camera -> ball tracker -> safety gate -> ch15 switch (the LED first, then the laser module).

The student runs it (AGENTS.md 3-1: it can switch ch15 ON). The laser servos are NOT driven: ch0 / ch1
keep the pulses they already hold (tools/laser_align.py leaves them at the boresight); this tool only
reads them. ch15 is switched only by src/safety.LaserGate (allow_laser) through PCA9685LaserSwitch,
which writes nothing but the four LED15 registers. Before reaching into the work area a person switches
the arm OFF or unplugs the laser (AGENTS.md section 8, r5).

Threads
  main      newest camera frame -> src/detect_target.detect -> src/kalman.TargetTracker [px] -> the
            track snapshot the control thread reads; one camera-log row per processed frame
  control   every CONTROL_PERIOD_S: arm switch (pin 31), held ch0 / ch1 pulses -> pan / tilt [deg]
            (src/sensing/calib.py, hw/laser_calib.json) -> aim point on the board [mm] (calib,
            provisional geometry) + the track snapshot -> SafetyState -> LaserGate.update; ch15 is read
            back after every update; one gate-log row per tick. The chip is read in three bus transfers
            per tick (PCA9685Reader.snapshot + one ch15 block read): every transfer can come back late
            under load, and 15 byte reads per tick left the 100 Hz log VOID (run 2026-12-12-1424)
  watchdog  no control tick for hw/limits.py SAFETY_WATCHDOG_S -> LaserGate.trip (latched until the
            arm switch has been OFF and then ON again)
Every way out (normal end, Ctrl-C, SIGTERM, an exception) closes the gate (LaserGuard): ch15 OFF and
kept OFF while the threads stop; the switch is written OFF once more at the end. The control counters
are kept on every way out, and PASS needs control ticks > 0 (AGENTS.md 5-4).

Timing set-up (each applied value goes into the log header): OpenCV runs OPENCV_THREADS worker threads
(its default, one per core, kept the cores busy so the woken control thread ran late), Python hands
the GIL over every GIL_SWITCH_INTERVAL_S, and the I2C
bus 7 controller should not suspend between transfers (power/control "on"; the tool warns otherwise):

    echo on | sudo tee /sys/devices/platform/bus@0/c250000.i2c/power/control      (until reboot)

    .venv/bin/python tools/laser_gate_run.py --run-id 2026-12-12-HHMM-ledgate --seconds 120 \\
        --exposure-us 2000 --gain 8 --sensor-mode 4 --hsv-low 0 120 40 --hsv-high 20 255 254 --max-area 40000
    .venv/bin/python tools/laser_gate_run.py --run-id dry-01 --seconds 5 --fake         (no device at all)
    ... --fake-chip      real camera, but an in-memory chip and arm switch (nothing on the rig is written)

Logs (src/logger.py, logs/runs/): <run-id>-cam (one row per frame; check_log --rate <fps> judges it
by lost frames) and <run-id>-gate (one row per control tick; check_log --rate 100). Gate rows keep
the decision and every failed reason, the arm reading, the held pulses and angles, the aim point and
the ch15 read-back, so "output == decision" can be checked tick by tick afterwards.
"""

from __future__ import annotations

import argparse
import math
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from hw import limits as L                 # noqa: E402
from src import camera as C                # noqa: E402
from src import detect_target as D         # noqa: E402
from src import kalman as K                # noqa: E402
from src import pca9685 as P               # noqa: E402
from src import safety as S                # noqa: E402
from src.arm import ArmSwitch, FakeGPIO    # noqa: E402
from src.logger import RunLogger           # noqa: E402
from src.sensing import calib as CAL       # noqa: E402

CONTROL_PERIOD_S = 0.01                    # 100 Hz control loop (AGENTS.md section 0)
OPENCV_THREADS = 2                         # agent assumption 2026-12-12: with the default 6 the 100 Hz
                                           # gate log had gaps > 15 ms (read-only probe runs)
GIL_SWITCH_INTERVAL_S = 0.001              # agent assumption 2026-12-12 (Python default 0.005): probe
                                           # runs 3/3 PASS vs 2/3 at the default, max gap 13.7 +- 0.4 vs
                                           # 14.9 +- 1.0 ms (n = 3 each); not shown to be the cause
WATCHDOG_POLL_S = 0.005
FIRST_FRAME_TIMEOUT_S = 5.0
STALL_TIMEOUT_S = 1.0
# Tracker settings in px (agent assumptions, 2026-12-12): meas_var from the still ball of the 01:12 run
# (u / v sd 0.39 / 0.44 px) raised to 2 px^2, jerk_psd large enough that replaying that run's 18015
# detections (mover sweeping) rejected none; pos_std then stayed 0.29..0.32 mm.
KALMAN = K.KalmanConfig(jerk_psd=1e10, meas_var=2.0, init_vel_std=500.0, init_acc_std=5000.0)
CAM_FIELDS = ("seq", "dropped", "diameter_px", "hits", "pos_std_mm")
GATE_FIELDS = ("armed", "chip_awake", "pan_us", "tilt_us", "aim_x_mm", "aim_y_mm", "hits", "pos_std_mm",
               "det_age_ms", "decision_on", "reasons", "ch15_on", "latched", "closed")


@dataclass(frozen=True)
class Track:
    """What the vision thread last saw; replaced as a whole (one assignment), read by the control thread."""
    frame_t: Optional[float] = None        # capture time of the frame [s, monotonic]
    seq: Optional[int] = None
    u: Optional[float] = None
    v: Optional[float] = None
    diameter_px: Optional[float] = None
    hits: int = 0                          # accepted measurements in a row (TargetTracker)
    pos_std_mm: Optional[float] = None     # tracker position std, ball-scale mm (larger axis)
    last_hit_t: Optional[float] = None     # time of the last accepted measurement [s, monotonic]


def _r(v, nd=3):
    return None if v is None else round(v, nd)


class Control:
    """The 100 Hz loop: read the inputs, ask the gate, read ch15 back, log the tick."""

    def __init__(self, gate: S.LaserGate, switch: P.PCA9685LaserSwitch, arm, reader: P.PCA9685Reader,
                 calib: dict, log: RunLogger, t0: float, clock=time.monotonic, on_change=print) -> None:
        self.gate, self.switch, self.arm, self.reader, self.calib, self.log = gate, switch, arm, reader, calib, log
        self.t0, self.clock, self.on_change = t0, clock, on_change
        self.track = Track()
        self.tick_n = 0
        self.last_tick_t: Optional[float] = None
        self.disagreements = 0             # ticks where the ch15 read-back differs from the decision
        self.closed_mid_tick = 0           # ...because the gate was closed (run end) between the two
        self.on_ticks = 0
        self.dt_max = 0.0
        self.error: Optional[BaseException] = None
        self.error_off: Optional[BaseException] = None
        self._last_on: Optional[bool] = None
        self._last_armed: Optional[bool] = None

    def tick(self) -> S.Decision:
        p0 = time.perf_counter()
        armed = self.arm.armed()
        snap = self.reader.snapshot((P.PAN_CH, P.TILT_CH))
        awake = snap["awake"]
        pan_us, tilt_us = snap["pulses"][P.PAN_CH], snap["pulses"][P.TILT_CH]
        pan = CAL.laser_deg("pan", pan_us, self.calib) if pan_us is not None else None
        tilt = CAL.laser_deg("tilt", tilt_us, self.calib) if tilt_us is not None else None
        aim = CAL.laser_aim_mm(pan, tilt) if pan is not None and tilt is not None else None
        tr = self.track
        now = self.clock()
        d = self.gate.update(S.SafetyState(
            now=now, armed=armed, pan_deg=pan, tilt_deg=tilt, aim_xy_mm=aim,
            consecutive_detections=tr.hits, pos_std_mm=tr.pos_std_mm, last_detection_t=tr.last_hit_t,
            last_loop_t=now))
        st = self.switch.state(block=snap["ai"])  # AI just seen set: one block read is safe
        ch15_on = st["full_on"] and not st["full_off"]
        if ch15_on != d.on:
            if d.on and not ch15_on and self.gate.closed is not None:
                self.closed_mid_tick += 1      # decided ON, then the run end wrote OFF: not a fault
            else:
                self.disagreements += 1
        self.on_ticks += d.on
        if self.last_tick_t is not None:
            self.dt_max = max(self.dt_max, now - self.last_tick_t)
        self.last_tick_t = now
        self.log.log({
            "t": now - self.t0, "tick": self.tick_n,
            "frame_ts": None if tr.frame_t is None else tr.frame_t - self.t0,
            "u_px": _r(tr.u), "v_px": _r(tr.v), "detected": tr.hits > 0,
            "pan_deg": _r(pan), "tilt_deg": _r(tilt), "laser_on": d.on,
            "proc_ms": round((time.perf_counter() - p0) * 1e3, 3),
            "armed": armed, "chip_awake": awake, "pan_us": _r(pan_us, 1), "tilt_us": _r(tilt_us, 1),
            "aim_x_mm": None if aim is None else round(aim[0], 1), "aim_y_mm": None if aim is None else round(aim[1], 1),
            "hits": tr.hits, "pos_std_mm": _r(tr.pos_std_mm),
            "det_age_ms": None if tr.last_hit_t is None else round((now - tr.last_hit_t) * 1e3, 1),
            "decision_on": d.on, "reasons": "|".join(d.reasons), "ch15_on": ch15_on,
            "latched": self.gate.latched or "", "closed": self.gate.closed or ""})
        self.tick_n += 1
        if armed != self._last_armed:
            self.on_change(f"[{now - self.t0:7.2f} s] arm switch {'ON' if armed else 'OFF'}")
            self._last_armed = armed
        if d.on != self._last_on:
            self.on_change(f"[{now - self.t0:7.2f} s] ch15 {'ON' if d.on else 'OFF'}"
                           + ("" if d.on else f"  ({', '.join(d.reasons)})"))
            self._last_on = d.on
        return d

    def loop(self, stop: threading.Event, period_s: float = CONTROL_PERIOD_S) -> None:
        nxt = time.monotonic()
        try:
            while not stop.is_set():
                self.tick()
                nxt += period_s
                delay = nxt - time.monotonic()
                if delay > 0:
                    stop.wait(delay)
                else:
                    nxt = time.monotonic()         # late: do not burst to catch up
        except BaseException as e:                 # noqa: B902 -- report any failure to the main thread
            self.error = e
            try:
                self.gate.trip(self.clock(), f"control thread {type(e).__name__}")
            except Exception as e2:                # noqa: BLE001 -- the main thread stops the run anyway
                self.error_off = e2


def watchdog(ctrl: Control, gate: S.LaserGate, stop: threading.Event, limit_s: float, counter: dict) -> None:
    while not stop.wait(WATCHDOG_POLL_S):
        last = ctrl.last_tick_t
        now = ctrl.clock()
        if last is not None and now - last > limit_s and gate.latched is None:
            counter["trips"] += 1
            try:
                gate.trip(now, f"watchdog: no control tick for {(now - last) * 1e3:.0f} ms")
            except Exception as e:                 # noqa: BLE001 -- ch15 read-back failed; keep watching
                counter["errors"].append(repr(e))
            ctrl.on_change(f"[{now - ctrl.t0:7.2f} s] WATCHDOG trip: ch15 OFF, latched until the arm switch "
                           "goes OFF and ON again")


def vision(cam: C.Camera, cfg: D.TargetConfig, tracker: K.TargetTracker, ctrl: Control, log: RunLogger,
           first, t0: float, end: float, dropped0: int) -> dict:
    f, tick, detected, proc, frame_ts = first, 0, 0, [], []
    while True:
        if ctrl.error is not None:
            raise RuntimeError(f"control thread failed: {ctrl.error!r}")
        p0 = time.perf_counter()
        d = D.detect(f.image, cfg)
        t = f.t_ns / 1e9
        st = tracker.step(t, (d.u, d.v) if d is not None else None)
        pos_std = None
        if st.estimate is not None and d is not None:
            pos_std = CAL.ball_px_to_mm(max(st.estimate.pos_std), d.diameter_px)
        elif st.estimate is not None and ctrl.track.diameter_px is not None:
            pos_std = CAL.ball_px_to_mm(max(st.estimate.pos_std), ctrl.track.diameter_px)
        ctrl.track = Track(frame_t=t, seq=f.seq, u=d.u if d else None, v=d.v if d else None,
                           diameter_px=d.diameter_px if d else ctrl.track.diameter_px,
                           hits=st.consecutive_hits, pos_std_mm=pos_std, last_hit_t=st.last_hit_t)
        ms = (time.perf_counter() - p0) * 1e3
        now = time.monotonic()
        log.log({"t": now - t0, "tick": tick, "frame_ts": t - t0, "u_px": d.u if d else None,
                 "v_px": d.v if d else None, "detected": d is not None, "pan_deg": None, "tilt_deg": None,
                 "laser_on": ctrl.gate.on, "proc_ms": round(ms, 3), "seq": f.seq,
                 "dropped": cam.dropped_at_read - dropped0, "diameter_px": d.diameter_px if d else None,
                 "hits": st.consecutive_hits, "pos_std_mm": _r(pos_std)})
        tick += 1
        detected += d is not None
        proc.append(ms)
        frame_ts.append(f.t_ns)
        if now >= end:
            break
        nxt = cam.read_latest(newer_than=f.seq, timeout=STALL_TIMEOUT_S)
        if nxt is None:
            if cam.ended:
                break
            raise RuntimeError(f"camera stalled: no new frame for {STALL_TIMEOUT_S} s after seq {f.seq}")
        f = nxt
    gaps = np.diff(frame_ts) / 1e6
    return {"frames": tick, "frames_captured": f.seq - first.seq + 1, "dropped": cam.dropped_at_read - dropped0,
            "detected": detected, "proc_ms_max": float(np.max(proc)),
            "frame_gap_ms_max": float(gaps.max()) if len(gaps) else math.nan}


def run(cam: C.Camera, cfg: D.TargetConfig, gate: S.LaserGate, switch: P.PCA9685LaserSwitch, arm,
        reader: P.PCA9685Reader, calib: dict, cam_log: RunLogger, gate_log: RunLogger, seconds: float,
        on_change=print, watchdog_s: float = None, out: Optional[dict] = None) -> dict:
    """Run until `seconds` after the first frame. The caller holds the LaserGuard around this.

    The result goes into `out` (a new dict if None) and is returned. The control counters go in on
    every way out, an exception or Ctrl-C included, so the caller can still judge the run."""
    out = {} if out is None else out
    first = cam.read_latest(timeout=FIRST_FRAME_TIMEOUT_S)
    if first is None:
        raise RuntimeError(f"no frame within {FIRST_FRAME_TIMEOUT_S} s")
    t0 = first.t_ns / 1e9
    ctrl = Control(gate, switch, arm, reader, calib, gate_log, t0, on_change=on_change)
    tracker = K.TargetTracker(KALMAN)
    stop = threading.Event()
    trips = {"trips": 0, "errors": []}
    threads = [threading.Thread(target=ctrl.loop, args=(stop,), name="control", daemon=True),
               threading.Thread(target=watchdog, args=(ctrl, gate, stop, watchdog_s or L.SAFETY_WATCHDOG_S, trips),
                                name="watchdog", daemon=True)]
    for th in threads:
        th.start()
    try:
        out.update(vision(cam, cfg, tracker, ctrl, cam_log, first, t0, t0 + seconds, cam.dropped_at_read))
    finally:
        try:
            gate.close("run end")                   # OFF for good before the threads stop
        finally:
            stop.set()
            for th in threads:
                th.join(timeout=1.0)
            out.update({"control_ticks": ctrl.tick_n, "control_on_ticks": ctrl.on_ticks,
                        "control_dt_max_ms": round(ctrl.dt_max * 1e3, 2),
                        "readback_disagreements": ctrl.disagreements, "closed_mid_tick": ctrl.closed_mid_tick,
                        "watchdog_trips": trips["trips"], "watchdog_errors": trips["errors"],
                        "control_error": repr(ctrl.error) if ctrl.error else None,
                        "control_error_off": repr(ctrl.error_off) if ctrl.error_off else None,
                        "tracker": dict(tracker.stats), "t0_monotonic_s": t0})
    return out


def gate_summary(gate: S.LaserGate, switch: P.PCA9685LaserSwitch, arm) -> dict:
    return {"off_events": dict(gate.off_events), "blocked_ticks": dict(gate.blocked_ticks),
            "audit": [(round(a.t, 3), a.kind, a.detail) for a in gate.audit],
            "switch_writes": switch.writes, "switch_readback_mismatches": switch.readback_mismatches,
            "arm_reads": getattr(arm, "reads", None), "arm_errors": getattr(arm, "errors", None)}


def verdict(summary: dict) -> list:
    """Why the run fails, [] = PASS. Missing counters fail too: a PASS needs the control loop to have
    run (ticks > 0) and its counters to be there (AGENTS.md 5-4)."""
    problems = []
    if summary.get("exit") not in ("normal", "interrupted"):
        problems.append(f"exit {summary.get('exit')}")
    ticks = summary.get("control_ticks")
    if not isinstance(ticks, int) or ticks <= 0:
        problems.append(f"control ticks {ticks}")
    if summary.get("readback_disagreements") != 0:
        problems.append(f"read-back disagreements {summary.get('readback_disagreements')}")
    if summary.get("switch_readback_mismatches") != 0:
        problems.append(f"switch read-back mismatches {summary.get('switch_readback_mismatches')}")
    if summary.get("ch15_at_exit") != "OFF":
        problems.append(f"ch15 at exit {summary.get('ch15_at_exit')}")
    if summary.get("control_error"):
        problems.append(f"control error {summary['control_error']}")
    if summary.get("cleanup_errors"):
        problems.append(f"cleanup errors {summary['cleanup_errors']}")
    return problems


def fake_chip(calib: dict) -> P.FakeBus:
    """An awake chip at the servo rate whose ch0 / ch1 hold the boresight pulses of `calib`."""
    bus = P.FakeBus()
    reader = P.PCA9685Reader(bus)
    bus.regs[P.MODE1], bus.regs[P.MODE2], bus.regs[P.PRE_SCALE] = P.MODE1_AWAKE, 0x04, reader.prescale
    for ch, axis in ((P.PAN_CH, "pan"), (P.TILT_CH, "tilt")):
        counts = round(calib[axis]["us_ref"] / reader.tick_us)
        bus.regs[P.led_reg(ch):P.led_reg(ch) + 4] = [0, 0, counts & 0xFF, counts >> 8]
    return bus


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--run-id", required=True)
    p.add_argument("--seconds", type=float, default=60.0)
    p.add_argument("--out", default=None, help="log folder (default logs/runs)")
    p.add_argument("--fake", action="store_true", help="synthetic camera, in-memory chip and arm switch")
    p.add_argument("--fake-chip", action="store_true", help="real camera; in-memory chip and arm switch")
    p.add_argument("--width", type=int, default=1280)
    p.add_argument("--height", type=int, default=720)
    p.add_argument("--fps", type=int, default=60)
    p.add_argument("--exposure-us", type=int, help="fixed exposure [us] (required with the real camera)")
    p.add_argument("--gain", type=float, help="fixed analog gain, >= 1 (required with the real camera)")
    p.add_argument("--sensor-mode", type=int, default=None)
    p.add_argument("--hsv-low", type=int, nargs=3, default=list(D.ASSUMED.hsv_low))
    p.add_argument("--hsv-high", type=int, nargs=3, default=list(D.ASSUMED.hsv_high))
    p.add_argument("--min-area", type=float, default=D.ASSUMED.min_area_px)
    p.add_argument("--max-area", type=float, default=D.ASSUMED.max_area_px)
    p.add_argument("--min-circularity", type=float, default=D.ASSUMED.min_circularity)
    p.add_argument("--min-solidity", type=float, default=D.ASSUMED.min_solidity)
    a = p.parse_args(argv)
    if not a.fake and (a.exposure_us is None or a.gain is None):
        p.error("--exposure-us and --gain are required with the real camera")
    if not (a.seconds > 0 and math.isfinite(a.seconds)):
        p.error("--seconds must be > 0")
    return a


def main(argv=None) -> int:
    a = parse_args(argv)
    calib = CAL.load_laser_calib()
    if calib is None:
        print("No hw/laser_calib.json: run tools/laser_align.py first.")
        return 1
    cfg = D.TargetConfig(hsv_low=tuple(a.hsv_low), hsv_high=tuple(a.hsv_high), min_area_px=a.min_area,
                         max_area_px=a.max_area, min_circularity=a.min_circularity, min_solidity=a.min_solidity)
    fake_io = a.fake or a.fake_chip
    if a.fake:
        cx, cy = a.width / 2, a.height / 2
        backend = C.FakeBackend(width=a.width, height=a.height, fps=float(a.fps), radius_px=40.0, noise_std=3.0,
                                path=lambda t: (cx + 150 * math.cos(2 * math.pi * t / 3), cy + 100 * math.sin(2 * math.pi * t / 3)))
    else:
        backend = C.GStreamerBackend(width=a.width, height=a.height, fps=a.fps, exposure_ns=a.exposure_us * 1000,
                                     gain=a.gain, sensor_mode=a.sensor_mode)
    if fake_io:
        bus = fake_chip(calib)
        arm = ArmSwitch(gpio=FakeGPIO(level=1))
    else:
        if not P.on_jetson():
            print("Not a Jetson: use --fake.")
            return 1
        bus = P.open_bus()
        arm = ArmSwitch()
    reader = P.PCA9685Reader(bus)
    switch = P.PCA9685LaserSwitch(bus)
    cv2.setNumThreads(OPENCV_THREADS)
    sys.setswitchinterval(GIL_SWITCH_INTERVAL_S)
    i2c_pm = None if fake_io else P.bus_runtime_pm()
    cfg_safety = S.SafetyConfig.from_limits()
    unset = [n for n in ("LASER_PAN_DEG", "LASER_TILT_DEG", "LASER_WORK_AREA_MM") if getattr(L, n) is None]
    if CAL.LASER_PIVOT_XY_MM is None:
        unset.append("calib LASER_PIVOT_XY_MM")
    gate = S.LaserGate(switch, cfg_safety)          # writes ch15 OFF first
    snap = reader.snapshot((P.PAN_CH, P.TILT_CH))
    print(f"ch15 OFF; chip awake {snap['awake']}, held pulses pan {snap['pulses'][P.PAN_CH]} us, "
          f"tilt {snap['pulses'][P.TILT_CH]} us; arm pin {arm.raw()}; OpenCV threads {cv2.getNumThreads()}")
    if not fake_io and i2c_pm != "on":
        print(f"WARNING: I2C bus {P.BUS} runtime PM is {i2c_pm!r}, not 'on': the 100 Hz gate log will likely be "
              "VOID (gaps > 15 ms). Fix (until reboot): echo on | sudo tee "
              "/sys/devices/platform/bus@0/c250000.i2c/power/control")
    if unset:
        print(f"Not set yet: {', '.join(unset)} -> ch15 stays OFF all run (reasons limits_unset / outside_work_area).")
    print("Before reaching into the work area: arm switch OFF (or unplug the laser). Ctrl-C ends the run (ch15 OFF).")
    cam = C.Camera(backend)
    cam_log = gate_log = None
    summary = {"exit": "error"}
    partial = {}                                     # run() fills it on every way out
    settings = {"tool": "tools/laser_gate_run.py", "seconds": a.seconds, "camera": cam.settings,
                "detector": cfg.as_dict(), "fake": a.fake, "fake_chip": a.fake_chip,
                "kalman": KALMAN.__dict__, "safety": cfg_safety.__dict__, "calib": calib,
                "laser_to_board_mm": CAL.LASER_TO_BOARD_MM, "laser_pivot_xy_mm": CAL.LASER_PIVOT_XY_MM,
                "control_period_s": CONTROL_PERIOD_S, "arm_pin": L.ARM_SENSE_PIN, "arm_stable_reads": L.ARM_STABLE_READS,
                "opencv_threads": cv2.getNumThreads(), "gil_switch_interval_s": sys.getswitchinterval(),
                "i2c_runtime_pm": i2c_pm,
                "chip_reads_per_tick": "snapshot (block MODE1..LED1 + PRE_SCALE) + ch15 block"}
    try:
        with S.LaserGuard(gate):
            cam_log = RunLogger(f"{a.run_id}-cam", out_dir=a.out, extra_fields=CAM_FIELDS, settings=settings)
            gate_log = RunLogger(f"{a.run_id}-gate", out_dir=a.out, extra_fields=GATE_FIELDS, settings=settings)
            result = run(cam, cfg, gate, switch, arm, reader, calib, cam_log, gate_log, a.seconds, out=partial)
            summary = {**result, "exit": "normal"}
    except KeyboardInterrupt:
        summary = {**partial, "exit": "interrupted"}
    except Exception as e:                           # noqa: BLE001 -- recorded, then exit 1
        summary = {**partial, "exit": f"error {type(e).__name__}: {e}"}
    finally:
        cleanup_errors = []
        for step in (lambda: gate.close("tool exit"), switch.close, cam.close):
            try:
                step()
            except Exception as e:                   # noqa: BLE001 -- finish the cleanup, report at the end
                cleanup_errors.append(repr(e))
        summary["cleanup_errors"] = cleanup_errors
        summary.update(gate_summary(gate, switch, arm))
        try:
            st = switch.state()                      # full OFF wins over full ON (datasheet): that is the output
            summary["ch15_at_exit"] = ("OFF" if st["full_off"] else "NOT OFF") + ("" if not st["full_on"] else f" {st}")
        except Exception as e:                       # noqa: BLE001
            summary["ch15_at_exit"] = f"unknown ({e!r})"
        arm.close()
        for lg in (cam_log, gate_log):
            if lg is not None:
                lg.close(summary)
        if not fake_io:
            bus.close()
    problems = verdict(summary)
    ok = not problems
    for lg in (cam_log, gate_log):
        if lg is not None:
            print(lg.csv_path)
    print(f"{'PASS' if ok else 'FAIL'}  exit {summary['exit']}, control ticks {summary.get('control_ticks')}, "
          f"ON ticks {summary.get('control_on_ticks')}, read-back disagreements {summary.get('readback_disagreements')}, "
          f"watchdog trips {summary.get('watchdog_trips')}, OFF at run end mid-tick {summary.get('closed_mid_tick')}, "
          f"ch15 at exit {summary['ch15_at_exit']}")
    if problems:
        print("FAIL because: " + "; ".join(problems))
    print(f"OFF switches by reason: {summary['off_events']}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
