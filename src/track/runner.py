"""The threaded tracking loop shared by tools/track_run.py and tools/aim_calib.py (docs/design/17 section 4).

  vision    newest frame -> laser spot (ROI around the predicted spot, only while ch15 is ON) -> spot painted
            out of the ball -> ball detector -> Kalman [px] -> predictor.observe -> snapshots; one cam-log row
  control   every 1 / control_hz: desired angles (a `Policy`) -> ServoCommander (limits, ramp, pulses) ->
            SafetyState(commanded angles, calib.laser_aim_mm of them, track) -> LaserGate -> ch15 read back;
            one ctrl-log row
  watchdog  no control tick for SAFETY_WATCHDOG_S -> gate.trip (latched until the arm goes OFF then ON)
The caller holds S.LaserGuard around run(); run() closes the gate before the threads stop.
"""

from __future__ import annotations

import math
import threading
import time
from collections import deque
from dataclasses import dataclass
from typing import Optional

import numpy as np

from hw import limits as L
from src import camera as C
from src import detect_target as D
from src import kalman as K
from src import safety as S
from src.sensing import calib as CAL
from src.track import spot as SP
from src.track.controller import SpotObs

FIRST_FRAME_TIMEOUT_S = 5.0
SPOT_ROI_MAX_FACTOR = 4          # the widened spot ROI radius stays <= this x spot_roi_px (time per frame)
STALL_TIMEOUT_S = 1.0
WATCHDOG_POLL_S = 0.005
from src.track.config import KALMAN_PX as KALMAN  # noqa: E402

CAM_FIELDS = ("seq", "dropped", "diameter_px", "hits", "pos_std_mm", "kf_u", "kf_v", "kf_vu", "kf_vv",
              "spot_u", "spot_v", "spot_detected", "spot_peak", "spot_roi_u", "spot_roi_v", "err_px", "err_mm",
              "hit", "spot_ms", "spot_roi_r")
CTRL_FIELDS = ("target_u", "target_v", "src", "h_ms", "res_u", "res_v", "des_pan_deg", "des_tilt_deg",
               "cmd_pan_us", "cmd_tilt_us", "clipped", "wrote", "fb_e_pan", "fb_e_tilt", "i_pan", "i_tilt",
               "armed", "aim_x_mm", "aim_y_mm", "hits", "pos_std_mm", "det_age_ms", "decision_on", "reasons",
               "ch15_on", "latched", "phase")


@dataclass(frozen=True)
class GateTrack:
    hits: int = 0
    pos_std_mm: Optional[float] = None
    last_hit_t: Optional[float] = None


class Policy:
    """Gives the desired (pan, tilt) each tick. track_run: predictor + controller; aim_calib: a schedule."""
    phase = ""

    def desired(self, now: float, dt: float, runner: "Runner") -> tuple:
        raise NotImplementedError

    def info(self) -> dict:
        return {}

    def done(self, now: float) -> bool:
        return False


def _r(v, nd=3):
    return None if v is None else round(float(v), nd)


class Runner:
    def __init__(self, *, cam: C.Camera, det_cfg: D.TargetConfig, gate: S.LaserGate, switch, arm, commander,
                 policy: Policy, predictor, cam_log, ctrl_log, beam: bool, control_hz: float = 100.0,
                 spot_cfg: SP.SpotConfig = SP.SpotConfig(), spot_roi_px: int = 80, aim_map=None,
                 mask_spot: bool = True, on_change=print, spot_lag_s: float = 0.0, preview=None) -> None:
        self.cam, self.det_cfg, self.gate, self.switch, self.arm = cam, det_cfg, gate, switch, arm
        self.cmdr, self.policy, self.pred = commander, policy, predictor
        self.cam_log, self.ctrl_log, self.beam = cam_log, ctrl_log, beam
        self.period = 1.0 / control_hz
        self.spot_cfg, self.spot_roi_px, self.aim, self.mask_spot = spot_cfg, spot_roi_px, aim_map, mask_spot
        # A frame shows the spot where the command of about spot_lag_s earlier sent the servos (the L of
        # docs/design/07 section 4: camera + servo delay). The ROI covers that command and the current one.
        self.spot_lag_s = spot_lag_s
        self.preview = preview                  # src/track/preview.Preview or None (display only)
        self.last_reasons: tuple = ()
        self.last_src = None
        self._cmd_hist: deque = deque(maxlen=max(10, int(4.0 * control_hz)))   # (t, pan, tilt), 4 s
        self._hist_lock = threading.Lock()
        self.on_change = on_change
        self.tracker = K.TargetTracker(KALMAN)
        self.gtrack = GateTrack()
        self.spot: Optional[SpotObs] = None
        self.cmd_deg = tuple(commander.pos)
        self.t0 = None
        self.tick_n = 0
        self.last_tick_t: Optional[float] = None
        self.dt_max = 0.0
        self.disagreements = 0
        self.closed_mid_tick = 0                    # decided ON, then the run end closed the gate before the read-back
        self.on_ticks = 0
        self.error: Optional[BaseException] = None
        self.stats = {"frames": 0, "detected": 0, "spots": 0, "spot_frames_on": 0, "on_ball_frames": 0,
                      "err_px": [], "err_mm": [],
                      "hits": 0, "proc_ms": [], "spot_ms": []}
        self._last_on = None
        self._last_armed = None
        self._last_d = None

    # ------------------------------------------------------------------ control
    def tick(self) -> None:
        p0 = time.perf_counter()
        now = time.monotonic()
        dt = self.period if self.last_tick_t is None else max(1e-4, now - self.last_tick_t)
        desired = self.policy.desired(now, dt, self)
        out = self.cmdr.step(now, dt, desired)
        sync = getattr(self.policy, "sync", None)
        if sync is not None:
            sync(out)                                   # the servo stage's result: angles, clipped axes, ramp lag
        self.cmd_deg = (out["pan_deg"], out["tilt_deg"])
        with self._hist_lock:
            self._cmd_hist.append((now, out["pan_deg"], out["tilt_deg"]))
        armed_raw = self.arm.armed()
        armed = armed_raw if self.beam else False          # --beam off: the gate sees the arm OFF
        aim = CAL.laser_aim_mm(out["pan_deg"], out["tilt_deg"])
        g = self.gtrack
        d = self.gate.update(S.SafetyState(
            now=now, armed=armed, pan_deg=out["pan_deg"], tilt_deg=out["tilt_deg"], aim_xy_mm=aim,
            consecutive_detections=g.hits, pos_std_mm=g.pos_std_mm, last_detection_t=g.last_hit_t, last_loop_t=now))
        st = self.switch.state()
        ch15_on = st["full_on"] and not st["full_off"]
        if ch15_on != d.on:
            if d.on and not ch15_on and self.gate.closed is not None:
                self.closed_mid_tick += 1           # run end (main thread) wrote OFF mid-tick: not a fault
            else:
                self.disagreements += 1
        self.on_ticks += d.on
        if self.last_tick_t is not None:
            self.dt_max = max(self.dt_max, now - self.last_tick_t)
        self.last_tick_t = now
        info = self.policy.info()
        self.last_reasons, self.last_src = tuple(d.reasons), info.get("src")      # for the preview
        snap = self.pred.snap if self.pred is not None else None
        row = {"t": now - self.t0, "tick": self.tick_n,
               "frame_ts": None if snap is None or snap.frame_t is None else snap.frame_t - self.t0,
               "u_px": None, "v_px": None, "detected": g.hits > 0,
               "pan_deg": _r(out["pan_deg"]), "tilt_deg": _r(out["tilt_deg"]), "laser_on": d.on,
               "des_pan_deg": _r(out["des_pan_deg"]), "des_tilt_deg": _r(out["des_tilt_deg"]),
               "cmd_pan_us": _r(out["cmd_pan_us"], 1), "cmd_tilt_us": _r(out["cmd_tilt_us"], 1),
               "clipped": out["clipped"], "wrote": out["wrote"], "armed": armed_raw,
               "aim_x_mm": None if aim is None else round(aim[0], 1), "aim_y_mm": None if aim is None else round(aim[1], 1),
               "hits": g.hits, "pos_std_mm": _r(g.pos_std_mm),
               "det_age_ms": None if g.last_hit_t is None else round((now - g.last_hit_t) * 1e3, 1),
               "decision_on": d.on, "reasons": "|".join(d.reasons), "ch15_on": ch15_on,
               "latched": self.gate.latched or "", "phase": self.policy.phase}
        row.update({k: v for k, v in info.items() if k in CTRL_FIELDS or k in ("u_px", "v_px")})
        row["proc_ms"] = round((time.perf_counter() - p0) * 1e3, 3)
        self.ctrl_log.log(row)
        self.tick_n += 1
        if armed_raw != self._last_armed:
            self.on_change(f"[{now - self.t0:7.2f} s] arm switch {'ON' if armed_raw else 'OFF'}"
                           + ("" if self.beam else " (beam off: the gate is told OFF)"))
            self._last_armed = armed_raw
        if d.on != self._last_on:
            self.on_change(f"[{now - self.t0:7.2f} s] ch15 {'ON' if d.on else 'OFF'}"
                           + ("" if d.on else f"  ({', '.join(d.reasons)})"))
            self._last_on = d.on

    def control_loop(self, stop: threading.Event) -> None:
        nxt = time.monotonic()
        try:
            while not stop.is_set():
                self.tick()
                nxt += self.period
                delay = nxt - time.monotonic()
                if delay > 0:
                    stop.wait(delay)
                else:
                    nxt = time.monotonic()
        except BaseException as e:                 # noqa: B902
            self.error = e
            try:
                self.gate.trip(time.monotonic(), f"control thread {type(e).__name__}")
            except Exception:                      # noqa: BLE001
                pass

    def watchdog(self, stop: threading.Event, limit_s: float, counter: dict) -> None:
        while not stop.wait(WATCHDOG_POLL_S):
            last, now = self.last_tick_t, time.monotonic()
            if last is not None and now - last > limit_s and self.gate.latched is None:
                counter["trips"] += 1
                try:
                    self.gate.trip(now, f"watchdog: no control tick for {(now - last) * 1e3:.0f} ms")
                except Exception as e:             # noqa: BLE001
                    counter["errors"].append(repr(e))
                self.on_change(f"[{now - self.t0:7.2f} s] WATCHDOG trip: ch15 OFF (latched)")

    # ------------------------------------------------------------------ vision
    def cmd_at(self, t: float) -> tuple:
        """The commanded (pan, tilt) in force at time t: the last one sent at or before t (the oldest kept
        if t is earlier, the current one if none is kept yet)."""
        with self._hist_lock:
            hist = list(self._cmd_hist)
        if not hist:
            return self.cmd_deg
        best = hist[0]
        for h in hist:
            if h[0] > t:
                break
            best = h
        return best[1], best[2]

    def spot_roi(self, t: float, img_shape) -> tuple:
        """(centre, radius) of the spot search for a frame of time t. With an aim map: the disc around the
        pixels of the command at t - spot_lag_s and of the current command, radius spot_roi_px beyond both
        (capped at SPOT_ROI_MAX_FACTOR x). spot_lag_s = 0 gives the plain disc around the current command.
        Without a map (aim_calib): the whole frame."""
        if self.aim is None:
            return (img_shape[1] / 2, img_shape[0] / 2), max(img_shape[:2])
        u1, v1 = self.aim.pixel(*self.cmd_deg)
        u0, v0 = self.aim.pixel(*self.cmd_at(t - self.spot_lag_s)) if self.spot_lag_s > 0 else (u1, v1)
        half = 0.5 * math.hypot(u1 - u0, v1 - v0)
        r = min(self.spot_roi_px + half, SPOT_ROI_MAX_FACTOR * self.spot_roi_px)
        return ((u0 + u1) / 2, (v0 + v1) / 2), int(math.ceil(r))

    def frame(self, f: C.Frame) -> None:
        p0 = time.perf_counter()
        t = f.t_ns / 1e9
        img = f.image
        spot, roi_c, radius, spot_ms = None, None, None, None
        laser_on = self.gate.on or self.switch.on
        if laser_on:
            s0 = time.perf_counter()
            roi_c, radius = self.spot_roi(t, img.shape)
            spot = (SP.detect_spot_whole(img, self.spot_cfg) if self.aim is None       # aim_calib: no map yet
                    else SP.detect_spot(img, roi_c, radius, self.spot_cfg))
            spot_ms = (time.perf_counter() - s0) * 1e3
            self.stats["spot_frames_on"] += 1
            self.stats["spot_ms"].append(spot_ms)
        last = self.pred.snap if self.pred is not None else None
        if spot is not None and self.mask_spot and last is not None and last.last_det_uv is not None:
            img = SP.paint_out(img, spot, last.last_det_uv, last.diameter_px)
        d = D.detect(img, self.det_cfg)
        st = self.tracker.step(t, (d.u, d.v) if d is not None else None)
        diam = d.diameter_px if d is not None else self._last_d
        self._last_d = diam
        pos_std = None
        if st.estimate is not None and diam:
            pos_std = CAL.ball_px_to_mm(max(st.estimate.pos_std), diam)
        snap = self.pred.observe(t, (d.u, d.v) if d is not None else None, diam, self.tracker)
        self.gtrack = GateTrack(hits=st.consecutive_hits, pos_std_mm=pos_std, last_hit_t=st.last_hit_t)
        if laser_on and d is not None:
            self.stats["on_ball_frames"] += 1      # the error could be measured here: spot found or missed
        err_px = err_mm = hit = None
        if spot is not None:
            self.stats["spots"] += 1
            self.spot = SpotObs(t=t, uv=(spot.u, spot.v), ball_uv=(d.u, d.v) if d is not None else None)
            if d is not None:
                err_px = math.hypot(spot.u - d.u, spot.v - d.v)
                err_mm = CAL.ball_px_to_mm(err_px, d.diameter_px)
                hit = err_mm is not None and err_mm <= CAL.HIT_RADIUS_MM    # r = 20 mm (AGENTS.md section 0)
                self.stats["err_px"].append(err_px)
                self.stats["err_mm"].append(err_mm)
                self.stats["hits"] += hit
        ms = (time.perf_counter() - p0) * 1e3
        self.stats["frames"] += 1
        self.stats["detected"] += d is not None
        self.stats["proc_ms"].append(ms)
        x = snap.x_post
        hook = getattr(self.policy, "on_frame", None)
        if hook is not None:
            hook(t, spot, d, self)
        self.cam_log.log({
            "t": time.monotonic() - self.t0, "tick": self.stats["frames"] - 1, "frame_ts": t - self.t0,
            "u_px": None if d is None else d.u, "v_px": None if d is None else d.v, "detected": d is not None,
            "pan_deg": _r(self.cmd_deg[0]), "tilt_deg": _r(self.cmd_deg[1]), "laser_on": self.gate.on,
            "proc_ms": round(ms, 3), "seq": f.seq, "dropped": self.cam.dropped_at_read - self._dropped0,
            "diameter_px": None if d is None else d.diameter_px, "hits": st.consecutive_hits, "pos_std_mm": _r(pos_std),
            "kf_u": None if x is None else _r(x[0, 0]), "kf_v": None if x is None else _r(x[1, 0]),
            "kf_vu": None if x is None else _r(x[0, 1]), "kf_vv": None if x is None else _r(x[1, 1]),
            "spot_u": None if spot is None else _r(spot.u), "spot_v": None if spot is None else _r(spot.v),
            "spot_detected": spot is not None, "spot_peak": None if spot is None else _r(spot.peak, 1),
            "spot_roi_u": None if roi_c is None else _r(roi_c[0], 1), "spot_roi_v": None if roi_c is None else _r(roi_c[1], 1),
            "err_px": _r(err_px), "err_mm": _r(err_mm), "hit": hit, "spot_ms": _r(spot_ms), "spot_roi_r": radius})
        if self.preview is not None:                # the same values as the row above, drawn on the raw frame
            self.preview.offer(f.image, {
                "t": t - self.t0, "ball": None if d is None else (d.u, d.v, d.diameter_px),
                "kf": None if x is None else (x[0, 0], x[1, 0]), "spot": None if spot is None else (spot.u, spot.v),
                "roi": None if roi_c is None else (roi_c, radius), "laser_on": self.gate.on,
                "reasons": self.last_reasons, "src": self.last_src, "cmd_deg": self.cmd_deg,
                "cmd_px": None if self.aim is None else self.aim.pixel(*self.cmd_deg)})

    # ------------------------------------------------------------------ run
    def run(self, seconds: float, watchdog_s: float = None) -> dict:
        first = self.cam.read_latest(timeout=FIRST_FRAME_TIMEOUT_S)
        if first is None:
            raise RuntimeError(f"no frame within {FIRST_FRAME_TIMEOUT_S} s")
        self.t0 = first.t_ns / 1e9
        self._dropped0 = self.cam.dropped_at_read
        end = self.t0 + seconds
        stop = threading.Event()
        trips = {"trips": 0, "errors": []}
        threads = [threading.Thread(target=self.control_loop, args=(stop,), name="control", daemon=True),
                   threading.Thread(target=self.watchdog, args=(stop, watchdog_s or L.SAFETY_WATCHDOG_S, trips),
                                    name="watchdog", daemon=True)]
        for th in threads:
            th.start()
        f = first
        exit_reason = "time"
        try:
            while True:
                if self.error is not None:
                    raise RuntimeError(f"control thread failed: {self.error!r}")
                self.frame(f)
                now = time.monotonic()
                if now >= end:
                    break
                if self.policy.done(now):
                    exit_reason = "policy done"
                    break
                nxt = self.cam.read_latest(newer_than=f.seq, timeout=STALL_TIMEOUT_S)
                if nxt is None:
                    if self.cam.ended:
                        exit_reason = "camera ended"
                        break
                    raise RuntimeError(f"camera stalled: no new frame for {STALL_TIMEOUT_S} s after seq {f.seq}")
                f = nxt
        finally:
            try:
                self.gate.close("run end")
            finally:
                stop.set()
                for th in threads:
                    th.join(timeout=1.0)
        s = self.stats
        e_px, e_mm = np.array(s["err_px"]), np.array(s["err_mm"])
        return {"stop": exit_reason, "frames": s["frames"], "detected": s["detected"], "spot_frames_on": s["spot_frames_on"],
                "spots": s["spots"], "err_pairs": int(len(e_px)), "laser_on_ball_frames": s["on_ball_frames"],
                # laser ON and ball found but no spot: these frames are not in err_* / hit_rate (count them)
                "spot_missed_on_ball": s["on_ball_frames"] - int(len(e_px)),
                "err_rms_px": float(np.sqrt(np.mean(e_px ** 2))) if len(e_px) else None,
                "err_max_px": float(e_px.max()) if len(e_px) else None,
                "err_rms_mm": float(np.sqrt(np.mean(e_mm ** 2))) if len(e_mm) else None,
                "hit_rate": s["hits"] / len(e_px) if len(e_px) else None,
                "proc_ms_mean": float(np.mean(s["proc_ms"])), "proc_ms_max": float(np.max(s["proc_ms"])),
                "spot_ms_mean": float(np.mean(s["spot_ms"])) if s["spot_ms"] else None,
                "control_ticks": self.tick_n, "control_on_ticks": self.on_ticks,
                "control_dt_max_ms": round(self.dt_max * 1e3, 2), "readback_disagreements": self.disagreements,
                "closed_mid_tick": self.closed_mid_tick,
                "watchdog_trips": trips["trips"], "watchdog_errors": trips["errors"],
                "control_error": repr(self.error) if self.error else None, "tracker": dict(self.tracker.stats),
                "servo_writes": self.cmdr.writes, "servo_clipped_ticks": self.cmdr.clipped_ticks,
                "t0_monotonic_s": self.t0}
