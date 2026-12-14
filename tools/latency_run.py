#!/usr/bin/env python3
"""Command -> laser spot delay: the `latency_ms` of the tracker, measured with step commands (AGENTS.md
section 8: the video -> actuation latency is measured, not estimated from the FPS; docs/design/07 section 4).

    .venv/bin/python tools/latency_run.py --run-id R --beam on --exposure-us 2000 --gain 8 --sensor-mode 4 \\
        --hsv-low 0 120 40 --hsv-high 20 255 254 --max-area 40000
    .venv/bin/python tools/latency_run.py --analyze R                  (again from logs/runs/R-ctrl / -cam)
    .venv/bin/python tools/latency_run.py --run-id sim --fake --beam on --out /tmp/lat

The laser steps back and forth on one axis at a time (pan, then tilt) between centre -/+ amplitude / 2,
--n-steps times each, holding --hold-s at each end, at the tracker's ramp (hw/limits.py
LASER_TRACK_MAX_SPEED_DEG_S / _ACC_DEG_S2, the same command shape a moving target gets). For each step:
  command   the written pulses (PCA9685 writes at the control ticks, ctrl log `wrote`, `cmd_*_us`) as a
            fraction of the step; a level is reached at the first write at or past it
  spot      the spot (cam log) projected on the line from its median position before the step to its
            median position at the end of the hold, as a fraction; a level is crossed linearly between
            frames; a frame's time is `frame_ts`, when the camera read returned (the time the tracker uses)
  L10 / L50 / L90 = spot time - command time at 10 / 50 / 90 % of the step
So L is the servo response plus the camera's capture -> read delay, which is what
src/track/predictor.py adds to the command time (h = now + latency - frame_t). ASSUMED: L50 is the value
for TrackConfig.latency_ms (the delay a ramp-limited command meets).
The beam is switched only by the gate (ball tracked, aim point in the work area, arm ON): the ball must be
in view and still (the mover holding its start pose), and the step points must be away from it (the
defaults put the spot near image (724, 276) on the 2026-12-12 aim map, the mover's start pose near (207, 184)).
PASS = at least half of the steps (and >= 3) measured on each axis and ch15 OFF at exit.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from hw import limits as L                        # noqa: E402
from src import safety as S                       # noqa: E402
from src.logger import RunLogger                  # noqa: E402
from src.sensing import calib as CAL              # noqa: E402
from src.track import build as B                  # noqa: E402
from src.track import rig as R                    # noqa: E402
from src.track import runner as RU                # noqa: E402
from src.sensing.calib import AIM_MAP_PATH, AimMap  # noqa: E402
from src.track.config import TrackConfig          # noqa: E402
from src.track.predictor import Predictor         # noqa: E402
from src.track.servo_cmd import ServoCommander, angle_limits  # noqa: E402

LEVELS = (0.1, 0.5, 0.9)
ENDS_S = 0.2              # spot medians: this long before the step, and at the end of the hold
MIN_END_SPOTS = 5
MIN_STEP_PX = 15.0
MIN_COVER = 0.8           # share of the frames in a step that must show the spot
AXES = ("pan", "tilt")


class StepPolicy(RU.Policy):
    """settle at the low end of pan, pan high / low n times, settle at the low end of tilt, tilt n times."""

    def __init__(self, center, amp, hold_s, n, settle_s) -> None:
        cp, ct = center
        h = amp / 2.0
        s = [("settle-pan", (cp - h, ct), settle_s)]
        s += [(f"pan{k:02d}", (cp + h if k % 2 == 0 else cp - h, ct), hold_s) for k in range(n)]
        s += [("settle-tilt", (cp, ct - h), settle_s)]
        s += [(f"tilt{k:02d}", (cp, ct + h if k % 2 == 0 else ct - h), hold_s) for k in range(n)]
        self.sched = s
        self.total = sum(d for _, _, d in s)
        self.t0 = None
        self.phase = s[0][0]

    def desired(self, now, dt, runner):
        if self.t0 is None:
            self.t0 = now
        el = now - self.t0
        for name, tgt, dur in self.sched:
            if el < dur:
                self.phase = name
                return tgt
            el -= dur
        self.phase = "done"
        return self.sched[-1][1]

    def done(self, now):
        return self.t0 is not None and now - self.t0 >= self.total

    def info(self):
        return {"target_u": None, "target_v": None, "src": self.phase}


def targets(center, amp):
    cp, ct = center
    h = amp / 2.0
    return [(cp - h, ct), (cp + h, ct), (cp, ct - h), (cp, ct + h)]


def _f(x):
    try:
        v = float(x)
        return v if math.isfinite(v) else None
    except (TypeError, ValueError):
        return None


def _on(x) -> bool:
    return str(x).strip() in ("1", "True", "true")


def _cross(ts, fs, q):
    """First time the series fs reaches q, linear between samples; None if it never does."""
    for j in range(len(fs)):
        if fs[j] >= q:
            if j == 0:
                return None                           # already past q before the step: not a crossing
            return ts[j - 1] + (q - fs[j - 1]) / (fs[j] - fs[j - 1]) * (ts[j] - ts[j - 1])
    return None


def analyze(ctrl_csv, cam_csv, hold_s, fps) -> dict:
    """Per-step delays from the two logs of a run (see the module docstring)."""
    ctrl = list(csv.DictReader(open(ctrl_csv)))
    cam = list(csv.DictReader(open(cam_csv)))
    writes = [(float(r["t"]), _f(r["cmd_pan_us"]), _f(r["cmd_tilt_us"])) for r in ctrl if _on(r["wrote"])]
    spots = [(float(r["frame_ts"]), float(r["spot_u"]), float(r["spot_v"]))
             for r in cam if _on(r["spot_detected"]) and _f(r["frame_ts"]) is not None]
    st = np.array([s[0] for s in spots]) if spots else np.zeros(0)
    suv = np.array([s[1:] for s in spots]) if spots else np.zeros((0, 2))
    steps, skipped = [], []
    prev = None
    for r in ctrl:
        ph = r["phase"]
        if ph != prev and ph[:3] in ("pan", "til") and not ph.startswith("settle"):
            axis = "pan" if ph.startswith("pan") else "tilt"
            ai = 1 if axis == "pan" else 2
            t_sw = float(r["t"])
            t_end = t_sw + hold_s
            before = [w for w in writes if w[0] < t_sw and w[ai] is not None]
            during = [w for w in writes if t_sw <= w[0] <= t_end and w[ai] is not None]
            why = None
            if not before or not during:
                why = "no writes around the step"
            else:
                u0, u1 = before[-1][ai], during[-1][ai]
                if abs(u1 - u0) < 1.0:
                    why = "command did not change"
            if why is None:
                k0 = (st >= t_sw - ENDS_S) & (st < t_sw)
                k1 = (st >= t_end - ENDS_S) & (st <= t_end)
                if k0.sum() < MIN_END_SPOTS or k1.sum() < MIN_END_SPOTS:
                    why = f"spot before / after: {int(k0.sum())} / {int(k1.sum())} frames (< {MIN_END_SPOTS})"
            if why is None:
                s0, s1 = np.median(suv[k0], axis=0), np.median(suv[k1], axis=0)
                d = s1 - s0
                if float(np.hypot(*d)) < MIN_STEP_PX:
                    why = f"spot moved {float(np.hypot(*d)):.1f} px (< {MIN_STEP_PX:g})"
            if why is None:
                kw = (st >= t_sw) & (st <= t_end)
                cover = kw.sum() / max(1.0, hold_s * fps)
                if cover < MIN_COVER:
                    why = f"spot in {cover:.0%} of the frames (< {MIN_COVER:.0%})"
            if why is None:
                kt = (st >= t_sw - ENDS_S) & (st <= t_end)
                fs = ((suv[kt] - s0) @ d) / float(d @ d)
                ts = st[kt]
                cts = [w[0] for w in [before[-1]] + during]
                cfs = [(w[ai] - u0) / (u1 - u0) for w in [before[-1]] + during]
                row = {"step": ph, "axis": axis, "t_switch": round(t_sw, 4), "step_px": round(float(np.hypot(*d)), 1),
                       "step_us": round(u1 - u0, 1)}
                for q in LEVELS:
                    tc = next((t for t, f in zip(cts, cfs) if f >= q), None)
                    tsq = _cross(list(ts), list(fs), q)
                    row[f"L{round(q * 100)}_ms"] = None if tc is None or tsq is None else round((tsq - tc) * 1e3, 2)
                if row["L50_ms"] is None:
                    why = "the spot did not cross 50 % after the step"
                else:
                    steps.append(row)
            if why is not None:
                skipped.append({"step": ph, "why": why})
        prev = ph
    out = {"steps": steps, "skipped": skipped}
    for name, sel in (("pan", "pan"), ("tilt", "tilt"), ("all", None)):
        rows = [s for s in steps if sel is None or s["axis"] == sel]
        agg = {"n": len(rows)}
        for q in LEVELS:
            v = np.array([s[f"L{round(q * 100)}_ms"] for s in rows if s[f"L{round(q * 100)}_ms"] is not None])
            if len(v):
                agg[f"L{round(q * 100)}_ms"] = {"mean": round(float(v.mean()), 2),
                                                "sd": round(float(v.std(ddof=1)), 2) if len(v) > 1 else None,
                                                "min": round(float(v.min()), 2), "max": round(float(v.max()), 2)}
        out[name] = agg
    return out


def report(res, n_steps) -> tuple:
    """Printed lines and PASS (enough steps measured on each axis)."""
    lines = []
    need = max(3, math.ceil(n_steps / 2))
    ok = True
    for name in ("pan", "tilt", "all"):
        a = res[name]
        parts = [f"{name:4s} n {a['n']:2d}"]
        for q in LEVELS:
            k = f"L{round(q * 100)}_ms"
            if k in a:
                sd = a[k]["sd"]
                parts.append(f"{k} {a[k]['mean']:6.1f} +- {sd if sd is not None else float('nan'):4.1f}")
        lines.append("  " + " | ".join(parts))
        if name != "all" and a["n"] < need:
            ok = False
            lines.append(f"  {name}: {a['n']} steps measured (< {need})")
    for s in res["skipped"]:
        lines.append(f"  skipped {s['step']}: {s['why']}")
    if "L50_ms" in res["all"]:
        lines.append(f"latency_ms (L50, all steps): {res['all']['L50_ms']['mean']:.1f}")
    return lines, ok


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--run-id", default=None)
    p.add_argument("--analyze", default=None, metavar="RUN_ID", help="only analyse the logs of an earlier run")
    p.add_argument("--center", type=float, nargs=2, default=(5.0, -12.0), metavar=("PAN", "TILT"))
    p.add_argument("--amp", type=float, default=4.0, help="step size [deg] (centre -/+ amp / 2)")
    p.add_argument("--hold-s", type=float, default=0.6)
    p.add_argument("--n-steps", type=int, default=20, help="steps per axis")
    p.add_argument("--settle-s", type=float, default=1.5, help="before each axis (the first also slews there)")
    p.add_argument("--spot-lag-s", type=float, default=0.25, help="spot ROI also covers the command this long ago")
    p.add_argument("--sim-servo-dead-ms", type=float, default=None, help="--fake only: the simulated servo dead time")
    B.add_camera_args(p)
    p.set_defaults(seconds=None)
    a = p.parse_args(argv)
    if a.analyze is not None:
        return a
    if a.run_id is None:
        p.error("--run-id is required (or --analyze RUN_ID)")
    if a.seconds is None:
        a.seconds = 2 * a.settle_s + 2 * a.n_steps * a.hold_s + 10.0
    B.check_camera_args(p, a)
    if a.beam != "on":
        p.error("the delay needs the spot: --beam on (the gate still decides)")
    if a.sim_servo_dead_ms is not None and not a.fake:
        p.error("--sim-servo-dead-ms is for --fake only")
    if not (0 < a.amp <= 10 and 0.2 <= a.hold_s <= 3 and 1 <= a.n_steps <= 100):
        p.error("--amp must be in (0, 10] deg, --hold-s in [0.2, 3], --n-steps in [1, 100]")
    (plo, phi), (tlo, thi) = angle_limits()
    cfg = S.SafetyConfig.from_limits()
    for pt in targets(a.center, a.amp):
        aim = CAL.laser_aim_mm(*pt)
        if not (plo + 1 <= pt[0] <= phi - 1 and tlo + 1 <= pt[1] <= thi - 1):
            p.error(f"step point {pt} is not 1 deg inside the laser limits pan {plo:g}..{phi:g}, tilt {tlo:g}..{thi:g}")
        if aim is None or not S._inside_polygon(aim, cfg.work_area_mm):
            p.error(f"step point {pt} aims at {aim} mm, outside the work area {cfg.work_area_mm}")
    if a.seconds < a.n_steps * 2 * a.hold_s + 2 * a.settle_s:
        p.error("--seconds is shorter than the step schedule")
    return a


def board_map(a, calib):
    """The board-plane aim map for the spot ROI: hw/aim_map.json (checked like tools/track_run.py), or on
    --fake the simulated rig's true map."""
    if a.fake:
        uv, ang = R.fake_aim_samples()
        cam = {**B.camera_mode(a), "width": R.SIM_WIDTH, "height": R.SIM_HEIGHT}
        return AimMap.fit(uv, ang, {"source": "simulated rig true map (--fake)", "fake": True,
                                    "laser_calib": calib, "camera": cam}), []
    aim = AimMap.load(AIM_MAP_PATH)
    if aim is None:
        return None, [f"no {AIM_MAP_PATH}: run tools/aim_calib.py first"]
    return aim, CAL.aim_map_problems(aim.meta, fake=False, laser_calib=calib, camera=B.camera_mode(a))


def run_analyze(run_id, out_dir) -> int:
    d = Path(out_dir) if out_dir else ROOT / "logs" / "runs"
    ctrl, cam = d / f"{run_id}-ctrl-orin.csv", d / f"{run_id}-cam-orin.csv"
    st = json.loads(ctrl.with_suffix(".json").read_text())["settings"]
    res = analyze(ctrl, cam, st["hold_s"], st["camera"].get("fps") or 60)
    lines, ok = report(res, st["n_steps"])
    print("\n".join(lines))
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


def main(argv=None) -> int:
    a = parse_args(argv)
    if a.analyze is not None:
        return run_analyze(a.analyze, a.out)
    calib = CAL.load_laser_calib()
    if calib is None:
        print("No hw/laser_calib.json: run tools/laser_align.py first.")
        return 1
    aim, problems = board_map(a, calib)
    if problems:
        print("aim map refused: " + "; ".join(problems))
        return 1
    tc = TrackConfig()
    policy = StepPolicy(tuple(a.center), a.amp, a.hold_s, a.n_steps, a.settle_s)
    rig = preview = None
    log_cam = log_ctrl = None
    summary = {"exit": "error"}
    try:
        preview = B.make_preview(a)
        rig = B.Rig(a, calib)
        cmdr = ServoCommander(rig.servos, calib, rig.start_deg, tc.max_speed_deg_s, tc.max_acc_deg_s2, tc.servo_write_hz)
        settings = {"tool": "tools/latency_run.py", "center": list(a.center), "amp": a.amp, "hold_s": a.hold_s,
                    "n_steps": a.n_steps, "settle_s": a.settle_s, "spot_lag_s": a.spot_lag_s,
                    "ramp": {"max_speed_deg_s": tc.max_speed_deg_s, "max_acc_deg_s2": tc.max_acc_deg_s2,
                             "servo_write_hz": tc.servo_write_hz, "control_hz": tc.control_hz},
                    "levels": list(LEVELS), "camera": {**rig.cam.settings, "fps": a.fps},
                    "detector": B.det_config(a).as_dict(), "calib": calib, "aim_map_meta": aim.meta,
                    "fake": a.fake, "sim_servo_dead_ms": a.sim_servo_dead_ms, "seconds": a.seconds,
                    "preview": None if preview is None else preview.settings()}
        with S.LaserGuard(rig.gate):
            log_cam = RunLogger(f"{a.run_id}-cam", out_dir=a.out, extra_fields=RU.CAM_FIELDS, settings=settings)
            log_ctrl = RunLogger(f"{a.run_id}-ctrl", out_dir=a.out, extra_fields=RU.CTRL_FIELDS, settings=settings)
            runner = RU.Runner(cam=rig.cam, det_cfg=B.det_config(a), gate=rig.gate, switch=rig.switch, arm=rig.arm,
                               commander=cmdr, policy=policy, predictor=Predictor("kf", 0.0), cam_log=log_cam,
                               ctrl_log=log_ctrl, beam=True, control_hz=tc.control_hz, aim_map=aim, mask_spot=False,
                               spot_lag_s=a.spot_lag_s, preview=preview)
            summary = {**runner.run(a.seconds), "exit": "normal"}
    except KeyboardInterrupt:
        summary = {"exit": "interrupted"}
    except Exception as e:                           # noqa: BLE001
        summary = {"exit": f"error {type(e).__name__}: {e}"}
    finally:
        if preview is not None:
            summary["preview"] = preview.close()
        if rig is not None:
            summary.update(rig.close(a.hold))
    res = None
    if log_cam is not None and log_ctrl is not None:
        log_cam.close(summary)
        log_ctrl.close(summary)
        try:
            res = analyze(log_ctrl.csv_path, log_cam.csv_path, a.hold_s, a.fps)
        except Exception as e:                       # noqa: BLE001
            summary["analysis_error"] = repr(e)
    if res is not None:
        Path(log_ctrl.csv_path).with_name(f"{a.run_id}-latency.json").write_text(json.dumps(res, indent=1))
    print(json.dumps({k: summary.get(k) for k in ("exit", "stop", "ch15_at_exit", "servo_at_exit", "errors",
                                                  "analysis_error")}, default=str))
    ok = False
    if res is not None:
        lines, ok = report(res, a.n_steps)
        print("\n".join(lines))
    ok = ok and summary.get("exit") == "normal" and summary.get("ch15_at_exit") == "OFF"
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
