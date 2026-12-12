#!/usr/bin/env python3
"""Aim map calibration: laser grid -> spot (u, v) -> hw/aim_map.json (docs/design/17 section 3, 07 section 2).

    .venv/bin/python tools/aim_calib.py --run-id R --beam on --exposure-us 2000 --gain 8 --sensor-mode 4
    .venv/bin/python tools/aim_calib.py --run-id sim-cal --fake --beam on --out-map /tmp/aim_map.json
    add --preview 8090 to watch it at http://localhost:8090 (src/track/preview.py)

The laser goes to each point of a pan x tilt grid (inside hw/limits.py LASER_PAN_DEG / LASER_TILT_DEG cut
to --pan / --tilt, margin 1 deg) and then to off-grid check points, at the tracker's ramp. At each point:
reach it, wait --settle-s, then collect the spot for at least --hold-s, until min-spots + 3 are seen or
--hold-max-s (whole-frame search, coarse to fine: spot.detect_spot_whole).
The beam is switched only by the gate (ball tracked, aim point in the work area, arm ON): a point where
the gate stays OFF or the spot is not seen is skipped. Spots inside the ball disk (+10 px) are dropped (the
map is for the board plane). The median spot of each point with >= --min-spots is a pair with the angles of the pulses actually written
(whole PCA9685 counts, ~0.44 deg each), not the requested ones, unless the point is rejected: spot sd
over --max-spot-sd-px or median peak under --min-spot-peak (a bright fixed feature, not the beam: the
17:52 run fitted 21 such points, the beam being off the image).
Grid pairs fit the map; check pairs give the off-grid residuals. Never overwrites --out-map unless --force;
saves the map (and prints PASS) only when every point was visited, the fit residual is at most
--max-fit-rms-px and at least 2 check pairs are within --max-check-rms-px; with --fake --out-map must be
outside hw/.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from hw import limits as L                        # noqa: E402
from src import safety as S                       # noqa: E402
from src.logger import RunLogger                  # noqa: E402
from src.sensing import calib as CAL              # noqa: E402
from src.track import build as B                  # noqa: E402
from src.track import runner as RU                # noqa: E402
from src.sensing.calib import AIM_MAP_PATH, AimMap  # noqa: E402
from src.track.calib_grid import check_points, grid  # noqa: E402
from src.track.config import TrackConfig          # noqa: E402
from src.track.predictor import Predictor         # noqa: E402
from src.track.servo_cmd import ServoCommander, angle_limits  # noqa: E402


class CalibPolicy(RU.Policy):
    def __init__(self, points, kinds, settle_s, hold_s, want_spots, hold_max_s) -> None:
        self.points, self.kinds, self.settle_s, self.hold_s = points, kinds, settle_s, hold_s
        self.want, self.hold_max_s = want_spots, hold_max_s
        self.i = 0
        self.phase = "move"
        self.t_phase = None
        self.spots = [[] for _ in points]
        self.written = [None for _ in points]          # angles of the pulses actually on the chip (counts)
        self.gate_on_frames = [0 for _ in points]

    def desired(self, now, dt, runner):
        if self.i >= len(self.points):
            return self.points[-1]
        tgt = np.array(self.points[self.i])
        pos, vel = runner.cmdr.pos, runner.cmdr.vel
        if self.phase == "move" and np.all(np.abs(pos - tgt) < 0.02) and np.all(np.abs(vel) < 1e-6):
            self.phase, self.t_phase = "settle", now
        elif self.phase == "settle" and now - self.t_phase >= self.settle_s:
            self.phase, self.t_phase = "hold", now
        elif self.phase == "hold" and now - self.t_phase >= self.hold_s and (
                len(self.spots[self.i]) >= self.want or now - self.t_phase >= self.hold_max_s):
            self.i += 1
            self.phase, self.t_phase = "move", None
            if self.i < len(self.points):
                tgt = np.array(self.points[self.i])
        return tuple(tgt)

    def on_frame(self, t, spot, det, runner):
        if self.phase != "hold" or self.i >= len(self.points):
            return
        self.gate_on_frames[self.i] += runner.gate.on
        self.written[self.i] = runner.cmdr.written_deg()
        if spot is None:
            return
        if det is not None and math.hypot(spot.u - det.u, spot.v - det.v) <= det.diameter_px / 2 + 10:
            return
        self.spots[self.i].append((spot.u, spot.v, spot.peak))

    def done(self, now):
        return self.i >= len(self.points)

    def info(self):
        return {"target_u": None, "target_v": None, "src": f"pt{self.i}"}


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--run-id", required=True)
    p.add_argument("--pan", type=float, nargs=2, default=None, help="pan range [deg] inside LASER_PAN_DEG")
    p.add_argument("--tilt", type=float, nargs=2, default=None, help="tilt range [deg] inside LASER_TILT_DEG")
    p.add_argument("--n-pan", type=int, default=5)
    p.add_argument("--n-tilt", type=int, default=5)
    p.add_argument("--settle-s", type=float, default=0.4)
    p.add_argument("--hold-s", type=float, default=0.5)
    p.add_argument("--min-spots", type=int, default=5)
    p.add_argument("--hold-max-s", type=float, default=2.0,
                   help="hold until min-spots + 3 spots are seen or this long (whole-frame search is slow)")
    # Agent assumptions (2026-12-12), from two runs: beam spots sd <= 1.6 px, median peak 142..230; the bright
    # fixed features found while the beam was off the image sd 25..380 px, peak 43..73; good map 7.5 / 17 px
    # (18:38, narrow box), bad map 162 / 165 px (17:52). Ball radius ~94 px on the rig.
    p.add_argument("--min-spot-peak", type=float, default=100.0, help="median top-hat peak a point needs")
    p.add_argument("--max-spot-sd-px", type=float, default=3.0, help="spot scatter (sd, each axis) a point may have")
    p.add_argument("--max-fit-rms-px", type=float, default=15.0, help="grid fit residual a saved map may have")
    p.add_argument("--max-check-rms-px", type=float, default=30.0, help="check residual a saved map may have")
    p.add_argument("--out-map", default=str(AIM_MAP_PATH))
    p.add_argument("--force", action="store_true")
    B.add_camera_args(p)
    p.set_defaults(seconds=180.0)
    a = p.parse_args(argv)
    B.check_camera_args(p, a)
    if a.beam != "on":
        p.error("the calibration needs the spot: --beam on (the gate still decides)")
    try:
        angle_limits(a.pan, a.tilt)
    except ValueError as e:
        p.error(str(e))
    if a.fake and Path(a.out_map).resolve() == AIM_MAP_PATH.resolve():
        p.error(f"--fake fits a map of the simulated rig: give --out-map outside {AIM_MAP_PATH.parent} "
                "(the rig's tools would aim with it)")
    if Path(a.out_map).exists() and not a.force:
        p.error(f"{a.out_map} exists (use --force to replace it, or --out-map)")
    return a


def reject_reason(n, sd, peak, a):
    """Why a point's spots do not make a pair (None = a pair): too few, scattered or too faint."""
    if n < a.min_spots:
        return f"{n} spots < --min-spots {a.min_spots}"
    if sd is not None and max(sd) > a.max_spot_sd_px:
        return f"spot sd {max(sd):.1f} px > --max-spot-sd-px {a.max_spot_sd_px:g}"
    if peak is None or peak < a.min_spot_peak:
        return f"median peak {peak:.0f} < --min-spot-peak {a.min_spot_peak:g}"
    return None


def quality_problem(meta, a):
    """Why a fitted map is not saved (None = save): fit or check residual too large, or too few check pairs."""
    if meta.get("fit_rms_px", math.inf) > a.max_fit_rms_px:
        return f"fit residual {meta.get('fit_rms_px'):.1f} px > --max-fit-rms-px {a.max_fit_rms_px:g}"
    if meta.get("check_n", 0) < 2:
        return f"{meta.get('check_n', 0)} check pairs (< 2): the map is not checked off the grid"
    if meta.get("check_rms_px", math.inf) > a.max_check_rms_px:
        return f"check residual {meta.get('check_rms_px'):.1f} px > --max-check-rms-px {a.max_check_rms_px:g}"
    return None


def ranges(a):
    """The grid box: hw/limits.py LASER_PAN_DEG / LASER_TILT_DEG, or --pan / --tilt inside them (else error)."""
    return angle_limits(a.pan, a.tilt)


def main(argv=None) -> int:
    a = parse_args(argv)
    calib = CAL.load_laser_calib()
    if calib is None:
        print("No hw/laser_calib.json: run tools/laser_align.py first.")
        return 1
    pr, tr = ranges(a)
    pts_grid = grid(pr, tr, a.n_pan, a.n_tilt)
    pts_check = check_points(pr, tr)
    cfg = S.SafetyConfig.from_limits()
    keep = [(p, "grid") for p in pts_grid] + [(p, "check") for p in pts_check]
    inside = [(p, k) for p, k in keep if (lambda m: m is not None and S._inside_polygon(m, cfg.work_area_mm))(CAL.laser_aim_mm(*p))]
    print(f"{len(inside)} of {len(keep)} points have their aim point inside the work area (others skipped)")
    points, kinds = [p for p, _ in inside], [k for _, k in inside]
    tc = TrackConfig()
    rig = preview = None
    log_cam = log_ctrl = None
    summary = {"exit": "error"}
    policy = CalibPolicy(points, kinds, a.settle_s, a.hold_s, a.min_spots + 3, a.hold_max_s)
    try:
        preview = B.make_preview(a)
        rig = B.Rig(a, calib)
        cmdr = ServoCommander(rig.servos, calib, rig.start_deg, tc.max_speed_deg_s / 2, tc.max_acc_deg_s2 / 2, tc.servo_write_hz)
        pred = Predictor("kf", 0.0)
        settings = {"tool": "tools/aim_calib.py", "points": points, "kinds": kinds, "settle_s": a.settle_s,
                    "hold_s": a.hold_s, "min_spots": a.min_spots, "min_spot_peak": a.min_spot_peak,
                    "max_spot_sd_px": a.max_spot_sd_px, "max_fit_rms_px": a.max_fit_rms_px,
                    "max_check_rms_px": a.max_check_rms_px, "preview": None if preview is None else preview.settings(),
                    "camera": rig.cam.settings, "detector": B.det_config(a).as_dict(),
                    "calib": calib, "fake": a.fake, "seconds": a.seconds}
        with S.LaserGuard(rig.gate):
            log_cam = RunLogger(f"{a.run_id}-cam", out_dir=a.out, extra_fields=RU.CAM_FIELDS, settings=settings)
            log_ctrl = RunLogger(f"{a.run_id}-ctrl", out_dir=a.out, extra_fields=RU.CTRL_FIELDS, settings=settings)
            runner = RU.Runner(cam=rig.cam, det_cfg=B.det_config(a), gate=rig.gate, switch=rig.switch, arm=rig.arm,
                               commander=cmdr, policy=policy, predictor=pred, cam_log=log_cam, ctrl_log=log_ctrl,
                               beam=True, aim_map=None, mask_spot=False, preview=preview)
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
    pairs = []
    for p, k, s, g, w in zip(points, kinds, policy.spots, policy.gate_on_frames, policy.written):
        arr = np.array(s, dtype=float).reshape(-1, 3)
        med = np.median(arr[:, :2], axis=0).tolist() if len(arr) >= a.min_spots else None
        sd = np.std(arr[:, :2], axis=0).tolist() if len(arr) >= 2 else None
        peak = float(np.median(arr[:, 2])) if len(arr) else None
        why = reject_reason(len(arr), sd, peak, a)
        w = w if w is not None else p
        pairs.append({"pan": w[0], "tilt": w[1], "pan_requested": p[0], "tilt_requested": p[1], "kind": k,
                      "n_spots": len(arr), "gate_on_frames": g, "uv": med if why is None else None,
                      "uv_median": med, "uv_sd": sd, "peak_median": peak, "rejected": why})
    summary["pairs"] = pairs
    gp = [q for q in pairs if q["kind"] == "grid" and q["uv"]]
    cp = [q for q in pairs if q["kind"] == "check" and q["uv"]]
    # Saved only when every point was visited (not on Ctrl-C, an error or the --seconds limit): a map from
    # part of the grid would extrapolate over the rest, and tools/track_run.py would use it without a word.
    complete = summary.get("exit") == "normal" and summary.get("stop") == "policy done"
    saved = False
    try:
        aim = AimMap.fit([q["uv"] for q in gp], [(q["pan"], q["tilt"]) for q in gp],
                         {"run_id": a.run_id, "created": time.strftime("%Y-%m-%d %H:%M"), "fake": a.fake,
                          "laser_calib": calib, "camera": B.camera_mode(a),
                          "plane": "board (spots on the ball dropped)"})
        if cp:
            aim.meta.update(aim.residuals([q["uv"] for q in cp], [(q["pan"], q["tilt"]) for q in cp], "check"))
        why = None if complete else (f"the run did not visit every point (exit {summary.get('exit')}, "
                                     f"stop {summary.get('stop')})")
        why = why or quality_problem(aim.meta, a)
        if why is None:
            aim.save(a.out_map)
            saved = True
            summary["aim_map"] = {"path": a.out_map, **aim.meta}
        else:
            summary["aim_map"] = {"path": None, "not_saved": why, **aim.meta}
    except ValueError as e:
        summary["aim_map"] = f"not fitted: {e} ({len(gp)} grid pairs)"
    for lg in (log_cam, log_ctrl):
        if lg is not None:
            lg.close(summary)
    print(json.dumps({k: summary.get(k) for k in ("exit", "stop", "ch15_at_exit", "servo_at_exit", "errors")}, default=str))
    print(f"pairs: grid {len(gp)} / {sum(k == 'grid' for k in kinds)}, check {len(cp)} / {sum(k == 'check' for k in kinds)}")
    for i, q in enumerate(pairs):
        if q["rejected"]:
            print(f"  point {i} ({q['kind']}, pan {q['pan']:.1f}, tilt {q['tilt']:.1f}) rejected: {q['rejected']}")
    am = summary["aim_map"]
    print("aim map: " + (am if isinstance(am, str) else str({k: v for k, v in am.items()
                                                            if k.endswith(("_rms_px", "_rms_deg", "_n", "path", "not_saved"))})))
    ok = saved and summary.get("ch15_at_exit") == "OFF"
    print("PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
