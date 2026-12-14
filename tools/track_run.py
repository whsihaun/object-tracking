#!/usr/bin/env python3
"""Tracking run: keep the laser spot on the ball (docs/design/17). Drives ch0 / ch1; ch15 only through the gate.

    # beam off, servos follow the ball (first check on the rig)
    .venv/bin/python tools/track_run.py --run-id R --mode ff --seconds 30 --exposure-us 2000 --gain 8 --sensor-mode 4
    # beam on (arm switch ON on the rig), Kalman + latency, spot feedback
    .venv/bin/python tools/track_run.py --run-id R --mode kf_lag --feedback --beam on --latency-ms 60 ...
    # learned predictor (train/train.py on the WSL machine writes the .npz)
    .venv/bin/python tools/track_run.py --run-id R --mode learned --model models/pred.npz --beam on ...
    # free mode: rod + ball taken off the target mover and moved by hand, no mover (demo only; free.sh)
    .venv/bin/python tools/track_run.py --run-id R --free --mode learned --feedback --model ... --beam on ...
    # closed-loop simulation, nothing on the rig
    .venv/bin/python tools/track_run.py --run-id sim-01 --fake --mode kf_lag --feedback --beam on --seconds 10

Needs hw/aim_map.json (tools/aim_calib.py) except with --fake (the simulated rig's map is fitted then),
hw/laser_calib.json (tools/laser_align.py) and hw/limits.py LASER_PAN_DEG / LASER_TILT_DEG.
Ends after --seconds (<= 600), on Ctrl-C / SIGTERM or an error: ch15 OFF (read back), then ch0 / ch1
full OFF (read back) unless --hold. Logs: <run-id>-cam (per frame) and <run-id>-ctrl (per tick).
"""

from __future__ import annotations

import os

# before numpy loads: one OpenBLAS thread. With the default pool (a thread a core) the stream model's
# matrix-vector products kept ~5 of the 6 cores busy and starved the camera and control threads (three
# watchdog trips, 2026-12-14 rand_sweep exploration). The run header logs the actual count (blas_info).
os.environ["OPENBLAS_NUM_THREADS"] = "1"

import argparse                                     # noqa: E402
import sys                                          # noqa: E402
from pathlib import Path                            # noqa: E402

import numpy as np                                  # noqa: E402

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
from src.track.config import MODES, TrackConfig, check_ramp_limits  # noqa: E402
from src.track.controller import Controller       # noqa: E402
from src.track.predictor import BACKENDS, SYNCS, Predictor, blas_info, load_model  # noqa: E402
from src.track.servo_cmd import ServoCommander, angle_limits  # noqa: E402


class TrackPolicy(RU.Policy):
    phase = "track"

    def __init__(self, cfg: TrackConfig, pred: Predictor, ctrl: Controller) -> None:
        self.cfg, self.pred, self.ctrl = cfg, pred, ctrl
        self._info = {}

    def desired(self, now, dt, runner):
        target, info = self.pred.target(now)
        des = self.ctrl.step(now, dt, target, runner.spot)
        e = self.ctrl.last_err_deg
        self._info = {"target_u": None if target is None else round(target[0], 2),
                      "target_v": None if target is None else round(target[1], 2),
                      "src": info["src"], "h_ms": info["h_ms"], "res_u": info["res_u"], "res_v": info["res_v"],
                      "fb_e_pan": None if e is None else round(float(e[0]), 4),
                      "fb_e_tilt": None if e is None else round(float(e[1]), 4),
                      "i_pan": round(float(self.ctrl.integral[0]), 4), "i_tilt": round(float(self.ctrl.integral[1]), 4)}
        return des

    def sync(self, out):
        self.ctrl.sync((out["pan_deg"], out["tilt_deg"]), out["clipped_axes"], out["lag_deg"])

    def info(self):
        return self._info


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--run-id", required=True)
    p.add_argument("--mode", choices=MODES, default="kf_lag")
    p.add_argument("--feedback", action="store_true")
    p.add_argument("--latency-ms", type=float, default=TrackConfig.latency_ms)
    p.add_argument("--model", default=None, help="learned predictor .npz (train/train.py)")
    p.add_argument("--gru-backend", choices=BACKENDS, default="auto",
                   help="stream model's GRU step: trt = Orin GPU (TensorRT), numpy = CPU, auto = trt if it builds "
                        "(the one used goes into the run header)")
    p.add_argument("--gru-sync", choices=SYNCS, default="spin",
                   help="how the CPU waits for the GPU step (trt only; the mode in force goes into the run header)")
    p.add_argument("--aim-map", default=None,
                   help=f"default {AIM_MAP_PATH.relative_to(ROOT)} on the rig; with --fake the simulated rig's own map")
    p.add_argument("--kp", type=float, default=TrackConfig.kp)
    p.add_argument("--ki", type=float, default=TrackConfig.ki)
    p.add_argument("--kfb", type=float, default=TrackConfig.kfb)
    p.add_argument("--max-speed", type=float, default=TrackConfig.max_speed_deg_s,
                   help="servo ramp speed [deg/s], at most hw/limits.py LASER_TRACK_MAX_SPEED_DEG_S")
    p.add_argument("--max-acc", type=float, default=TrackConfig.max_acc_deg_s2,
                   help="servo ramp acceleration [deg/s^2], at most hw/limits.py LASER_TRACK_MAX_ACC_DEG_S2")
    p.add_argument("--pan", type=float, nargs=2, default=None, metavar=("LO", "HI"),
                   help="narrower pan range [deg] inside LASER_PAN_DEG (first runs, AGENTS.md 3-3)")
    p.add_argument("--tilt", type=float, nargs=2, default=None, metavar=("LO", "HI"),
                   help="narrower tilt range [deg] inside LASER_TILT_DEG")
    p.add_argument("--no-mask-spot", action="store_true")
    p.add_argument("--free", action="store_true",
                   help="the ball is moved by hand (rod + ball off the target mover, no mover): only marks the run "
                        "header target = hand, so the logs stay out of tracking comparisons (AGENTS.md section 8: "
                        "hand-moved targets are for demos, training data and replay comparisons). Safety gate unchanged")
    B.add_camera_args(p)
    a = p.parse_args(argv)
    B.check_camera_args(p, a)
    if a.mode == "learned" and not a.model:
        p.error("--mode learned needs --model")
    try:
        check_ramp_limits(a.max_speed, a.max_acc)
        angle_limits(a.pan, a.tilt)
    except ValueError as e:
        p.error(str(e))
    return a


def run_camera(a) -> dict:
    """The camera mode an aim map must have been made in (calib.AIM_MAP_CAMERA_KEYS)."""
    return B.camera_mode(a)


def load_aim_map(a, calib, out=print):
    """The aim map for this run, or None (reason printed). --fake without --aim-map: the simulated rig's map
    (never hw/aim_map.json). Any map is refused unless calib.aim_map_problems finds nothing: made on the same
    kind of rig (fake / real), with the same hw/laser_calib.json and in the same camera mode. On the real rig
    the board-plane map is wrapped in calib.BallPlaneAim (parallax; its meta goes into the run settings)."""
    if a.aim_map is None and a.fake:
        uv, ang = R.fake_aim_samples()
        cam = {**run_camera(a), "width": R.SIM_WIDTH, "height": R.SIM_HEIGHT}
        aim = AimMap.fit(uv, ang, {"source": "simulated rig true map (--fake)", "fake": True,
                                   "laser_calib": calib, "camera": cam})
    else:
        path = a.aim_map if a.aim_map is not None else AIM_MAP_PATH
        aim = AimMap.load(path)
        if aim is None:
            out(f"No {path}: run tools/aim_calib.py first.")
            return None
    problems = CAL.aim_map_problems(aim.meta, fake=a.fake, laser_calib=calib, camera=run_camera(a))
    if problems:
        out("aim map refused: " + "; ".join(problems))
        return None
    if a.fake:
        return aim                                  # the simulated rig draws ball and spot in one plane
    return CAL.BallPlaneAim(aim, CAL.parallax_drop_mm())   # real rig: hit the ball plane (camera-laser parallax)


def main(argv=None) -> int:
    a = parse_args(argv)
    cfg = TrackConfig(mode=a.mode, feedback=a.feedback, latency_ms=a.latency_ms, kp=a.kp, ki=a.ki, kfb=a.kfb,
                      max_speed_deg_s=a.max_speed, max_acc_deg_s2=a.max_acc, mask_spot=not a.no_mask_spot)
    calib = CAL.load_laser_calib()
    if calib is None:
        print("No hw/laser_calib.json: run tools/laser_align.py first.")
        return 1
    aim = load_aim_map(a, calib)
    if aim is None:
        return 1
    model = load_model(a.model, a.gru_backend, a.gru_sync) if a.model else None
    if model is not None:
        bi = model.backend_info
        print(f"model {a.model}: {model.kind}, GRU step on {bi['backend']}"
              + (f" (sync {bi['sync_in_force']}, engine built in {bi['build_s']} s)" if bi["backend"] == "trt" else "")
              + (f" ({model.backend_info['trt_unavailable']})" if "trt_unavailable" in model.backend_info else ""))
    rig = preview = None
    cam_log = ctrl_log = None
    summary = {"exit": "error"}
    try:
        preview = B.make_preview(a)
        rig = B.Rig(a, calib)
        print(f"servos {rig.start_info['mode']}, start angles pan {rig.start_deg[0]:.2f} tilt {rig.start_deg[1]:.2f} deg; "
              f"ch15 OFF; beam {a.beam}; mode {cfg.mode}{' + feedback' if cfg.feedback else ''}; limit {a.seconds:g} s"
              + ("; FREE mode (ball moved by hand, demo only)" if a.free else ""))
        pred = Predictor(cfg.mode, cfg.latency_ms / 1e3, model, cfg.learned_max_residual_ball, cfg.learned_max_z)
        ctrl = Controller(cfg, aim, rig.start_deg)
        cmdr = ServoCommander(rig.servos, calib, rig.start_deg, cfg.max_speed_deg_s, cfg.max_acc_deg_s2,
                              cfg.servo_write_hz, limits=(a.pan, a.tilt))
        settings = {"tool": "tools/track_run.py", "track": cfg.as_dict(), "beam": a.beam, "fake": a.fake,
                    "seconds": a.seconds, "target": "hand" if a.free else "mover", "camera": rig.cam.settings, "detector": B.det_config(a).as_dict(),
                    "kalman": RU.KALMAN.__dict__, "safety": rig.safety_cfg.__dict__, "calib": calib,
                    "aim_map_meta": aim.meta, "model_meta": model.meta if model else None,
                    "model_backend": model.backend_info if model else None, "blas": blas_info(),
                    "preview": None if preview is None else preview.settings(),
                    "servo_start": {k: v for k, v in rig.start_info.items() if k != "before"},
                    "limits": {"pan": cmdr.limits[0], "tilt": cmdr.limits[1],
                               "pan_full": L.LASER_PAN_DEG, "tilt_full": L.LASER_TILT_DEG,
                               "track_max_speed_deg_s": L.LASER_TRACK_MAX_SPEED_DEG_S,
                               "track_max_acc_deg_s2": L.LASER_TRACK_MAX_ACC_DEG_S2}}
        with S.LaserGuard(rig.gate):
            cam_log = RunLogger(f"{a.run_id}-cam", out_dir=a.out, extra_fields=RU.CAM_FIELDS, settings=settings)
            ctrl_log = RunLogger(f"{a.run_id}-ctrl", out_dir=a.out, extra_fields=RU.CTRL_FIELDS, settings=settings)
            runner = RU.Runner(cam=rig.cam, det_cfg=B.det_config(a), gate=rig.gate, switch=rig.switch, arm=rig.arm,
                               commander=cmdr, policy=TrackPolicy(cfg, pred, ctrl), predictor=pred, cam_log=cam_log,
                               ctrl_log=ctrl_log, beam=a.beam == "on", control_hz=cfg.control_hz,
                               spot_roi_px=cfg.spot_roi_px, aim_map=aim, mask_spot=cfg.mask_spot,
                               spot_lag_s=cfg.latency_ms / 1e3, preview=preview)
            result = runner.run(a.seconds)
            summary = {**result, "exit": "normal", "learned_used": pred.learned_used, "learned_fallbacks": pred.fallbacks}
    except KeyboardInterrupt:
        summary = {"exit": "interrupted"}
    except Exception as e:                           # noqa: BLE001
        summary = {"exit": f"error {type(e).__name__}: {e}"}
    finally:
        if preview is not None:
            summary["preview"] = preview.close()
        if rig is not None:
            summary.update(rig.close(a.hold))
            summary.update(rig.sim_truth())
            summary.update({"off_events": dict(rig.gate.off_events), "blocked_ticks": dict(rig.gate.blocked_ticks),
                            "switch_readback_mismatches": rig.switch.readback_mismatches})
        for lg in (cam_log, ctrl_log):
            if lg is not None:
                lg.close(summary)
    servo_ok = a.hold or summary.get("servo_at_exit") == {0: "OFF", 1: "OFF"}
    ok = (summary.get("exit") in ("normal", "interrupted") and summary.get("ch15_at_exit") == "OFF" and servo_ok
          and summary.get("readback_disagreements", 0) == 0 and not summary.get("errors") and not summary.get("control_error"))
    for lg in (cam_log, ctrl_log):
        if lg is not None:
            print(lg.csv_path)
    def f(k, nd=2):
        v = summary.get(k)
        return "-" if v is None else (f"{v:.{nd}f}" if isinstance(v, float) else str(v))
    print(f"{'PASS' if ok else 'FAIL'}  exit {summary['exit']}; frames {f('frames')}, detected {f('detected')}, "
          f"spots {f('spots')}; err RMS {f('err_rms_px')} px / {f('err_rms_mm')} mm, hit {f('hit_rate', 3)} "
          f"over {f('err_pairs')} frames, spot missed in {f('spot_missed_on_ball')} of {f('laser_on_ball_frames')} "
          f"laser-on ball frames; "
          f"ticks {f('control_ticks')} (dt max {f('control_dt_max_ms')} ms), ON ticks {f('control_on_ticks')}; "
          f"ch15 {summary.get('ch15_at_exit')}, servos {summary.get('servo_at_exit')}, "
          f"read-back disagreements {summary.get('readback_disagreements')} (OFF at run end mid-tick {summary.get('closed_mid_tick')})")
    if a.fake:
        print(f"sim truth: spot-ball RMS {f('sim_truth_err_rms_px')} px over {f('sim_truth_pairs')} frames, "
              f"hit {f('sim_truth_hit_rate', 3)}")
    print(f"OFF switches by reason: {summary.get('off_events')}")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
