#!/usr/bin/env python3
"""Same-recording comparison of the predictors (docs/design/17 section 6, 07 section 5). numpy, no torch;
stream models can run their GRU step on the Orin GPU (--gru-backend trt, TensorRT).

    python -m train.evaluate --logs 'logs/runs/2026-12-14-*-rec-rs-s10[123]-orin.csv' \\
        --model old=models/pred.npz new=models/pred_rs_h1024.npz --h-ms 60 77 100 [--json out.json]

Each camera log is replayed frame by frame through the run-time code: one src.kalman.TargetTracker with the
run-time settings, and one src.track.predictor.Predictor per predictor fed the same frames, as
tools/track_run.py feeds them (observe each frame, target at a control tick). For frame time t_k and
horizon h the predictors are asked for the target of a command sent at t_k + h - latency (so the target time
is t_k + h) and compared with truth(t_k + h) (train/dataset.truth_at):
  hold     mode p: the last detection
  ca       mode kf_lag: the Kalman CA extrapolation by h
  <name>   mode learned with that model file (window or stream kind; out-of-range inputs, a residual over
           the limit or a stream model before its warm-up fall back to ca, as at run time; counted)
Only frames where every predictor gives a target are used, the same frames for all (n in the table).
mm by the ball's own scale (src/sensing/calib.ball_px_to_mm_array). Subsets:
  all    every frame of the logs
  play   frames inside the mover's play phase, when the mover log of the same run time is found
         (<date-HHMM>-mover-*-orin.csv next to the camera log)
  fast   frames with ball speed >= --fast-mm-s (default 100 mm/s), speed from the detections (5-frame mean,
         centred difference), as in the hold_sweep analysis
Timing: per-frame observe and per-call target time of every learned predictor, p50 / p99 [ms] (on the Orin
this is the model's share of the frame and of the control tick).
"""

from __future__ import annotations

import os

os.environ["OPENBLAS_NUM_THREADS"] = "1"          # as tools/track_run.py (before numpy loads): the same timing

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src import kalman as K                       # noqa: E402
from src.sensing import calib as CAL              # noqa: E402
from src.track.config import KALMAN_PX, TrackConfig  # noqa: E402
from src.track.predictor import BACKENDS, SYNCS, Predictor, blas_info, load_model  # noqa: E402
from train import dataset as DS                    # noqa: E402


def mover_log_for(cam: Path):
    found = sorted(cam.parent.glob(cam.name[:15] + "-mover-*-orin.csv"))
    return found[0] if len(found) == 1 else None


def play_window(cam: Path):
    """(a, b) of the play phase in the camera log's frame_ts clock, or None without a mover log."""
    mov = mover_log_for(cam)
    if mov is None:
        return None
    import csv
    ts = [float(r["t"]) for r in csv.DictReader(open(mov)) if r["phase"] == "play"]
    if not ts:
        return None
    s = lambda p: json.loads(p.with_suffix(".json").read_text())["summary"]["t0_monotonic_s"]
    off = s(mov) - s(cam)
    return off + ts[0], off + ts[-1]


def ball_speed_mm_s(run: dict) -> np.ndarray:
    t, u, v, d = run["t"], run["u"], run["v"], run["d"]
    if len(t) < 5:
        return np.full(len(t), np.nan)
    sm = lambda x: np.convolve(x, np.ones(5) / 5, "same")
    sp_px = np.hypot(np.gradient(sm(u), t), np.gradient(sm(v), t))
    return CAL.ball_px_to_mm_array(sp_px, d)


def replay(path, models: dict, hs_s, latency_s, max_z, max_res, max_gap_s=0.04):
    """Per sample (frame, h): truth, every predictor's target, D, speed, in-play; plus timing lists."""
    run = DS.load_run(path)
    speed = ball_speed_mm_s(run)
    win = play_window(Path(path))
    tr = K.TargetTracker(KALMAN_PX)
    preds = {"hold": Predictor("p", latency_s), "ca": Predictor("kf_lag", latency_s)}
    for name, m in models.items():
        preds[name] = Predictor("learned", latency_s, m, max_res, max_z)
    names = list(preds)
    t_obs = {n: [] for n in models}
    t_tgt = {n: [] for n in models}
    out = {"err": {n: [] for n in names}, "D": [], "speed": [], "play": [], "h": []}
    for k, tk in enumerate(run["t"]):
        tk = float(tk)
        det = None if np.isnan(run["u"][k]) else (float(run["u"][k]), float(run["v"][k]))
        dd = None if np.isnan(run["d"][k]) else float(run["d"][k])
        tr.step(tk, det)
        for n, p in preds.items():
            t0 = time.perf_counter()
            p.observe(tk, det, dd, tr)
            if n in t_obs:
                t_obs[n].append(time.perf_counter() - t0)
        d = preds["ca"].snap.diameter_px
        for h in hs_s:
            tru = DS.truth_at(run, tk + h, max_gap_s)
            if tru is None or not d:
                continue
            got = {}
            for n, p in preds.items():
                t0 = time.perf_counter()
                uv, _ = p.target(tk + h - latency_s)
                if n in t_tgt:
                    t_tgt[n].append(time.perf_counter() - t0)
                got[n] = uv
            if any(uv is None for uv in got.values()):
                continue
            for n in names:
                out["err"][n].append(np.asarray(got[n]) - tru)
            out["D"].append(d); out["speed"].append(speed[k]); out["h"].append(h)
            out["play"].append(win is not None and win[0] <= tk <= win[1])
    fb = {n: (preds[n].fallbacks, preds[n].fallbacks + preds[n].learned_used) for n in models}
    return out, t_obs, t_tgt, fb, win is not None


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--logs", nargs="+", required=True)
    ap.add_argument("--model", nargs="*", default=[], help="name=path.npz (or path: named by its file stem)")
    ap.add_argument("--h-ms", type=float, nargs="+", default=[60, 77, 100])
    ap.add_argument("--latency-ms", type=float, default=TrackConfig.latency_ms,
                    help="only shifts the asking time; the target time is t_k + h either way")
    ap.add_argument("--fast-mm-s", type=float, default=100.0)
    ap.add_argument("--max-z", type=float, default=TrackConfig.learned_max_z)
    ap.add_argument("--max-residual-ball", type=float, default=TrackConfig.learned_max_residual_ball)
    ap.add_argument("--gru-backend", choices=BACKENDS, default="numpy", help="stream models' GRU step (as track_run)")
    ap.add_argument("--gru-sync", choices=SYNCS, default="spin", help="GPU sync mode (as track_run)")
    ap.add_argument("--json", default=None)
    a = ap.parse_args(argv)
    paths = DS.find_logs(a.logs)
    if not paths:
        print("no logs")
        return 1
    models = {}
    for spec in a.model:
        name, _, p = spec.rpartition("=")
        m = load_model(p)
        if m.kind == "stream" and a.gru_backend != "numpy":    # window models run on numpy only
            m = load_model(p, a.gru_backend, a.gru_sync)
        models[name or Path(p).stem] = m
    hs = [h / 1e3 for h in a.h_ms]
    names = ["hold", "ca"] + list(models)
    err = {n: [] for n in names}
    D, speed, play, H = [], [], [], []
    t_obs = {n: [] for n in models}
    t_tgt = {n: [] for n in models}
    fb = {n: [0, 0] for n in models}
    any_play = False
    for p in paths:
        o, to, tt, f, has_play = replay(p, models, hs, a.latency_ms / 1e3, a.max_z, a.max_residual_ball)
        any_play |= has_play
        for n in names:
            err[n] += o["err"][n]
        D += o["D"]; speed += o["speed"]; play += o["play"]; H += o["h"]
        for n in models:
            t_obs[n] += to[n]; t_tgt[n] += tt[n]
            fb[n][0] += f[n][0]; fb[n][1] += f[n][1]
    D, speed, play, H = np.array(D), np.array(speed), np.array(play, bool), np.array(H)
    err = {n: np.array(e).reshape(-1, 2) for n, e in err.items()}
    subsets = {"all": np.ones(len(D), bool)}
    if any_play:
        subsets["play"] = play
    subsets["fast"] = np.nan_to_num(speed, nan=-1.0) >= a.fast_mm_s
    rows = []
    for sname, sm in subsets.items():
        for h in hs:
            k = sm & np.isclose(H, h)
            r = {"subset": sname, "h_ms": round(h * 1e3, 1), "n": int(k.sum())}
            for n in names:
                e = err[n][k]
                r[f"{n}_px"] = float(np.sqrt(np.mean(np.sum(e ** 2, 1)))) if len(e) else None
                r[f"{n}_mm"] = (float(np.sqrt(np.mean(np.sum(CAL.ball_px_to_mm_array(e, D[k][:, None]) ** 2, 1))))
                                if len(e) else None)
            rows.append(r)
    cols = ["subset", "h_ms", "n"] + [f"{n}_mm" for n in names] + [f"{n}_px" for n in names]
    print("| " + " | ".join(cols) + " |")
    print("|" + "---|" * len(cols))
    for r in rows:
        print("| " + " | ".join(f"{r[c]:.2f}" if isinstance(r.get(c), float) else str(r.get(c)) for c in cols) + " |")
    timing = {}
    for n in models:
        q = lambda x: [round(float(np.percentile(np.array(x) * 1e3, p)), 3) for p in (50, 99)] if x else None
        timing[n] = {"observe_ms_p50_p99": q(t_obs[n]), "target_ms_p50_p99": q(t_tgt[n]),
                     "fallbacks": fb[n][0], "targets": fb[n][1], "kind": models[n].kind,
                     "backend": models[n].backend_info.get("backend")}
        print(f"{n} ({models[n].kind}): observe p50 / p99 {timing[n]['observe_ms_p50_p99']} ms, target "
              f"{timing[n]['target_ms_p50_p99']} ms, fallback {fb[n][0]} of {fb[n][1]} targets")
    if not any_play:
        print("no mover log found next to the camera logs: no play subset")
    if a.json:
        Path(a.json).write_text(json.dumps({"logs": [str(p) for p in paths], "models": a.model, "rows": rows,
                                            "timing": timing, "latency_ms": a.latency_ms, "blas": blas_info()}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
