#!/usr/bin/env python3
"""Report of tracking runs: integrity, accuracy, timing and latency in one table (demo.sh / free.sh print it).

    .venv/bin/python tools/run_report.py <run id> [<run id> ...] [--dir logs/runs] [--json out.json]

A run id is the track_run --run-id (its logs <id>-cam-orin / <id>-ctrl-orin). The window:
  mover runs   the target mover's play phase (its log is found by start time: started 0-30 s after the
               camera log; tools/track_eval.play_window)
  free runs    (header target = hand, no mover) the whole camera log
Rows (AGENTS.md section 8 metrics, computed from the logs; px -> mm only through src/sensing/calib):
  integrity    tools/check_log.py on ctrl (100 Hz), cam (60 Hz), mover (50 Hz): PASS / VOID
  accuracy     error RMS [mm] and [px], p95 [mm], hit rate (r = 20 mm) over laser-ON frames with ball and spot,
               hit counting a laser-ON frame without a spot as a miss; ball >= 100 mm/s: error RMS and the
               mean along the ball's direction (- = spot behind the ball)
  vision       processing FPS mean / min (1 s bins), detection failures, dropped frames (seq), frame
               processing p50 / p99 [ms]
  control      tick dt mean / max [ms], watchdog trips, laser ON share of the window, learned predictor share
  latency      the run's compensation (latency_ms); detection age at the control tick p50 / p99 [ms] (frame
               read -> used); command -> spot L50 is not measured per run: MEASURED_CMD_TO_SPOT below
Ends with report: OK when every run's logs PASS and no watchdog tripped, else FAILED (with the reasons; exit 1).
"""

from __future__ import annotations

import argparse
import contextlib
import csv
import io
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))
import check_log                                   # noqa: E402
import track_eval as TE                            # noqa: E402
from src.sensing import calib as CAL               # noqa: E402

# Not measured per run: the step-command method (tools/latency_run.py), 3 runs x 40 steps, 2026-12-14.
MEASURED_CMD_TO_SPOT = "L50 77.1 +- 0.4 ms (n = 3, logs/experiments/2026-12-14-latency.md)"
FAST_MM_S = 100.0
RATES = {"ctrl": 100, "cam": 60, "mover": 50}


def _wall(j: dict) -> datetime:
    return datetime.strptime(j["start_wall"], "%Y-%m-%d %H:%M:%S %z")


def find_mover(cam_json: Path, folder: Path):
    """The mover log that started 0-30 s after this camera log (wall clock), or None."""
    t = _wall(json.loads(cam_json.read_text()))
    best = None
    for p in folder.glob("*-mover-*-orin.json"):
        try:
            d = (_wall(json.loads(p.read_text())) - t).total_seconds()
        except (ValueError, KeyError, json.JSONDecodeError):
            continue
        if 0 <= d <= 30 and (best is None or d < best[0]):
            best = (d, p.with_suffix(".csv"))
    return best[1] if best else None


def integrity(path: Path, rate: int) -> str:
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        rc = check_log.main([str(path), "--rate", str(rate)])
    return "PASS" if rc == 0 else "VOID"


def _rows(path: Path) -> list:
    with open(path) as f:
        return list(csv.DictReader(f))


def fast_metrics(rows: list) -> dict:
    """Ball >= FAST_MM_S (from the detections, 5-frame mean, centred difference): error RMS and along-track mean."""
    r = [x for x in rows if TE._on(x["detected"]) and TE._f(x["diameter_px"])]
    if len(r) < 10:
        return {"fast_pairs": 0, "fast_err_rms_mm": None, "fast_along_mm": None}
    t = np.array([float(x["frame_ts"]) for x in r])
    u, v = np.array([float(x["u_px"]) for x in r]), np.array([float(x["v_px"]) for x in r])
    d = np.array([float(x["diameter_px"]) for x in r])
    k = np.ones(5) / 5
    vu, vv = np.gradient(np.convolve(u, k, "same"), t), np.gradient(np.convolve(v, k, "same"), t)
    speed = CAL.ball_px_to_mm_array(np.hypot(vu, vv), d)
    pair = np.array([TE._on(x["laser_on"]) and TE._on(x["spot_detected"]) and TE._f(x["err_mm"]) is not None for x in r])
    su = np.array([TE._f(x["spot_u"]) if TE._f(x["spot_u"]) is not None else np.nan for x in r])
    sv = np.array([TE._f(x["spot_v"]) if TE._f(x["spot_v"]) is not None else np.nan for x in r])
    eu, ev = CAL.ball_px_to_mm_array(su - u, d), CAL.ball_px_to_mm_array(sv - v, d)
    n = np.maximum(np.hypot(vu, vv), 1e-9)
    along = (eu * vu + ev * vv) / n
    err = np.array([TE._f(x["err_mm"]) if TE._f(x["err_mm"]) is not None else np.nan for x in r])
    m = pair & (speed >= FAST_MM_S)
    return {"fast_pairs": int(m.sum()), "fast_share": float(m.sum() / max(1, pair.sum())),
            "fast_err_rms_mm": float(np.sqrt(np.mean(err[m] ** 2))) if m.any() else None,
            "fast_along_mm": float(np.mean(along[m])) if m.any() else None}


def report(run_id: str, folder: Path) -> dict:
    cam, ctrl = folder / f"{run_id}-cam-orin.csv", folder / f"{run_id}-ctrl-orin.csv"
    if not cam.exists() or not ctrl.exists():
        return {"run": run_id, "missing": [str(p) for p in (cam, ctrl) if not p.exists()]}
    cj, kj = json.loads(cam.with_suffix(".json").read_text()), json.loads(ctrl.with_suffix(".json").read_text())
    st = kj["settings"]
    free = st.get("target") == "hand"
    mover = None if free else find_mover(cam.with_suffix(".json"), folder)
    out = {"run": run_id, "target": st.get("target", "mover"), "mode": st["track"]["mode"] + ("+fb" if st["track"].get("feedback") else ""),
           "latency_ms": st["track"].get("latency_ms"),
           "backend": (st.get("model_backend") or {}).get("backend"), "sync": (st.get("model_backend") or {}).get("sync_in_force"),
           "blas_threads": (st.get("blas") or {}).get("threads"), "mover_log": str(mover) if mover else None}
    out["integrity"] = {"ctrl": integrity(ctrl, RATES["ctrl"]), "cam": integrity(cam, RATES["cam"]),
                        "mover": integrity(mover, RATES["mover"]) if mover else ("n/a (free)" if free else "MISSING")}
    t0 = cj["summary"]["t0_monotonic_s"]
    crow = _rows(cam)
    if mover:
        a, b = TE.play_window(mover)
        out["window"] = "mover play"
    else:
        ts = [TE._f(r["frame_ts"]) for r in crow if TE._f(r["frame_ts"]) is not None]
        a, b = t0 + min(ts), t0 + max(ts)
        out["window"] = "whole run" if free else "whole run (no mover log found)"
    acc = TE.evaluate_window(cam, a, b)
    win = [r for r in crow if TE._f(r["frame_ts"]) is not None and a <= t0 + float(r["frame_ts"]) <= b]
    epx = np.array([TE._f(r["err_px"]) for r in win if TE._on(r["laser_on"]) and TE._on(r["detected"]) and TE._f(r["err_px"]) is not None])
    out["accuracy"] = {**acc, "err_rms_px": float(np.sqrt(np.mean(epx ** 2))) if len(epx) else None, **fast_metrics(win)}
    ft = np.array([float(r["frame_ts"]) for r in crow if TE._f(r["frame_ts"]) is not None])
    bins = np.bincount(((ft - ft[0]) // 1.0).astype(int))[1:-1] if len(ft) > 2 else np.array([])
    seq = np.array([int(float(r["seq"])) for r in crow if TE._f(r["seq"]) is not None])
    proc = np.array([TE._f(r["proc_ms"]) for r in crow if TE._f(r["proc_ms"]) is not None])
    out["vision"] = {"frames": len(crow), "fps_mean": float((len(ft) - 1) / (ft[-1] - ft[0])) if len(ft) > 1 else None,
                     "fps_min_1s": int(bins.min()) if len(bins) else None,
                     "detect_fail_window": sum(not TE._on(r["detected"]) for r in win),
                     "detect_fail_run": sum(not TE._on(r["detected"]) for r in crow),
                     "dropped_frames": int(np.sum(np.diff(seq) - 1)) if len(seq) > 1 else None,
                     "proc_p50_ms": float(np.percentile(proc, 50)) if len(proc) else None,
                     "proc_p99_ms": float(np.percentile(proc, 99)) if len(proc) else None}
    krow = _rows(ctrl)
    tk = np.array([float(r["t"]) for r in krow])
    kw = [r for r in krow if a <= kj["summary"]["t0_monotonic_s"] + float(r["t"]) <= b]
    age = np.array([TE._f(r["det_age_ms"]) for r in kw if TE._f(r["det_age_ms"]) is not None])
    on = [TE._on(r["ch15_on"]) for r in kw]
    out["control"] = {"ticks": len(krow), "dt_mean_ms": float(np.mean(np.diff(tk)) * 1e3) if len(tk) > 1 else None,
                      "dt_max_ms": float(np.max(np.diff(tk)) * 1e3) if len(tk) > 1 else None,
                      "watchdog_trips": kj["summary"].get("watchdog_trips"),
                      "laser_on_share": float(np.mean(on)) if on else None,
                      "learned_share": (sum(r["src"] == "learned" for r in kw) / len(kw)) if kw and out["mode"].startswith("learned") else None,
                      "off_events": kj["summary"].get("off_events")}
    out["latency"] = {"compensation_ms": out["latency_ms"],
                      "det_age_p50_ms": float(np.percentile(age, 50)) if len(age) else None,
                      "det_age_p99_ms": float(np.percentile(age, 99)) if len(age) else None,
                      "cmd_to_spot": MEASURED_CMD_TO_SPOT}
    probs = [f"{k} log {v}" for k, v in out["integrity"].items() if v not in ("PASS", "n/a (free)")]
    if out["control"]["watchdog_trips"]:
        probs.append(f"watchdog tripped {out['control']['watchdog_trips']} time(s)")
    out["problems"] = probs
    return out


def _fmt(v, nd=2):
    if v is None:
        return "-"
    if isinstance(v, float):
        return f"{v:.{nd}f}"
    return str(v)


ROWS = [
    ("RUN", None),
    ("condition", lambda r: r["mode"] + (f" {r['latency_ms']:g}" if r["mode"].startswith(("kf_lag", "learned")) else "")),
    ("GRU step / BLAS threads", lambda r: f"{r['backend'] or '-'}{'/' + r['sync'] if r['sync'] else ''} / {r['blas_threads']}"),
    ("window", lambda r: r["window"]),
    ("INTEGRITY", None),
    ("ctrl/cam/mover log", lambda r: f"{r['integrity']['ctrl']}/{r['integrity']['cam']}/{r['integrity']['mover'].split(' ')[0]}"),
    ("ACCURACY (window)", None),
    ("error RMS [mm]", lambda r: _fmt(r["accuracy"]["err_rms_mm"])),
    ("error RMS [px]", lambda r: _fmt(r["accuracy"]["err_rms_px"], 1)),
    ("error p95 [mm]", lambda r: _fmt(r["accuracy"]["err_p95_mm"])),
    ("hit rate (r 20 mm)", lambda r: _fmt(r["accuracy"]["hit"], 3)),
    ("hit, no spot = miss", lambda r: _fmt(r["accuracy"]["hit_all"], 3)),
    (f"ball >= {FAST_MM_S:g} mm/s: RMS [mm]", lambda r: _fmt(r["accuracy"]["fast_err_rms_mm"])),
    ("  lag along motion [mm]", lambda r: _fmt(r["accuracy"]["fast_along_mm"])),
    ("  share of frames", lambda r: _fmt(r["accuracy"].get("fast_share"), 2)),
    ("VISION (whole run)", None),
    ("processing FPS mean / min", lambda r: f"{_fmt(r['vision']['fps_mean'], 1)} / {_fmt(r['vision']['fps_min_1s'])}"),
    ("detection failures win / run", lambda r: f"{r['vision']['detect_fail_window']} / {r['vision']['detect_fail_run']}"),
    ("dropped frames", lambda r: _fmt(r["vision"]["dropped_frames"])),
    ("frame processing p50/p99 [ms]", lambda r: f"{_fmt(r['vision']['proc_p50_ms'], 1)} / {_fmt(r['vision']['proc_p99_ms'], 1)}"),
    ("CONTROL", None),
    ("tick dt mean / max [ms]", lambda r: f"{_fmt(r['control']['dt_mean_ms'])} / {_fmt(r['control']['dt_max_ms'], 1)}"),
    ("watchdog trips", lambda r: _fmt(r["control"]["watchdog_trips"])),
    ("laser ON share (window)", lambda r: _fmt(r["control"]["laser_on_share"], 3)),
    ("learned predictor share", lambda r: _fmt(r["control"]["learned_share"], 3)),
    ("LATENCY", None),
    ("compensation [ms]", lambda r: _fmt(r["latency"]["compensation_ms"], 0)),
    ("detection age p50/p99 [ms]", lambda r: f"{_fmt(r['latency']['det_age_p50_ms'], 1)} / {_fmt(r['latency']['det_age_p99_ms'], 1)}"),
]


def table(reps: list) -> str:
    ok = [r for r in reps if "missing" not in r]
    names = [r["run"].split("-", 4)[-1] if r["run"].count("-") >= 4 else r["run"] for r in ok]
    body = []
    for label, fn in ROWS:
        cells = None
        if fn is not None:
            cells = []
            for r in ok:
                try:
                    cells.append(fn(r))
                except (KeyError, TypeError):
                    cells.append("-")
        body.append((label, fn, cells))
    w = max([12] + [len(n) for n in names] + [len(c) for _, _, cs in body if cs for c in cs])
    lines = []
    for label, fn, cells in body:
        if fn is None:
            lines.append(f"{label:30s}" + "".join(f"{n:>{w + 2}s}" for n in names) if label == "RUN" else f"-- {label}")
        else:
            lines.append(f"{label:30s}" + "".join(f"{c:>{w + 2}s}" for c in cells))
    lines.append(f"command -> spot latency (not per run): {MEASURED_CMD_TO_SPOT}")
    for r in reps:
        if "missing" in r:
            lines.append(f"{r['run']}: logs missing {r['missing']}")
    return "\n".join(lines)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("run_ids", nargs="+")
    ap.add_argument("--dir", default=str(ROOT / "logs" / "runs"))
    ap.add_argument("--json", default=None)
    a = ap.parse_args(argv)
    folder = Path(a.dir)
    reps = [report(r, folder) for r in a.run_ids]
    print(table(reps))
    if a.json:
        Path(a.json).write_text(json.dumps(reps, indent=1, default=str))
    probs = [f"{r['run']}: logs missing" for r in reps if "missing" in r]
    probs += [f"{r['run']}: {p}" for r in reps if "missing" not in r for p in r["problems"]]
    print("report: OK" if not probs else "report: FAILED (" + "; ".join(probs) + ")")
    return 0 if not probs else 1


if __name__ == "__main__":
    sys.exit(main())
