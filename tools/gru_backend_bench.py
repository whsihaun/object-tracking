#!/usr/bin/env python3
"""Bench the streaming GRU's backends under the tracker's load, without hardware.

Each condition runs in a fresh process (OPENBLAS_NUM_THREADS only works before numpy loads): a 60 Hz 'vision'
thread does OpenCV work on a 1280x720 frame and then one GRU step on recorded inputs (the rows a real log gives
through train/dataset.stream_replay), and a 100 Hz 'control' thread sleeps to its next tick and calls the
model's head on the latest hidden state, as Predictor.target does. Conditions:

  nomodel       OpenCV work + control only (no model), one BLAS thread
  numpy1        numpy step, OPENBLAS_NUM_THREADS=1 (what tools/track_run.py now sets)
  numpy6        numpy step, OpenBLAS's default thread pool (positive control: the load that tripped the watchdog)
  trt_blocking  GPU step (src/track/gru_trt), CPU waits blocked on the sync
  trt_spin      GPU step, CPU spins on the sync

Per run: step p50 / p99 / max [ms], OpenCV work p50 / p99 [ms], control gaps p50 / p99 / max [ms] and how many
are over 20 ms, process CPU [% of one core], threads, the BLAS pool in force, and for GPU runs the largest
difference of the head output from numpy on the same steps [ball diameters]. The rounds rotate the order of
the conditions. The rule that picks the backend is in RULE below and is applied to the medians / means.

  python3 tools/gru_backend_bench.py --model models/pred_rs_h512.npz --log <recording csv> \
      --seconds 40 --rounds 3 --json logs/experiments/<name>.json
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CONDITIONS = ("nomodel", "numpy1", "numpy6", "trt_blocking", "trt_spin")
H_S = 0.077                                    # the head's horizon in the bench (the offline main metric's h)
RULE = ("valid only if numpy6's OpenCV work p99 >= 2 x numpy1's (the bench sees the known starvation) and every "
        "GPU run's head differs from numpy by <= 1e-3 ball diameters; a GPU variant is adopted if its median step "
        "p99 <= numpy1's median step p99 and its mean CPU <= numpy1's mean CPU + 1 %-point; if both GPU variants "
        "qualify, the one with the lower median step p99; if none, numpy1")


def child(cond: str, model_path: str, log_path: str, secs: float) -> dict:
    import threading

    import cv2
    import numpy as np

    sys.path.insert(0, str(ROOT))
    from src.track.predictor import StreamGRUModel, blas_info
    from train import dataset as DS

    with np.load(model_path, allow_pickle=False) as z:
        arrays = {k: z[k] for k in z.files if k != "meta"}
        meta = json.loads(str(z["meta"]))
    ref = StreamGRUModel(arrays, meta)
    m = None
    if cond.startswith("numpy"):
        m = ref
    elif cond.startswith("trt"):
        from src.track.gru_trt import TrtStreamGRUModel
        m = TrtStreamGRUModel(arrays, meta, sync=cond.split("_", 1)[1])
    rows = [r for _, _, r, _, _, n in DS.stream_replay(DS.load_run(log_path)) if r is not None]
    xs = [ref.normalise(r) for r in rows]
    frame = np.random.default_rng(0).integers(0, 255, (720, 1280, 3)).astype(np.uint8)
    stop = threading.Event()
    gaps, work, step, hs = [], [], [], []
    latest = {"h": m.zero() if m else None}

    def control():
        nxt, last = time.perf_counter(), None
        while not stop.is_set():
            nxt += 0.01
            d = nxt - time.perf_counter()
            if d > 0:
                time.sleep(d)
            now = time.perf_counter()
            if last is not None:
                gaps.append((now - last) * 1e3)
            last = now
            if m is not None:
                m.head(latest["h"], H_S)

    def vision():
        h, k, nxt = (m.zero() if m else None), 0, time.perf_counter()
        while not stop.is_set():
            nxt += 1 / 60
            d = nxt - time.perf_counter()
            if d > 0:
                time.sleep(d)
            t0 = time.perf_counter()
            hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
            cv2.inRange(hsv, (0, 120, 40), (20, 255, 254))
            cv2.GaussianBlur(frame, (5, 5), 0)
            t1 = time.perf_counter()
            if m is not None:
                h = m.step(xs[k % len(xs)], h)
                latest["h"] = h
                hs.append(h)
                k += 1
            t2 = time.perf_counter()
            work.append((t1 - t0) * 1e3)
            step.append((t2 - t1) * 1e3)

    th = [threading.Thread(target=control), threading.Thread(target=vision)]
    c0 = os.times()
    for t in th:
        t.start()
    time.sleep(secs)
    threads = len(os.listdir(f"/proc/{os.getpid()}/task"))
    stop.set()
    for t in th:
        t.join()
    c1 = os.times()
    cpu = (c1.user - c0.user + c1.system - c0.system) / secs * 100
    diff = None
    if cond.startswith("trt"):                         # same steps on numpy, after the timing
        hr, diff = ref.zero(), 0.0
        for k, h in enumerate(hs):
            hr = ref.step(xs[k % len(xs)], hr)
            diff = max(diff, float(np.max(np.abs(m.head(h, H_S) - ref.head(hr, H_S)))))
    g, w, s = np.array(gaps), np.array(work), np.array(step)

    def q(a, p):
        return round(float(np.percentile(a, p)), 3)

    return {"cond": cond, "seconds": secs, "env_OPENBLAS_NUM_THREADS": os.environ.get("OPENBLAS_NUM_THREADS"),
            "blas": blas_info(), "threads_in_process": threads, "cpu_pct": round(cpu, 1),
            "backend": getattr(m, "backend_info", None) if m else None, "steps": len(hs), "frames": len(w),
            "ticks": len(g), "step_p50": q(s, 50) if m else None, "step_p99": q(s, 99) if m else None,
            "step_max": round(float(s.max()), 3) if m else None, "cv_work_p50": q(w, 50), "cv_work_p99": q(w, 99),
            "ctrl_gap_p50": q(g, 50), "ctrl_gap_p99": q(g, 99), "ctrl_gap_max": round(float(g.max()), 3),
            "ctrl_gaps_over_20ms": int((g > 20).sum()), "head_maxdiff_ball": diff}


def run_child(cond: str, a) -> dict:
    env = dict(os.environ)
    if cond == "numpy6":
        env.pop("OPENBLAS_NUM_THREADS", None)
    else:
        env["OPENBLAS_NUM_THREADS"] = "1"
    r = subprocess.run([sys.executable, __file__, "--child", cond, "--model", a.model, "--log", a.log,
                        "--seconds", str(a.seconds)], cwd=ROOT, env=env, capture_output=True, text=True)
    if r.returncode != 0:
        raise RuntimeError(f"{cond}: exit {r.returncode}\n{r.stderr[-1500:]}")
    return json.loads(r.stdout.strip().splitlines()[-1])


def summarise(runs: list) -> dict:
    import statistics as st
    out = {}
    for c in CONDITIONS:
        rs = [r for r in runs if r["cond"] == c]

        def med(k):
            v = [r[k] for r in rs if r[k] is not None]
            return round(st.median(v), 3) if v else None
        cpu = [r["cpu_pct"] for r in rs]
        out[c] = {"n": len(rs), "cpu_mean": round(st.mean(cpu), 1), "cpu_sd": round(st.stdev(cpu), 1) if len(cpu) > 1 else 0.0,
                  **{k: med(k) for k in ("step_p50", "step_p99", "step_max", "cv_work_p50", "cv_work_p99",
                                         "ctrl_gap_p99", "ctrl_gap_max")},
                  "ctrl_gaps_over_20ms": sum(r["ctrl_gaps_over_20ms"] for r in rs),
                  "blas_threads": sorted({r["blas"]["threads"] for r in rs}, key=str),
                  "head_maxdiff_ball": max((r["head_maxdiff_ball"] for r in rs if r["head_maxdiff_ball"] is not None), default=None)}
    return out


def decide(s: dict) -> dict:
    n1, n6 = s["numpy1"], s["numpy6"]
    checks = {"positive_control": n6["cv_work_p99"] >= 2 * n1["cv_work_p99"],
              "gpu_equal_to_numpy": all(s[c]["head_maxdiff_ball"] is not None and s[c]["head_maxdiff_ball"] <= 1e-3
                                        for c in ("trt_blocking", "trt_spin"))}
    qual = {c: s[c]["step_p99"] <= n1["step_p99"] and s[c]["cpu_mean"] <= n1["cpu_mean"] + 1.0
            for c in ("trt_blocking", "trt_spin")}
    ok = [c for c, v in qual.items() if v]
    pick = min(ok, key=lambda c: s[c]["step_p99"]) if ok else "numpy1"
    return {"valid": all(checks.values()), "checks": checks, "qualifies": qual, "adopt": pick}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--model", required=True)
    ap.add_argument("--log", required=True, help="a recording whose stream rows feed the step")
    ap.add_argument("--seconds", type=float, default=40.0)
    ap.add_argument("--rounds", type=int, default=3)
    ap.add_argument("--json", default=None)
    ap.add_argument("--child", choices=CONDITIONS, default=None, help=argparse.SUPPRESS)
    a = ap.parse_args(argv)
    if a.child:
        print(json.dumps(child(a.child, a.model, a.log, a.seconds)), flush=True)
        return 0
    sys.stdout.reconfigure(line_buffering=True)
    print(f"rule: {RULE}")
    runs = []
    try:
        for k in range(a.rounds):
            order = CONDITIONS[k % len(CONDITIONS):] + CONDITIONS[:k % len(CONDITIONS)]
            for c in order:
                r = run_child(c, a)
                r["round"] = k + 1
                runs.append(r)
                print(f"round {k + 1} {c:13s} cpu {r['cpu_pct']:6.1f} %  threads {r['threads_in_process']:3d}  "
                      f"blas {r['blas']['threads']}  step p50/p99/max {r['step_p50']}/{r['step_p99']}/{r['step_max']} ms  "
                      f"cv p99 {r['cv_work_p99']} ms  ctrl gap p99/max {r['ctrl_gap_p99']}/{r['ctrl_gap_max']} ms "
                      f"(>20 ms: {r['ctrl_gaps_over_20ms']})  head diff {r['head_maxdiff_ball']}")
    except Exception as e:                                  # noqa: BLE001
        print(f"result: FAILED ({e})")
        return 1
    s = summarise(runs)
    d = decide(s)
    print("\ncondition      n  CPU % mean±sd   step p50 / p99 / max [ms]   cv work p50 / p99 [ms]   ctrl gap p99 / max [ms]  >20ms  BLAS")
    for c in CONDITIONS:
        v = s[c]
        print(f"{c:13s} {v['n']:2d}  {v['cpu_mean']:6.1f} ± {v['cpu_sd']:4.1f}   {v['step_p50']} / {v['step_p99']} / {v['step_max']}"
              f"   {v['cv_work_p50']} / {v['cv_work_p99']}   {v['ctrl_gap_p99']} / {v['ctrl_gap_max']}   {v['ctrl_gaps_over_20ms']}   {v['blas_threads']}")
    print(f"\nchecks {d['checks']}; qualifies {d['qualifies']}; adopt {d['adopt']}")
    if a.json:
        Path(a.json).write_text(json.dumps({"tool": "tools/gru_backend_bench.py", "model": a.model, "log": a.log,
                                            "seconds": a.seconds, "rounds": a.rounds, "rule": RULE, "runs": runs,
                                            "summary": s, "decision": d}, indent=1))
        print(f"wrote {a.json}")
    print(f"result: {'OK' if d['valid'] else 'FAILED (bench not valid: ' + str(d['checks']) + ')'}")
    return 0 if d["valid"] else 1


if __name__ == "__main__":
    sys.exit(main())
