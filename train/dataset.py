"""Training samples for the learned predictor from camera logs (docs/design/17 section 6). numpy only.

A camera log is any <run>-cam-orin.csv / <run>-orin.csv with frame_ts, u_px, v_px, detected, diameter_px
(tools/vision_run.py, laser_gate_run.py, track_run.py). The Kalman tracker is replayed frame by frame with
the run-time settings (src/track/config.KALMAN_PX) and the same feature code as src/track/predictor.py.

Sample at frame k, horizon h:
    x = window_features(last `window` frame rows)            (window, 6)
    y = (truth(t_k + h) - CA extrapolation of x_k by h) / D   (2,)  D = ball diameter [px] at k
truth(t) = linear interpolation between the two detections around t, only if both exist and are less than
max_gap_s apart (a miss there drops the sample, no invented labels).

Streams (stream kind, build_streams): one row of STREAM_FEATURES per frame with a Kalman posterior and a
ball diameter, from src/track/predictor.StreamInput like Predictor.observe, and per row `per_frame` random
horizons with their labels (NaN where truth_at has none). A row with n == 1 starts a new segment: the
hidden state is zero before it (track start or a track lost and found again), as at run time.
"""

from __future__ import annotations

import csv
import math
from collections import deque
from pathlib import Path

import numpy as np

from src import kalman as K
from src.track.config import KALMAN_PX
from src.track.predictor import STREAM_FEATURES, StreamInput, ca_extrapolate, frame_row, window_features


def _f(x):
    try:
        v = float(x)
        return v if math.isfinite(v) else None
    except (TypeError, ValueError):
        return None


def load_run(path) -> dict:
    """Arrays t, u, v, d (NaN where not detected), sorted by frame time, duplicate frame times dropped."""
    t, u, v, d = [], [], [], []
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            ts = _f(r.get("frame_ts"))
            if ts is None:
                continue
            det = str(r.get("detected", "")).strip() in ("1", "True", "true")
            uu, vv, dd = _f(r.get("u_px")), _f(r.get("v_px")), _f(r.get("diameter_px"))
            ok = det and None not in (uu, vv, dd) and dd > 0
            t.append(ts); u.append(uu if ok else np.nan); v.append(vv if ok else np.nan); d.append(dd if ok else np.nan)
    t, u, v, d = map(np.asarray, (t, u, v, d))
    order = np.argsort(t, kind="stable")
    t, u, v, d = t[order], u[order], v[order], d[order]
    keep = np.concatenate([[True], np.diff(t) > 0])
    return {"t": t[keep], "u": u[keep], "v": v[keep], "d": d[keep], "path": str(path)}


def truth_at(run: dict, tq: float, max_gap_s: float):
    t, u, v = run["t"], run["u"], run["v"]
    i = int(np.searchsorted(t, tq))
    if i <= 0 or i >= len(t):
        return None
    a, b = i - 1, i
    if np.isnan(u[a]) or np.isnan(u[b]) or t[b] - t[a] > max_gap_s:
        return None
    w = (tq - t[a]) / (t[b] - t[a])
    return np.array([u[a] + w * (u[b] - u[a]), v[a] + w * (v[b] - v[a])])


def replay(run: dict, window: int):
    """Yield (k, t_k, rows (window, 6) or None, x_post (2, 3) or None, D) per frame, like Predictor.observe."""
    tr = K.TargetTracker(KALMAN_PX)
    rows: deque = deque(maxlen=window)
    prev_t, track_n, last_d = None, None, None
    for k, tk in enumerate(run["t"]):
        z = None if np.isnan(run["u"][k]) else (run["u"][k], run["v"][k])
        st = tr.step(float(tk), z)
        if not np.isnan(run["d"][k]):
            last_d = float(run["d"][k])
        post = tr.posterior()
        if post is None or tr.stats["tracks_started"] != track_n:
            rows.clear(); prev_t = None; track_n = tr.stats["tracks_started"]
        if post is None:
            yield k, float(tk), None, None, last_d
            continue
        rows.append(frame_row(float(tk), prev_t, post[0], bool(st.accepted)))
        prev_t = float(tk)
        yield k, float(tk), (np.array(rows) if len(rows) == window else None), post[0], last_d


def build(paths, window=16, h_range=(0.02, 0.15), per_frame=4, max_gap_s=0.04, seed=0, fixed_h=None):
    """Samples from all runs: X (n, window, 6), H (n,), Y (n, 2), D (n,), run index (n,), also the
    'hold last detection' error E_none (n, 2) [px] for the evaluation table."""
    rng = np.random.default_rng(seed)
    X, H, Y, Dm, R, E0 = [], [], [], [], [], []
    for ri, p in enumerate(paths):
        run = load_run(p)
        for k, tk, rows, x, d in replay(run, window):
            if rows is None or not d:
                continue
            hs = [fixed_h] if fixed_h is not None else rng.uniform(*h_range, per_frame)
            for h in hs:
                tru = truth_at(run, tk + h, max_gap_s)
                if tru is None:
                    continue
                ca = ca_extrapolate(x, h)
                X.append(window_features(rows, d)); H.append(h); Y.append((tru - ca) / d); Dm.append(d); R.append(ri)
                last = np.array([run["u"][k], run["v"][k]]) if not np.isnan(run["u"][k]) else x[:, 0]
                E0.append(tru - last)
    if not X:
        return None
    return {"X": np.array(X, np.float32), "H": np.array(H, np.float32), "Y": np.array(Y, np.float32),
            "D": np.array(Dm, np.float32), "R": np.array(R), "E_none": np.array(E0, np.float32),
            "paths": [str(p) for p in paths], "window": window, "h_range": list(h_range)}


def stream_replay(run: dict):
    """Yield (k, t_k, row (len(STREAM_FEATURES),) or None, x_post (2, 3) or None, D, n since the reset) per
    frame, like Predictor.observe with a stream model (the same StreamInput and reset rule)."""
    tr = K.TargetTracker(KALMAN_PX)
    sin = StreamInput()
    last_d = None
    for k, tk in enumerate(run["t"]):
        z = None if np.isnan(run["u"][k]) else (run["u"][k], run["v"][k])
        st = tr.step(float(tk), z)
        if not np.isnan(run["d"][k]):
            last_d = float(run["d"][k])
        post = tr.posterior()
        x = None if post is None else post[0]
        if x is None or tr.stats["tracks_started"] != sin.track_n:
            sin.reset(tr.stats["tracks_started"])
        if x is None:
            yield k, float(tk), None, None, last_d, 0
            continue
        row = sin.row(float(tk), x, bool(st.accepted), last_d)
        yield k, float(tk), row, x, last_d, sin.n


def truth_array(run: dict, tq: np.ndarray, max_gap_s: float) -> np.ndarray:
    """truth_at for an array of times: (..., 2), NaN where truth_at gives None."""
    t, u, v = run["t"], run["u"], run["v"]
    i = np.searchsorted(t, tq)
    ok = (i > 0) & (i < len(t))
    a, b = np.clip(i - 1, 0, len(t) - 1), np.clip(i, 0, len(t) - 1)
    ok &= ~np.isnan(u[a]) & ~np.isnan(u[b]) & (t[b] - t[a] <= max_gap_s)
    w = (tq - t[a]) / np.where(t[b] > t[a], t[b] - t[a], 1.0)
    out = np.stack([u[a] + w * (u[b] - u[a]), v[a] + w * (v[b] - v[a])], -1)
    out[~ok] = np.nan
    return out


def build_streams(paths, h_range=(0.02, 0.15), per_frame=4, max_gap_s=0.04, seed=0, fixed_h=None) -> list:
    """Per run: rows (N, F), n (N,) since the reset (n == 1 starts a segment), H (N, K) horizons [s],
    Y (N, K, 2) = (truth - CA) / D with NaN where there is no truth, D (N,), t (N,), k (N,) frame index,
    E_hold (N, K, 2) [px] = truth - the frame's detection (the Kalman position on a miss)."""
    rng = np.random.default_rng(seed)
    out = []
    for p in paths:
        run = load_run(p)
        rows, ns, xs, ds, ts, ks = [], [], [], [], [], []
        for k, tk, row, x, d, n in stream_replay(run):
            if row is None:
                continue
            rows.append(row); ns.append(n); xs.append(x); ds.append(d); ts.append(tk); ks.append(k)
        if not rows:
            continue
        N = len(rows)
        ts, ds = np.array(ts), np.array(ds)
        H = np.full((N, 1), fixed_h) if fixed_h is not None else rng.uniform(*h_range, (N, per_frame))
        tru = truth_array(run, ts[:, None] + H, max_gap_s)
        ca = np.array([[ca_extrapolate(x, h) for h in hk] for x, hk in zip(xs, H)])
        last = np.array([[run["u"][k], run["v"][k]] if not np.isnan(run["u"][k]) else x[:, 0] for k, x in zip(ks, xs)])
        out.append({"rows": np.array(rows, np.float32), "n": np.array(ns), "H": H.astype(np.float32),
                    "Y": ((tru - ca) / ds[:, None, None]).astype(np.float32), "D": ds.astype(np.float32),
                    "t": ts, "k": np.array(ks), "E_hold": (tru - last[:, None, :]).astype(np.float32),
                    "path": str(p), "features": list(STREAM_FEATURES)})
    return out


def find_logs(patterns) -> list:
    out = []
    for pat in patterns:
        p = Path(pat)
        out += sorted(p.parent.glob(p.name)) if any(c in p.name for c in "*?[") else [p]
    return [p for p in out if p.suffix == ".csv"]
