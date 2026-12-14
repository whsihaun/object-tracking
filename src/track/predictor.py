"""Target position predictors for the tracking loop (docs/design/17 sections 4 and 6, 07 sections 4-5).

The vision thread calls observe() once per frame; the control thread calls target(now) every tick and
gets the image position (u, v) [px] to aim at. Modes (TrackConfig.mode):
  p, ff    the latest detection as it is (no filter)
  kf       the Kalman posterior position at the frame time
  kf_lag   the CA state extrapolated to now + L_act (07 section 4)
  learned  kf_lag + a GRU residual (07 section 5); falls back to kf_lag when the input is outside the
           training range or the residual is implausibly large (counted in `fallbacks`)

Learned models (train/train.py writes them, numpy inference here, no torch / onnxruntime on the Orin), two
kinds by the model file's meta "kind" (load_model):
  window  GRU over the last `window` frames of FEATURES (one row per frame, see frame_row), re-encoded every
          frame from a zero hidden state (GRUModel, float64)
  stream  one GRU step per frame on STREAM_FEATURES (StreamInput), the hidden state carried from the start
          of the track, usable after `warmup` frames (StreamGRUModel, float32: hidden 1024 fits the frame
          budget, logs/experiments/2026-12-14-rand-sweep.md section 1)
Both end in the same head MLP on [hidden, normalised horizon] -> residual / ball diameter, times y_std.
  residual = true position(t_k + h) - CA extrapolation(t_k + h), h = target time - frame time.
The same frame_row / window_features / StreamInput code builds the training samples (train/dataset.py): one
definition of the input.
"""

from __future__ import annotations

import json
import math
from collections import deque
from dataclasses import dataclass
from typing import Optional

import numpy as np

from src import kalman as K
from src.track.config import TrackConfig

FEATURES = ("du", "dv", "vu", "vv", "dt", "hit")   # du, dv, vu, vv in ball diameters (per s for v)
# streaming model, per frame: step of the Kalman position since the last row, velocity and acceleration (ball
# diameters, per s, per s^2), dt [s], hit, and the absolute image position [px] (where the ball is on this rig
# tells where a sweep must turn; the window model left it out)
STREAM_FEATURES = ("du", "dv", "vu", "vv", "au", "av", "dt", "hit", "u", "v")


def frame_row(t: float, prev_t: Optional[float], x_post: np.ndarray, hit: bool) -> np.ndarray:
    """Raw per-frame row [u, v, vu, vv, dt, hit] (u, v, vu, vv in px); normalised later by window_features."""
    dt = 0.0 if prev_t is None else t - prev_t
    return np.array([x_post[0, 0], x_post[1, 0], x_post[0, 1], x_post[1, 1], dt, 1.0 if hit else 0.0])


def window_features(rows: np.ndarray, diameter_px: float) -> np.ndarray:
    """(window, 6) raw rows (oldest first) -> FEATURES: positions relative to the newest row and
    everything in ball diameters, so the model does not depend on where the ball is or how far it is."""
    out = rows.copy()
    out[:, 0] = (rows[:, 0] - rows[-1, 0]) / diameter_px
    out[:, 1] = (rows[:, 1] - rows[-1, 1]) / diameter_px
    out[:, 2] = rows[:, 2] / diameter_px
    out[:, 3] = rows[:, 3] / diameter_px
    return out


class StreamInput:
    """Per-frame input rows of the streaming model and their reset, the same in Predictor.observe and
    train/dataset.py. reset() at a track start or loss; row() for each frame with a Kalman posterior."""

    def __init__(self) -> None:
        self.track_n = None
        self.reset(None)

    def reset(self, track_n) -> None:
        self.track_n, self.prev_t, self.prev_uv, self.n = track_n, None, None, 0

    def row(self, t: float, x_post: np.ndarray, hit: bool, diameter_px: Optional[float]) -> Optional[np.ndarray]:
        """STREAM_FEATURES row of this frame, or None without a ball diameter yet (then no GRU step)."""
        if not diameter_px:
            return None
        d = float(diameter_px)
        u, v = float(x_post[0, 0]), float(x_post[1, 0])
        du = 0.0 if self.prev_uv is None else (u - self.prev_uv[0]) / d
        dv = 0.0 if self.prev_uv is None else (v - self.prev_uv[1]) / d
        dt = 0.0 if self.prev_t is None else t - self.prev_t
        self.prev_t, self.prev_uv = t, (u, v)
        self.n += 1
        return np.array([du, dv, x_post[0, 1] / d, x_post[1, 1] / d, x_post[0, 2] / d, x_post[1, 2] / d,
                         dt, 1.0 if hit else 0.0, u, v])


def ca_extrapolate(x_post: np.ndarray, dt: float) -> np.ndarray:
    """Position (axes,) of the CA state dt seconds after its time (no covariance: the control tick only)."""
    return (x_post @ K.transition(dt).T)[:, 0]


def _sigmoid(x):
    # = 1 / (1 + exp(-x)) without exp overflowing (float32 overflows below x = -88)
    return 0.5 * (1.0 + np.tanh(0.5 * x))


class GRUModel:
    """numpy inference of train/train.py's ResidualGRU (PyTorch gate order r, z, n), window kind."""

    kind = "window"
    backend_info = {"backend": "numpy"}

    KEYS = ("w_ih", "w_hh", "b_ih", "b_hh", "h1_w", "h1_b", "h2_w", "h2_b", "x_mean", "x_std", "h_mean",
            "h_std", "y_std")

    def __init__(self, arrays: dict, meta: dict) -> None:
        missing = [k for k in self.KEYS if k not in arrays]
        if missing:
            raise ValueError(f"model file misses {missing}")
        self.a = {k: np.asarray(arrays[k], np.float64) for k in self.KEYS}
        self.meta = meta
        self.window = int(meta["window"])
        self.h_range = (float(meta["h_min_s"]), float(meta["h_max_s"]))
        self.hidden = self.a["w_hh"].shape[1]
        if self.a["w_ih"].shape != (3 * self.hidden, len(FEATURES)):
            raise ValueError(f"w_ih shape {self.a['w_ih'].shape} does not fit {len(FEATURES)} features")

    @classmethod
    def load(cls, path) -> "GRUModel":
        with np.load(path, allow_pickle=False) as z:
            arrays = {k: z[k] for k in z.files if k != "meta"}
            meta = json.loads(str(z["meta"]))
        return cls(arrays, meta)

    def normalise(self, feats: np.ndarray) -> np.ndarray:
        return (feats - self.a["x_mean"]) / self.a["x_std"]

    def encode(self, xn: np.ndarray) -> np.ndarray:
        """Normalised (window, 6) -> final hidden state (H,)."""
        a, H = self.a, self.hidden
        h = np.zeros(H)
        for x in xn:
            gi = a["w_ih"] @ x + a["b_ih"]
            gh = a["w_hh"] @ h + a["b_hh"]
            r = _sigmoid(gi[:H] + gh[:H])
            z = _sigmoid(gi[H:2 * H] + gh[H:2 * H])
            n = np.tanh(gi[2 * H:] + r * gh[2 * H:])
            h = (1.0 - z) * n + z * h
        return h

    def head(self, hidden: np.ndarray, h_s: float) -> np.ndarray:
        """Residual in ball diameters (2,) for horizon h_s [s]."""
        a = self.a
        hn = (h_s - a["h_mean"].item()) / a["h_std"].item()
        y = np.tanh(a["h1_w"] @ np.concatenate([hidden, [hn]]) + a["h1_b"])
        return (a["h2_w"] @ y + a["h2_b"]) * a["y_std"]


class StreamGRUModel:
    """numpy float32 inference of train/train.py's StreamGRU: step() once per frame, head() per control tick."""

    kind = "stream"
    KEYS = GRUModel.KEYS
    backend_info = {"backend": "numpy"}

    def __init__(self, arrays: dict, meta: dict) -> None:
        missing = [k for k in self.KEYS if k not in arrays]
        if missing:
            raise ValueError(f"model file misses {missing}")
        # np.array keeps 0-d arrays 0-d (np.ascontiguousarray made h_mean (1,), which numpy 2 refuses in float())
        self.a = {k: np.array(arrays[k], np.float32, order="C") for k in self.KEYS}
        self.meta = meta
        self.warmup = int(meta["warmup"])
        self.clip_z = float(meta["clip_z"])         # step() clips the normalised row to +-clip_z, as in training
        self.h_range = (float(meta["h_min_s"]), float(meta["h_max_s"]))
        self.hidden = self.a["w_hh"].shape[1]
        if self.a["w_ih"].shape != (3 * self.hidden, len(STREAM_FEATURES)):
            raise ValueError(f"w_ih shape {self.a['w_ih'].shape} does not fit {len(STREAM_FEATURES)} stream features")
        self._hm, self._hs = float(self.a["h_mean"]), float(self.a["h_std"])

    def zero(self) -> np.ndarray:
        return np.zeros(self.hidden, np.float32)

    def normalise(self, row: np.ndarray) -> np.ndarray:
        return ((np.asarray(row, np.float32) - self.a["x_mean"]) / self.a["x_std"]).astype(np.float32)

    def step(self, xn: np.ndarray, h: np.ndarray) -> np.ndarray:
        """Next hidden state (H,) from a normalised row (PyTorch gate order r, z, n)."""
        a, H = self.a, self.hidden
        gi = a["w_ih"] @ np.clip(xn, -self.clip_z, self.clip_z) + a["b_ih"]
        gh = a["w_hh"] @ h + a["b_hh"]
        r = _sigmoid(gi[:H] + gh[:H])
        z = _sigmoid(gi[H:2 * H] + gh[H:2 * H])
        n = np.tanh(gi[2 * H:] + r * gh[2 * H:])
        return ((1.0 - z) * n + z * h).astype(np.float32)

    def head(self, hidden: np.ndarray, h_s: float) -> np.ndarray:
        """Residual in ball diameters (2,) for horizon h_s [s]."""
        a = self.a
        x = np.empty(self.hidden + 1, np.float32)
        x[:-1] = hidden
        x[-1] = (h_s - self._hm) / self._hs
        y = np.tanh(a["h1_w"] @ x + a["h1_b"])
        return ((a["h2_w"] @ y + a["h2_b"]) * a["y_std"]).astype(np.float64)


BACKENDS = ("numpy", "trt", "auto")
# How the CPU waits for the GPU step (cudaSetDeviceFlags). spin: chosen by the backend bench 2026-12-14
# (tools/gru_backend_bench.py: step p99 0.544 ms vs numpy 0.562, CPU 63.3 vs 63.1 %; blocking 0.583 ms).
SYNCS = ("spin", "blocking", "yield")


def load_model(path, backend: str = "numpy", sync: str = "spin"):
    """GRUModel or StreamGRUModel by the file's meta "kind" (files without one are window models).

    backend (stream models): numpy = StreamGRUModel.step on the CPU; trt = the GRU step on the Orin GPU
    (src/track/gru_trt.TrtStreamGRUModel, same head / normalise on the CPU), an error if TensorRT or CUDA
    is missing; auto = trt when it can be built, else numpy (the reason in backend_info). Window models are
    numpy only (trt refuses them, auto keeps numpy). sync: how the CPU waits for the GPU (SYNCS; the mode in
    force is backend_info["sync_in_force"]). model.backend_info says what was used."""
    if backend not in BACKENDS:
        raise ValueError(f"backend {backend!r} not in {BACKENDS}")
    if sync not in SYNCS:
        raise ValueError(f"sync {sync!r} not in {SYNCS}")
    with np.load(path, allow_pickle=False) as z:
        arrays = {k: z[k] for k in z.files if k != "meta"}
        meta = json.loads(str(z["meta"]))
    kind = meta.get("kind", "window")
    if kind == "window":
        if backend == "trt":
            raise ValueError(f"{path}: a window model runs on numpy only (--gru-backend trt is for stream models)")
        m = GRUModel(arrays, meta)
        m.backend_info = {"backend": "numpy", "asked": backend}
        return m
    if kind != "stream":
        raise ValueError(f"unknown model kind {kind!r} in {path}")
    if backend in ("trt", "auto"):
        try:
            from src.track.gru_trt import TrtStreamGRUModel
            m = TrtStreamGRUModel(arrays, meta, sync=sync)
            m.backend_info["asked"] = backend
            return m
        except Exception as e:                       # noqa: BLE001  (no tensorrt, no GPU, a build error)
            if backend == "trt":
                raise
            why = f"{type(e).__name__}: {e}"
    m = StreamGRUModel(arrays, meta)
    m.backend_info = {"backend": "numpy", "asked": backend, **({"trt_unavailable": why} if backend == "auto" else {})}
    return m


def blas_info() -> dict:
    """The OpenBLAS this process loaded and its thread count (run logs: the actual value, not the setting).
    track_run.py sets OPENBLAS_NUM_THREADS=1 before numpy loads: with the default pool (one thread a core)
    the stream model's matrix-vector products kept ~5 of the 6 cores busy and starved the camera and
    control threads (rand_sweep exploration 2026-12-14, watchdog trips)."""
    import ctypes
    import os
    out = {"env_OPENBLAS_NUM_THREADS": os.environ.get("OPENBLAS_NUM_THREADS"), "lib": None, "threads": None}
    try:
        libs = sorted({ln.split()[-1] for ln in open("/proc/self/maps") if "openblas" in ln.split()[-1]})
    except OSError:
        libs = []
    for lib in libs:
        try:
            f = ctypes.CDLL(lib).openblas_get_num_threads
            out.update(lib=lib, threads=int(f()))
            break
        except (OSError, AttributeError):
            continue
    return out


@dataclass(frozen=True)
class Snapshot:
    frame_t: Optional[float] = None
    det_uv: Optional[tuple] = None          # this frame's detection (None if missed)
    det_t: Optional[float] = None           # time of the last detection
    last_det_uv: Optional[tuple] = None
    diameter_px: Optional[float] = None
    x_post: Optional[np.ndarray] = None     # (2, 3) Kalman state at frame_t, None when LOST
    hidden: Optional[np.ndarray] = None     # GRU final hidden (learned mode), None if not usable
    z_ok: bool = False


class Predictor:
    def __init__(self, mode: str, latency_s: float, model=None,
                 max_residual_ball: float = TrackConfig.learned_max_residual_ball,
                 max_z: float = TrackConfig.learned_max_z, max_det_age_s: float = 0.25) -> None:
        if mode == "learned" and model is None:
            raise ValueError("mode learned needs a model file (--model)")
        self.mode, self.latency_s, self.model = mode, latency_s, model
        self.max_residual_ball, self.max_z, self.max_det_age_s = max_residual_ball, max_z, max_det_age_s
        self.snap = Snapshot()
        self.stream = model is not None and model.kind == "stream"
        self._rows: deque = deque(maxlen=model.window if model and not self.stream else 1)
        self._prev_t: Optional[float] = None
        self._track_n = None
        self._sin = StreamInput()                   # stream kind: input rows since the track start
        self._h: Optional[np.ndarray] = None        # stream kind: hidden state carried frame to frame
        self.fallbacks = 0
        self.learned_used = 0

    # vision thread ---------------------------------------------------------------------------------
    def observe(self, t: float, det_uv, diameter_px, tracker: K.TargetTracker) -> Snapshot:
        st = tracker.state
        post = tracker.posterior()
        x = None if post is None else post[0]
        if x is None or tracker.stats["tracks_started"] != self._track_n:
            self._rows.clear()
            self._prev_t = None
            self._track_n = tracker.stats["tracks_started"]
            self._sin.reset(self._track_n)
            self._h = None
        d = diameter_px if diameter_px is not None else self.snap.diameter_px
        hidden, z_ok = None, False
        if x is not None and self.stream:
            row = self._sin.row(t, x, bool(st.accepted), d)
            if row is not None:
                xn = self.model.normalise(row)
                z_ok = bool(np.all(np.abs(xn) <= self.max_z))
                self._h = self.model.step(xn, self._h if self._h is not None else self.model.zero())
                if self._sin.n >= self.model.warmup:
                    hidden = self._h
        elif x is not None:
            self._rows.append(frame_row(t, self._prev_t, x, bool(st.accepted)))
            self._prev_t = t
            if self.model is not None and len(self._rows) == self.model.window and d:
                xn = self.model.normalise(window_features(np.array(self._rows), d))
                z_ok = bool(np.all(np.abs(xn) <= self.max_z))
                hidden = self.model.encode(xn)
        prev = self.snap
        snap = Snapshot(frame_t=t, det_uv=det_uv, det_t=t if det_uv is not None else prev.det_t,
                        last_det_uv=det_uv if det_uv is not None else prev.last_det_uv, diameter_px=d,
                        x_post=None if x is None else x.copy(), hidden=hidden, z_ok=z_ok)
        self.snap = snap                                     # one assignment: the control thread sees old or new
        return snap

    # control thread --------------------------------------------------------------------------------
    def target(self, now: float):
        """(u, v) to aim at for a command sent at `now`, and a dict of what was used; (None, info) if nothing."""
        s = self.snap
        info = {"src": None, "h_ms": None, "res_u": None, "res_v": None}
        if self.mode in ("p", "ff"):
            if s.det_t is None or now - s.det_t > self.max_det_age_s:
                return None, info
            info["src"] = "det"
            return s.last_det_uv, info
        if s.x_post is None:
            return None, info
        if self.mode == "kf":
            info["src"] = "kf"
            return (float(s.x_post[0, 0]), float(s.x_post[1, 0])), info
        h = max(0.0, now + self.latency_s - s.frame_t)
        info["h_ms"] = round(h * 1e3, 2)
        p = ca_extrapolate(s.x_post, h)
        info["src"] = "ca"
        if self.mode == "learned":
            m = self.model
            if s.hidden is not None and s.z_ok and s.diameter_px and m.h_range[0] <= h <= m.h_range[1]:
                r = m.head(s.hidden, h)
                if np.all(np.isfinite(r)) and float(np.hypot(*r)) <= self.max_residual_ball:
                    p = p + r * s.diameter_px
                    info.update(src="learned", res_u=round(float(r[0] * s.diameter_px), 3),
                                res_v=round(float(r[1] * s.diameter_px), 3))
                    self.learned_used += 1
                    return (float(p[0]), float(p[1])), info
            self.fallbacks += 1
        return (float(p[0]), float(p[1])), info
