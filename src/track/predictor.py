"""Target position predictors for the tracking loop (docs/design/17 sections 4 and 6, 07 sections 4-5).

The vision thread calls observe() once per frame; the control thread calls target(now) every tick and
gets the image position (u, v) [px] to aim at. Modes (TrackConfig.mode):
  p, ff    the latest detection as it is (no filter)
  kf       the Kalman posterior position at the frame time
  kf_lag   the CA state extrapolated to now + L_act (07 section 4)
  learned  kf_lag + a GRU residual (07 section 5); falls back to kf_lag when the input is outside the
           training range or the residual is implausibly large (counted in `fallbacks`)

Learned model (train/train.py writes it, numpy inference here, no torch / onnxruntime on the Orin):
  GRU over the last `window` frames of FEATURES (one row per frame, see frame_features), then a head
  MLP on [final hidden, normalised horizon] -> residual / ball diameter, times y_std.
  residual = true position(t_k + h) - CA extrapolation(t_k + h), h = target time - frame time.
The same frame_features / window code builds the training samples (train/dataset.py): one definition.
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


def ca_extrapolate(x_post: np.ndarray, dt: float) -> np.ndarray:
    """Position (axes,) of the CA state dt seconds after its time (no covariance: the control tick only)."""
    return (x_post @ K.transition(dt).T)[:, 0]


def _sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


class GRUModel:
    """numpy inference of train/train.py's ResidualGRU (PyTorch gate order r, z, n)."""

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
    def __init__(self, mode: str, latency_s: float, model: Optional[GRUModel] = None,
                 max_residual_ball: float = TrackConfig.learned_max_residual_ball,
                 max_z: float = TrackConfig.learned_max_z, max_det_age_s: float = 0.25) -> None:
        if mode == "learned" and model is None:
            raise ValueError("mode learned needs a model file (--model)")
        self.mode, self.latency_s, self.model = mode, latency_s, model
        self.max_residual_ball, self.max_z, self.max_det_age_s = max_residual_ball, max_z, max_det_age_s
        self.snap = Snapshot()
        self._rows: deque = deque(maxlen=model.window if model else 1)
        self._prev_t: Optional[float] = None
        self._track_n = None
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
        d = diameter_px if diameter_px is not None else self.snap.diameter_px
        hidden, z_ok = None, False
        if x is not None:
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
