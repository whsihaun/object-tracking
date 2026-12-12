"""Camera capture: a thread keeps only the newest frame, with its capture time (docs/design/06 section 1).

Adapted from third_party/jetson-rlgl/hardware.py `Camera` and `_gstreamer_pipeline`
(RichardPu/jetson-rlgl @ 10896d8, MIT License for the source code, Copyright (c) 2026 Richard Pu --
full text in third_party/jetson-rlgl/LICENSE).

Kept from the original: a daemon capture thread, a lock around one shared newest frame, a frame
counter (rlgl `frame_id`, here `Frame.seq`), and an nvarguscamerasrc pipeline ending in
`appsink drop=true max-buffers=1`.
Changes:
  - every frame carries time.monotonic_ns() taken when the read returned; frames replaced before
    anyone read them are counted (`dropped`); frames are read-only arrays (no copy, no accidental edits)
  - the backend is injected: GStreamerBackend (IMX219) or FakeBackend (synthetic frames, tests)
  - no silent fallback to V4L2 / the default camera: if the pipeline does not open, it raises.
    A backend that changes behind a run breaks AGENTS.md 4-4
  - the pipeline locks auto exposure and fixes exposure time, sensor gain and ISP gain (rlgl left them
    automatic). Every value is a required argument chosen at the camera step (handoff step 12) and
    returned in `settings` for the run header
  - white balance is locked only after it has settled: `awblock=true` in the pipeline string locks the
    balance of the first frames, before auto white balance has converged (measured 2026-12-02, mode 4,
    2 ms, gain 4, 3 runs each: R/G 1.69-1.72 locked at start vs 1.055 converged). The pipeline starts
    with white balance free, AwbSettle watches the frame colour, and the backend then sets awblock on
    the running source. cv2.VideoCapture cannot change a source property once open, so the real backend
    uses GStreamer's Python binding (system python3-gi) instead of OpenCV's GStreamer support
    (agent choice, 2026-12-03)
  - no sleep in the capture loop except after a failed read (the backend read blocks until the next frame)

Not yet known: whether the runtime lock holds when the light colour changes (it held, with R/G within
1 %, in an unchanged scene -- which an unlocked balance also does), and the offset between the
read-return time and the exposure time (measure with the LED, 09 stage 2).
"""

from __future__ import annotations

import math
import threading
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import Callable, Optional

import cv2
import numpy as np


@dataclass(frozen=True)
class Frame:
    image: np.ndarray       # BGR, read-only
    seq: int                # 1, 2, 3, ... in capture order
    t_ns: int               # time.monotonic_ns() when the backend read returned


class Backend(ABC):
    ended = False           # True once a finite source has no more frames

    @abstractmethod
    def open(self) -> dict:
        """Open the source; return the settings actually applied (for the run header)."""

    @abstractmethod
    def read(self) -> Optional[np.ndarray]:
        """Block until the next frame; None on a failed read or at the end of a finite source."""

    def close(self) -> None:
        pass


# The IMX219 sits upside down on the rig: flip-method 2 (nvvidconv: rotate 180 deg) puts the board's top at
# the image top and its right at the image right, as seen from the camera / laser side. Student's decision
# 2026-12-12 (clock read 18:11; "180도가 맞음"). Seen in the flip-method 0 frames: the target mover's
# shoulder block, at the board's bottom edge (docs/design/04), at the image top, and its two links at about
# 145 / 119 deg from the image right after a 180 deg turn (read off one frame by eye), against the last
# commanded 138 / 116 deg (run 2026-12-12-0115-mover-wide; a vertical flip alone gives 35 / 61 deg).
# Logs before this change carry flip-method=0 in their pipeline string: their (u, v) are turned 180 deg
# against later logs.
RIG_FLIP_METHOD = 2


def gstreamer_pipeline(*, width: int, height: int, fps: int, exposure_ns: int, gain: float,
                       flip: int = RIG_FLIP_METHOD, sensor_id: int = 0, sensor_mode: Optional[int] = None) -> str:
    """IMX219 pipeline: locked exposure / gain, white balance free until the backend locks it, and a
    one-frame drop-old appsink. The source is named `src` and the sink `sink`. `flip` = nvvidconv
    flip-method, RIG_FLIP_METHOD on the rig."""
    for name, v in (("width", width), ("height", height), ("fps", fps), ("exposure_ns", exposure_ns)):
        if not (isinstance(v, int) and not isinstance(v, bool) and v > 0):
            raise ValueError(f"{name} must be a positive int, got {v!r}")
    if not (isinstance(gain, (int, float)) and not isinstance(gain, bool) and math.isfinite(gain) and gain >= 1):
        raise ValueError(f"gain must be a finite number >= 1, got {gain!r}")
    if flip not in range(8):
        raise ValueError(f"flip must be 0..7 (nvvidconv flip-method), got {flip!r}")
    mode = f"sensor-mode={sensor_mode} " if sensor_mode is not None else ""
    return (f"nvarguscamerasrc name=src sensor-id={sensor_id} {mode}"
            f"aelock=true awblock=false "
            f'exposuretimerange="{exposure_ns} {exposure_ns}" gainrange="{gain:g} {gain:g}" '
            f'ispdigitalgainrange="1 1" '
            f"! video/x-raw(memory:NVMM), width={width}, height={height}, format=NV12, framerate={fps}/1 "
            f"! nvvidconv flip-method={flip} ! video/x-raw, format=BGRx "
            f"! videoconvert ! video/x-raw, format=BGR "
            f"! appsink name=sink drop=true max-buffers=1 sync=false")


def channel_ratios(img: np.ndarray) -> tuple:
    """Grey-world (R/G, B/G) of a BGR frame from every 4th pixel each way; (nan, nan) for a black frame."""
    b, g, r = img[::4, ::4].mean(axis=(0, 1))
    return (math.nan, math.nan) if g < 1.0 else (float(r / g), float(b / g))


@dataclass(frozen=True)
class AwbSettleConfig:
    """White balance counts as settled when the mean R/G and B/G of the last `window_s` both differ by
    less than `tol` (relative) from the mean of a window that ended `lag_s` earlier, and at least
    `min_s` has passed. Not settled within `timeout_s` -> RuntimeError (a moving balance is never locked).
    Defaults are an assumption (2026-12-03): the measured convergence took 0.5-1 s and the per-frame
    R/G scatter of a still scene was 1.5-2 %."""
    min_s: float = 1.0
    window_s: float = 0.25
    lag_s: float = 0.5
    tol: float = 0.02
    timeout_s: float = 5.0
    min_frames: int = 3               # per window

    def __post_init__(self) -> None:
        for name in ("min_s", "window_s", "lag_s", "tol", "timeout_s"):
            v = getattr(self, name)
            if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or v <= 0:
                raise ValueError(f"{name} must be a finite number > 0, got {v!r}")
        if not (isinstance(self.min_frames, int) and not isinstance(self.min_frames, bool) and self.min_frames >= 1):
            raise ValueError(f"min_frames must be an int >= 1, got {self.min_frames!r}")
        if self.min_s < self.window_s + self.lag_s:
            raise ValueError("min_s must cover both windows (min_s >= window_s + lag_s)")
        if self.timeout_s <= self.min_s:
            raise ValueError("timeout_s must be > min_s")


class AwbSettle:
    """Feed (time, R/G, B/G) per frame; add() returns True once white balance has settled."""

    def __init__(self, cfg: AwbSettleConfig = AwbSettleConfig()) -> None:
        self.cfg = cfg
        self._t: list = []
        self._x: list = []
        self.settled = False
        self._at_lock = None

    def add(self, t: float, rg: float, bg: float) -> bool:
        if self.settled:
            raise RuntimeError("white balance already settled")
        self._t.append(t)
        self._x.append((rg, bg))
        c, ts, x = self.cfg, np.asarray(self._t), np.asarray(self._x)
        now, elapsed = ts[-1], ts[-1] - ts[0]
        if elapsed >= c.min_s:
            last = ts > now - c.window_s
            before = (ts > now - c.lag_s - c.window_s) & (ts <= now - c.lag_s)
            if last.sum() >= c.min_frames and before.sum() >= c.min_frames:
                a, b = x[last].mean(axis=0), x[before].mean(axis=0)
                change = np.abs(a - b) / b                 # nan (black frames) never passes
                if np.all(change < c.tol):
                    self.settled = True
                    self._at_lock = (float(elapsed), a, float(change.max()))
                    return True
        if elapsed >= c.timeout_s:
            raise RuntimeError(f"white balance did not settle within {c.timeout_s} s (last R/G {rg:.3f}, "
                               f"B/G {bg:.3f}); a moving balance is not locked")
        return False

    def result(self) -> dict:
        if not self.settled:
            raise RuntimeError("white balance has not settled")
        elapsed, a, change = self._at_lock
        c = self.cfg
        return {"mode": "settle_then_lock", "min_s": c.min_s, "window_s": c.window_s, "lag_s": c.lag_s,
                "tol": c.tol, "timeout_s": c.timeout_s, "frames": len(self._t), "settle_s": elapsed,
                "rg_first": float(self._x[0][0]), "bg_first": float(self._x[0][1]),
                "rg_at_lock": float(a[0]), "bg_at_lock": float(a[1]), "change_at_lock": change}


def _gst():
    """Gst from the system PyGObject, imported on first use (the fake backend needs none)."""
    import gi
    gi.require_version("Gst", "1.0")
    from gi.repository import Gst
    if not Gst.is_initialized():
        Gst.init(None)
    return Gst


def _to_array(data, width: int, height: int) -> np.ndarray:
    """BGR rows from a mapped buffer; GStreamer pads each 3-byte-per-pixel row to a multiple of 4 bytes."""
    flat = np.frombuffer(data, np.uint8)
    stride = flat.size // height
    if stride * height != flat.size or stride < 3 * width:
        raise RuntimeError(f"buffer of {flat.size} bytes is not {height} rows of >= {3 * width} bytes")
    rows = flat.reshape(height, stride)
    if stride == 3 * width:
        return rows.reshape(height, width, 3)
    return np.ascontiguousarray(rows[:, :3 * width]).reshape(height, width, 3)


class GStreamerBackend(Backend):
    """The CSI camera through GStreamer's Python binding (system python3-gi; no pip opencv-python, section 8).

    open() starts the pipeline with white balance free, drops frames until AwbSettle says the colour has
    stopped changing, locks white balance on the running source and checks the lock reads back.
    """

    FIRST_FRAME_TIMEOUT_S = 5.0
    PULL_TIMEOUT_S = 1.0

    def __init__(self, *, awb: AwbSettleConfig = AwbSettleConfig(), **pipeline_args) -> None:
        pipeline_args.setdefault("flip", RIG_FLIP_METHOD)      # in the settings open() returns (AGENTS.md 4-4)
        self.pipeline = gstreamer_pipeline(**pipeline_args)
        self._args = dict(pipeline_args)
        self.awb = awb
        self._Gst = self._pipe = self._src = self._sink = None

    def _start(self) -> None:
        Gst = self._Gst = _gst()
        try:
            pipe = Gst.parse_launch(self.pipeline)
        except Exception as e:                                       # GLib.Error
            raise RuntimeError(f"GStreamer pipeline did not parse (no fallback to another backend): {e}: "
                               + self.pipeline) from e
        src, sink = pipe.get_by_name("src"), pipe.get_by_name("sink")
        if src is None or sink is None:
            raise RuntimeError("pipeline needs elements named src and sink (no fallback): " + self.pipeline)
        if pipe.set_state(Gst.State.PLAYING) == Gst.StateChangeReturn.FAILURE:
            pipe.set_state(Gst.State.NULL)
            raise RuntimeError("GStreamer pipeline did not start (no fallback to another backend): " + self.pipeline)
        self._pipe, self._src, self._sink = pipe, src, sink

    def _pull(self, timeout_s: float) -> Optional[np.ndarray]:
        sample = self._sink.emit("try-pull-sample", int(timeout_s * 1e9))
        if sample is None:                                           # timeout or end of stream
            return None
        caps = sample.get_caps().get_structure(0)
        buf = sample.get_buffer()
        ok, info = buf.map(self._Gst.MapFlags.READ)
        if not ok:
            return None
        try:
            return _to_array(info.data, caps.get_value("width"), caps.get_value("height"))
        finally:
            buf.unmap(info)

    @staticmethod
    def _lock_awb(src) -> None:
        src.set_property("awblock", True)
        if src.get_property("awblock") is not True:
            raise RuntimeError("awblock did not read back True after locking white balance")

    def _settle_and_lock(self) -> dict:
        settle = AwbSettle(self.awb)
        timeout = self.FIRST_FRAME_TIMEOUT_S
        while True:
            img = self._pull(timeout)
            if img is None:
                raise RuntimeError(f"no frame within {timeout} s while white balance settled (no fallback)")
            timeout = self.PULL_TIMEOUT_S
            if settle.add(time.monotonic(), *channel_ratios(img)):
                break
        self._lock_awb(self._src)
        return settle.result()

    def open(self) -> dict:
        self._start()
        try:
            awb = self._settle_and_lock()
        except BaseException:
            self.close()
            raise
        return {"backend": "gstreamer-gi", "pipeline": self.pipeline, **self._args, "awb": awb}

    def read(self) -> Optional[np.ndarray]:
        return self._pull(self.PULL_TIMEOUT_S)

    def close(self) -> None:
        if self._pipe is not None:
            self._pipe.set_state(self._Gst.State.NULL)
            self._pipe = self._src = self._sink = None


# Orange ball on a white board (docs/design/02 2026-11-25). BGR. The ball is not saturated
# (HSV 13 / 233 / 230), like a correctly exposed frame: saturated pixels never count as ball (06 section 2).
BOARD_BGR = (235, 235, 235)
BALL_BGR = (20, 110, 230)


class FakeBackend(Backend):
    """Synthetic frames: a white board and an orange ball whose centre follows path(t) [px].

    Frame k shows the ball at path(k / fps). With pace=True frames come at fps on the monotonic
    clock, like a camera; with pace=False each read returns at once. `truth[k]` = (t, u, v).
    Noise: NOISE_BANK Gaussian frames drawn from `seed` at open(), one picked per frame and added with
    saturating uint8 add / subtract (= clip(img + noise)); drawing fresh noise for every 1280x720
    frame took 68 ms on the Orin, too slow for 60 fps.
    """

    NOISE_BANK = 8

    def __init__(self, *, width: int = 1280, height: int = 720, fps: float = 60.0,
                 path: Optional[Callable[[float], tuple]] = None, radius_px: float = 12.0,
                 noise_std: float = 0.0, seed: int = 0, pace: bool = True, n_frames: Optional[int] = None) -> None:
        self.width, self.height, self.fps = width, height, fps
        self.path = path or (lambda t: (width / 2, height / 2))
        self.radius_px, self.noise_std, self.seed = radius_px, noise_std, seed
        self.pace, self.n_frames = pace, n_frames
        self.truth: list[tuple] = []
        self._rng = np.random.default_rng(seed)
        self._k = 0
        self._t0 = None

    def open(self) -> dict:
        self._board = np.empty((self.height, self.width, 3), np.uint8)
        self._board[:] = BOARD_BGR
        self._noise = []
        if self.noise_std > 0:
            for _ in range(self.NOISE_BANK):
                n = np.rint(self._rng.normal(0.0, self.noise_std, self._board.shape))
                self._noise.append((np.clip(n, 0, 255).astype(np.uint8), np.clip(-n, 0, 255).astype(np.uint8)))
        self._t0 = time.monotonic()
        return {"backend": "fake", "width": self.width, "height": self.height, "fps": self.fps,
                "radius_px": self.radius_px, "noise_std": self.noise_std, "noise_bank": len(self._noise),
                "seed": self.seed}

    def read(self) -> Optional[np.ndarray]:
        if self.n_frames is not None and self._k >= self.n_frames:
            self.ended = True
            return None
        t = self._k / self.fps
        if self.pace:
            time.sleep(max(0.0, self._t0 + t - time.monotonic()))
        u, v = self.path(t)
        img = self._board.copy()
        s = 4                                              # draw with 1/16 px precision
        cv2.circle(img, (round(u * 2 ** s), round(v * 2 ** s)), round(self.radius_px * 2 ** s), BALL_BGR,
                   -1, cv2.LINE_AA, s)
        if self._noise:
            plus, minus = self._noise[int(self._rng.integers(len(self._noise)))]
            img = cv2.subtract(cv2.add(img, plus), minus)  # plus and minus never overlap: exact clip(img + n)
        self.truth.append((t, u, v))
        self._k += 1
        return img


class Camera:
    """Runs backend.read() on a thread and keeps only the newest frame (older unread ones are dropped)."""

    def __init__(self, backend: Backend) -> None:
        self._backend = backend
        self.settings = backend.open()            # raises if the source does not open
        self._cond = threading.Condition()
        self._latest: Optional[Frame] = None
        self._seq = 0
        self._read_seq = 0
        self.dropped = 0                          # frames replaced before they were read
        self.dropped_at_read = 0                  # `dropped` when the last read_latest() returned a frame
        self.failures = 0                         # failed reads
        self.fps = 0.0
        self._running = True
        self._ended = False
        self._thread = threading.Thread(target=self._loop, name="capture", daemon=True)
        self._thread.start()

    def _loop(self) -> None:
        fps_t, fps_n = time.monotonic(), 0
        while self._running:
            img = self._backend.read()
            t_ns = time.monotonic_ns()
            if img is None:
                if self._backend.ended:
                    break
                self.failures += 1
                time.sleep(0.01)
                continue
            img.setflags(write=False)
            with self._cond:
                self._seq += 1
                if self._latest is not None and self._latest.seq > self._read_seq:
                    self.dropped += 1
                self._latest = Frame(img, self._seq, t_ns)
                self._cond.notify_all()
            fps_n += 1
            now = time.monotonic()
            if now - fps_t >= 1.0:
                self.fps, fps_t, fps_n = fps_n / (now - fps_t), now, 0
        with self._cond:
            self._ended = True
            self._cond.notify_all()

    def read_latest(self, newer_than: int = 0, timeout: Optional[float] = None) -> Optional[Frame]:
        """The newest frame with seq > newer_than, waiting up to `timeout` s; None if there is none."""
        with self._cond:
            self._cond.wait_for(lambda: (self._latest is not None and self._latest.seq > newer_than)
                                or self._ended or not self._running, timeout)
            f = self._latest
            if f is None or f.seq <= newer_than:
                return None
            self._read_seq = max(self._read_seq, f.seq)
            self.dropped_at_read = self.dropped   # same lock: exactly the frames before f that nobody read
            return f

    @property
    def frames(self) -> int:
        return self._seq

    @property
    def ended(self) -> bool:
        return self._ended

    def close(self) -> None:
        self._running = False
        self._thread.join(timeout=2.0)
        self._backend.close()
