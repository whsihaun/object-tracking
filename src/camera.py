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
  - the pipeline locks auto exposure and white balance and fixes exposure time, sensor gain and ISP
    gain (rlgl left them automatic). Every value is a required argument chosen at the camera step
    (handoff step 12) and returned in `settings` for the run header
  - no sleep in the capture loop except after a failed read (the backend read blocks until the next frame)

Not yet known (camera step): whether `awblock=true` locks a converged white balance on this sensor,
and the offset between the read-return time and the exposure time (measure with the LED, 09 stage 2).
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


def gstreamer_pipeline(*, width: int, height: int, fps: int, exposure_ns: int, gain: float,
                       flip: int = 0, sensor_id: int = 0, sensor_mode: Optional[int] = None) -> str:
    """IMX219 pipeline with locked exposure / gain / white balance and a one-frame drop-old appsink."""
    for name, v in (("width", width), ("height", height), ("fps", fps), ("exposure_ns", exposure_ns)):
        if not (isinstance(v, int) and not isinstance(v, bool) and v > 0):
            raise ValueError(f"{name} must be a positive int, got {v!r}")
    if not (isinstance(gain, (int, float)) and not isinstance(gain, bool) and math.isfinite(gain) and gain >= 1):
        raise ValueError(f"gain must be a finite number >= 1, got {gain!r}")
    if flip not in range(8):
        raise ValueError(f"flip must be 0..7 (nvvidconv flip-method), got {flip!r}")
    mode = f"sensor-mode={sensor_mode} " if sensor_mode is not None else ""
    return (f"nvarguscamerasrc sensor-id={sensor_id} {mode}"
            f"aelock=true awblock=true "
            f'exposuretimerange="{exposure_ns} {exposure_ns}" gainrange="{gain:g} {gain:g}" '
            f'ispdigitalgainrange="1 1" '
            f"! video/x-raw(memory:NVMM), width={width}, height={height}, format=NV12, framerate={fps}/1 "
            f"! nvvidconv flip-method={flip} ! video/x-raw, format=BGRx "
            f"! videoconvert ! video/x-raw, format=BGR "
            f"! appsink drop=true max-buffers=1 sync=false")


class GStreamerBackend(Backend):
    """The CSI camera through the system OpenCV's GStreamer support (no pip opencv-python, section 8)."""

    def __init__(self, **pipeline_args) -> None:
        self.pipeline = gstreamer_pipeline(**pipeline_args)
        self._args = dict(pipeline_args)
        self._cap = None

    def open(self) -> dict:
        cap = cv2.VideoCapture(self.pipeline, cv2.CAP_GSTREAMER)
        if not cap.isOpened():
            cap.release()
            raise RuntimeError("GStreamer pipeline did not open (no fallback to another backend): " + self.pipeline)
        self._cap = cap
        return {"backend": "gstreamer", "pipeline": self.pipeline, **self._args}

    def read(self) -> Optional[np.ndarray]:
        ok, img = self._cap.read()
        return img if ok else None

    def close(self) -> None:
        if self._cap is not None:
            self._cap.release()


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
