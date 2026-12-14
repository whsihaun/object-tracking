"""Build the parts a tracking tool needs (real rig or --fake simulation) and tear them down in order."""

from __future__ import annotations

import math

import numpy as np

from hw import limits as L
from src import camera as C
from src import detect_target as D
from src import pca9685 as P
from src import safety as S
from src.arm import ArmSwitch, FakeGPIO
from src.sensing import calib as CAL
from src.track import rig as R


def add_camera_args(p) -> None:
    p.add_argument("--fake", action="store_true", help="closed-loop simulation: fake chip, arm and camera")
    p.add_argument("--width", type=int, default=1280)
    p.add_argument("--height", type=int, default=720)
    p.add_argument("--fps", type=int, default=60)
    p.add_argument("--exposure-us", type=int)
    p.add_argument("--gain", type=float)
    p.add_argument("--sensor-mode", type=int, default=None)
    p.add_argument("--hsv-low", type=int, nargs=3, default=list(D.ASSUMED.hsv_low))
    p.add_argument("--hsv-high", type=int, nargs=3, default=list(D.ASSUMED.hsv_high))
    p.add_argument("--min-area", type=float, default=D.ASSUMED.min_area_px)
    p.add_argument("--max-area", type=float, default=D.ASSUMED.max_area_px)
    p.add_argument("--min-circularity", type=float, default=D.ASSUMED.min_circularity)
    p.add_argument("--min-solidity", type=float, default=D.ASSUMED.min_solidity)
    p.add_argument("--beam", choices=("off", "on"), default="off",
                   help="on: the gate may switch ch15 (arm switch still needed); off: the gate is told disarmed")
    p.add_argument("--seconds", type=float, default=30.0, help="hard time limit of the run")
    p.add_argument("--hold", action="store_true", help="keep the last ch0 / ch1 pulse at the end (default: full OFF)")
    p.add_argument("--out", default=None, help="log folder (default logs/runs)")
    p.add_argument("--preview", type=int, default=None, metavar="PORT",
                   help="live view of the run at http://localhost:PORT (127.0.0.1 only, src/track/preview.py)")
    p.add_argument("--preview-gain", type=float, default=None,
                   help="preview brightening, display only (default 4 on the rig: 2 ms frames are dark; 1 with --fake)")
    p.add_argument("--preview-fps", type=float, default=10.0, help="preview frames per second (drawing + JPEG)")
    p.add_argument("--sim-ball-path", choices=("circle", "fig8", "jerky", "edge"), default="circle",
                   help="--fake only; edge = along the top of the image, beyond LASER_TILT_DEG (limit tests)")


def check_camera_args(p, a) -> None:
    if not a.fake and (a.exposure_us is None or a.gain is None):
        p.error("--exposure-us and --gain are required with the real camera")
    if not (a.seconds > 0 and math.isfinite(a.seconds)) or a.seconds > 600:
        p.error("--seconds must be in (0, 600]")
    if a.preview is not None and not 1024 <= a.preview <= 65535:
        p.error("--preview PORT must be 1024..65535")


def make_preview(a):
    """The live view (--preview PORT) or None. Started before the rig: a taken port fails the run at once."""
    if a.preview is None:
        return None
    from src.track.preview import Preview
    gain = a.preview_gain if a.preview_gain is not None else (1.0 if a.fake else 4.0)
    pv = Preview(a.preview, fps=a.preview_fps, gain=gain)
    print(f"preview: http://localhost:{a.preview} (display only)")
    return pv


def camera_mode(a) -> dict:
    """The camera mode an aim map is made in and checked against (calib.AIM_MAP_CAMERA_KEYS): its pixels
    belong to that image. flip = the rig camera's nvvidconv flip-method; None on the simulated rig."""
    return {"width": a.width, "height": a.height, "sensor_mode": a.sensor_mode,
            "flip": None if a.fake else C.RIG_FLIP_METHOD}


def det_config(a) -> D.TargetConfig:
    return D.TargetConfig(hsv_low=tuple(a.hsv_low), hsv_high=tuple(a.hsv_high), min_area_px=a.min_area,
                          max_area_px=a.max_area, min_circularity=a.min_circularity, min_solidity=a.min_solidity)


def sim_path(name, w, h):
    if name == "fig8":
        return lambda t: (w / 2 + 170 * math.sin(2 * math.pi * t / 5), h / 2 + 80 * math.sin(4 * math.pi * t / 5))
    if name == "edge":                     # tilt ~ +11 deg on the simulated rig: past LASER_TILT_DEG max 7
        return lambda t: (w / 2 + 300 * math.sin(2 * math.pi * t / 4), 110 + 20 * math.cos(2 * math.pi * t / 4))
    if name == "jerky":
        def f(t):
            k, r = divmod(t, 1.2)
            rng = np.random.default_rng(int(k))
            a, b = rng.uniform(-150, 150, 2), np.random.default_rng(int(k) + 1).uniform(-150, 150, 2)
            s = min(1.0, r / 0.4)
            s = s * s * (3 - 2 * s)
            return (w / 2 + a[0] + (b[0] - a[0]) * s, h / 2 + (a[1] + (b[1] - a[1]) * s) * 0.5)
        return f
    return lambda t: (w / 2 + 160 * math.cos(2 * math.pi * t / 4), h / 2 + 90 * math.sin(2 * math.pi * t / 4))


class Rig:
    """bus, servos (ch0 / ch1), switch (ch15), gate, arm, camera. close() in the safe order."""

    def __init__(self, a, calib: dict) -> None:
        self.fake = a.fake
        self.closed = False
        self.cam = None
        if a.fake:
            self.bus = R.sim_bus()
            self.arm = ArmSwitch(gpio=FakeGPIO(level=1))
        else:
            if not P.on_jetson():
                raise RuntimeError("Not a Jetson: use --fake")
            self.bus = P.open_bus()
            self.arm = ArmSwitch()
        self.servos = P.PCA9685Servos(self.bus, channels=(P.PAN_CH, P.TILT_CH))
        self.start_info = self.servos.start(adopt=True)
        self.switch = P.PCA9685LaserSwitch(self.bus)
        self.safety_cfg = S.SafetyConfig.from_limits()
        self.gate = S.LaserGate(self.switch, self.safety_cfg)      # ch15 OFF first
        start = []
        for ch, axis in ((P.PAN_CH, "pan"), (P.TILT_CH, "tilt")):
            us = self.servos.last_us.get(ch)
            start.append(CAL.laser_deg(axis, us, calib) if us is not None else 0.0)
        lo_hi = (L.LASER_PAN_DEG, L.LASER_TILT_DEG)
        self.start_deg = tuple(min(max(v, r[0]), r[1]) for v, r in zip(start, lo_hi))
        if a.fake:
            dead_ms = getattr(a, "sim_servo_dead_ms", None)      # tools/latency_run.py: a known delay to find
            servo = R.ServoSim() if dead_ms is None else R.ServoSim(dead_s=dead_ms / 1000.0)
            self.backend = R.SimBackend(self.bus, calib, width=a.width, height=a.height, fps=float(a.fps),
                                        ball_path=sim_path(a.sim_ball_path, a.width, a.height), servo=servo)
        else:
            self.backend = C.GStreamerBackend(width=a.width, height=a.height, fps=a.fps,
                                              exposure_ns=a.exposure_us * 1000, gain=a.gain, sensor_mode=a.sensor_mode)
        self.cam = C.Camera(self.backend)

    def close(self, hold: bool) -> dict:
        """Laser OFF, then the servos (full OFF unless hold), camera, arm, bus. Every step tried."""
        out = {"errors": []}
        steps = [("gate", lambda: self.gate.close("tool exit")), ("switch", self.switch.close)]
        if not hold:
            steps.append(("servos", lambda: out.__setitem__("servo_close", self.servos.close())))
        if self.cam is not None:
            steps.append(("camera", self.cam.close))
        for name, fn in steps:
            try:
                fn()
            except Exception as e:                 # noqa: BLE001
                out["errors"].append(f"{name}: {e!r}")
        try:
            st = self.switch.state()
            out["ch15_at_exit"] = "OFF" if st["full_off"] else f"NOT OFF {st}"
        except Exception as e:                     # noqa: BLE001
            out["ch15_at_exit"] = f"unknown ({e!r})"
        try:
            out["servo_at_exit"] = {ch: ("OFF" if self.servos.read_channel(ch)["full_off"] else "pulsing")
                                    for ch in (P.PAN_CH, P.TILT_CH)}
        except Exception as e:                     # noqa: BLE001
            out["servo_at_exit"] = f"unknown ({e!r})"
        self.arm.close()
        if not self.fake:
            try:
                self.bus.close()
            except Exception as e:                 # noqa: BLE001
                out["errors"].append(f"bus: {e!r}")
        self.closed = True
        return out

    def sim_truth(self) -> dict:
        if not self.fake:
            return {}
        e = [(math.hypot(su - bu, sv - bv)) for _, bu, bv, su, sv in self.backend.truth if su is not None]
        e = np.array(e)
        r = self.backend.r
        return {"sim_truth_pairs": int(len(e)), "sim_truth_err_rms_px": float(np.sqrt(np.mean(e ** 2))) if len(e) else None,
                "sim_truth_hit_rate": float(np.mean(e <= r)) if len(e) else None}
