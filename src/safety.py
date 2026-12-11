"""Laser safety gate: allow_laser() is the single place that decides whether the laser may be ON.

docs/design/08_safety.md section 2 -- the laser is ON only while ALL of these hold:
  arm           the arm switch is ON (a person switched it on)
  angle limits  the pan / tilt command is inside hw/limits.py LASER_PAN_DEG / LASER_TILT_DEG
  work area     the aim point (x, y) [mm] is inside hw/limits.py LASER_WORK_AREA_MM
  tracking      the target was detected in the last N frames in a row and its position std is small
  occlusion     the last target detection is no older than the occlusion timeout
  watchdog      the control loop updated within the watchdog time (a trip latches, see LaserGate)
  exit          exceptions, Ctrl-C, SIGTERM and normal exit switch the laser OFF (LaserGuard)
No software intrusion check (AGENTS.md r5, 2026-12-12): a person switches the arm OFF or unplugs the
laser before reaching into the work area.

The conditions cannot be switched off by configuration. Thresholds live in hw/limits.py and may be
changed through an approved plan, but a None / zero / negative / infinite / NaN threshold is
rejected, and a missing limit (None) keeps the laser OFF with the reason "limits_unset".
Bad inputs (NaN, None, a non-bool switch reading, a time from the future) count as failed checks.

Pattern adapted from third_party/aegis/src/aegis/safety_fsm.py (MikeBertin/aegis @ aac9e3a, MIT
License, Copyright (c) 2026 Mike Bertin -- full text in third_party/aegis/LICENSE): a frozen,
validated config; a reason for every blocked tick; an audit log of transitions; a fault that
latches until a person acts (there: reset(); here: the arm switch OFF then ON). Changes: the fire /
magazine / object-label policy is replaced by the laser conditions above; every failing reason is
returned, not only the first, for the per-reason OFF statistics of 08 section 4; the decision is a
pure function so it can be tested on fake states.

Not covered by software (08 section 1): a killed process (SIGKILL) or a board crash leaves the
laser output in its last state. The arm switch (cuts the laser supply) is the backstop.
"""

from __future__ import annotations

import atexit
import math
import signal
import threading
import time
from collections import Counter
from dataclasses import dataclass
from typing import TYPE_CHECKING, Optional

from hw import limits as L

if TYPE_CHECKING:
    from src.actuators import LaserOutput

LIMITS_UNSET = "limits_unset"
DISARMED = "disarmed"
ANGLE_LIMIT = "angle_limit"
WORK_AREA = "outside_work_area"
UNSTABLE = "tracking_unstable"
OCCLUDED = "occluded"
WATCHDOG = "watchdog"
LATCHED = "latched"
CLOSED = "closed"


def _number(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def _positive(v) -> bool:
    return _number(v) and v > 0


@dataclass(frozen=True)
class SafetyConfig:
    pan_deg: Optional[tuple]        # (min, max) [deg] or None = not measured yet
    tilt_deg: Optional[tuple]
    work_area_mm: Optional[tuple]   # ((x, y), ...) polygon [mm] or None
    confirm_frames: int
    pos_std_max_mm: float
    occlusion_timeout_s: float
    watchdog_s: float

    def __post_init__(self) -> None:
        cf = self.confirm_frames
        if not (isinstance(cf, int) and not isinstance(cf, bool) and cf >= 1):
            raise ValueError(f"confirm_frames must be an int >= 1, got {cf!r} (a safety condition cannot be off)")
        for name in ("pos_std_max_mm", "occlusion_timeout_s", "watchdog_s"):
            v = getattr(self, name)
            if not _positive(v):
                raise ValueError(f"{name} must be a positive finite number, got {v!r} "
                                 "(a safety condition cannot be off)")
        for name in ("pan_deg", "tilt_deg"):
            r = getattr(self, name)
            if r is None:
                continue
            if not (len(r) == 2 and _number(r[0]) and _number(r[1]) and r[0] < r[1]):
                raise ValueError(f"{name} must be (min, max) finite numbers with min < max, got {r!r}")
            object.__setattr__(self, name, (float(r[0]), float(r[1])))
        poly = self.work_area_mm
        if poly is not None:
            pts = tuple((float(p[0]), float(p[1])) for p in poly if len(p) == 2 and _number(p[0]) and _number(p[1]))
            if len(pts) != len(poly) or len(pts) < 3 or abs(_area(pts)) <= 0.0:
                raise ValueError(f"work_area_mm must be >= 3 finite (x, y) points enclosing an area, got {poly!r}")
            object.__setattr__(self, "work_area_mm", pts)

    @classmethod
    def from_limits(cls, limits=L) -> "SafetyConfig":
        """Read every value from hw/limits.py at call time (the only place these numbers live)."""
        return cls(pan_deg=limits.LASER_PAN_DEG, tilt_deg=limits.LASER_TILT_DEG,
                   work_area_mm=limits.LASER_WORK_AREA_MM, confirm_frames=limits.SAFETY_CONFIRM_FRAMES,
                   pos_std_max_mm=limits.SAFETY_POS_STD_MAX_MM,
                   occlusion_timeout_s=limits.SAFETY_OCCLUSION_TIMEOUT_S, watchdog_s=limits.SAFETY_WATCHDOG_S)


@dataclass(frozen=True)
class SafetyState:
    """What the control loop knows this tick. All times are time.monotonic() seconds."""
    now: float
    armed: bool                         # arm switch reading (must be exactly True)
    pan_deg: float                      # laser pan command about to be sent [deg]
    tilt_deg: float
    aim_xy_mm: Optional[tuple]          # laser aim point on the board [mm] (src/sensing/calib.py)
    consecutive_detections: int         # target detected in this many frames in a row
    pos_std_mm: float                   # target position std from the tracker [mm]
    last_detection_t: Optional[float]   # time of the last target detection
    last_loop_t: float                  # time the control loop last updated


@dataclass(frozen=True)
class Decision:
    on: bool
    reasons: tuple      # every failed condition; empty when on


def _area(pts) -> float:
    return 0.5 * sum(x1 * y2 - x2 * y1 for (x1, y1), (x2, y2) in zip(pts, pts[1:] + pts[:1]))


def _inside_range(v, r) -> bool:
    return _number(v) and r[0] <= v <= r[1]


def _inside_polygon(p, poly) -> bool:
    """Even-odd rule; a point on an edge counts as outside (conservative)."""
    try:
        x, y = p
    except (TypeError, ValueError):
        return False
    if not (_number(x) and _number(y)):
        return False
    inside = False
    for (x1, y1), (x2, y2) in zip(poly, poly[1:] + poly[:1]):
        cross = (x2 - x1) * (y - y1) - (y2 - y1) * (x - x1)
        if (abs(cross) <= 1e-9 * max(1.0, abs(x2 - x1) + abs(y2 - y1))
                and min(x1, x2) <= x <= max(x1, x2) and min(y1, y2) <= y <= max(y1, y2)):
            return False
        if (y1 > y) != (y2 > y) and x < x1 + (y - y1) * (x2 - x1) / (y2 - y1):
            inside = not inside
    return inside


def _age_ok(now, then, limit) -> bool:
    return _number(now) and _number(then) and 0.0 <= now - then <= limit


def allow_laser(state: SafetyState, cfg: SafetyConfig) -> Decision:
    """Pure decision for one tick. ON only when no condition fails."""
    reasons = []
    if cfg.pan_deg is None or cfg.tilt_deg is None or cfg.work_area_mm is None:
        reasons.append(LIMITS_UNSET)
    if state.armed is not True:
        reasons.append(DISARMED)
    if cfg.pan_deg is not None and cfg.tilt_deg is not None and not (
            _inside_range(state.pan_deg, cfg.pan_deg) and _inside_range(state.tilt_deg, cfg.tilt_deg)):
        reasons.append(ANGLE_LIMIT)
    if cfg.work_area_mm is not None and not _inside_polygon(state.aim_xy_mm, cfg.work_area_mm):
        reasons.append(WORK_AREA)
    n = state.consecutive_detections
    if not (isinstance(n, int) and not isinstance(n, bool) and n >= cfg.confirm_frames
            and _number(state.pos_std_mm) and 0.0 <= state.pos_std_mm <= cfg.pos_std_max_mm):
        reasons.append(UNSTABLE)
    if not _age_ok(state.now, state.last_detection_t, cfg.occlusion_timeout_s):
        reasons.append(OCCLUDED)
    if not _age_ok(state.now, state.last_loop_t, cfg.watchdog_s):
        reasons.append(WATCHDOG)
    return Decision(not reasons, tuple(reasons))


@dataclass(frozen=True)
class AuditEntry:
    t: float
    kind: str       # "on" | "off" | "latch" | "unlatch"
    detail: str


class LaserGate:
    """Applies allow_laser() every control tick; the only caller of LaserOutput.set().

    A watchdog trip (or trip() from the caller, e.g. a failed thread) latches: the laser stays OFF
    with the reason "latched" until the arm switch has been seen OFF and then ON again, so a person
    has to act before the laser can come back (pattern from aegis SafetyStateMachine FAULT -> reset).
    close() (LaserGuard: exit, exception, signal) writes OFF and keeps the gate OFF for good, so a
    control thread still ticking during shutdown cannot switch the laser back ON.
    """

    def __init__(self, output: "LaserOutput", cfg: SafetyConfig) -> None:
        self._out = output
        self.cfg = cfg
        self._lock = threading.RLock()      # re-entrant: a signal handler may call force_off() mid-update
        self.on = False
        self.latched: Optional[str] = None
        self.closed: Optional[str] = None
        self._arm_off_since_latch = False
        self.ticks = 0
        self.audit: list[AuditEntry] = []
        self.blocked_ticks: Counter = Counter()   # ticks spent OFF, per reason
        self.off_events: Counter = Counter()      # ON -> OFF switches, per reason
        self._out.set(False)                      # default OFF from the first moment

    def update(self, state: SafetyState) -> Decision:
        with self._lock:
            self.ticks += 1
            d = allow_laser(state, self.cfg)
            if self.latched is not None:
                if state.armed is not True:
                    self._arm_off_since_latch = True
                elif self._arm_off_since_latch and WATCHDOG not in d.reasons:
                    self.audit.append(AuditEntry(state.now, "unlatch", f"{self.latched}: arm switch OFF -> ON"))
                    self.latched = None
            if WATCHDOG in d.reasons and self.latched is None:
                self._latch(state.now, WATCHDOG)
            if self.latched is not None:
                d = Decision(False, d.reasons + (LATCHED,))
            if self.closed is not None:
                d = Decision(False, d.reasons + (CLOSED,))
            self.blocked_ticks.update(d.reasons)
            self._apply(d, state.now)
            return d

    def trip(self, now: float, reason: str) -> None:
        """Latch OFF from outside the tick (e.g. the capture or detection thread died)."""
        with self._lock:
            if self.latched is None:
                self._latch(now, reason)
            self._apply(Decision(False, (LATCHED,)), now)

    def close(self, reason: str) -> None:
        """Write OFF and stay OFF for good: every later update() decides OFF with the reason "closed"."""
        with self._lock:
            if self.closed is None:
                self.closed = reason
            self.force_off(reason)

    def force_off(self, reason: str) -> None:
        """Write OFF unconditionally (LaserGuard start; close() for exit, exception, signal)."""
        with self._lock:
            self._out.set(False)
            if self.on:
                self.off_events[reason] += 1
            self.on = False
            self.audit.append(AuditEntry(time.monotonic(), "off", reason))

    def _latch(self, now: float, reason: str) -> None:
        self.latched = reason
        self._arm_off_since_latch = False
        self.audit.append(AuditEntry(now, "latch", reason))

    def _apply(self, d: Decision, now: float) -> None:
        if d.on == self.on:
            return
        self._out.set(d.on)
        self.on = d.on
        if d.on:
            self.audit.append(AuditEntry(now, "on", ""))
        else:
            self.off_events.update(d.reasons)
            self.audit.append(AuditEntry(now, "off", ",".join(d.reasons)))


class LaserGuard:
    """with-block that switches the laser OFF on normal exit, exceptions, Ctrl-C, SIGTERM and atexit.

    Entering writes OFF; every way out (exit, exception, signal, atexit) calls LaserGate.close(), so the
    laser stays OFF afterwards even if a control thread is still ticking.
    SIGINT / SIGTERM first switch the laser OFF, then raise KeyboardInterrupt / SystemExit so the
    program still unwinds through its finally blocks. Signal handlers can only be installed from
    the main thread; elsewhere `signals_installed` is False and only the other paths apply.
    """

    def __init__(self, gate: LaserGate, signals=(signal.SIGINT, signal.SIGTERM)) -> None:
        self._gate = gate
        self._signals = tuple(signals)
        self._saved: dict = {}
        self.signals_installed = False

    def _off(self, reason: str) -> None:
        self._gate.close(reason)

    def _handler(self, signum, frame) -> None:
        self._off(f"signal {signal.Signals(signum).name}")
        if signum == signal.SIGINT:
            raise KeyboardInterrupt
        raise SystemExit(128 + signum)

    def __enter__(self) -> "LaserGuard":
        self._gate.force_off("guard start")
        if threading.current_thread() is threading.main_thread():
            for s in self._signals:
                self._saved[s] = signal.signal(s, self._handler)
            self.signals_installed = True
        atexit.register(self._off, "atexit")
        return self

    def __exit__(self, exc_type, exc, tb) -> bool:
        try:
            self._off(f"exception {exc_type.__name__}" if exc_type else "exit")
        finally:
            for s, h in self._saved.items():
                signal.signal(s, h)
            self._saved.clear()
            atexit.unregister(self._off)
        return False
