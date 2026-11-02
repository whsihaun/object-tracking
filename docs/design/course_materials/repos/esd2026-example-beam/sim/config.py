"""Run configuration: one dataclass, every field written to run_config.json.

Common settings (ToF budget, PWM rate, servo limit, deadband compensation) are
single variables here and are passed to BOTH arms of a comparison (AGENTS.md 4-4).
Gains are for the fictional plant in sim/plant.py only.
"""

import hashlib
import json
from dataclasses import asdict, dataclass, fields, replace

from hw import limits


@dataclass
class RunConfig:
    name: str = "run"
    arm: str = "baseline"            # label only: "baseline" | "improved"
    # controller (sim plant only -- re-tune on a real rig)
    kp: float = 0.50                 # deg / mm
    ki: float = 0.03                 # deg / (mm s)
    kd: float = 0.20                 # deg s / mm
    deriv_fc_hz: float = 10.0        # realised window = round(fs / fc), logged
    anti_windup: str = "off"         # "off" | "clamp"   (written for every arm since Day 12)
    ff_velocity: bool = False        # velocity feed-forward (written for every arm since Day 12)
    # common settings -- one value for both arms
    tof_budget_ms: float = 33.0
    pwm_hz: int = 50
    servo_limit_deg: float = limits.SERVO_MAX_DEG
    deadband_comp: bool = False
    noise_scale: float = 1.0
    guard: bool = True
    # scenario
    duration_s: float = 8.0
    x0_mm: float = -50.0
    step_at_s: float = 1.0
    step_to_mm: float = 50.0
    ref_rate_mm_s: float = 0.0       # 0 = step; >0 = cosine profile at this mean speed
    kick_deg: float = 0.0            # disturbance: pulse added to the servo command
    kick_len_s: float = 0.3
    kick_count: int = 0
    kick_mode: str = "grid"          # "grid": fixed times | "settle": after 2 s settled
    kick_first_s: float = 5.0
    kick_interval_s: float = 4.0
    kick_phase_s: float = 0.0
    kick_seed: int = 7               # disturbance sequence (signs, sizes)
    seed: int = 1                    # sensor noise


def improved(cfg, **kw):
    """The improved arm = baseline + anti-windup. (Velocity feed-forward was
    scouted on Day 5, raised overshoot, and was left out.)"""
    return replace(cfg, arm="improved", anti_windup="clamp", **kw)


def config_dict(cfg):
    return asdict(cfg)


def config_json(cfg):
    return json.dumps(config_dict(cfg), sort_keys=True, indent=1)


def config_hash(cfg):
    return hashlib.sha256(config_json(cfg).encode()).hexdigest()[:12]


def field_names():
    return [f.name for f in fields(RunConfig)]
