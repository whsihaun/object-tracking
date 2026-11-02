"""Seeded disturbance sequences: pulses added to the servo command.

A pulse of kick_deg for kick_len_s is reproducible on a real rig as well
(added in software), unlike a push by hand. The same kick_seed gives the same
signs and sizes to every arm, which is what "same input" means (AGENTS.md 4-3).
"""

import random


def kick_sequence(cfg):
    """List of signed pulse sizes [deg], length cfg.kick_count."""
    rng = random.Random(cfg.kick_seed)
    seq = []
    for _ in range(cfg.kick_count):
        sign = 1.0 if rng.random() < 0.5 else -1.0
        seq.append(sign * cfg.kick_deg * rng.uniform(0.8, 1.0))
    return seq


def grid_times(cfg):
    """Start times [s] for kick_mode="grid"."""
    return [cfg.kick_first_s + k * cfg.kick_interval_s + cfg.kick_phase_s
            for k in range(cfg.kick_count)]
