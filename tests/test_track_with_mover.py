#!/usr/bin/env python3
"""tools/track_with_mover.py: --seed reaches the mover, a random pattern without a seed (or a seed on a
fixed pattern) is refused before any process starts. Child processes are faked (nothing moves)."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))
sys.path.insert(0, str(ROOT / "tools"))

import _runner                                     # noqa: E402
import track_with_mover as TWM                     # noqa: E402


class FakeProc:
    def __init__(self, cmd, cwd=None):
        self.cmd, self.returncode, self.polls = cmd, None, 0

    def poll(self):
        self.polls += 1
        if self.polls > 3:
            self.returncode = 0
        return self.returncode

    def wait(self, timeout=None):
        self.returncode = 0
        return 0

    def send_signal(self, sig):
        pass


def _run(argv):
    started = []

    def popen(cmd, cwd=None):
        p = FakeProc(cmd, cwd)
        started.append(p)
        return p

    real = TWM.subprocess.Popen
    TWM.subprocess.Popen = popen
    try:
        try:
            rc = TWM.main(argv)
        except SystemExit as e:
            rc = ("refused", e.code)
    finally:
        TWM.subprocess.Popen = real
    return rc, [p.cmd for p in started]


def test_seed_goes_to_the_mover():
    rc, cmds = _run(["--pattern", "rand_sweep", "--seed", "201", "--mover-delay", "0", "--", "--run-id", "x"])
    assert len(cmds) == 2, cmds                         # premise: both children started
    assert cmds[0][1].endswith("track_run.py") and cmds[0][2:] == ["--run-id", "x"]
    assert cmds[1][1].endswith("target_mover.py")
    assert cmds[1][2:] == ["rand_sweep", "--direction-checked", "--seed", "201"], cmds[1]
    rc2, cmds2 = _run(["--pattern", "hold_sweep", "--mover-delay", "0", "--", "--run-id", "x"])
    assert cmds2[1][2:] == ["hold_sweep", "--direction-checked"], cmds2[1]     # no seed: none passed


def test_seed_rules_refused_before_anything_starts():
    rc, cmds = _run(["--pattern", "rand_sweep", "--", "--run-id", "x"])
    assert rc == ("refused", 2) and cmds == [], (rc, cmds)
    rc, cmds = _run(["--pattern", "hold_sweep", "--seed", "3", "--", "--run-id", "x"])
    assert rc == ("refused", 2) and cmds == [], (rc, cmds)


if __name__ == "__main__":
    _runner.run(globals())
