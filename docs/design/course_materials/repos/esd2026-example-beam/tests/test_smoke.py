"""The smoke invariants must reject a run whose control loop never started (Day 2)."""

import unittest

from sim.config import RunConfig
from sim.run import simulate
from tools import smoke


class SmokeInvariants(unittest.TestCase):
    def test_dead_loop_is_rejected(self):
        cfg = RunConfig(kp=0.0, ki=0.0, kd=0.0)
        runs = [(n, simulate(c, controller_alive=False), m) for n, c, m in smoke.scenarios(cfg)]
        fails = smoke.check_invariants("abc", runs, cfg)
        self.assertTrue(any(f.startswith("I2") for f in fails))
        self.assertTrue(any(f.startswith("I3") for f in fails))

    def test_live_loop_passes_invariants(self):
        cfg = RunConfig()
        runs = [(n, simulate(c), m) for n, c, m in smoke.scenarios(cfg)]
        self.assertEqual(smoke.check_invariants("abc", runs, cfg), [])


if __name__ == "__main__":
    unittest.main()
