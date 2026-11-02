"""PID properties that the report relies on."""

import unittest

from ctrl.pid import PID, derivative_window


class PIDTest(unittest.TestCase):
    def test_window_is_an_integer_of_fs_over_fc(self):
        fs = 1000.0 / 35.0
        self.assertEqual([derivative_window(fs, fc) for fc in (6, 7, 8, 9, 10, 11, 12, 14)],
                         [5, 4, 4, 3, 3, 3, 2, 2])

    def test_setpoint_jump_does_not_kick_the_derivative(self):
        p = PID(0.5, 0.0, 0.2, fs_hz=28.57, fc_hz=10.0, u_limit=90.0)
        for _ in range(5):
            p.update(0.0, 0.0)
        u, _ = p.update(10.0, 0.0)          # reference jumps, measurement does not move
        self.assertAlmostEqual(u, 0.5 * 10.0)

    def test_anti_windup_off_integrates_while_saturated(self):
        off = PID(0.5, 1.0, 0.0, fs_hz=28.57, fc_hz=10.0, u_limit=5.0)
        clamp = PID(0.5, 1.0, 0.0, fs_hz=28.57, fc_hz=10.0, u_limit=5.0, anti_windup="clamp")
        for _ in range(50):
            off.update(100.0, 0.0)
            clamp.update(100.0, 0.0)
        self.assertGreater(off.integ, 100.0)
        self.assertEqual(clamp.integ, 0.0)


if __name__ == "__main__":
    unittest.main()
