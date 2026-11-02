"""Field-level comparison rules (AGENTS.md 5-6)."""

import unittest

from tools.compare_config import compare


class CompareConfig(unittest.TestCase):
    def test_inactive_new_field_allowed(self):
        n, problems, allowed = compare({"kp": 0.5}, {"kp": 0.5, "anti_windup": "off"})
        self.assertEqual((n, problems, allowed), (1, [], ["anti_windup='off'"]))

    def test_active_new_field_rejected(self):
        _, problems, _ = compare({"kp": 0.5}, {"kp": 0.5, "anti_windup": "clamp"})
        self.assertEqual(len(problems), 1)

    def test_lost_field_and_changed_value_rejected(self):
        _, problems, _ = compare({"kp": 0.5, "ki": 0.03}, {"kp": 0.6})
        self.assertEqual(len(problems), 2)


if __name__ == "__main__":
    unittest.main()
