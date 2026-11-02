"""Conversion audit (AGENTS.md 5-5): one conversion path, checked over the full range.

The grep test finds second paths; the sweep finds wrong arithmetic premises in
the one path (Day 3 found one of each).
"""

import os
import re
import unittest

from hw import tof
from sim.plant import tof_raw_from_dist

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
# A second conversion usually shows up as the mount offset or the centre distance written out.
SUSPECT = re.compile(r"raw\s*-\s*\d|\b215(\.0)?\b|BEAM_HALF_MM\s*\+\s*MOUNT_OFFSET_MM")
ALLOWED = {os.path.join("hw", "tof.py"), os.path.join("sim", "plant.py"), os.path.join("sim", "legacy.py"),
           os.path.join("tests", "test_conversion.py")}


class ConversionAudit(unittest.TestCase):
    def test_no_second_conversion_path(self):
        hits = []
        for d in ("ctrl", "hw", "sim", "tools"):
            for dirpath, _, files in os.walk(os.path.join(ROOT, d)):
                for fn in files:
                    rel = os.path.relpath(os.path.join(dirpath, fn), ROOT)
                    if not fn.endswith(".py") or rel in ALLOWED:
                        continue
                    with open(os.path.join(ROOT, rel)) as f:
                        for no, line in enumerate(f, start=1):
                            if SUSPECT.search(line):
                                hits.append(f"{rel}:{no}: {line.strip()}")
        self.assertEqual(hits, [], "conversion outside hw/tof.py:\n" + "\n".join(hits))

    def test_sweep_monotonic_and_matches_model(self):
        prev = None
        d = 25.0
        while d <= 400.0:
            raw = tof_raw_from_dist(d)
            x = tof.to_mm(raw)
            truth = d - tof.BEAM_HALF_MM - tof.MOUNT_OFFSET_MM
            self.assertLess(abs(x - truth), 1.5, f"to_mm off by {x - truth:+.2f} mm at d={d}")
            if prev is not None:
                self.assertGreater(x, prev, f"not monotonic at d={d}")
            prev = x
            d += 0.5

    def test_table_points_exact(self):
        for raw, dist in zip(*tof.load_calib()):
            self.assertAlmostEqual(tof.to_mm(raw), dist - tof.BEAM_HALF_MM - tof.MOUNT_OFFSET_MM, places=6)


if __name__ == "__main__":
    unittest.main()
