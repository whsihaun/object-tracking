"""ToF distance sensor: the ONLY raw -> position conversion in this repo (AGENTS.md 5-5).

Frame (docs/design/frames-units.md): x [mm], 0 = beam centre, + = away from the sensor.
The sensor window sits MOUNT_OFFSET_MM behind the near end of the beam, so
x = dist - (BEAM_HALF_MM + MOUNT_OFFSET_MM).

Any other module that needs a position calls to_mm(). Do not write a second
formula (linear shortcut, different offset) anywhere else: Day 3 is what
happens when the end-zone guard used its own shortcut.
"""

import bisect
import csv
import os

BEAM_HALF_MM = 200.0
MOUNT_OFFSET_MM = 15.0      # sensor window behind the beam end (assumed value)
CALIB_PATH = os.path.join(os.path.dirname(__file__), "calib_tof.csv")


def load_calib(path=CALIB_PATH):
    """Return (raw, dist) lists sorted by raw. Rows starting with '#' are comments."""
    with open(path, newline="") as f:
        rows = [line for line in f if not line.startswith("#")]
    raw, dist = [], []
    for row in csv.DictReader(rows):
        raw.append(float(row["raw_mm"]))
        dist.append(float(row["dist_mm"]))
    pairs = sorted(zip(raw, dist))
    return [p[0] for p in pairs], [p[1] for p in pairs]


_RAW, _DIST = load_calib()


def raw_to_dist(raw, table=None):
    """Piecewise-linear interpolation over the calibration table (any spacing)."""
    xs, ys = table if table is not None else (_RAW, _DIST)
    if raw <= xs[0]:
        i = 1
    elif raw >= xs[-1]:
        i = len(xs) - 1
    else:
        i = bisect.bisect_right(xs, raw)
    x0, x1, y0, y1 = xs[i - 1], xs[i], ys[i - 1], ys[i]
    return y0 + (raw - x0) * (y1 - y0) / (x1 - x0)


def to_mm(raw, table=None):
    """Raw ToF reading [mm] -> ball position x [mm] on the beam."""
    return raw_to_dist(raw, table) - (BEAM_HALF_MM + MOUNT_OFFSET_MM)


class ToF:
    """Distance sensor with two backends.

    backend="sim": readings come from a sim.plant.BeamPlant (see sim/run.py).
    backend="pi":  VL53L1X over I2C. UNTESTED skeleton -- see PiToF.
    """

    def __init__(self, backend="sim", plant=None, budget_ms=33.0):
        self.budget_ms = budget_ms
        if backend == "sim":
            if plant is None:
                raise ValueError("sim backend needs a plant")
            self._read = plant.read_tof_raw
        elif backend == "pi":
            self._read = PiToF(budget_ms).read_raw
        else:
            raise ValueError(f"unknown backend {backend!r}")

    @property
    def period_s(self):
        """Sample period implied by the timing budget (assumed 2 ms overhead)."""
        return (self.budget_ms + 2.0) / 1000.0

    def read_raw(self):
        return self._read()

    def read_mm(self):
        return to_mm(self.read_raw())


class PiToF:
    """UNTESTED skeleton for a VL53L1X on I2C bus 1, address 0x29.

    Nobody has run this class on a rig in this repository. The calls follow the
    common Python VL53L1X wrapper; check them against the library you install.
    Run it as your own user in the `i2c` group -- not with sudo (Day 2).
    """

    def __init__(self, budget_ms, bus=1, address=0x29):
        import VL53L1X  # not available on the development laptop
        self._dev = VL53L1X.VL53L1X(i2c_bus=bus, i2c_address=address)
        self._dev.open()
        self._dev.set_timing(int(budget_ms * 1000), int(budget_ms + 2))
        self._dev.start_ranging(0)
        self.budget_us = int(budget_ms * 1000)   # log this realised value (AGENTS.md 4-4)

    def read_raw(self):
        return float(self._dev.get_distance())
