#!/usr/bin/env python3
"""Read the arm switch (pin 31) for a while and print every change. Read only: nothing is driven.

    .venv/bin/python tools/arm_check.py --seconds 30

Press the laser YwRobot button ON and OFF a few times while it runs. Expected: armed ON while the
button is on, OFF within a few ms after it goes off, no flicker in between.
"""

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.arm import ArmSwitch    # noqa: E402


def main(argv=None) -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--seconds", type=float, default=30.0)
    p.add_argument("--rate", type=float, default=100.0, help="reads per second (default 100)")
    a = p.parse_args(argv)
    arm = ArmSwitch()
    t0 = time.monotonic()
    last, changes, on_s, n = None, 0, 0.0, 0
    prev_t = t0
    try:
        print(f"reading pin {arm.pin} for {a.seconds:g} s at {a.rate:g} Hz")
        while (now := time.monotonic()) - t0 < a.seconds:
            v = arm.armed()
            if last is True:
                on_s += now - prev_t
            prev_t = now
            n += 1
            if v != last:
                print(f"{now - t0:8.3f} s  armed {'ON ' if v else 'OFF'}  (raw reads {arm.reads}, errors {arm.errors})",
                      flush=True)
                changes += last is not None
                last = v
            time.sleep(1.0 / a.rate)
    finally:
        arm.close()
    print(f"done: {n} reads, {changes} changes, armed {on_s:.1f} s of {a.seconds:g} s, read errors {arm.errors}")
    return 0 if arm.errors == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
