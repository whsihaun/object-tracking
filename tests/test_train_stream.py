#!/usr/bin/env python3
"""train/train.py end to end on synthetic camera logs (both kinds): exit 0, a model file of the kind asked
for, the numpy check inside train.py passed, and the stream model beats CA on the validation run.

Needs torch: on the Orin run it with a scratch venv that has torch (the project .venv has none, and the
Orin does not train). Without torch it prints SKIP (not run) and exits 0.
"""

from __future__ import annotations

import json
import math
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

try:
    import torch  # noqa: F401
except ImportError:
    print("SKIP (not run): no torch in this Python")
    sys.exit(0)

import numpy as np                                 # noqa: E402

import _runner                                     # noqa: E402
from src.track import predictor as PR              # noqa: E402
from train import train as TT                      # noqa: E402

_DIR = tempfile.TemporaryDirectory()
DATA = Path(_DIR.name)


def _logs():
    """6 runs of 20 s: sweeps at different speeds and phases, small detection noise, a few misses."""
    if list(DATA.glob("*.csv")):
        return
    for r in range(6):
        rng = np.random.default_rng(r)
        f, ph = 0.4 + 0.15 * r, r
        rows = ["frame_ts,u_px,v_px,detected,diameter_px"]
        for k in range(1200):
            t = k / 60.0
            if k % 97 == 13:
                rows.append(f"{t},,,0,")
                continue
            u = 640 + 300 * math.sin(2 * math.pi * f * t + ph) + rng.normal(0, 0.3)
            v = 360 + 120 * math.sin(2 * math.pi * 0.5 * f * t) + rng.normal(0, 0.3)
            rows.append(f"{t},{u},{v},1,{70 + 5 * math.sin(t)}")
        (DATA / f"2026-01-01-000{r}-rec-syn-s{r}-orin.csv").write_text("\n".join(rows) + "\n")


def test_stream_kind_trains_exports_and_beats_ca():
    _logs()
    out = DATA / "stream.npz"
    rc = TT.main(["--kind", "stream", "--logs", str(DATA / "*.csv"), "--val-runs", "syn-s5-", "--hidden", "16",
                  "--epochs", "12", "--piece", "256", "--chunk", "64", "--warmup", "20", "--batch", "8",
                  "--device", "cpu", "--out", str(out)])
    assert rc == 0, rc                                   # includes the numpy float32 vs torch check
    m = PR.load_model(out)
    assert m.kind == "stream" and m.hidden == 16 and m.warmup == 20
    meta = m.meta
    assert meta["n_train_frames"] > 5000 and meta["val_runs"][0].endswith("-s5-orin.csv"), meta["val_runs"]
    v = meta["val_rms_px"]
    assert v["learned"] < v["ca"], v                     # it learned something on the held-out run
    assert m.a["x_std"][PR.STREAM_FEATURES.index("dt")] >= TT.STD_FLOOR["dt"]
    # --check (no training) on the same logs passes; a file whose weights were changed fails it
    assert TT.main(["--check", str(out), "--logs", str(DATA / "*.csv"), "--device", "cpu"]) == 0
    with np.load(out) as z:
        arr = {k: z[k] for k in z.files}
    arr["w_hh"] = arr["w_hh"] * 0.5
    bad = DATA / "stream_changed.npz"
    np.savez(bad, **arr)
    assert TT.main(["--check", str(bad), "--logs", str(DATA / "*.csv"), "--device", "cpu"]) == 1


def test_window_kind_still_trains():
    _logs()
    out = DATA / "window.npz"
    rc = TT.main(["--logs", str(DATA / "*.csv"), "--val-runs", "syn-s5-", "--hidden", "8", "--epochs", "2",
                  "--window", "8", "--device", "cpu", "--out", str(out)])
    assert rc == 0, rc
    m = PR.load_model(out)
    assert m.kind == "window" and m.window == 8 and m.meta["kind"] == "window"


if __name__ == "__main__":
    _runner.run(globals())
