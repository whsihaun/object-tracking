#!/usr/bin/env python3
"""Same-recording comparison of the predictors (docs/design/17 section 6, 07 section 5). numpy only, cheap.

    python -m train.evaluate --logs 'logs/runs/2026-12-11-2015-wide-cam-orin.csv' [--model models/pred.npz] \\
        --h-ms 20 50 80 120 [--json out.json]

For each horizon h: RMS of truth(t_k + h) minus the prediction, over the same frames, for
  hold     the frame's own detection (no prediction)
  ca       the Kalman CA extrapolation by h
  learned  ca + GRU residual (only with --model; out-of-range inputs fall back to ca, as at run time)
in px and in mm by the ball's own scale (src/sensing/calib.ball_px_to_mm_array). n = samples used (identical for all three).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from src.sensing import calib as CAL              # noqa: E402
from src.track.config import TrackConfig         # noqa: E402
from src.track.predictor import GRUModel          # noqa: E402
from train import dataset as DS                    # noqa: E402

def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--logs", nargs="+", required=True)
    ap.add_argument("--model", default=None)
    ap.add_argument("--h-ms", type=float, nargs="+", default=[20, 50, 80, 120])
    ap.add_argument("--window", type=int, default=16)
    ap.add_argument("--max-z", type=float, default=TrackConfig.learned_max_z)
    ap.add_argument("--max-residual-ball", type=float, default=TrackConfig.learned_max_residual_ball)
    ap.add_argument("--json", default=None)
    a = ap.parse_args(argv)
    paths = DS.find_logs(a.logs)
    g = GRUModel.load(a.model) if a.model else None
    window = g.window if g else a.window
    rows = []
    for hm in a.h_ms:
        h = hm / 1e3
        d = DS.build(paths, window, fixed_h=h)
        if d is None:
            rows.append({"h_ms": hm, "n": 0}); continue
        D = d["D"][:, None]
        e_ca = d["Y"] * D
        out = {"h_ms": hm, "n": int(len(D))}
        for name, e in (("hold", d["E_none"]), ("ca", e_ca)):
            out[f"{name}_px"] = float(np.sqrt(np.mean(np.sum(e ** 2, 1))))
            out[f"{name}_mm"] = float(np.sqrt(np.mean(np.sum(CAL.ball_px_to_mm_array(e, D) ** 2, 1))))
        if g is not None:
            fb = 0
            res = np.zeros_like(d["Y"], dtype=np.float64)
            in_range = g.h_range[0] <= h <= g.h_range[1]
            for i in range(len(D)):
                xn = g.normalise(d["X"][i].astype(np.float64))
                if not in_range or np.any(np.abs(xn) > a.max_z):
                    fb += 1; continue
                r = g.head(g.encode(xn), h)
                if np.hypot(*r) > a.max_residual_ball:
                    fb += 1; continue
                res[i] = r
            e_l = (d["Y"] - res) * D
            out["learned_px"] = float(np.sqrt(np.mean(np.sum(e_l ** 2, 1))))
            out["learned_mm"] = float(np.sqrt(np.mean(np.sum(CAL.ball_px_to_mm_array(e_l, D) ** 2, 1))))
            out["learned_fallback"] = fb
        rows.append(out)
    cols = ["h_ms", "n", "hold_px", "ca_px"] + (["learned_px", "learned_fallback"] if g else []) + ["hold_mm", "ca_mm"] + (["learned_mm"] if g else [])
    print("| " + " | ".join(cols) + " |")
    print("|" + "---|" * len(cols))
    for r in rows:
        print("| " + " | ".join(f"{r[c]:.2f}" if isinstance(r.get(c), float) else str(r.get(c, "-")) for c in cols) + " |")
    if a.json:
        Path(a.json).write_text(json.dumps({"logs": [str(p) for p in paths], "model": a.model, "rows": rows}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
