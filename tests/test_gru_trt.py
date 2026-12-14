#!/usr/bin/env python3
"""GPU backend of the streaming GRU (src/track/gru_trt.py) and the one-thread OpenBLAS of tools/track_run.py.

Needs TensorRT and the Orin GPU (JetPack); elsewhere it prints SKIP (not run) and exits 0.
"""

from __future__ import annotations

import json
import math
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tests"))

try:
    import tensorrt  # noqa: F401
    import ctypes
    ctypes.CDLL("libcudart.so.12")
except (ImportError, OSError) as e:
    print(f"SKIP (not run): {e}")
    sys.exit(0)

import numpy as np                                 # noqa: E402

import _runner                                     # noqa: E402
from src import kalman as K                        # noqa: E402
from src.track import predictor as PR              # noqa: E402
from src.track.config import KALMAN_PX             # noqa: E402
from train import dataset as DS                    # noqa: E402

MODEL = ROOT / "models" / "pred_rs_h512.npz"
VAL_LOG = ROOT / "logs" / "runs" / "2026-12-14-1625-rec-rs-s101-orin.csv"
PY = sys.executable


def _tiny_arrays(H=16, seed=0, bias=(0.1, -0.05)):
    rng = np.random.default_rng(seed)
    F = len(PR.STREAM_FEATURES)
    return ({"w_ih": rng.normal(0, .3, (3 * H, F)), "w_hh": rng.normal(0, .3, (3 * H, H)), "b_ih": rng.normal(0, .1, 3 * H),
             "b_hh": rng.normal(0, .1, 3 * H), "h1_w": rng.normal(0, .1, (5, H + 1)), "h1_b": np.zeros(5),
             "h2_w": rng.normal(0, .1, (2, 5)), "h2_b": np.array(bias),
             "x_mean": np.array([0, 0, 0, 0, 0, 0, 1 / 60, 1, 400, 300]),
             "x_std": np.array([1, 1, 10, 10, 100, 100, 0.004, 0.5, 1000, 1000]),
             "h_mean": np.array(0.0), "h_std": np.array(1.0), "y_std": np.array([1.0, 1.0])},
            {"kind": "stream", "warmup": 5, "clip_z": 6.0, "h_min_s": 0.0, "h_max_s": 0.5})


def _save(d, arrays, meta, name):
    p = Path(d) / name
    np.savez(p, meta=np.array(json.dumps(meta)), **arrays)
    return p


def test_gpu_step_equals_numpy_on_real_frames_and_detects_a_change():
    g, c = PR.load_model(MODEL, "trt"), PR.load_model(MODEL, "numpy")
    assert g.backend_info["backend"] == "trt" and c.backend_info["backend"] == "numpy"
    assert g.backend_info["sync_in_force"] in ("blocking", "spin", "yield"), g.backend_info
    run = DS.load_run(VAL_LOG)
    rows = [r for _, _, r, _, _, n in DS.stream_replay(run) if r is not None][:3000]
    assert len(rows) == 3000
    hg, hc, md = g.zero(), c.zero(), 0.0
    for r in rows:
        xn = c.normalise(r)
        hg, hc = g.step(xn, hg), c.step(xn, hc)
        md = max(md, float(np.max(np.abs(g.head(hg, 0.077) - c.head(hc, 0.077)))))
    assert md <= 1e-3, md                              # the limit train.py's export check uses
    # positive control: an engine from changed weights does not pass for the same
    with tempfile.TemporaryDirectory() as d:
        z = np.load(MODEL)
        arr = {k: z[k] for k in z.files if k != "meta"}
        meta = json.loads(str(z["meta"]))
        arr["w_hh"] = arr["w_hh"] * 0.9
        g2 = PR.load_model(_save(d, arr, meta, "changed.npz"), "trt")
    h2, hc, md2 = g2.zero(), c.zero(), 0.0
    for r in rows[:500]:
        xn = c.normalise(r)
        h2, hc = g2.step(xn, h2), c.step(xn, hc)
        md2 = max(md2, float(np.max(np.abs(g2.head(h2, 0.077) - c.head(hc, 0.077)))))
    assert md2 > 1e-2, md2


def test_backend_choice_and_refusals():
    with tempfile.TemporaryDirectory() as d:
        arr, meta = _tiny_arrays()
        ps = _save(d, arr, meta, "s.npz")
        w = {k: np.zeros((3, 6)) if k == "w_ih" else v for k, v in arr.items()}
        pw = _save(d, {**w, "w_ih": np.zeros((48, 6)), "h1_w": np.zeros((5, 17))}, {"window": 4, "h_min_s": 0, "h_max_s": 1}, "w.npz")
        assert PR.load_model(ps, "auto").backend_info["backend"] == "trt"
        assert PR.load_model(ps).backend_info["backend"] == "numpy"           # default stays numpy
        assert PR.load_model(pw, "auto").backend_info["backend"] == "numpy"   # window: numpy only
        try:
            PR.load_model(pw, "trt")
            raise AssertionError("a window model loaded on trt")
        except ValueError:
            pass
        for bad in ({"backend": "gpu"}, {"backend": "trt", "sync": "busy"}):
            try:
                PR.load_model(ps, **bad)
                raise AssertionError(f"{bad} was taken")
            except ValueError:
                pass


def test_predictor_same_targets_on_gpu_and_numpy_with_misses_and_a_loss():
    with tempfile.TemporaryDirectory() as d:
        arr, meta = _tiny_arrays()
        ps = _save(d, arr, meta, "s.npz")
        g, c = PR.load_model(ps, "trt"), PR.load_model(ps, "numpy")
    preds = {"g": PR.Predictor("learned", 0.06, g), "c": PR.Predictor("learned", 0.06, c)}
    tr = K.TargetTracker(KALMAN_PX)
    used = 0
    for k in range(240):
        t = 1 + k / 60
        miss = k % 17 == 5 or 100 <= k < 130
        z = None if miss else (400 + 150 * math.sin(2 * t), 300 + 60 * math.cos(3 * t))
        tr.step(t, z)
        for p in preds.values():
            p.observe(t, z, None if miss else 80.0, tr)
        a, ia = preds["g"].target(t + 0.01)
        b, ib = preds["c"].target(t + 0.01)
        assert (a is None) == (b is None) and ia["src"] == ib["src"], (k, ia, ib)
        if a is not None:
            assert abs(a[0] - b[0]) < 1e-3 and abs(a[1] - b[1]) < 1e-3, (k, a, b)
        used += ia["src"] == "learned"
    assert tr.stats["tracks_started"] == 2 and used > 150, (tr.stats, used)   # premise: a loss, mostly learned


def test_track_run_pins_one_openblas_thread():
    code = ("import importlib.util, sys; sys.argv=['x']; "
            "spec=importlib.util.spec_from_file_location('tr', 'tools/track_run.py'); m=importlib.util.module_from_spec(spec); "
            "spec.loader.exec_module(m); from src.track.predictor import blas_info; print(blas_info()['threads'])")
    one = subprocess.run([PY, "-c", code], cwd=ROOT, capture_output=True, text=True, timeout=120)
    assert one.stdout.strip().splitlines()[-1] == "1", (one.stdout, one.stderr[-500:])
    ctrl = subprocess.run([PY, "-c", "import sys; sys.path.insert(0, '.'); import numpy; from src.track.predictor import blas_info; "
                           "print(blas_info()['threads'])"], cwd=ROOT, capture_output=True, text=True, timeout=60,
                          env={k: v for k, v in __import__('os').environ.items() if k != "OPENBLAS_NUM_THREADS"})
    assert int(ctrl.stdout.strip()) > 1, ctrl.stdout                      # positive control: the default pool


def _fake_run(extra):
    with tempfile.TemporaryDirectory() as d:
        r = subprocess.run([PY, "tools/track_run.py", "--run-id", "trt-fake", "--fake", "--mode", "learned", "--feedback",
                            "--model", str(MODEL), "--gru-backend", "trt", "--beam", "on", "--seconds", "6", "--out", d, *extra],
                           cwd=ROOT, capture_output=True, text=True, timeout=180)
        assert r.returncode == 0, r.stdout[-800:] + r.stderr[-800:]
        return json.loads((Path(d) / "trt-fake-ctrl-orin.json").read_text())


def test_fake_track_run_uses_the_gpu_with_spin_and_logs_it():
    j = _fake_run([])
    s, b = j["settings"], j["settings"]["model_backend"]
    assert b["backend"] == "trt" and b["sync_asked"] == "spin" and b["sync_in_force"] == "spin", b
    assert s["blas"]["threads"] == 1, s["blas"]
    assert j["summary"]["learned_used"] > 100 and j["summary"]["watchdog_trips"] == 0, j["summary"]
    # positive control: the option reaches CUDA (another mode asked, another mode in force)
    b2 = _fake_run(["--gru-sync", "blocking"])["settings"]["model_backend"]
    assert b2["sync_asked"] == "blocking" and b2["sync_in_force"] == "blocking", b2


if __name__ == "__main__":
    _runner.run(globals())
