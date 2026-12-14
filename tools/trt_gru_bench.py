#!/usr/bin/env python3
"""Exploration: the streaming GRU step (src/track/predictor.StreamGRUModel) with TensorRT on the Orin GPU
against the numpy step, on the real inputs of a recording, called at the camera rate as at run time.

    .venv/bin/python tools/trt_gru_bench.py --model models/pred_rs_h512.npz \\
        --log logs/runs/2026-12-14-1625-rec-rs-s101-orin.csv --json logs/experiments/2026-12-14-trt-bench.json

No torch, no ONNX: the TensorRT network is built from the .npz weights (TensorRT 10, JetPack), CUDA
memory through ctypes on libcudart. Variants (each a separate block of --frames steps from a zero hidden
state, numpy first and again last as a drift control):
  numpy        StreamGRUModel.step (float32)
  trt_copy     device buffers, row host -> device and hidden device -> host by cudaMemcpyAsync, then sync
  trt_zero     pinned mapped host memory (Orin: CPU and GPU share DRAM), no copies, enqueue then sync
  trt_graph    trt_zero with the enqueue captured as two CUDA graphs (A -> B, B -> A hidden buffers)
  trt_graph16  trt_graph with FP16 allowed in the engine
  ctrl_reset   positive control of the comparison: the numpy step with its hidden state set to zero once,
               a third of the way in (must come out far over the limit; not paced)
Time per step: from the normalised, clipped row ready in a numpy array to the next hidden state in a numpy
array of its own (copied, as a caller would keep it), perf_counter. Pacing: --rate-hz (default 60, the
camera; 0 = back to back). Equality: each variant carries its own hidden state; the head (numpy, h = 77 ms)
of its hidden is compared with the numpy chain's at every step: max |diff| in ball diameters, limit 1e-3
(train.py's check). The GPU / CPU clocks and nvpmodel go into the json.
"""

from __future__ import annotations

import argparse
import ctypes
import json
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import tensorrt as trt                              # noqa: E402

from src.track.predictor import StreamGRUModel, load_model  # noqa: E402
from train import dataset as DS                      # noqa: E402

GPU_DEVFREQ = Path("/sys/devices/platform/bus@0/17000000.gpu/devfreq/17000000.gpu")
MAX_DIFF = 1e-3


class Cuda:
    """The few CUDA runtime calls needed, through ctypes (they release the GIL while they run)."""

    H2D, D2H = 1, 2

    def __init__(self) -> None:
        self.rt = ctypes.CDLL("libcudart.so.12")
        self.stream = ctypes.c_void_p()
        self.ok(self.rt.cudaStreamCreate(ctypes.byref(self.stream)), "cudaStreamCreate")

    def ok(self, err: int, what: str) -> None:
        if err != 0:
            self.rt.cudaGetErrorString.restype = ctypes.c_char_p
            raise RuntimeError(f"{what}: CUDA error {err} {self.rt.cudaGetErrorString(err).decode()}")

    def malloc(self, n: int) -> int:
        p = ctypes.c_void_p()
        self.ok(self.rt.cudaMalloc(ctypes.byref(p), ctypes.c_size_t(n)), "cudaMalloc")
        return p.value

    def mapped(self, shape) -> tuple:
        """Pinned host memory mapped into the GPU: (numpy view, device pointer)."""
        n = int(np.prod(shape)) * 4
        p, d = ctypes.c_void_p(), ctypes.c_void_p()
        self.ok(self.rt.cudaHostAlloc(ctypes.byref(p), ctypes.c_size_t(n), ctypes.c_uint(2)), "cudaHostAlloc")
        self.ok(self.rt.cudaHostGetDevicePointer(ctypes.byref(d), p, ctypes.c_uint(0)), "cudaHostGetDevicePointer")
        buf = (ctypes.c_float * (n // 4)).from_address(p.value)
        return np.frombuffer(buf, np.float32).reshape(shape), d.value

    def copy(self, dst: int, src: int, n: int, kind: int) -> None:
        self.ok(self.rt.cudaMemcpyAsync(ctypes.c_void_p(dst), ctypes.c_void_p(src), ctypes.c_size_t(n),
                                        ctypes.c_int(kind), self.stream), "cudaMemcpyAsync")

    def sync(self) -> None:
        self.ok(self.rt.cudaStreamSynchronize(self.stream), "cudaStreamSynchronize")

    def capture(self, fn) -> ctypes.c_void_p:
        """fn() enqueued on the stream, captured and instantiated as a CUDA graph."""
        g, ge = ctypes.c_void_p(), ctypes.c_void_p()
        self.ok(self.rt.cudaStreamBeginCapture(self.stream, ctypes.c_int(1)), "cudaStreamBeginCapture")
        fn()
        self.ok(self.rt.cudaStreamEndCapture(self.stream, ctypes.byref(g)), "cudaStreamEndCapture")
        self.ok(self.rt.cudaGraphInstantiate(ctypes.byref(ge), g, ctypes.c_ulonglong(0)), "cudaGraphInstantiate")
        return ge

    def launch(self, ge) -> None:
        self.ok(self.rt.cudaGraphLaunch(ge, self.stream), "cudaGraphLaunch")


def build_engine(m: StreamGRUModel, fp16: bool, logger) -> tuple:
    """TensorRT engine of one GRU step: inputs x (1, F) normalised and clipped, h (1, H); output h_out (1, H)."""
    a, H, F = m.a, m.hidden, m.a["w_ih"].shape[1]
    b = trt.Builder(logger)
    net = b.create_network(0)
    x = net.add_input("x", trt.float32, (1, F))
    h = net.add_input("h", trt.float32, (1, H))
    keep = []                                            # weights must outlive the build

    def const(arr):
        arr = np.ascontiguousarray(arr, np.float32)
        keep.append(arr)
        return net.add_constant(arr.shape, trt.Weights(arr)).get_output(0)

    def mm(v, w):                                       # v (1, k) @ w.T, w (3H, k)
        return net.add_matrix_multiply(v, trt.MatrixOperation.NONE, const(w), trt.MatrixOperation.TRANSPOSE).get_output(0)

    def ew(p, q, op):
        return net.add_elementwise(p, q, op).get_output(0)

    def act(p, kind):
        return net.add_activation(p, kind).get_output(0)

    def part(v, i):
        return net.add_slice(v, (0, i * H), (1, H), (1, 1)).get_output(0)

    S, P, D = trt.ElementWiseOperation.SUM, trt.ElementWiseOperation.PROD, trt.ElementWiseOperation.SUB
    gi = ew(mm(x, a["w_ih"]), const(a["b_ih"].reshape(1, -1)), S)
    gh = ew(mm(h, a["w_hh"]), const(a["b_hh"].reshape(1, -1)), S)
    r = act(ew(part(gi, 0), part(gh, 0), S), trt.ActivationType.SIGMOID)
    z = act(ew(part(gi, 1), part(gh, 1), S), trt.ActivationType.SIGMOID)
    n = act(ew(part(gi, 2), ew(r, part(gh, 2), P), S), trt.ActivationType.TANH)
    out = ew(n, ew(z, ew(h, n, D), P), S)                # (1 - z) n + z h = n + z (h - n)
    net.mark_output(out)
    net.get_output(0).name = "h_out"
    cfg = b.create_builder_config()
    cfg.set_memory_pool_limit(trt.MemoryPoolType.WORKSPACE, 1 << 26)
    if fp16:
        cfg.set_flag(trt.BuilderFlag.FP16)
    t0 = time.time()
    plan = b.build_serialized_network(net, cfg)
    if plan is None:
        raise RuntimeError("TensorRT build failed")
    eng = trt.Runtime(logger).deserialize_cuda_engine(plan)
    return eng, time.time() - t0


class TrtStep:
    """One engine, called like StreamGRUModel.step: step(xn_clipped) -> hidden (own numpy copy)."""

    def __init__(self, eng, cuda: Cuda, H: int, F: int, mode: str) -> None:
        self.c, self.H, self.F, self.mode = cuda, H, F, mode
        self.ctx = eng.create_execution_context()
        self.flip = 0
        if mode == "copy":
            self.hx = np.zeros((1, F), np.float32)
            self.hh = np.zeros((1, H), np.float32)
            self.dx, self.dh = cuda.malloc(F * 4), [cuda.malloc(H * 4), cuda.malloc(H * 4)]
            zero = np.zeros(H, np.float32)
            for p in self.dh:
                cuda.copy(p, zero.ctypes.data, H * 4, Cuda.H2D)
            cuda.sync()
        else:
            self.vx, self.dx = cuda.mapped((1, F))
            vA, dA = cuda.mapped((1, H))
            vB, dB = cuda.mapped((1, H))
            vA[:] = 0.0; vB[:] = 0.0
            self.vh, self.dh = [vA, vB], [dA, dB]
        self.ctx.set_tensor_address("x", self.dx)
        self.graphs = None
        if mode == "graph":
            gs = []
            for i in (0, 1):
                self._bind(i)
                self.ctx.execute_async_v3(cuda.stream.value)        # once before capture (TensorRT's advice)
                cuda.sync()
                gs.append(cuda.capture(lambda: self.ctx.execute_async_v3(self.c.stream.value)))
            self.graphs = gs
            self.vh[0][:] = 0.0; self.vh[1][:] = 0.0

    def _bind(self, i: int) -> None:
        self.ctx.set_tensor_address("h", self.dh[i])
        self.ctx.set_tensor_address("h_out", self.dh[1 - i])

    def step(self, xn: np.ndarray) -> np.ndarray:
        i = self.flip
        if self.mode == "copy":
            self.hx[0] = xn
            self.c.copy(self.dx, self.hx.ctypes.data, self.F * 4, Cuda.H2D)
            self._bind(i)
            self.ctx.execute_async_v3(self.c.stream.value)
            self.c.copy(self.hh.ctypes.data, self.dh[1 - i], self.H * 4, Cuda.D2H)
            self.c.sync()
            out = self.hh[0].copy()
        else:
            self.vx[0] = xn
            if self.graphs is not None:
                self.c.launch(self.graphs[i])
            else:
                self._bind(i)
                self.ctx.execute_async_v3(self.c.stream.value)
            self.c.sync()
            out = self.vh[1 - i][0].copy()
        self.flip = 1 - i
        return out


class NumpyStep:
    def __init__(self, m: StreamGRUModel, reset_at=None) -> None:
        self.m, self.h, self.k, self.reset_at = m, m.zero(), 0, reset_at

    def step(self, xn: np.ndarray) -> np.ndarray:
        if self.k == self.reset_at:
            self.h = self.m.zero()
        self.k += 1
        self.h = self.m.step(xn, self.h)
        return self.h.copy()


def clocks() -> dict:
    out = {}
    for f in ("cur_freq", "min_freq", "max_freq"):
        try:
            out[f"gpu_{f}"] = int((GPU_DEVFREQ / f).read_text())
        except OSError:
            out[f"gpu_{f}"] = None
    try:
        out["nvpmodel"] = subprocess.run(["nvpmodel", "-q"], capture_output=True, text=True, timeout=5).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        out["nvpmodel"] = None
    cpu = Path("/sys/devices/system/cpu/cpufreq")
    out["cpu_khz"] = {p.name: (p / "scaling_cur_freq").read_text().strip() for p in sorted(cpu.glob("policy*"))}
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--model", required=True)
    ap.add_argument("--log", required=True, help="camera log whose rows feed the step")
    ap.add_argument("--frames", type=int, default=3000)
    ap.add_argument("--rate-hz", type=float, default=60.0)
    ap.add_argument("--variants", nargs="+",
                    default=["ctrl_reset", "numpy", "trt_copy", "trt_zero", "trt_graph", "trt_graph16", "numpy"])
    ap.add_argument("--json", default=None)
    a = ap.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(line_buffering=True)
    m = load_model(a.model)
    if m.kind != "stream":
        print(f"{a.model} is a {m.kind} model; this bench is for stream models")
        return 1
    print(f"model {a.model}: hidden {m.hidden}; TensorRT {trt.__version__}; reading {a.log} ...")
    run = DS.load_run(a.log)
    rows = [r for _, _, r, _, _, n in DS.stream_replay(run) if r is not None]
    xs = [np.clip(m.normalise(r), -m.clip_z, m.clip_z).astype(np.float32) for r in rows[:a.frames]]
    print(f"{len(xs)} input rows")
    ref = []                                            # numpy chain: hidden and head at every step
    h = m.zero()
    for x in xs:
        h = m.step(x, h)
        ref.append(m.head(h, 0.077))
    cuda = Cuda()
    logger = trt.Logger(trt.Logger.WARNING)
    engines, build_s = {}, {}
    for v in sorted(set(a.variants) - {"numpy", "ctrl_reset"}):
        fp16 = v.endswith("16")
        if fp16 not in engines:
            print(f"building the TensorRT engine ({'FP16 allowed' if fp16 else 'FP32'}) ...")
            engines[fp16], build_s["fp16" if fp16 else "fp32"] = build_engine(m, fp16, logger)
    period = 1.0 / a.rate_hz if a.rate_hz > 0 else 0.0
    results = []
    for v in a.variants:
        if v in ("numpy", "ctrl_reset"):
            fn = NumpyStep(m, len(xs) // 3 if v == "ctrl_reset" else None).step
        else:
            mode = {"trt_copy": "copy", "trt_zero": "zero", "trt_graph": "graph", "trt_graph16": "graph"}[v]
            fn = TrtStep(engines[v.endswith("16")], cuda, m.hidden, len(xs[0]), mode).step
        print(f"{v}: {len(xs)} steps at {a.rate_hz:g} Hz ...")
        ts, md = [], 0.0
        nxt = time.perf_counter()
        for k, x in enumerate(xs):
            if period and v != "ctrl_reset":
                nxt += period
                while time.perf_counter() < nxt:
                    time.sleep(max(0.0, nxt - time.perf_counter() - 0.001))
            t0 = time.perf_counter()
            hk = fn(x)
            ts.append(time.perf_counter() - t0)
            md = max(md, float(np.max(np.abs(m.head(hk, 0.077) - ref[k]))))
        q = np.percentile(np.array(ts) * 1e3, [50, 90, 99, 100])
        r = {"variant": v, "p50_ms": round(q[0], 4), "p90_ms": round(q[1], 4), "p99_ms": round(q[2], 4),
             "max_ms": round(q[3], 4), "max_diff_ball": md, "equal": md <= MAX_DIFF, "n": len(ts)}
        results.append(r)
        print(f"  p50 {q[0]:.3f}  p90 {q[1]:.3f}  p99 {q[2]:.3f}  max {q[3]:.3f} ms;  head diff vs numpy {md:.2e} "
              f"ball diameters ({'OK' if md <= MAX_DIFF else 'OVER ' + str(MAX_DIFF)})")
    print("| variant | p50 ms | p90 ms | p99 ms | max ms | max diff [D] |")
    print("|---|---|---|---|---|---|")
    for r in results:
        print(f"| {r['variant']} | {r['p50_ms']:.3f} | {r['p90_ms']:.3f} | {r['p99_ms']:.3f} | {r['max_ms']:.3f} | {r['max_diff_ball']:.1e} |")
    if a.json:
        Path(a.json).write_text(json.dumps({"model": a.model, "log": a.log, "frames": len(xs), "rate_hz": a.rate_hz,
                                            "tensorrt": trt.__version__, "build_s": build_s, "clocks": clocks(),
                                            "created": time.strftime("%Y-%m-%d %H:%M"), "results": results}, indent=1))
    print("result: OK")
    return 0


if __name__ == "__main__":
    sys.exit(main())
