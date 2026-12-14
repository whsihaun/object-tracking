"""GPU backend of the streaming GRU step (TensorRT 10 on the Orin, JetPack): the same step as
src/track/predictor.StreamGRUModel.step, run on the GPU; normalise, head and everything else stay on the
CPU (numpy). Load it through predictor.load_model(path, backend="trt" | "auto").

The engine is built from the model file's own weights when the model is loaded (FP32, about 3.3 s for
hidden 512 on the Orin, so track_with_mover needs a longer --mover-delay; no ONNX, no torch). Buffers are pinned host memory mapped into the GPU (the Orin's CPU and GPU
share DRAM, so nothing is copied), the step is one CUDA graph, and the CPU waits for it in the sync mode
asked for (cudaSetDeviceFlags, only possible before the process's CUDA context exists; the flags actually
in force are read back into backend_info). CUDA runtime calls go through ctypes (they release the GIL while
the GPU works). One caller at a time (a lock): Predictor.observe runs in the vision thread.

Exploration 2026-12-14 (tools/trt_gru_bench.py, hidden 512, 60 Hz): step p50 / p99 0.41 / 0.43 ms with the
CUDA graph, outputs within 1.5e-7 ball diameters of numpy; see logs/experiments/2026-12-14-rand-sweep.md.
Under the tracker's load (tools/gru_backend_bench.py, 3 x 40 s): spin step p99 0.544 ms, blocking 0.583, numpy
with one BLAS thread 0.562; CPU 63.3 / 61.9 / 63.1 % of one core. Default sync: spin.
"""

from __future__ import annotations

import ctypes
import threading
import time

import numpy as np
import tensorrt as trt

from src.track.predictor import StreamGRUModel

SYNC_FLAGS = {"spin": 0x01, "yield": 0x02, "blocking": 0x04}
_SCHED_MASK = 0x07
_ERR_SET_ON_ACTIVE = 708            # cudaErrorSetOnActiveProcess


class Cuda:
    """The few CUDA runtime calls needed, through ctypes."""

    def __init__(self) -> None:
        self.rt = ctypes.CDLL("libcudart.so.12")
        self.rt.cudaGetErrorString.restype = ctypes.c_char_p

    def ok(self, err: int, what: str) -> None:
        if err != 0:
            raise RuntimeError(f"{what}: CUDA error {err} {self.rt.cudaGetErrorString(err).decode()}")

    def set_sync(self, mode: str) -> str:
        """Ask for a sync mode; returns the mode in force (set, or the one an existing context has)."""
        err = self.rt.cudaSetDeviceFlags(ctypes.c_uint(SYNC_FLAGS[mode]))
        if err not in (0, _ERR_SET_ON_ACTIVE):
            self.ok(err, "cudaSetDeviceFlags")
        flags = ctypes.c_uint()
        self.ok(self.rt.cudaGetDeviceFlags(ctypes.byref(flags)), "cudaGetDeviceFlags")
        sched = flags.value & _SCHED_MASK
        return next((k for k, v in SYNC_FLAGS.items() if v == sched), f"auto (flags {flags.value:#x})")

    def stream(self) -> ctypes.c_void_p:
        s = ctypes.c_void_p()
        self.ok(self.rt.cudaStreamCreate(ctypes.byref(s)), "cudaStreamCreate")
        return s

    def mapped(self, n_floats: int) -> tuple:
        """Pinned host memory mapped into the GPU: (numpy float32 view (1, n), device pointer)."""
        p, d = ctypes.c_void_p(), ctypes.c_void_p()
        self.ok(self.rt.cudaHostAlloc(ctypes.byref(p), ctypes.c_size_t(4 * n_floats), ctypes.c_uint(2)), "cudaHostAlloc")
        self.ok(self.rt.cudaHostGetDevicePointer(ctypes.byref(d), p, ctypes.c_uint(0)), "cudaHostGetDevicePointer")
        buf = (ctypes.c_float * n_floats).from_address(p.value)
        return np.frombuffer(buf, np.float32).reshape(1, n_floats), d.value

    def sync(self, s) -> None:
        self.ok(self.rt.cudaStreamSynchronize(s), "cudaStreamSynchronize")

    def capture(self, s, fn) -> ctypes.c_void_p:
        g, ge = ctypes.c_void_p(), ctypes.c_void_p()
        self.ok(self.rt.cudaStreamBeginCapture(s, ctypes.c_int(1)), "cudaStreamBeginCapture")
        fn()
        self.ok(self.rt.cudaStreamEndCapture(s, ctypes.byref(g)), "cudaStreamEndCapture")
        self.ok(self.rt.cudaGraphInstantiate(ctypes.byref(ge), g, ctypes.c_ulonglong(0)), "cudaGraphInstantiate")
        return ge

    def launch(self, ge, s) -> None:
        self.ok(self.rt.cudaGraphLaunch(ge, s), "cudaGraphLaunch")


def build_engine(a: dict, logger, fp16: bool = False):
    """TensorRT engine of one GRU step from the model arrays: inputs x (1, F) normalised and clipped, h (1, H);
    output h_out (1, H). PyTorch gate order r, z, n, as StreamGRUModel.step."""
    H, F = a["w_hh"].shape[1], a["w_ih"].shape[1]
    b = trt.Builder(logger)
    net = b.create_network(0)
    x = net.add_input("x", trt.float32, (1, F))
    h = net.add_input("h", trt.float32, (1, H))
    keep = []                                            # weights must outlive the build

    def const(arr):
        arr = np.ascontiguousarray(arr, np.float32)
        keep.append(arr)
        return net.add_constant(arr.shape, trt.Weights(arr)).get_output(0)

    def mm(v, w):                                       # v (1, k) @ w.T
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
    plan = b.build_serialized_network(net, cfg)
    if plan is None:
        raise RuntimeError("TensorRT engine build failed")
    return trt.Runtime(logger).deserialize_cuda_engine(plan)


class TrtStreamGRUModel(StreamGRUModel):
    """StreamGRUModel whose step() runs on the GPU (TensorRT engine replayed as a CUDA graph)."""

    def __init__(self, arrays: dict, meta: dict, sync: str = "spin") -> None:
        super().__init__(arrays, meta)
        t0 = time.time()
        self._cuda = Cuda()
        in_force = self._cuda.set_sync(sync)            # before anything creates the context
        self._stream = self._cuda.stream()
        self._logger = trt.Logger(trt.Logger.WARNING)
        self._engine = build_engine(self.a, self._logger)
        self._ctx = self._engine.create_execution_context()
        F = self.a["w_ih"].shape[1]
        self._vx, dx = self._cuda.mapped(F)
        self._vin, din = self._cuda.mapped(self.hidden)
        self._vout, dout = self._cuda.mapped(self.hidden)
        self._vx[:] = 0.0; self._vin[:] = 0.0; self._vout[:] = 0.0
        for name, ptr in (("x", dx), ("h", din), ("h_out", dout)):
            self._ctx.set_tensor_address(name, ptr)
        self._ctx.execute_async_v3(self._stream.value)  # once before capture (TensorRT's advice)
        self._cuda.sync(self._stream)
        self._graph = self._cuda.capture(self._stream, lambda: self._ctx.execute_async_v3(self._stream.value))
        self._lock = threading.Lock()
        self.backend_info = {"backend": "trt", "tensorrt": trt.__version__, "precision": "fp32", "cuda_graph": True,
                             "zero_copy": True, "sync_asked": sync, "sync_in_force": in_force,
                             "build_s": round(time.time() - t0, 2)}

    def step(self, xn: np.ndarray, h: np.ndarray) -> np.ndarray:
        with self._lock:
            np.clip(xn, -self.clip_z, self.clip_z, out=self._vx[0])
            self._vin[0] = h
            self._cuda.launch(self._graph, self._stream)
            self._cuda.sync(self._stream)
            return self._vout[0].copy()
