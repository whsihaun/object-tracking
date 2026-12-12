#!/usr/bin/env python3
"""Train the learned predictor (CA + GRU residual) on the WSL machine, export numpy weights for the Orin.

    python -m train.train --logs 'data/*-cam-orin.csv' 'data/*wide-cam-orin.csv' --out models/pred.npz

Run from the repository root (it imports src/). Do NOT run on the Jetson (CPU load; the Orin only runs
inference, src/track/predictor.GRUModel). Split is by run file (--val-runs names, else every 5th file), so
neighbouring frames of one run never sit on both sides. After export the numpy inference is compared with
torch on the validation batch; a difference > 1e-4 fails the export (exit 1).

--device auto (default) trains on the GPU when torch can run on it, else on the CPU (and prints why).
--device cuda exits 1 instead. "Can run" also needs kernels for the GPU's architecture in the torch build:
torch.cuda.is_available() is True for a cu124 build on an RTX 50 (sm_120), which then fails at the first
kernel ("no kernel image is available for execution on the device"). The best epoch's model is moved to the CPU for the validation RMS, the export and the numpy check, so the
exported weights and the check do not depend on the device. The device used and the training time go
into the model's meta.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import torch                                       # noqa: E402
from torch import nn                               # noqa: E402

from src.track.predictor import FEATURES, GRUModel  # noqa: E402
from train import dataset as DS                    # noqa: E402


class ResidualGRU(nn.Module):
    def __init__(self, n_in=len(FEATURES), hidden=32, head=32):
        super().__init__()
        self.gru = nn.GRU(n_in, hidden, batch_first=True)
        self.h1 = nn.Linear(hidden + 1, head)
        self.h2 = nn.Linear(head, 2)

    def forward(self, x, hn):
        _, h = self.gru(x)
        y = torch.tanh(self.h1(torch.cat([h[-1], hn[:, None]], dim=1)))
        return self.h2(y)


def gpu_problem() -> str | None:
    """Why torch cannot train on GPU 0, or None when it can."""
    if not torch.cuda.is_available():
        return "torch sees no GPU (a CPU build of torch, or no driver in WSL: check nvidia-smi)"
    major, minor = torch.cuda.get_device_capability(0)
    built = [a for a in torch.cuda.get_arch_list() if re.fullmatch(r"sm_\d+", a)]
    # torch's own rule (torch.cuda._check_cubins): kernels run on a GPU of the same major compute capability
    if not any(int(a[3:]) // 10 == major for a in built):
        return (f"torch {torch.__version__} has no kernels for {torch.cuda.get_device_name(0)} (sm_{major}{minor}; "
                f"built for {' '.join(built) or 'none'}): install a torch build with sm_{major}{minor}, see train/README.md")
    return None


def split(paths, val_names):
    if val_names:
        val = [i for i, p in enumerate(paths) if any(n in str(p) for n in val_names)]
    else:
        val = list(range(4, len(paths), 5)) or [len(paths) - 1]
    return [i for i in range(len(paths)) if i not in val], val


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--logs", nargs="+", required=True)
    ap.add_argument("--val-runs", nargs="*", default=None, help="substrings of the validation run files")
    ap.add_argument("--window", type=int, default=16)
    ap.add_argument("--hidden", type=int, default=32)
    ap.add_argument("--h-min", type=float, default=0.02)
    ap.add_argument("--h-max", type=float, default=0.15)
    ap.add_argument("--per-frame", type=int, default=4)
    ap.add_argument("--epochs", type=int, default=60)
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--lr", type=float, default=2e-3)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="models/pred.npz")
    ap.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto",
                    help="auto: cuda if torch can run on the GPU (build has its architecture), else cpu")
    a = ap.parse_args(argv)
    problem = gpu_problem() if a.device != "cpu" else None
    if problem:
        print(f"--device {a.device}: {problem}" + ("" if a.device == "cuda" else "; training on the CPU"))
        if a.device == "cuda":
            return 1
    dev = torch.device("cuda" if a.device != "cpu" and problem is None else "cpu")
    dev_name = torch.cuda.get_device_name(dev) if dev.type == "cuda" else "cpu"
    print(f"device: {dev} ({dev_name}), torch {torch.__version__}")
    torch.manual_seed(a.seed)
    paths = DS.find_logs(a.logs)
    if len(paths) < 2:
        print(f"need >= 2 log files (train / val split by run), got {len(paths)}")
        return 1
    data = DS.build(paths, a.window, (a.h_min, a.h_max), a.per_frame, seed=a.seed)
    if data is None:
        print("no samples")
        return 1
    tr_runs, va_runs = split(paths, a.val_runs)
    tr, va = np.isin(data["R"], tr_runs), np.isin(data["R"], va_runs)
    if tr.sum() == 0 or va.sum() == 0:
        print(f"empty split: train {tr.sum()}, val {va.sum()} samples")
        return 1
    X, H, Y, D = data["X"], data["H"], data["Y"], data["D"]
    x_mean = X[tr].reshape(-1, X.shape[2]).mean(0)
    x_std = np.maximum(X[tr].reshape(-1, X.shape[2]).std(0), 1e-3)
    h_mean, h_std = float(H[tr].mean()), float(max(H[tr].std(), 1e-3))
    y_std = np.maximum(Y[tr].std(0), 1e-4)
    t = lambda z: torch.tensor(z, dtype=torch.float32)
    Xn, Hn, Yn = t((X - x_mean) / x_std), t((H - h_mean) / h_std), t(Y / y_std)      # CPU copies
    Xd, Hd, Yd = Xn.to(dev), Hn.to(dev), Yn.to(dev)          # training copies (the same tensors on the CPU)
    model = ResidualGRU(hidden=a.hidden).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=a.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.epochs)
    tri, vai = np.where(tr)[0], np.where(va)[0]
    vai_d = torch.as_tensor(vai, device=dev)
    best, best_state = float("inf"), None
    t_start = time.time()
    for ep in range(a.epochs):
        model.train()
        perm = torch.as_tensor(np.random.default_rng(a.seed + ep).permutation(tri), device=dev)
        for i in range(0, len(perm), a.batch):
            b = perm[i:i + a.batch]
            loss = nn.functional.mse_loss(model(Xd[b], Hd[b]), Yd[b])
            opt.zero_grad(); loss.backward(); opt.step()
        sched.step()
        model.eval()
        with torch.no_grad():
            vl = nn.functional.mse_loss(model(Xd[vai_d], Hd[vai_d]), Yd[vai_d]).item()
        if vl < best:
            best, best_state = vl, {k: v.detach().to("cpu").clone() for k, v in model.state_dict().items()}
        if ep % 10 == 0 or ep == a.epochs - 1:
            print(f"epoch {ep:3d}  train {loss.item():.4f}  val {vl:.4f}  ({time.time() - t_start:.0f} s)")
    train_s = time.time() - t_start
    print(f"trained {a.epochs} epochs in {train_s:.0f} s on {dev}")
    model = model.to("cpu")                                   # validation RMS, export and check on the CPU
    model.load_state_dict(best_state)
    model.eval()
    with torch.no_grad():
        pv = model(Xn[vai], Hn[vai]).numpy() * y_std
    dv = D[vai][:, None]
    ca_rms = float(np.sqrt(np.mean(np.sum((Y[vai] * dv) ** 2, 1))))
    le_rms = float(np.sqrt(np.mean(np.sum(((Y[vai] - pv) * dv) ** 2, 1))))
    none_rms = float(np.sqrt(np.mean(np.sum(data["E_none"][vai] ** 2, 1))))
    print(f"val RMS [px] at random h in [{a.h_min}, {a.h_max}] s: hold {none_rms:.2f}, CA {ca_rms:.2f}, learned {le_rms:.2f}")
    sd = model.state_dict()
    arrays = {"w_ih": sd["gru.weight_ih_l0"].numpy(), "w_hh": sd["gru.weight_hh_l0"].numpy(),
              "b_ih": sd["gru.bias_ih_l0"].numpy(), "b_hh": sd["gru.bias_hh_l0"].numpy(),
              "h1_w": sd["h1.weight"].numpy(), "h1_b": sd["h1.bias"].numpy(),
              "h2_w": sd["h2.weight"].numpy(), "h2_b": sd["h2.bias"].numpy(),
              "x_mean": x_mean, "x_std": x_std, "h_mean": np.array(h_mean), "h_std": np.array(h_std), "y_std": y_std}
    meta = {"window": a.window, "h_min_s": a.h_min, "h_max_s": a.h_max, "hidden": a.hidden, "features": list(FEATURES),
            "train_runs": [str(paths[i]) for i in tr_runs], "val_runs": [str(paths[i]) for i in va_runs],
            "n_train": int(tr.sum()), "n_val": int(va.sum()), "val_rms_px": {"hold": none_rms, "ca": ca_rms, "learned": le_rms},
            "created": time.strftime("%Y-%m-%d %H:%M"), "seed": a.seed, "epochs": a.epochs, "torch": torch.__version__,
            "device": str(dev), "device_name": dev_name, "train_s": round(train_s, 1)}
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(out, meta=np.array(json.dumps(meta)), **arrays)
    # numpy inference == torch (the Orin runs the numpy one)
    g = GRUModel.load(out)
    n = min(256, len(vai))
    diffs = []
    for j in vai[:n]:
        r = g.head(g.encode(g.normalise(X[j].astype(np.float64))), float(H[j]))
        with torch.no_grad():
            rt = model(Xn[j:j + 1], Hn[j:j + 1]).numpy()[0] * y_std
        diffs.append(np.max(np.abs(r - rt)))
    md = float(np.max(diffs))
    print(f"wrote {out}; numpy vs torch max diff {md:.2e} over {n} val samples")
    return 0 if md <= 1e-4 else 1


if __name__ == "__main__":
    sys.exit(main())
