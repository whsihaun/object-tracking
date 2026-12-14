#!/usr/bin/env python3
"""Train the learned predictor (CA + GRU residual) on the WSL machine, export numpy weights for the Orin.

    python -m train.train --logs 'data/*-cam-orin.csv' 'data/*wide-cam-orin.csv' --out models/pred.npz
    python -m train.train --kind stream --hidden 1024 --logs 'data/*-rec-rs-s*-orin.csv' \
        --val-runs rs-s101- rs-s102- rs-s103- --out models/pred_rs_h1024.npz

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

--kind stream (src/track/predictor.StreamGRUModel): one GRU step a frame with the hidden state carried, as
at run time. Training is truncated backpropagation through time: each epoch cuts every track segment of the
training runs into pieces of --piece frames at a random offset, starts each piece from a zero hidden state,
runs the pieces side by side in chunks of --chunk frames (the hidden state carried, the gradient cut between
chunks) and counts the loss only from frame --warmup of a piece (run time uses the hidden state from frame
--warmup of a track). Validation runs whole segments from a zero hidden state, as at run time. The inputs
are clipped to +-clip_z after normalisation (the numpy step clips the same); dt and hit get a floor on their
scale (STD_FLOOR) so a dropped frame or a miss does not read as thousands of sigmas when the recordings had
none. The numpy check runs the float32 numpy step over a long validation segment: max difference of the
residual <= 1e-3 ball diameters (0.04 mm), else exit 1.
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

from src.track.config import TrackConfig            # noqa: E402
from src.track.predictor import FEATURES, STREAM_FEATURES, GRUModel, load_model  # noqa: E402
from train import dataset as DS                    # noqa: E402

# stream inputs: scale floor per feature (default 1e-3). Agent assumption: a frame late by a quarter period
# (4 ms) is 1 sigma of dt, a miss is 2 sigma of hit, even when the training recordings had neither.
STD_FLOOR = {"dt": 0.004, "hit": 0.5}
STREAM_CHECK_MAX_DIFF = 1e-3          # ball diameters, numpy float32 vs torch over a long segment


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


class StreamGRU(nn.Module):
    """GRU over a stream (one step a frame) and the same head as ResidualGRU, for several horizons a frame."""

    def __init__(self, n_in=len(STREAM_FEATURES), hidden=256, head=32, dropout=0.0):
        super().__init__()
        self.gru = nn.GRU(n_in, hidden, batch_first=True)
        self.h1 = nn.Linear(hidden + 1, head)
        self.h2 = nn.Linear(head, 2)
        self.drop = nn.Dropout(dropout)

    def heads(self, hs, hn):
        """hs (B, T, H) hidden states, hn (B, T, K) normalised horizons -> (B, T, K, 2). The same as h1 on
        [hidden, horizon] for each horizon, without copying the hidden state K times."""
        hs = self.drop(hs)
        w, n = self.h1.weight, hs.shape[-1]
        z = (hs @ w[:, :n].T + self.h1.bias).unsqueeze(2) + hn.unsqueeze(-1) * w[:, n]
        return self.h2(torch.tanh(z))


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
    ap.add_argument("--kind", choices=("window", "stream"), default="window")
    ap.add_argument("--logs", nargs="+", required=True)
    ap.add_argument("--val-runs", nargs="*", default=None, help="substrings of the validation run files")
    ap.add_argument("--window", type=int, default=16)
    ap.add_argument("--hidden", type=int, default=32)
    ap.add_argument("--h-min", type=float, default=0.02)
    ap.add_argument("--h-max", type=float, default=0.15)
    ap.add_argument("--per-frame", type=int, default=4)
    ap.add_argument("--epochs", type=int, default=None, help="default 60 (window) / 100 (stream)")
    ap.add_argument("--batch", type=int, default=None, help="samples (window, default 512) / pieces (stream, default 32)")
    ap.add_argument("--lr", type=float, default=None, help="default 2e-3 (window) / 1e-3 (stream)")
    ap.add_argument("--piece", type=int, default=2048, help="stream: frames a piece (from a zero hidden state)")
    ap.add_argument("--chunk", type=int, default=128, help="stream: frames between gradient cuts")
    ap.add_argument("--warmup", type=int, default=60, help="stream: frames before the hidden state is used")
    ap.add_argument("--head", type=int, default=32, help="stream: head width")
    ap.add_argument("--dropout", type=float, default=0.1, help="stream: on the hidden state before the head")
    ap.add_argument("--weight-decay", type=float, default=1e-4, help="stream: AdamW")
    ap.add_argument("--clip-z", type=float, default=TrackConfig.learned_max_z, help="stream: input clip [sigma]")
    ap.add_argument("--check", default=None, metavar="MODEL.npz",
                    help="no training: check an exported stream model on --logs (its validation runs from its meta)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="models/pred.npz")
    ap.add_argument("--device", choices=("auto", "cpu", "cuda"), default="auto",
                    help="auto: cuda if torch can run on the GPU (build has its architecture), else cpu")
    a = ap.parse_args(argv)
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(line_buffering=True)   # every line shows at once, also through `| tee`
    stream = a.kind == "stream"
    a.epochs = a.epochs or (100 if stream else 60)
    a.batch = a.batch or (32 if stream else 512)
    a.lr = a.lr or (1e-3 if stream else 2e-3)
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
    if a.check:
        rc = check_stream(a, paths)
        print("result: OK" if rc == 0 else f"result: FAILED (exit {rc}, see the lines above)")
        return rc
    if stream:
        rc = train_stream(a, paths, dev, dev_name)
        print("result: OK" if rc == 0 else f"result: FAILED (exit {rc}, see the lines above)")
        return rc
    t_build = time.time()
    print(f"reading {len(paths)} logs and replaying the tracker ...")
    data = DS.build(paths, a.window, (a.h_min, a.h_max), a.per_frame, seed=a.seed)
    print(f"samples built in {time.time() - t_build:.0f} s")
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
        el = time.time() - t_start
        print(f"epoch {ep + 1:3d}/{a.epochs}  train {loss.item():.4f}  val {vl:.4f}{' *' if vl == best else '  '}"
              f"  {el:.0f} s, about {el / (ep + 1) * (a.epochs - ep - 1):.0f} s left")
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
    meta = {"kind": "window", "window": a.window, "h_min_s": a.h_min, "h_max_s": a.h_max, "hidden": a.hidden, "features": list(FEATURES),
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
    print("result: OK" if md <= 1e-4 else "result: FAILED (numpy vs torch differ by more than 1e-4)")
    return 0 if md <= 1e-4 else 1


def _segments(runs, idx):
    """(run, start, end) of every track segment (n == 1 starts one) of the runs idx."""
    out = []
    for ri in idx:
        starts = list(np.where(runs[ri]["n"] == 1)[0]) + [len(runs[ri]["n"])]
        out += [(ri, s, e) for s, e in zip(starts[:-1], starts[1:]) if e > s]
    return out


def _pack(runs, pieces, norm, warmup, chunk):
    """Pieces (run, start, end) side by side, padded to a multiple of chunk: X (B, T, F), Hn (B, T, K),
    Y (B, T, K, 2) normalised (0 where missing), M (B, T, K) loss mask."""
    xm, xs, clip, hm, hs, ys = norm
    T = max(e - s for _, s, e in pieces)
    T = -(-T // chunk) * chunk
    K = runs[pieces[0][0]]["H"].shape[1]
    X = np.zeros((len(pieces), T, xm.size), np.float32)
    Hn = np.zeros((len(pieces), T, K), np.float32)
    Y = np.zeros((len(pieces), T, K, 2), np.float32)
    M = np.zeros((len(pieces), T, K), np.float32)
    for b, (ri, s, e) in enumerate(pieces):
        r, n = runs[ri], e - s
        X[b, :n] = np.clip((r["rows"][s:e] - xm) / xs, -clip, clip)
        Hn[b, :n] = (r["H"][s:e] - hm) / hs
        y = r["Y"][s:e] / ys
        ok = ~np.isnan(y).any(-1)
        Y[b, :n] = np.where(ok[..., None], y, 0.0)
        M[b, :n] = ok & (np.arange(n) + 1 >= warmup)[:, None]
    return X, Hn, Y, M


def _stream_loss(model, X, Hn, Y, M, chunk, dev, opt=None):
    """Sum of squared errors and mask count over the chunks (gradient steps when opt is given)."""
    B = X.shape[0]
    h = torch.zeros(1, B, model.gru.hidden_size, device=dev)
    sse, cnt = 0.0, 0.0
    for c in range(0, X.shape[1], chunk):
        x, hn, y, m = (torch.as_tensor(z[:, c:c + chunk], device=dev) for z in (X, Hn, Y, M))
        if m.sum() == 0 and opt is not None:
            with torch.no_grad():
                _, h = model.gru(x, h)
            continue
        out, h = model.gru(x, h)
        e = ((model.heads(out, hn) - y) ** 2).sum(-1) * m
        if opt is not None:
            loss = e.sum() / m.sum().clamp(min=1.0)
            opt.zero_grad(); loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            h = h.detach()
        sse += float(e.sum().detach()); cnt += float(m.sum())
    return sse, cnt


def train_stream(a, paths, dev, dev_name) -> int:
    t_build = time.time()
    print(f"reading {len(paths)} logs and replaying the tracker (about 2 s a log) ...")
    runs = DS.build_streams(paths, (a.h_min, a.h_max), a.per_frame, seed=a.seed)
    print(f"streams built in {time.time() - t_build:.0f} s")
    by_path = {r["path"]: i for i, r in enumerate(runs)}
    tr_files, va_files = split(paths, a.val_runs)
    tr_runs = [by_path[str(paths[i])] for i in tr_files if str(paths[i]) in by_path]
    va_runs = [by_path[str(paths[i])] for i in va_files if str(paths[i]) in by_path]
    if not tr_runs or not va_runs:
        print(f"empty split: {len(tr_runs)} train runs, {len(va_runs)} val runs with rows")
        return 1
    rows = np.concatenate([runs[i]["rows"] for i in tr_runs])
    xm = rows.mean(0).astype(np.float32)
    xs = np.maximum(rows.std(0), [STD_FLOOR.get(f, 1e-3) for f in STREAM_FEATURES]).astype(np.float32)
    Htr = np.concatenate([runs[i]["H"].ravel() for i in tr_runs])
    hm, hs = float(Htr.mean()), float(max(Htr.std(), 1e-3))
    Ytr = np.concatenate([runs[i]["Y"].reshape(-1, 2) for i in tr_runs])
    ys = np.maximum(np.nanstd(Ytr, 0), 1e-4).astype(np.float32)
    clipped = float(np.mean(np.any(np.abs((rows - xm) / xs) > a.clip_z, 1)))
    print(f"stream: {len(tr_runs)} train runs ({len(rows)} frames), {len(va_runs)} val runs; "
          f"train rows beyond +-{a.clip_z} sigma {clipped * 100:.3f} %")
    norm = (xm, xs, a.clip_z, hm, hs, ys)
    tr_seg, va_seg = _segments(runs, tr_runs), _segments(runs, va_runs)
    Xv, Hv, Yv, Mv = _pack(runs, va_seg, norm, a.warmup, a.chunk)
    model = StreamGRU(hidden=a.hidden, head=a.head, dropout=a.dropout).to(dev)
    opt = torch.optim.AdamW(model.parameters(), lr=a.lr, weight_decay=a.weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, a.epochs)
    rng = np.random.default_rng(a.seed)
    best, best_ep, best_state = float("inf"), -1, None
    t_start = time.time()
    for ep in range(a.epochs):
        pieces = []
        for ri, s, e in tr_seg:
            off = int(rng.integers(0, a.piece))
            for p0 in range(s - off, e, a.piece):
                p1 = min(e, p0 + a.piece)
                p0 = max(s, p0)
                if p1 - p0 > a.warmup:
                    pieces.append((ri, p0, p1))
        rng.shuffle(pieces)
        model.train()
        sse = cnt = 0.0
        for i in range(0, len(pieces), a.batch):
            q, w = _stream_loss(model, *_pack(runs, pieces[i:i + a.batch], norm, a.warmup, a.chunk), a.chunk, dev, opt)
            sse += q; cnt += w
        sched.step()
        model.eval()
        with torch.no_grad():
            q, w = _stream_loss(model, Xv, Hv, Yv, Mv, a.chunk, dev)
        vl = q / max(w, 1.0)
        if vl < best:
            best, best_ep, best_state = vl, ep, {k: v.detach().to("cpu").clone() for k, v in model.state_dict().items()}
        el = time.time() - t_start
        print(f"epoch {ep + 1:3d}/{a.epochs}  train {sse / max(cnt, 1.0):.4f}  val {vl:.4f}{' *' if ep == best_ep else '  '}"
              f"  ({len(pieces)} pieces)  {el:.0f} s, about {el / (ep + 1) * (a.epochs - ep - 1):.0f} s left")
    train_s = time.time() - t_start
    print(f"trained {a.epochs} epochs in {train_s:.0f} s on {dev}; best val epoch {best_ep + 1}")
    print("validation RMS of the best epoch on the CPU ...")
    model = model.to("cpu")
    model.load_state_dict(best_state)
    model.eval()
    none_rms, ca_rms, le_rms, n_val = _stream_val_rms(model, runs, va_seg, norm, a.warmup, a.chunk)
    print(f"val RMS [px] at random h in [{a.h_min}, {a.h_max}] s from frame {a.warmup}: "
          f"hold {none_rms:.2f}, CA {ca_rms:.2f}, learned {le_rms:.2f}")
    sd = model.state_dict()
    arrays = {"w_ih": sd["gru.weight_ih_l0"].numpy(), "w_hh": sd["gru.weight_hh_l0"].numpy(),
              "b_ih": sd["gru.bias_ih_l0"].numpy(), "b_hh": sd["gru.bias_hh_l0"].numpy(),
              "h1_w": sd["h1.weight"].numpy(), "h1_b": sd["h1.bias"].numpy(),
              "h2_w": sd["h2.weight"].numpy(), "h2_b": sd["h2.bias"].numpy(),
              "x_mean": xm, "x_std": xs, "h_mean": np.array(hm), "h_std": np.array(hs), "y_std": ys}
    meta = {"kind": "stream", "warmup": a.warmup, "clip_z": a.clip_z, "h_min_s": a.h_min, "h_max_s": a.h_max,
            "hidden": a.hidden, "head": a.head, "features": list(STREAM_FEATURES), "std_floor": STD_FLOOR,
            "piece": a.piece, "chunk": a.chunk, "dropout": a.dropout, "weight_decay": a.weight_decay, "lr": a.lr,
            "batch": a.batch, "per_frame": a.per_frame, "train_runs": [runs[i]["path"] for i in tr_runs],
            "val_runs": [runs[i]["path"] for i in va_runs], "n_train_frames": int(len(rows)),
            "n_val": n_val, "val_rms_px": {"hold": none_rms, "ca": ca_rms, "learned": le_rms},
            "best_epoch": best_ep + 1, "created": time.strftime("%Y-%m-%d %H:%M"), "seed": a.seed, "epochs": a.epochs,
            "torch": torch.__version__, "device": str(dev), "device_name": dev_name, "train_s": round(train_s, 1)}
    outp = Path(a.out)
    outp.parent.mkdir(parents=True, exist_ok=True)
    np.savez(outp, meta=np.array(json.dumps(meta)), **arrays)
    print(f"wrote {outp}")
    return 0 if _stream_numpy_check(model, outp, runs, va_seg, norm, (a.h_min + a.h_max) / 2) else 1


def _stream_val_rms(model, runs, va_seg, norm, warmup, chunk):
    """Validation RMS [px] hold / CA / learned over whole segments from frame `warmup` (no run-time
    fallbacks here: train/evaluate.py has them), and the number of (frame, horizon) samples."""
    _, _, _, _, _, ys = norm
    Xv, Hv, Yv, Mv = _pack(runs, va_seg, norm, warmup, chunk)
    with torch.no_grad():
        out, _ = model.gru(torch.as_tensor(Xv))
        pv = model.heads(out, torch.as_tensor(Hv)).numpy() * ys
    m = Mv > 0
    D = np.zeros(Mv.shape[:2], np.float32)
    Yraw = np.zeros(Yv.shape, np.float32)
    Eh = np.zeros(Yv.shape, np.float32)
    for b, (ri, s, e) in enumerate(va_seg):
        D[b, :e - s] = runs[ri]["D"][s:e]
        Yraw[b, :e - s] = np.nan_to_num(runs[ri]["Y"][s:e])
        Eh[b, :e - s] = np.nan_to_num(runs[ri]["E_hold"][s:e])
    Dk = np.broadcast_to(D[:, :, None, None], Yv.shape)
    rms = lambda e: float(np.sqrt(np.mean(np.sum(e[m] ** 2, -1))))
    return rms(Eh), rms(Yraw * Dk), rms((Yraw - pv) * Dk), int(m.sum())


def _stream_numpy_check(model, path, runs, va_seg, norm, h_check) -> bool:
    """numpy float32 step (the Orin's) == torch over the longest validation segment, up to 3000 frames."""
    xm, xs, clip, hm, hs, ys = norm
    g = load_model(path)
    ri, s, e = va_seg[int(np.argmax([e - s for _, s, e in va_seg]))]
    n = min(e - s, 3000)
    x = torch.as_tensor(np.clip((runs[ri]["rows"][s:s + n] - xm) / xs, -clip, clip)[None])
    with torch.no_grad():
        out, _ = model.gru(x)
        rt = model.heads(out, torch.full((1, n, 1), (h_check - hm) / hs)).numpy()[0, :, 0] * ys
    print(f"numpy float32 check over {n} frames ...")
    h, md = g.zero(), 0.0
    for j in range(n):
        h = g.step(g.normalise(runs[ri]["rows"][s + j]), h)
        md = max(md, float(np.max(np.abs(g.head(h, h_check) - rt[j]))))
    print(f"numpy float32 vs torch max diff {md:.2e} ball diameters over {n} frames of a val segment "
          f"(limit {STREAM_CHECK_MAX_DIFF:g})")
    return md <= STREAM_CHECK_MAX_DIFF


def check_stream(a, paths) -> int:
    """--check: an exported stream model against torch rebuilt from its own arrays, on the same logs as its
    training in the same order (validation runs from its meta), without training. Passes when the validation
    RMS comes out as in the meta (so the file holds the trained weights and the data is the same; 1e-3 px +
    1e-4 relative for another machine's float rounding) and the numpy float32 check passes."""
    with np.load(a.check, allow_pickle=False) as z:
        arr = {k: z[k] for k in z.files if k != "meta"}
        meta = json.loads(str(z["meta"]))
    if meta.get("kind") != "stream":
        print(f"{a.check}: kind {meta.get('kind')!r}, --check is for stream models")
        return 1
    model = StreamGRU(hidden=meta["hidden"], head=meta["head"])
    sd = {"gru.weight_ih_l0": arr["w_ih"], "gru.weight_hh_l0": arr["w_hh"], "gru.bias_ih_l0": arr["b_ih"],
          "gru.bias_hh_l0": arr["b_hh"], "h1.weight": arr["h1_w"], "h1.bias": arr["h1_b"],
          "h2.weight": arr["h2_w"], "h2.bias": arr["h2_b"]}
    model.load_state_dict({k: torch.as_tensor(np.asarray(v, np.float32)) for k, v in sd.items()})
    model.eval()
    norm = (np.asarray(arr["x_mean"], np.float32), np.asarray(arr["x_std"], np.float32), float(meta["clip_z"]),
            float(np.asarray(arr["h_mean"]).reshape(())), float(np.asarray(arr["h_std"]).reshape(())),
            np.asarray(arr["y_std"], np.float32))
    print(f"reading {len(paths)} logs and replaying the tracker (about 2 s a log) ...")
    runs = DS.build_streams(paths, (meta["h_min_s"], meta["h_max_s"]), meta["per_frame"], seed=meta["seed"])
    val_names = {Path(p).name for p in meta["val_runs"]}
    va_runs = [i for i, r in enumerate(runs) if Path(r["path"]).name in val_names]
    if len(va_runs) != len(val_names):
        print(f"found {len(va_runs)} of the {len(val_names)} validation runs of the model in --logs")
        return 1
    va_seg = _segments(runs, va_runs)
    none_rms, ca_rms, le_rms, n_val = _stream_val_rms(model, runs, va_seg, norm, meta["warmup"], meta["chunk"])
    mv = meta["val_rms_px"]
    print(f"val RMS [px] again: hold {none_rms:.2f}, CA {ca_rms:.2f}, learned {le_rms:.2f} (n {n_val}); in the meta: "
          f"hold {mv['hold']:.2f}, CA {mv['ca']:.2f}, learned {mv['learned']:.2f} (n {meta['n_val']})")
    same = n_val == meta["n_val"] and all(abs(x - mv[k]) <= 1e-3 + 1e-4 * abs(mv[k])
                                          for k, x in (("hold", none_rms), ("ca", ca_rms), ("learned", le_rms)))
    if not same:
        print("validation RMS differs from the meta: the logs (or their order) are not the training ones, or the "
              "file's weights are not the trained model's")
    ok = _stream_numpy_check(model, a.check, runs, va_seg, norm, (meta["h_min_s"] + meta["h_max_s"]) / 2)
    return 0 if ok and same else 1


if __name__ == "__main__":
    sys.exit(main())
