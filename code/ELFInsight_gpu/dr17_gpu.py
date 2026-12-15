#!/usr/bin/env python3
"""
ELFInsight autoencoder training in PyTorch, GPU version of dr17_torch.py.

Changes from dr17_torch.py (model, initial weights, data order, loss and learning rates are the same):
  * --device: "cuda" if available, else "cpu". On CUDA the normal PyTorch conv backward is used; on the CPU the
    GEMM backward is kept, so --device cpu gives the same numbers as dr17_torch.py.
  * checkpoints are stored as CPU tensors, so they can be evaluated on a machine without a GPU
  * relative paths in the file lists are resolved from this folder; the data is in data/benign_debian
Dropout uses the GPU random generator, so a GPU run is close to, but not identical to, a CPU run.

The network and training settings follow DeepReflect's autoencoder.py, which the paper uses
(Sec. 5.2, 5.3.6). Only the feature count changes, 18 -> 17 (paper Table 4).

  model     1D U-Net: Conv1D(kernel 24, stride 1, 'same', ReLU) x2 per level, widths
            128-256-512-1024-2048 (factor 2), MaxPool/UpSample x2, skip concatenation,
            Dropout 0.5 after levels 4 and 5, Conv1D(34) -> Conv1D(17, k=1, tanh).
            368.2M parameters; Keras initialisers (he_normal; glorot_uniform for the last layer)
  data      first 18,000 basic blocks of each binary, zero-padded, address column dropped,
            divided by the training-set maximum (dr.py DR.generator)
  training  MSE loss, Adam(lr 1e-4, Keras eps 1e-7), lr / 10 every 2 epochs, batch 10,
            steps/epoch = n_train // 10, the file list is read cyclically without per-epoch
            shuffle (Keras generator), best model by val_mse on the test split each epoch

CPU notes
  * Batch 10 is computed as 5 micro-batches of 2. The gradient is the same as one batch of 10.
  * PyTorch's CPU conv backward is very slow for the wide layers on this machine (~10 GFLOP/s).
    SameConv1d computes the same gradients with GEMMs (~450 GFLOP/s), checked against autograd.

Usage
  python dr17_gpu.py --bench --batch-size 2
  python dr17_gpu.py train --out runs/full
  python dr17_gpu.py train --out runs/sub560 --n-train 560 --n-test 140
  (rerunning the same command resumes from runs/<name>/last.pt)
"""
import argparse
import csv
import math
import os
import queue
import random
import resource
import sys
import threading
import time

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

N_FEAT = 17
HERE = os.path.dirname(os.path.abspath(__file__))
DS = os.path.join(HERE, "data", "benign_debian")
KERAS_TRUNC = 0.87962566103423978      # Keras VarianceScaling truncated-normal stddev correction


class SameConv1d(torch.autograd.Function):
    """conv1d with TF/Keras 'same' padding (extra pad on the right) and a GEMM-based backward."""

    @staticmethod
    def forward(ctx, x, w, b):
        k = w.shape[2]
        pl, pr = (k - 1) // 2, (k - 1) - (k - 1) // 2
        ctx.save_for_backward(x, w)
        ctx.pads = (pl, pr)
        return F.conv1d(F.pad(x, (pl, pr)), w, b)

    @staticmethod
    def backward(ctx, gy):
        x, w = ctx.saved_tensors
        pl, pr = ctx.pads
        B, cin, L = x.shape
        cout, _, k = w.shape
        gy = gy.contiguous()
        gx = F.conv1d(F.pad(gy, (pr, pl)), w.flip(2).transpose(0, 1).contiguous())
        xp = F.pad(x, (pl, pr))
        gw = torch.zeros(cout, cin * k, dtype=w.dtype)
        for i in range(B):                                   # im2col one sample at a time (memory)
            cols = xp[i].unfold(1, k, 1).permute(1, 0, 2).reshape(L, cin * k)
            gw.addmm_(gy[i], cols)
        return gx, gw.view(cout, cin, k), gy.sum((0, 2))


class Conv(nn.Module):
    def __init__(self, cin, cout, k, act=nn.ReLU, init="he_normal"):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(cout, cin, k))
        self.bias = nn.Parameter(torch.zeros(cout))
        if init == "he_normal":
            std = math.sqrt(2.0 / (cin * k)) / KERAS_TRUNC
            nn.init.trunc_normal_(self.weight, std=std, a=-2 * std, b=2 * std)
        else:                                                # Keras default glorot_uniform
            lim = math.sqrt(6.0 / (cin * k + cout * k))
            nn.init.uniform_(self.weight, -lim, lim)
        self.act = act()

    def forward(self, x):
        if self.weight.shape[2] == 1:
            return self.act(F.conv1d(x, self.weight, self.bias))
        if x.is_cuda:
            k = self.weight.shape[2]
            return self.act(F.conv1d(F.pad(x, ((k - 1) // 2, (k - 1) - (k - 1) // 2)), self.weight, self.bias))
        return self.act(SameConv1d.apply(x, self.weight, self.bias))


class DR17(nn.Module):
    def __init__(self, n_feat=N_FEAT, kernel=24, factor=2):
        super().__init__()
        w = [64 * factor * 2 ** i for i in range(5)]           # 128 .. 2048
        self.down = nn.ModuleList()
        cin = n_feat
        for c in w:
            self.down.append(nn.Sequential(Conv(cin, c, kernel), Conv(c, c, kernel)))
            cin = c
        self.drop = nn.Dropout(0.5)
        self.pool = nn.MaxPool1d(2, 2)
        self.up = nn.Upsample(scale_factor=2, mode="nearest")
        self.up_conv, self.merge = nn.ModuleList(), nn.ModuleList()
        for c in reversed(w[:4]):
            self.up_conv.append(Conv(cin, c, kernel))
            self.merge.append(nn.Sequential(Conv(2 * c, c, kernel), Conv(c, c, kernel)))
            cin = c
        self.tail = Conv(cin, n_feat * factor, kernel)
        self.out = Conv(n_feat * factor, n_feat, 1, act=nn.Tanh, init="glorot_uniform")

    def forward(self, x):                      # x: (B, L, F) like Keras
        x = x.transpose(1, 2)
        skips = []
        for i, block in enumerate(self.down):
            x = block(x)
            if i >= 3:
                x = self.drop(x)
            if i < 4:
                skips.append(x)
                x = self.pool(x)
        for up_conv, merge, skip in zip(self.up_conv, self.merge, reversed(skips)):
            x = merge(torch.cat([skip, up_conv(self.up(x))], dim=1))
        return self.out(self.tail(x)).transpose(1, 2)


def peak_rss_gb():
    return resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20


def log(msg, fh=None):
    line = f"{time.strftime('%m-%d %H:%M:%S')} {msg}"
    print(line, flush=True)
    if fh:
        fh.write(line + "\n")
        fh.flush()


# ----------------------------------------------------------------------------- data
GROUPS = {"structural": [0, 1], "instruction": list(range(2, 9)), "api": list(range(9, 17))}


def feature_cols(features):
    """'all' or 'no-<group>' (paper Sec. 6.3 ablation: the group's dimensions are removed)."""
    if features == "all":
        return list(range(N_FEAT))
    drop = GROUPS[features[3:]]
    return [c for c in range(N_FEAT) if c not in drop]


def load_block_matrix(path, max_len, maximum, cols=None):
    """dr.py DR.generator(): first max_len blocks, drop address column, zero-pad, divide by max."""
    cols = list(range(N_FEAT)) if cols is None else cols
    b = np.zeros((max_len, len(cols)), dtype=np.float32)
    a = np.load(path, allow_pickle=False)
    if len(a):
        a = a[:max_len, 1:][:, cols]
        b[:len(a)] = a
    return b / maximum


def fit_max(paths, max_len, cols):
    """Per-feature maximum over the training files actually used (paper Eq. 2; DR divides by max)."""
    mx = np.zeros(len(cols))
    for p in paths:
        a = np.load(p, allow_pickle=False)
        if len(a):
            mx = np.maximum(mx, a[:max_len, 1:][:, cols].max(axis=0))
    return np.where(mx == 0, 1.0, mx).astype(np.float32)


class Prefetch:
    """Background thread that loads the next files while the CPU trains."""

    def __init__(self, paths, max_len, maximum, cols=None, depth=6):
        self.q = queue.Queue(depth)
        self.t = threading.Thread(target=self._run, args=(paths, max_len, maximum, cols), daemon=True)
        self.t.start()

    def _run(self, paths, max_len, maximum, cols):
        for p in paths:
            self.q.put(load_block_matrix(p, max_len, maximum, cols))

    def get(self):
        return self.q.get()


def pick(files, n, seed):
    """Deterministic subset, balanced over architectures (armel/mipsel)."""
    if not n or n >= len(files):
        return list(files)
    by_arch = {}
    for f in files:
        by_arch.setdefault(os.path.basename(os.path.dirname(f)), []).append(f)
    rng = random.Random(seed)
    out = []
    arches = sorted(by_arch)
    for i, a in enumerate(arches):
        k = n // len(arches) + (1 if i < n % len(arches) else 0)
        out += rng.sample(by_arch[a], min(k, len(by_arch[a])))
    return out


# ----------------------------------------------------------------------------- train
def evaluate(model, paths, max_len, maximum, micro, cols=None):
    model.eval()
    tot, n = 0.0, 0
    pf = Prefetch(paths, max_len, maximum, cols)
    with torch.no_grad():
        for i in range(0, len(paths), micro):
            xb = torch.from_numpy(np.stack([pf.get() for _ in paths[i:i + micro]])).to(next(model.parameters()).device)
            tot += F.mse_loss(model(xb), xb, reduction="sum").item()
            n += xb.numel()
    model.train()
    return tot / n


def to_cpu(o):
    if torch.is_tensor(o):
        return o.detach().cpu()
    if isinstance(o, dict):
        return {k: to_cpu(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return type(o)(to_cpu(v) for v in o)
    return o


def read_list(path):
    """File list; relative entries are relative to this script's folder."""
    with open(path) as f:
        return [os.path.join(HERE, l.strip()) for l in f if l.strip()]      # absolute entries stay as they are


def snapshot(model, opt, state, dev):
    ck = {"model": model.state_dict(), "opt": opt.state_dict(), "rng": torch.get_rng_state(), "state": state}
    if dev.type == "cuda":
        ck["cuda_rng"] = torch.cuda.get_rng_state()
    return ck


def save(path, obj):
    torch.save(to_cpu(obj), path + ".tmp")
    os.replace(path + ".tmp", path)


def train(args):
    torch.set_num_threads(args.threads)
    out = os.path.abspath(args.out)
    os.makedirs(out, exist_ok=True)
    logf = open(os.path.join(out, "train.log"), "a")
    if args.train_list:                               # reuse another run's exact subsets
        train_files, test_files = read_list(args.train_list), read_list(args.test_list)
    else:
        files = {}
        for split in ("train", "test"):
            with open(os.path.join(args.dataset, f"{split}.txt")) as f:
                files[split] = [os.path.join(HERE, l.strip()) for l in f if l.strip()]
        train_files = pick(files["train"], args.n_train, args.seed)
        test_files = pick(files["test"], args.n_test, args.seed)
    if args.arch != "all":                            # architecture-specific model (DR-ARM / DR-MIPS)
        train_files = [f for f in train_files if f"{os.sep}{args.arch}{os.sep}" in f]
        test_files = [f for f in test_files if f"{os.sep}{args.arch}{os.sep}" in f]
    if args.feat_dir != "vec17":                      # e.g. native17 = native-assembly features
        sub = lambda f: f.replace(f"{os.sep}vec17{os.sep}", f"{os.sep}{args.feat_dir}{os.sep}")
        train_files, test_files = [sub(f) for f in train_files], [sub(f) for f in test_files]
    random.Random(args.seed).shuffle(train_files)    # one fixed order, read cyclically like dr.py
    cols = feature_cols(args.features)
    with open(os.path.join(out, "train_files.txt"), "w") as f:
        f.write("\n".join(train_files) + "\n")
    with open(os.path.join(out, "test_files.txt"), "w") as f:
        f.write("\n".join(test_files) + "\n")
    if args.normalize == "fit":
        maximum = fit_max(train_files, args.max_bb, cols)
    else:
        maximum = np.load(os.path.join(args.dataset, "normalize_vec17_max.npy")).astype(np.float32)[cols]
    np.save(os.path.join(out, "normalize_max.npy"), maximum)

    dev = torch.device(args.device)
    torch.manual_seed(args.seed)                      # initial weights are drawn on the CPU: same as dr17_torch.py
    model = DR17(n_feat=len(cols), kernel=args.kernel).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=args.lr, eps=1e-7)
    steps = len(train_files) // args.batch_size
    accum = args.batch_size // args.micro
    assert accum * args.micro == args.batch_size, "--batch-size must be a multiple of --micro"
    state = {"epoch": 0, "step": 0, "cursor": 0, "best": float("inf")}
    last = os.path.join(out, "last.pt")
    if os.path.exists(last):
        ck = torch.load(last, weights_only=False, mmap=True, map_location="cpu")   # no second in-memory copy of 4.4 GB
        model.load_state_dict(ck["model"])
        opt.load_state_dict(ck["opt"])
        torch.set_rng_state(ck["rng"])
        if dev.type == "cuda" and "cuda_rng" in ck:
            torch.cuda.set_rng_state(ck["cuda_rng"])
        state = ck["state"]
        log(f"resumed from {last}: {state}", logf)
    log(f"params={sum(p.numel() for p in model.parameters()) / 1e6:.1f}M train={len(train_files)} "
        f"test={len(test_files)} max_bb={args.max_bb} batch={args.batch_size} (micro {args.micro}) "
        f"steps/epoch={steps} epochs={args.epochs} threads={args.threads} "
        f"features={args.features}({len(cols)}) arch={args.arch} feat_dir={args.feat_dir} device={dev}"
        + (f" gpu={torch.cuda.get_device_name(dev)}" if dev.type == "cuda" else ""), logf)

    hist_path = os.path.join(out, "history.csv")
    new_hist = not os.path.exists(hist_path)
    hist = open(hist_path, "a", newline="")
    hw = csv.writer(hist)
    if new_hist:
        hw.writerow(["epoch", "lr", "loss", "val_mse", "epoch_sec", "best"])

    t_start = time.time()
    done_at_start = state["epoch"] * steps + state["step"]
    total_steps = args.epochs * steps
    last_ckpt = time.time()
    while state["epoch"] < args.epochs:
        e = state["epoch"]
        lr = args.lr / 10.0 ** (e // 2)                # DeepReflect LearningRateScheduler
        for g in opt.param_groups:
            g["lr"] = lr
        need = (steps - state["step"]) * args.batch_size
        order = [train_files[(state["cursor"] + i) % len(train_files)] for i in range(need)]
        pf = Prefetch(order, args.max_bb, maximum, cols)
        t_epoch = time.time()
        run_loss = state.get("run_loss", 0.0)
        while state["step"] < steps:
            opt.zero_grad(set_to_none=True)
            step_loss = 0.0
            for _ in range(accum):
                xb = torch.from_numpy(np.stack([pf.get() for _ in range(args.micro)])).to(dev)
                loss = F.mse_loss(model(xb), xb) / accum
                loss.backward()
                step_loss += loss.item()
            opt.step()
            state["step"] += 1
            state["cursor"] = (state["cursor"] + args.batch_size) % len(train_files)
            run_loss += step_loss
            state["run_loss"] = run_loss
            done = e * steps + state["step"]
            if state["step"] % args.log_every == 0 or state["step"] == steps:
                rate = (time.time() - t_start) / max(1, done - done_at_start)
                eta = rate * (total_steps - done) + (args.epochs - e) * len(test_files) * rate / args.batch_size / 3
                log(f"epoch {e + 1}/{args.epochs} step {state['step']}/{steps} lr={lr:.0e} "
                    f"loss={run_loss / state['step']:.4e} {rate:.1f}s/step eta~{eta / 3600:.1f}h "
                    f"rss={peak_rss_gb():.1f}GB", logf)
            if time.time() - last_ckpt > args.ckpt_min * 60 and state["step"] < steps:
                save(last, snapshot(model, opt, state, dev))
                last_ckpt = time.time()
        val = evaluate(model, test_files, args.max_bb, maximum, args.micro, cols)
        better = val < state["best"]
        if better:
            state["best"] = val
            save(os.path.join(out, "dr17_best.pt"), {"model": model.state_dict(), "epoch": e + 1, "val_mse": val,
                                                      "args": vars(args), "cols": cols, "feat_dir": args.feat_dir,
                                                      "maximum": maximum.tolist()})
        sec = time.time() - t_epoch
        hw.writerow([e + 1, lr, run_loss / steps, val, round(sec), int(better)])
        hist.flush()
        log(f"EPOCH {e + 1} done loss={run_loss / steps:.4e} val_mse={val:.4e} "
            f"{'(best, saved)' if better else ''} {sec / 3600:.2f}h", logf)
        state.update(epoch=e + 1, step=0, run_loss=0.0)
        save(last, snapshot(model, opt, state, dev))
        last_ckpt = time.time()
    log(f"DONE best val_mse={state['best']:.4e} total {(time.time() - t_start) / 3600:.1f}h", logf)


def bench(args):
    dev = torch.device(args.device)
    torch.manual_seed(0)
    torch.set_num_threads(args.threads)
    model = DR17(kernel=args.kernel).to(dev)
    opt = torch.optim.Adam(model.parameters(), lr=1e-4, eps=1e-7)
    n = sum(p.numel() for p in model.parameters())
    print(f"params={n / 1e6:.1f}M input=({args.max_bb}, {N_FEAT}) batch={args.batch_size} threads={args.threads}", flush=True)
    x = torch.rand(args.batch_size, args.max_bb, N_FEAT, device=dev) * 0.01
    times = []
    for i in range(args.bench_steps):
        t = time.time()
        opt.zero_grad(set_to_none=True)
        loss = F.mse_loss(model(x), x)
        loss.backward()
        opt.step()
        if dev.type == "cuda":
            torch.cuda.synchronize()
            print(f"  peak GPU memory {torch.cuda.max_memory_allocated() / 2**30:.2f} GB", flush=True)
        times.append(time.time() - t)
        print(f"  step {i + 1}: {times[-1]:.1f}s loss={loss.item():.3e} peak RSS {peak_rss_gb():.2f} GB", flush=True)
    steady = times[1:] or times
    per_sample = sum(steady) / len(steady) / args.batch_size
    print(f"RESULT torch batch={args.batch_size} threads={args.threads} sec/sample={per_sample:.1f} "
          f"peakRSS={peak_rss_gb():.2f}GB epoch(1601)~{per_sample * 1601 / 3600:.1f}h", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", nargs="?", default="bench", choices=["bench", "train"])
    ap.add_argument("--bench", action="store_true", help="same as cmd=bench")
    ap.add_argument("--dataset", default=DS)
    ap.add_argument("--out", default=os.path.join(HERE, "runs", "dr17"))
    ap.add_argument("--kernel", type=int, default=24)
    ap.add_argument("--batch-size", type=int, default=10)
    ap.add_argument("--micro", type=int, default=2, help="samples per forward/backward (memory)")
    ap.add_argument("--epochs", type=int, default=10)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--max-bb", type=int, default=18000)
    ap.add_argument("--n-train", type=int, default=0, help="use a balanced subset of the training split")
    ap.add_argument("--n-test", type=int, default=0, help="use a balanced subset of the test split")
    ap.add_argument("--train-list", help="explicit training file list (e.g. runs/sub480_e10/train_files.txt)")
    ap.add_argument("--test-list", help="explicit test file list")
    ap.add_argument("--features", default="all", choices=["all", "no-structural", "no-instruction", "no-api"],
                    help="ablation: drop one feature group (paper Sec. 6.3)")
    ap.add_argument("--arch", default="all", choices=["all", "armel", "mipsel"], help="architecture-specific model")
    ap.add_argument("--feat-dir", default="vec17", help="feature folder: vec17 (VEX-IR) or native17 (native assembly)")
    ap.add_argument("--normalize", default="dataset", choices=["dataset", "fit"],
                    help="dataset = normalize_vec17_max.npy of the training split; fit = max over the files used")
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu", help="cuda, cuda:1, cpu")
    ap.add_argument("--threads", type=int, default=12)
    ap.add_argument("--log-every", type=int, default=5)
    ap.add_argument("--ckpt-min", type=float, default=60, help="mid-epoch checkpoint interval (minutes)")
    ap.add_argument("--bench-steps", type=int, default=3)
    args = ap.parse_args()
    if args.max_bb % 16:
        sys.exit("--max-bb must be divisible by 16 (four 2x poolings)")
    if args.bench or args.cmd == "bench":
        if args.batch_size == 10 and "--batch-size" not in sys.argv:
            args.batch_size = 2
        bench(args)
    else:
        train(args)


if __name__ == "__main__":
    main()
