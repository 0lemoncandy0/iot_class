#!/usr/bin/env python3
"""Final-label metrics for the 1,600-file runs, seeds 2026-2028 (CPU only; reads features, never a sample file).

Uses the same locked units.json and the same steps as evaluate_merged.py (block errors -> function mean -> AUC and
operating points at TPR 70/80/90 %). Writes only NEW files:
  eval_merged/block_mse_full/<run>.npz      block errors for runs that do not have one yet (seeds 2027, 2028)
  eval_merged/full_seeds_summary.csv        one row per run x sample
The existing eval_merged/summary.csv and block_mse/ are read but never written.

usage: score_full_seeds.py score            compute missing block_mse_full/*.npz
       score_full_seeds.py report           write full_seeds_summary.csv (uses block_mse/ for 2026, block_mse_full/ for 2027-28)
"""
import csv, glob, hashlib, importlib.util, io, json, os, sys, tarfile, time
import numpy as np
import torch

ROOT = "/data/lemon/ELFInsight_gpu"
E = f"{ROOT}/eval_merged"
LAP = f"{ROOT}/results/output/evals"
MAX_BB = 18000
NEW_DIR = f"{E}/block_mse_full"
TARGETS = (0.7, 0.8, 0.9)
FAMILIES = ["main", "dr_arm", "dr_mips", "no-structural", "no-instruction", "no-api"]

assert hashlib.sha256(open(f"{E}/units.json", "rb").read()).hexdigest() in \
    open("/data/lemon/malware_bazaar/SELECTION_RULES_amendment4_final.md").read(), "units.json is not the locked file"
U = json.load(open(f"{E}/units.json"))


def load_samples():
    """Features of all 12 samples, with the same two block orders evaluate_merged uses."""
    S = {}
    for p, old in (("samples1", True), ("newsamples1", False)):
        with tarfile.open(f"/data/lemon/vm/jobs/{p}/out.tar") as t:
            F = {m.name.removeprefix("./"): t.extractfile(m).read() for m in t if m.isfile() and m.size < 100_000_000}
        for n in sorted({k.split("/")[1] for k in F if k.startswith("features/") and k.count("/") == 2}):
            v, a = (np.load(io.BytesIO(F[f"features/{n}/{f}.npy"]), allow_pickle=False) for f in ("vec17", "native17"))
            assert np.array_equal(v[:, 0], a[:, 0]) and len(v) <= MAX_BB
            order = {"vm": np.arange(len(v))}
            if old:
                row = {int(x): i for i, x in enumerate(v[:, 0])}
                lap = [int(x["block_addr"], 16) for x in csv.DictReader(open(f"{LAP}/{n}/sub480_e10/block_mse.csv"))]
                assert len(row) == len(v) and set(lap) == set(row) and len(lap) == len(row)
                order["laptop"] = np.array([row[x] for x in lap])
            S[n] = {"vec17": v, "native17": a, "order": order}
    return S


def score_runs(runs):
    spec = importlib.util.spec_from_file_location("dr17_torch", f"{ROOT}/code/dr17_torch.py")
    dr = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(dr)
    S = load_samples()
    os.makedirs(NEW_DIR, exist_ok=True)
    torch.set_num_threads(24)
    t0 = time.time()
    for run in runs:
        dst = f"{NEW_DIR}/{run}.npz"
        if os.path.exists(dst):
            print(run, "already done", flush=True)
            continue
        assert "DONE best" in open(f"{ROOT}/runs_gpu/{run}/train.log").read(), run
        ck = torch.load(f"{ROOT}/runs_gpu/{run}/dr17_best.pt", map_location="cpu", weights_only=False, mmap=True)
        cols = ck.get("cols", list(range(dr.N_FEAT)))
        model = dr.DR17(n_feat=len(cols))
        model.load_state_dict(ck["model"])
        model.eval()
        mx = np.asarray(ck["maximum"], np.float32)
        assert mx.shape == (len(cols),)
        feat = ck.get("feat_dir", "vec17")
        res = {}
        for n, s in S.items():
            for o, idx in s["order"].items():
                f = s[feat][idx]
                x = np.zeros((MAX_BB, len(cols)), np.float32)
                x[:len(f)] = f[:, 1:][:, cols]
                x /= mx
                with torch.no_grad():
                    y = model(torch.from_numpy(x[None]))[0].numpy()
                e = ((x - y) ** 2).mean(axis=1)[:len(f)]
                back = np.empty_like(e)
                back[idx] = e
                assert np.isfinite(back).all()
                res[f"{n}|{o}"] = back
        np.savez(dst + ".tmp.npz", **res)
        os.replace(dst + ".tmp.npz", dst)
        print(f"{run:30s} {len(res)} arrays  {time.time() - t0:.0f}s", flush=True)
        del model, ck


def roc_auc_score(y, s):
    """Mann-Whitney AUC with average ranks for ties (same value as sklearn.metrics.roc_auc_score)."""
    y, s = np.asarray(y, int), np.asarray(s, float)
    o = np.argsort(s, kind="mergesort")
    ss = s[o]
    ranks = np.empty(len(s))
    i = 0
    while i < len(s):
        j = i
        while j + 1 < len(s) and ss[j + 1] == ss[i]:
            j += 1
        ranks[o[i:j + 1]] = (i + j) / 2 + 1
        i = j + 1
    pos = int(y.sum())
    neg = len(y) - pos
    return float((ranks[y == 1].sum() - pos * (pos + 1) / 2) / (pos * neg))


def operating(score, y, target):
    """First ROC point with TPR >= target (same as evaluate_merged.operating)."""
    s, y = np.asarray(score, float), np.asarray(y, int)
    o = np.argsort(-s, kind="stable")
    s, y = s[o], y[o]
    last = np.r_[np.where(np.diff(s))[0], len(s) - 1]
    tp, fp, th = np.cumsum(y)[last], (1 + last) - np.cumsum(y)[last], s[last]
    P, N = int(tp[-1]), int(fp[-1])
    if len(tp) > 2:
        k = np.where(np.r_[True, np.logical_or(np.diff(fp, 2), np.diff(tp, 2)), True])[0]
        tp, fp, th = tp[k], fp[k], th[k]
    i = int(np.where(tp / P >= target)[0][0])
    t, f = int(tp[i]), int(fp[i])
    p, r = t / (t + f), t / P
    return dict(threshold=float(th[i]), tp=t, fp=f, fn=P - t, tn=N - f, tpr=r, fpr=f / N, precision=p, recall=r,
                f1=2 * p * r / (p + r))


def metrics(z, sample, order, addr):
    m = dict(zip(addr[sample], z[f"{sample}|{order}"].tolist()))
    rows = [(float(np.mean([m[b] for b in u["blocks"]])), int(u["label"])) for u in U[sample]["merged"]]
    y = [r[1] for r in rows]
    out = {"auc": roc_auc_score(y, [r[0] for r in rows]), "functions": len(rows), "malicious": sum(y)}
    for t in TARGETS:
        for k, v in operating([r[0] for r in rows], y, t).items():
            out[f"{k}_{int(t * 100)}"] = v
    return out


def addresses():
    out = {}
    for p in ("samples1", "newsamples1"):
        with tarfile.open(f"/data/lemon/vm/jobs/{p}/out.tar") as t:
            for m in t:
                k = m.name.removeprefix("./")
                if m.isfile() and k.startswith("features/") and k.endswith("/vec17.npy"):
                    out[k.split("/")[1]] = [int(a) for a in np.load(io.BytesIO(t.extractfile(m).read()),
                                                                    allow_pickle=False)[:, 0]]
    return out


def report():
    ADDR = addresses()
    runs = [f"full_{f}_s{s}_e10" for f in FAMILIES for s in (2026, 2027, 2028)] + \
           ["untrained"]
    fields = ["run", "family", "seed", "sample", "order", "functions", "malicious", "auc",
              "tpr_70", "fpr_70", "precision_70", "f1_70", "tpr_80", "fpr_80", "precision_80", "f1_80",
              "tpr_90", "fpr_90", "precision_90", "f1_90"]
    out = open(f"{E}/full_seeds_summary.csv", "w", newline="")
    w = csv.DictWriter(out, fieldnames=fields)
    w.writeheader()
    for run in runs:
        for path in (f"{E}/block_mse/{run}.npz", f"{NEW_DIR}/{run}.npz"):
            if os.path.exists(path):
                z = np.load(path)
                break
        else:
            print("missing block errors for", run, flush=True)
            continue
        fam = run.replace("full_", "").rsplit("_s", 1)[0] if run.startswith("full_") else "untrained"
        seed = run.rsplit("_s", 1)[1].split("_")[0] if run.startswith("full_") else "-"
        for key in sorted(z.files):
            sample, order = key.split("|")
            if sample not in U:
                continue
            mt = metrics(z, sample, order, ADDR)
            w.writerow({"run": run, "family": fam, "seed": seed, "sample": sample, "order": order,
                        "functions": mt["functions"], "malicious": mt["malicious"], "auc": f"{mt['auc']:.6f}",
                        **{f"{k}_{t}": mt[f"{k}_{t}"] for t in (70, 80, 90)
                           for k in ("tpr", "fpr", "precision", "f1")}})
        print("done", run, flush=True)
    out.close()


if __name__ == "__main__":
    if sys.argv[1:] == ["score"]:
        score_runs(sorted(f"full_{f}_s{s}_e10" for f in FAMILIES for s in (2027, 2028)))
    elif sys.argv[1:] == ["report"]:
        report()
    else:
        sys.exit(__doc__)
