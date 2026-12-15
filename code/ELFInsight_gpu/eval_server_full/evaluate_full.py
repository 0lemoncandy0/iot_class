#!/usr/bin/env python3
"""Evaluate trained models on sample features extracted in the offline VM (no sample file is read here). CPU only.
Same steps as evaluate_sample.py: first 18,000 blocks, divide by the checkpoint's maximum, block MSE, function mean.

Block order (angr does not always return the same order; decided BEFORE any new model was scored):
  laptop  PRIMARY: the order of the laptop evaluation output/evals/<sample>/sub480_e10/block_mse.csv, for every model
  vm      sensitivity check: the order returned by the VM
Output: eval_server_full/<order>/<sample>/<run>.json, <run>_function_scores.csv and eval_server_full/summary.csv
"""
import csv, glob, importlib.util, io, json, os, sys, tarfile, time
import numpy as np
import torch

ROOT = "/data/lemon/ELFInsight_gpu"
OUT, LAP = f"{ROOT}/eval_server_full", f"{ROOT}/results/output/evals"
TAR = "/data/lemon/vm/jobs/samples1/out.tar"
MAX_BB = 18000
spec = importlib.util.spec_from_file_location("dr17_torch", f"{ROOT}/code/dr17_torch.py")
dr = importlib.util.module_from_spec(spec); spec.loader.exec_module(dr)


def read_labels(path):
    keys = set()
    for line in open(path):
        tok = line.split("#")[0].strip()
        if tok:
            keys.add(tok.split()[0].removeprefix("mal-").lower())
    return keys


def roc(score, y):
    """AUC, and the threshold / counts at the first ROC point with TPR >= 0.8 (as sklearn.roc_curve, drop_intermediate=True)."""
    s, y = np.asarray(score, float), np.asarray(y, int)
    o = np.argsort(-s, kind="stable"); s, y = s[o], y[o]
    last = np.r_[np.where(np.diff(s))[0], len(s) - 1]
    tps, fps = np.cumsum(y)[last], (1 + last) - np.cumsum(y)[last]
    thr = s[last]
    if len(tps) > 2:
        keep = np.where(np.r_[True, np.logical_or(np.diff(fps, 2), np.diff(tps, 2)), True])[0]
        tps, fps, thr = tps[keep], fps[keep], thr[keep]
    tps, fps, thr = np.r_[0, tps], np.r_[0, fps], np.r_[np.inf, thr]
    tpr, fpr = tps / tps[-1], fps / fps[-1]
    auc = float(np.sum(np.diff(fpr) * (tpr[1:] + tpr[:-1]) / 2))
    t = thr[np.where(tpr >= 0.8)[0][0]]
    pred = np.asarray(score) >= t
    yy = np.asarray(y); ss = s >= t
    tp, fp = int((ss & (yy == 1)).sum()), int((ss & (yy == 0)).sum())
    fn, tn = int((~ss & (yy == 1)).sum()), int((~ss & (yy == 0)).sum())
    return {"auc": auc, "threshold": float(t), "tp": tp, "fp": fp, "fn": fn, "tn": tn}


def check_laptop():
    bad = n = 0
    for p in sorted(glob.glob(f"{LAP}/*/*/result.json")):
        r = json.load(open(p)); rows = list(csv.DictReader(open(os.path.dirname(p) + "/function_scores.csv")))
        m = roc([float(x["score"]) for x in rows], [int(x["label"]) for x in rows]); n += 1
        if abs(m["auc"] - r["auc"]) > 1e-9 or any(m[k] != r[k] for k in ("tp", "fp", "fn", "tn")):
            bad += 1; print("MISMATCH", p, m, {k: r[k] for k in ("auc", "tp", "fp", "fn", "tn")})
    print(f"metric check on saved laptop results: {n - bad}/{n} match (AUC and TP/FP/FN/TN)", flush=True)
    return bad == 0 and n > 0


def main():
    torch.set_num_threads(24)
    if not check_laptop():
        sys.exit("metric check failed; nothing was scored")
    with tarfile.open(TAR) as t:
        files = {m.name.removeprefix("./"): t.extractfile(m).read() for m in t if m.isfile() and m.size < 100_000_000}
    samples = {}
    for n in sorted({k.split("/")[1] for k in files if k.startswith("features/")}):
        vec = np.load(io.BytesIO(files[f"features/{n}/vec17.npy"]), allow_pickle=False)
        nat = np.load(io.BytesIO(files[f"features/{n}/native17.npy"]), allow_pickle=False)
        assert np.array_equal(vec[:, 0], nat[:, 0]) and len(vec) <= MAX_BB
        row = {int(a): i for i, a in enumerate(vec[:, 0])}
        lap = [int(x["block_addr"], 16) for x in csv.DictReader(open(f"{LAP}/{n}/sub480_e10/block_mse.csv"))]
        assert len(row) == len(vec) and set(lap) == set(row) and len(lap) == len(row)
        samples[n] = {"vec17": vec, "native17": nat, "funcs": json.loads(files[f"features/{n}/functions.json"]),
                      "labels": read_labels(f"{ROOT}/results/samples/{n}/labels.txt"),
                      "order": {"laptop": np.array([row[a] for a in lap]), "vm": np.arange(len(vec))}}
    runs = sorted(os.path.basename(d) for d in glob.glob(f"{ROOT}/runs_gpu/full_*_e10")
                  if os.path.exists(f"{d}/dr17_best.pt") and "DONE best" in open(f"{d}/train.log").read())
    print(len(samples), "samples,", len(runs), "models + untrained:", runs, flush=True)
    summary, t0 = [], time.time()
    for run in ["untrained"] + runs:
        ck = {} if run == "untrained" else torch.load(f"{ROOT}/runs_gpu/{run}/dr17_best.pt", map_location="cpu", weights_only=False, mmap=True)
        cols = ck.get("cols", list(range(dr.N_FEAT)))
        torch.manual_seed(2026)
        model = dr.DR17(n_feat=len(cols))
        if ck:
            model.load_state_dict(ck["model"])
        model.eval()
        mx = np.asarray(ck["maximum"], np.float32) if "maximum" in ck else np.load(f"{ROOT}/data/benign_debian/normalize_vec17_max.npy").astype(np.float32)[cols]
        feat = ck.get("feat_dir", "vec17")
        for order in ("laptop", "vm"):
            for n, s in samples.items():
                f = s[feat][s["order"][order]]
                x = np.zeros((MAX_BB, len(cols)), np.float32); x[:len(f)] = f[:, 1:][:, cols]; x /= mx
                with torch.no_grad():
                    y = model(torch.from_numpy(x[None]))[0].numpy()
                mse = dict(zip(f[:, 0].astype(np.int64).tolist(), ((x - y) ** 2).mean(axis=1)[:len(f)].tolist()))
                rows = []
                for fa, name, blocks in s["funcs"]:
                    v = [mse[b] for b in blocks if b in mse]
                    if v:
                        rows.append((fa, name, len(v), float(np.mean(v)), int(name.lower() in s["labels"] or hex(fa) in s["labels"])))
                rows.sort(key=lambda r: -r[3])
                m = roc([r[3] for r in rows], [r[4] for r in rows])
                d = f"{OUT}/{order}/{n}"; os.makedirs(d, exist_ok=True)
                with open(f"{d}/{run}_function_scores.csv", "w", newline="") as fh:
                    w = csv.writer(fh); w.writerow(["rank", "addr", "name", "blocks", "score", "label"])
                    w.writerows([i, hex(r[0]), *r[1:]] for i, r in enumerate(rows, 1))
                res = {"order": order, "sample": n, "run": run, "feat_dir": feat, "n_features": len(cols), "blocks": len(f),
                       "functions": len(rows), "malicious": sum(r[4] for r in rows), **m}
                json.dump(res, open(f"{d}/{run}.json", "w"), indent=1); summary.append(res)
        print(f"{run:24s} done  {time.time() - t0:.0f}s", flush=True)
        del model, ck
    with open(f"{OUT}/summary.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(summary[0])); w.writeheader(); w.writerows(summary)
    print("ALL DONE", len(summary), "evaluations")


if __name__ == "__main__":
    main()
