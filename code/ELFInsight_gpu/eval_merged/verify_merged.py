#!/usr/bin/env python3
"""Independent check of eval_merged/summary.csv. It does not import the evaluation code.
Function membership is rebuilt with a plain linear search over the raw symbol files, and AUC / P / R / F1 are recalculated from pairs and counts."""
import csv, io, json, math, os, tarfile
import numpy as np
ROOT, MB = "/data/lemon/ELFInsight_gpu", "/data/lemon/malware_bazaar"
E = f"{ROOT}/eval_merged"


def rd(p):
    with tarfile.open(p) as t:
        return {m.name.removeprefix("./"): t.extractfile(m).read() for m in t if m.isfile() and m.size < 100_000_000}


S1, NW = rd("/data/lemon/vm/jobs/samples1/out.tar"), rd("/data/lemon/vm/jobs/newsamples1/out.tar")
GS = {e["sha256"]: e["functions"] for e in json.loads(rd("/data/lemon/vm/jobs/symcheck_gafgyt/out.tar")["features/symcheck.json"])}
NS = {e["sha256"][:6]: e["functions"] for e in json.load(open(f"{MB}/rule3_pass.json"))}
rows = list(csv.DictReader(open(f"{E}/summary.csv")))
by = {}
for r in rows: by.setdefault((r["unit"], r["order"], r["sample"]), []).append(r)
print("rows", len(rows), "runs", len({r["run"] for r in rows}))

# 1. function membership, rebuilt from the raw files
memb = {}
for F, group in ((S1, "old"), (NW, "new")):
    for n in sorted({k.split("/")[1] for k in F if k.startswith("features/") and k.count("/") == 2}):
        if n == "bofishy": continue
        addr = [int(a) for a in np.load(io.BytesIO(F[f"features/{n}/vec17.npy"]), allow_pickle=False)[:, 0]]
        fn = json.loads(F[f"features/{n}/functions.json"]); known = {b for _, _, bl in fn for b in bl}
        starts = {}
        for s, (a, z) in (GS[n] if group == "old" else NS[n.split("_")[-1]]).items():
            starts[a & ~1] = max(z, starts.get(a & ~1, 0))
        m = {}
        for b in addr:
            if b not in known: continue
            x = b & ~1; c = [a for a, z in starts.items() if a <= x < a + z]
            if c: m.setdefault(hex(max(c)), set()).add(b)
        memb[n] = (m, addr)
bad = 0
for n, (m, addr) in memb.items():
    o = "laptop" if n in GS else "vm"
    f = list(csv.DictReader(open(f"{E}/results/merged/{o}/{n}/untrained_function_scores.csv")))
    got = {r["addr"]: int(r["blocks"]) for r in f if not r["name"].endswith("(outside symbols)")}
    if got != {a: len(b) for a, b in m.items()}: bad += 1; print("UNIT MISMATCH", n)
print("function units rebuilt with a plain search, mismatching samples:", bad, "of", len(memb))

# 2. function scores from the block errors, 3. metrics
bad_s = bad_m = n_s = 0
for (unit, o, n), rr in by.items():
    for r in rr:
        f = list(csv.DictReader(open(f"{E}/results/{unit}/{o}/{n}/{r['run']}_function_scores.csv")))
        sc = np.array([float(x["score"]) for x in f]); y = np.array([int(x["label"]) for x in f])
        if unit == "merged" and n in memb:
            m, addr = memb[n]; e = dict(zip(addr, np.load(f"{E}/block_mse/{r['run']}.npz")[f"{n}|{o}"].astype(float)))
            for x in f:
                if x["addr"] in m and not x["name"].endswith("(outside symbols)"):
                    n_s += 1
                    v = math.fsum(e[b] for b in m[x["addr"]]) / len(m[x["addr"]])
                    if abs(v - float(x["score"])) > 1e-9 * max(abs(v), 1e-12): bad_s += 1
        pos, neg = sc[y == 1], sc[y == 0]
        auc = ((pos[:, None] > neg).sum() + 0.5 * (pos[:, None] == neg).sum()) / (len(pos) * len(neg))
        ok = abs(auc - float(r["auc"])) < 1e-12 and len(f) == int(r["functions"]) and y.sum() == int(r["malicious"]) and np.isfinite(sc).all()
        for t in (70, 80, 90):
            p = sc >= float(r[f"threshold_{t}"]); tp, fp = int((p & (y == 1)).sum()), int((p & (y == 0)).sum())
            P, N = int(y.sum()), int((y == 0).sum()); pr, rc = tp / (tp + fp), tp / P
            ok &= (tp, fp) == (int(r[f"tp_{t}"]), int(r[f"fp_{t}"])) and rc >= t / 100 and abs(rc - float(r[f"recall_{t}"])) < 1e-12 and abs(pr - float(r[f"precision_{t}"])) < 1e-12 \
                and abs(fp / N - float(r[f"fpr_{t}"])) < 1e-12 and abs(2 * pr * rc / (pr + rc) - float(r[f"f1_{t}"])) < 1e-12
        bad_m += not ok
print(f"function scores recalculated from block errors: {n_s - bad_s}/{n_s} match")
print(f"AUC, counts and P/R/F1 at 70/80/90%: {len(rows) - bad_m}/{len(rows)} evaluations match")
try:
    from sklearn.metrics import roc_auc_score, roc_curve
    k = d = 0
    for (unit, o, n), rr in by.items():
        for r in rr:
            f = list(csv.DictReader(open(f"{E}/results/{unit}/{o}/{n}/{r['run']}_function_scores.csv")))
            s, y = [float(x["score"]) for x in f], [int(x["label"]) for x in f]; fpr, tpr, th = roc_curve(y, s); k += 1
            i = [int(np.where(tpr >= t / 100)[0][0]) for t in (70, 80, 90)]
            d += not (abs(roc_auc_score(y, s) - float(r["auc"])) < 1e-9 and all(abs(th[j] - float(r[f"threshold_{t}"])) < 1e-12 and abs(fpr[j] - float(r[f"fpr_{t}"])) < 1e-9 for j, t in zip(i, (70, 80, 90))))
    print(f"sklearn AUC, thresholds and FPR: {k - d}/{k} match")
except ImportError:
    print("sklearn is not installed here; that extra check was skipped")
