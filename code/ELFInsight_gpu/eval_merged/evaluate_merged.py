#!/usr/bin/env python3
"""Step 2: function scores and the paper's metrics, from block_mse/*.npz and the locked units.json. Never overwrites older evaluation folders.
Units: angr (old unit, 7 old samples, only to reproduce the saved results), merged (all 12 samples), merged_nocheck (5 new samples).
  evaluate_merged.py check   reproduce the saved old-unit results (480, 1,600 and FirmAE evaluations); nothing else is computed
  evaluate_merged.py run     run the check again, then write results/ and summary.csv"""
import csv, glob, hashlib, importlib.util, json, os, sys
import numpy as np

ROOT = "/data/lemon/ELFInsight_gpu"
E = f"{ROOT}/eval_merged"
spec = importlib.util.spec_from_file_location("ev", f"{ROOT}/eval_server_fw/evaluate_fw.py")
ev = importlib.util.module_from_spec(spec); spec.loader.exec_module(ev)
assert hashlib.sha256(open(f"{E}/units.json", "rb").read()).hexdigest() in open("/data/lemon/malware_bazaar/SELECTION_RULES_amendment4_final.md").read(), "units.json is not the locked file"
U = json.load(open(f"{E}/units.json"))
OLD7 = [n for n in U if U[n]["group"] == "old7"]; NEW5 = [n for n in U if U[n]["group"] == "new5"]
assert len(OLD7) == 7 and len(NEW5) == 5


def addresses():
    import io, tarfile
    out = {}
    for p in ("samples1", "newsamples1"):
        with tarfile.open(f"/data/lemon/vm/jobs/{p}/out.tar") as t:
            for m in t:
                k = m.name.removeprefix("./")
                if m.isfile() and k.startswith("features/") and k.endswith("/vec17.npy"):
                    out[k.split("/")[1]] = [int(a) for a in np.load(io.BytesIO(t.extractfile(m).read()), allow_pickle=False)[:, 0]]
    return out


ADDR = addresses()
RUNS = sorted(os.path.basename(p)[:-4] for p in glob.glob(f"{E}/block_mse/*.npz") if not p.endswith(".tmp.npz"))
assert len(RUNS) == 26, len(RUNS)


def operating(score, y, target):
    """First ROC point with TPR >= target, as ev.roc (sklearn.roc_curve with drop_intermediate=True)."""
    s, y = np.asarray(score, float), np.asarray(y, int)
    o = np.argsort(-s, kind="stable"); s, y = s[o], y[o]
    last = np.r_[np.where(np.diff(s))[0], len(s) - 1]
    tp, fp, th = np.cumsum(y)[last], (1 + last) - np.cumsum(y)[last], s[last]
    P, N = int(tp[-1]), int(fp[-1])
    if len(tp) > 2:
        k = np.where(np.r_[True, np.logical_or(np.diff(fp, 2), np.diff(tp, 2)), True])[0]
        tp, fp, th = tp[k], fp[k], th[k]
    i = int(np.where(tp / P >= target)[0][0]); t, f = int(tp[i]), int(fp[i])
    p, r = t / (t + f), t / P
    return dict(threshold=float(th[i]), tp=t, fp=f, fn=P - t, tn=N - f, tpr=r, fpr=f / N, precision=p, recall=r, f1=2 * p * r / (p + r))


def score(z, sample, order, unit, drop_check=False):
    m = dict(zip(ADDR[sample], z[f"{sample}|{order}"].tolist()))
    rows = [(u["addr"], u["name"], len(u["blocks"]), float(np.mean([m[b] for b in u["blocks"]])), u["label"], u["conf"])
            for u in U[sample][unit] if not (drop_check and u["conf"] == "check")]
    rows.sort(key=lambda r: -r[3])
    return rows


def check():
    saved = {d: {(r["order"], r["sample"], r["run"]): r for r in csv.DictReader(open(f"{ROOT}/{d}/summary.csv"))} for d in ("eval_server", "eval_server_full", "eval_server_fw")}
    total = bad = 0; worst = 0.0; seen = set()
    for run in RUNS:
        z = np.load(f"{E}/block_mse/{run}.npz")
        for d, t in saved.items():
            for (o, s, r), v in t.items():
                if r != run: continue
                rows = score(z, s, o, "angr"); y = [x[4] for x in rows]
                m = ev.roc([x[3] for x in rows], y); total += 1; seen.add((d, run))
                f = list(csv.DictReader(open(f"{ROOT}/{d}/{o}/{s}/{r}_function_scores.csv")))
                a, b = {int(x["addr"], 16): float(x["score"]) for x in f}, {x[0]: x[3] for x in rows}
                rel = max(abs(a[k] - b[k]) / max(abs(a[k]), 1e-12) for k in a) if a.keys() == b.keys() else 9
                worst = max(worst, rel)
                ok = abs(m["auc"] - float(v["auc"])) < 1e-12 and all(m[k] == int(v[k]) for k in ("tp", "fp", "fn", "tn")) \
                    and len(rows) == int(v["functions"]) and sum(y) == int(v["malicious"]) and rel < 1e-4
                if not ok:
                    bad += 1; print("MISMATCH", d, o, s, r, "relative score difference", rel)
    want = {(d, k[2]) for d, t in saved.items() for k in t}
    print(f"old-unit reproduction: {total - bad}/{total} match; (evaluation, run) pairs {len(seen)}/{len(want)}; largest relative function-score difference {worst:.2e}")
    return bad == 0 and seen == want


def run_all():
    out, summary = f"{E}/results", []
    assert not os.path.exists(out), "results/ already exists"
    for run in RUNS:
        z = np.load(f"{E}/block_mse/{run}.npz")
        jobs = [("merged", n, o, False) for n in OLD7 for o in ("laptop", "vm")] + [("merged", n, "vm", False) for n in NEW5] \
            + [("merged_nocheck", n, "vm", True) for n in NEW5] + [("angr", n, o, False) for n in OLD7 for o in ("laptop", "vm")]
        for unit, n, o, drop in jobs:
            rows = score(z, n, o, "angr" if unit == "angr" else "merged", drop)
            sc, y = [r[3] for r in rows], [r[4] for r in rows]
            m = ev.roc(sc, y); op = {t: operating(sc, y, t / 100) for t in (70, 80, 90)}
            assert all(m[k] == op[80][k] for k in ("tp", "fp", "fn", "tn", "threshold"))
            d = f"{out}/{unit}/{o}/{n}"; os.makedirs(d, exist_ok=True)
            with open(f"{d}/{run}_function_scores.csv", "w", newline="") as fh:
                w = csv.writer(fh); w.writerow(["rank", "addr", "name", "blocks", "score", "label", "conf"])
                w.writerows([i, hex(r[0]), *r[1:]] for i, r in enumerate(rows, 1))
            row = dict(unit=unit, order=o, sample=n, run=run, functions=len(rows), malicious=sum(y), auc=m["auc"])
            for t in (70, 80, 90):
                row.update({f"{k}_{t}": v for k, v in op[t].items()})
            summary.append(row)
    with open(f"{E}/summary.csv", "x", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=list(summary[0])); w.writeheader(); w.writerows(summary)
    print("ALL DONE", len(summary), "evaluations")


if __name__ == "__main__":
    if not check():
        sys.exit("old results were not reproduced; nothing was written")
    if sys.argv[1:] == ["run"]:
        run_all()
