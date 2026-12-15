#!/usr/bin/env python3
"""
Build the results web page (report/index.html) from the recorded and newly computed results.

  Part 1  paper numbers vs numbers recomputed from the authors' records (reproduce_paper_results.py)
  Part 2  our own training runs (runs/<run>/history.csv, train.log; the queue order is JOBS) and every Bofishy
          evaluation (output/eval_bofishy_<name>/result.json: untrained, trained, dr_arm, dr_mips, abl240_*)
  Extra   downloaded Gafgyt samples (samples/gafgyt_*, output/evals/<sample>/<run>/result.json)

Every number in the page comes from this script; rerun it after training to refresh the page.

Usage
  .venv/bin/python -I build_report.py [--run runs/sub480_e10]
"""
import argparse
import csv
import glob
import importlib.util
import json
import os
import re
import time

import numpy as np
from sklearn.metrics import auc as sk_auc, roc_auc_score, roc_curve

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.normpath(os.path.join(HERE, "..", "ELFInsight_work"))


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def thin(fpr, tpr, max_pts=400):
    pts = [[round(float(a), 5), round(float(b), 5)] for a, b in zip(fpr, tpr)]
    if len(pts) > max_pts:
        idx = np.unique(np.linspace(0, len(pts) - 1, max_pts).astype(int))
        pts = [pts[i] for i in idx]
    return pts


def part1(rpr):
    with open(os.path.join(REPO, "elfsample_19nov2025.txt tesinting"), encoding="utf-8", errors="ignore") as f:
        blocks = rpr.parse_roc_blocks(f.read())
    vex = {}
    for b in blocks:
        total = b["selected"]["total"] if b["selected"] else None
        if total == 24 and "Bofishy" not in vex:
            vex["Bofishy"] = b
        elif total == 146 and "BPFDoor" not in vex:
            vex["BPFDoor"] = b
    vex["Mirai"] = rpr.roc_block(rpr.mirai_function_scores(REPO), rpr.mirai_labels(REPO, "rbot_annotation.txt"))

    table5, roc, table6 = [], {}, []
    for s in ("Bofishy", "BPFDoor", "Mirai"):
        pm, pt, pa, pp, pr, pf = rpr.PAPER_TABLE5[s]
        b = vex[s]
        sel = b["selected"]
        pts = np.array(b["points"])
        a = sk_auc(pts[:, 0], pts[:, 1])
        p, r, f1 = rpr.prf(sel["tp"], sel["fp"], sel["fn"])
        table5.append({"sample": s, "paper": {"mal": pm, "total": pt, "auc": pa, "p": pp, "r": pr, "f1": pf},
                       "ours": {"mal": sel["tp"] + sel["fn"], "total": sel["total"], "auc": a, "p": p, "r": r,
                                "f1": f1, "threshold": sel["threshold"], "tp": sel["tp"], "fp": sel["fp"],
                                "fn": sel["fn"], "tn": sel["tn"]}})
        curves = [{"name": "AE-VEX-IR", "pts": thin(pts[:, 0], pts[:, 1]), "auc": a, "paper_auc": pa,
                   "mal": sel["tp"] + sel["fn"], "total": sel["total"]}]
        for j, name in enumerate(("DR-MIPS", "DR-ARM")):
            zname, member = rpr.DR_NPZ[s][name]
            d = rpr.load_npz_from_zip(os.path.join(REPO, zname), member)
            y, score = d["y"].astype(int), d["score"]
            fpr, tpr, _ = roc_curve(y, score)
            curves.append({"name": name, "pts": thin(fpr, tpr), "auc": float(roc_auc_score(y, score)),
                           "paper_auc": rpr.PAPER_FIG_DR_AUC[s][j], "mal": int(y.sum()), "total": int(len(y))})
        roc[s] = curves

        P, N = sel["tp"] + sel["fn"], sel["fp"] + sel["tn"]
        for label, thr, ptpr, pfpr, pf1 in rpr.PAPER_TABLE6[s]:
            cand = min((q for q in b["points"] if np.isfinite(q[2])), key=lambda q: abs(q[2] - thr) / thr)
            fpr_, tpr_, th_ = cand
            tp, fp = round(tpr_ * P), round(fpr_ * N)
            _, _, f1_ = rpr.prf(tp, fp, P - tp)
            table6.append({"sample": s, "label": label, "paper": {"thr": thr, "tpr": ptpr, "fpr": pfpr, "f1": pf1},
                           "ours": {"thr": float(th_), "tpr": float(tpr_), "fpr": float(fpr_), "f1": f1_}})

    with open(os.path.join(REPO, "deepreflect_6nov2025_rework_firmfuzz_server_24may26_ablation1.txt"),
              encoding="utf-8", errors="ignore") as f:
        ab = rpr.parse_roc_blocks(f.read())
    nostruct = ab[-1] if ab else None
    table8 = []
    for cfg, vals in rpr.PAPER_TABLE8.items():
        row = {"config": cfg, "cells": []}
        for s, pv in zip(("Bofishy", "BPFDoor", "Mirai"), vals):
            ours, note = None, ""
            if cfg.startswith("Full"):
                ours = vex[s]["auc_printed"]
            elif cfg == "No-structural" and s == "Bofishy" and nostruct:
                ours = nostruct["auc_printed"]
                note = f"함수 {nostruct['selected']['total']}개로 평가"
            row["cells"].append({"sample": s, "paper": pv, "ours": ours, "note": note})
        table8.append(row)
    return {"table5": table5, "roc": roc, "table6": table6, "table8": table8}


# Training jobs in queue order (run_queue.sh): run dir under runs/, Bofishy evaluation name, label on the page
JOBS = [("sub480_e10", "trained", "본 모델"), ("dr_arm", "dr_arm", "DR-ARM"), ("dr_mips", "dr_mips", "DR-MIPS")]
# Table 8 ablation: skipped on 11/29 at the user's request; a model is listed only if its run exists
ABLATION = [("abl240_all", "abl240_all", "전체 특징"), ("abl240_no-structural", "abl240_no-structural", "구조 제외"),
        ("abl240_no-instruction", "abl240_no-instruction", "명령어 제외"), ("abl240_no-api", "abl240_no-api", "API 제외")]
HIST_COLS = ("epoch", "lr", "loss", "val_mse", "epoch_sec", "best")
EVAL_KEYS = ("auc", "threshold", "tp", "fp", "fn", "tn", "precision", "recall", "f1", "functions", "blocks", "mal_rank",
             "epoch", "val_mse", "roc")


def run_status(run):
    """Config, latest progress line, history and state (waiting / running / stopped / done) of one training run."""
    out = {"run": os.path.relpath(run, HERE), "history": [], "progress": None, "config": None, "done": False,
           "state": "waiting"}
    log = os.path.join(run, "train.log")
    if os.path.exists(log):
        lines = open(log).read().splitlines()
        for l in lines:
            m = re.search(r"params=([\d.]+)M train=(\d+) test=(\d+) max_bb=(\d+) batch=(\d+).*steps/epoch=(\d+) "
                          r"epochs=(\d+)", l)
            if m:
                out["config"] = dict(zip(("params_m", "train", "test", "max_bb", "batch", "steps", "epochs"),
                                         map(float, m.groups())))
                out["started"] = l[:14]
        for l in reversed(lines):
            m = re.search(r"epoch (\d+)/(\d+) step (\d+)/(\d+) lr=(\S+) loss=(\S+) ([\d.]+)s/step eta~([\d.]+)h", l)
            if m:
                e, E, st, S = map(int, m.groups()[:4])
                out["progress"] = {"time": l[:14], "epoch": e, "epochs": E, "step": st, "steps": S,
                                   "lr": float(m.group(5)), "loss": float(m.group(6)),
                                   "sec_per_step": float(m.group(7)), "eta_h": float(m.group(8))}
                break
        out["done"] = any(l.split(" ", 2)[-1].startswith("DONE") for l in lines)
        # a log untouched for 30 min without DONE means the job died (the queue then moves on)
        out["state"] = "done" if out["done"] else (
            "running" if time.time() - os.path.getmtime(log) < 1800 else "stopped")
    hist = os.path.join(run, "history.csv")
    if os.path.exists(hist):   # dr17_torch.py writes history.csv without a header line
        with open(hist) as f:
            rows = [r for r in csv.reader(f) if r and r[0] != "epoch"]
        out["history"] = [dict(zip(HIST_COLS, map(float, r))) for r in rows]
    return out


def load_evals():
    """Every Bofishy evaluation: output/eval_bofishy_<name>/result.json -> {name: summary}."""
    evals = {}
    for p in sorted(glob.glob(os.path.join(HERE, "output", "eval_bofishy_*", "result.json"))):
        key = os.path.basename(os.path.dirname(p))[len("eval_bofishy_"):]
        r = json.load(open(p))
        evals[key] = {k: r.get(k) for k in EVAL_KEYS}
        evals[key]["ranking"] = [{k: x[k] for k in ("rank", "name", "addr", "score", "blocks", "label")}
                                 for x in r["ranking"]]
    return evals


# Extra experiment: downloaded Gafgyt samples (samples/<dir>), in page order
EXTRA = [("gafgyt_20260520_prism_arm5", "2026-05-20", "ARM"), ("gafgyt_20260520_prism_mpsl", "2026-05-20", "MIPS"),
         ("gafgyt_20260909_arm5", "2026-09-09", "ARM"), ("gafgyt_20260909_mipsel", "2026-09-09", "MIPS"),
         ("gafgyt_20261007_dissarm4", "2026-10-07", "ARM"), ("gafgyt_20261007_dissmpsl", "2026-10-07", "MIPS")]


def load_extra():
    """Downloaded samples: fixed ground-truth size, function count, and output/evals/<sample>/<run>/result.json."""
    out = []
    for d, seen, arch in EXTRA:
        sd = os.path.join(HERE, "samples", d)
        lab = os.path.join(sd, "labels_fixed.txt")
        if not os.path.exists(lab):
            continue
        mal = sum(1 for l in open(lab) if l.split("#")[0].strip())
        prep = os.path.join(sd, "prep_functions.tsv")
        total = sum(int(l.split("\t")[3]) > 0 for l in list(open(prep))[1:]) if os.path.exists(prep) else None
        evals = {}
        for p in sorted(glob.glob(os.path.join(HERE, "output", "evals", d, "*", "result.json"))):
            r = json.load(open(p))
            if r.get("auc") is None:
                continue
            e = {k: r.get(k) for k in ("auc", "tp", "fp", "fn", "tn", "precision", "recall", "f1", "functions",
                                       "labels_total", "labels_matched")}
            e["roc"] = thin([q[0] for q in r["roc"]], [q[1] for q in r["roc"]], 200)
            evals[os.path.basename(os.path.dirname(p))] = e
        out.append({"dir": d, "seen": seen, "arch": arch, "mal": mal, "total": total, "eval": evals})
    return out


def part2(run):
    out = run_status(run)
    out["eval"] = load_evals()
    jobs = []
    for d, ev, label in JOBS + [a for a in ABLATION if os.path.exists(os.path.join(HERE, "runs", a[0], "train.log"))]:
        st = run_status(os.path.join(HERE, "runs", d))
        jobs.append({"key": d, "eval": ev, "label": label, "state": st["state"], "progress": st["progress"],
                     "config": st["config"],
                     "epochs_done": int(max((h["epoch"] for h in st["history"]), default=0)), "best_val": min((h["val_mse"] for h in st["history"]), default=None)})
    out["jobs"] = jobs
    out["extra"] = load_extra()
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--run", default=os.path.join(HERE, "runs", "sub480_e10"))
    ap.add_argument("--template", default=os.path.join(HERE, "report", "template.html"))
    ap.add_argument("--out", default=os.path.join(HERE, "report", "index.html"))
    args = ap.parse_args()
    rpr = _load("reproduce_paper_results", os.path.join(HERE, "reproduce_paper_results.py"))
    data = {"updated": time.strftime("%Y-%m-%d %H:%M"), "part1": part1(rpr), "part2": part2(args.run),
            "paper_bofishy_roc": [[0.0, 0.0], [0.0435, 0.0], [0.0435, 1.0], [1.0, 1.0]]}
    blob = json.dumps(data, ensure_ascii=False, separators=(",", ":"))
    html = open(args.template, encoding="utf-8").read().replace("__REPORT_DATA__", blob)
    with open(args.out, "w", encoding="utf-8") as f:
        f.write(html)
    print(f"wrote {args.out} ({len(html) / 1024:.0f} KB, data {len(blob) / 1024:.0f} KB)")


if __name__ == "__main__":
    main()
