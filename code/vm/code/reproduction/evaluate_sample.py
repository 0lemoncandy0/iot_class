#!/usr/bin/env python3
"""
Score an ELF sample with the trained ELFInsight autoencoder (paper Sec. 4.4, 5.4, Table 5).

  1. static feature extraction: the same code that built the training set
     (extract_dataset.extract_one, 17 features per basic block). The sample is never executed.
  2. first 18,000 blocks, zero-padded, divided by the training-set maximum
  3. reconstruction error per basic block = mean squared error over the 17 features
  4. function score = mean error of the function's blocks (DeepReflect grader/roc.py)
  5. with ground truth (--mal main ...): ROC/AUC, threshold at TPR 80 %, TP/FP/FN/TN, P/R/F1

Usage
  .venv/bin/python -I evaluate_sample.py ../ELFInsight_work/bofishy_output.elf --mal main \
      --model runs/sub480_e10/dr17_best.pt
Outputs: output/eval_<sample>/  result.json, function_scores.csv, block_mse.csv, roc.png, ranking.png
"""
import argparse
import contextlib
import csv
import importlib.util
import io
import json
import logging
import os
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
DS = os.path.normpath(os.path.join(HERE, "..", "dataset", "benign_debian"))

# Paper Table 5 / roc.py logs (elfsample_19nov2025.txt): sample -> reference values
PAPER = {
    "bofishy_output": {"name": "Bofishy", "mal": 1, "total": 24, "auc": 0.9565, "p": 0.50, "r": 1.00, "f1": 0.667,
                       "fpr": [0.0, 0.0435, 0.0435, 1.0], "tpr": [0.0, 0.0, 1.0, 1.0]},
}
C_OURS, C_PAPER, C_OTHER = "#2a78d6", "#eb6834", "#b9b8b2"


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def functions_of(binary):
    """Functions located in the binary itself (incl. PLT stubs) -> (addr, name, [block addrs])."""
    import angr
    proj = angr.Project(binary, auto_load_libs=False)
    with contextlib.redirect_stdout(io.StringIO()):
        proj.analyses.CFGFast(normalize=True)
    obj = proj.loader.main_object
    out = []
    for f in proj.kb.functions.values():
        if obj.min_addr <= f.addr <= obj.max_addr:
            out.append((f.addr, f.name, sorted(f.block_addrs)))
    return sorted(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("elf")
    ap.add_argument("--model", required=True,
                    help="dr17_best.pt / last.pt from dr17_torch.py, or 'untrained' = the run's initial weights")
    ap.add_argument("--seed", type=int, default=2026, help="init seed for --model untrained (same as training)")
    ap.add_argument("--mal", nargs="*", default=[], help="malicious function names or 0x addresses (ground truth)")
    ap.add_argument("--labels", help="ground-truth file: one malicious function name or 0x address per line (# = comment)")
    ap.add_argument("--dataset", default=DS, help="for normalize_vec17_max.npy")
    ap.add_argument("--max-bb", type=int, default=18000)
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--out", default=None)
    ap.add_argument("--top", type=int, default=10)
    args = ap.parse_args()
    logging.disable(logging.WARNING)
    t0 = time.time()
    if args.labels:
        for line in open(args.labels):
            tok = line.split("#")[0].strip()
            if tok:
                args.mal.append(tok.split()[0].removeprefix("mal-"))

    stem = os.path.splitext(os.path.basename(args.elf))[0]
    out = args.out or os.path.join(HERE, "output", f"eval_{stem}")
    os.makedirs(out, exist_ok=True)

    # 1. features (same extractor as the training set)
    ext = _load("extract_dataset", os.path.join(HERE, "extract_dataset.py"))
    _, vec, _ = ext.extract_one(args.elf)
    funcs = functions_of(args.elf)
    t_feat = time.time() - t0

    # 2-3. model reconstruction error per block
    import torch
    torch.set_num_threads(args.threads)
    dr = _load("dr17_torch", os.path.join(HERE, "dr17_torch.py"))
    if args.model == "untrained":                    # identical to the training run's starting weights
        ck = {"epoch": 0}
    else:
        ck = torch.load(args.model, map_location="cpu", weights_only=False, mmap=True)
    cols = ck.get("cols", list(range(dr.N_FEAT)))    # ablation models drop a feature group
    feat_dir = ck.get("feat_dir", "vec17")           # native17 = DR-ARM / DR-MIPS native-assembly features
    torch.manual_seed(args.seed)
    model = dr.DR17(n_feat=len(cols))
    if "model" in ck:
        model.load_state_dict(ck["model"])
    model.eval()
    if "maximum" in ck:
        maximum = np.asarray(ck["maximum"], dtype=np.float32)
    else:
        maximum = np.load(os.path.join(args.dataset, "normalize_vec17_max.npy")).astype(np.float32)[cols]
    feats = vec
    if feat_dir == "native17":
        nat = _load("extract_native", os.path.join(HERE, "extract_native.py"))
        feats = nat.native_matrix(args.elf, vec)
    x = np.zeros((args.max_bb, len(cols)), dtype=np.float32)
    n = min(len(vec), args.max_bb)
    x[:n] = feats[:n, 1:][:, cols]
    x /= maximum
    with torch.no_grad():
        y = model(torch.from_numpy(x[None]))[0].numpy()
    block_mse = ((x - y) ** 2).mean(axis=1)[:n]
    addr = vec[:n, 0].astype(np.int64)
    mse_of = dict(zip(addr.tolist(), block_mse.tolist()))
    t_model = time.time() - t0 - t_feat

    # 4. function scores
    rows = []
    for fa, name, blocks in funcs:
        vals = [mse_of[b] for b in blocks if b in mse_of]
        if vals:
            rows.append({"addr": fa, "name": name, "blocks": len(vals), "score": float(np.mean(vals))})
    mal_keys = {m.lower() for m in args.mal}
    for r in rows:
        r["label"] = int(r["name"].lower() in mal_keys or hex(r["addr"]) in mal_keys)
    rows.sort(key=lambda r: -r["score"])
    for rank, r in enumerate(rows, 1):
        r["rank"] = rank

    with open(os.path.join(out, "function_scores.csv"), "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["rank", "addr", "name", "blocks", "score", "label"])
        w.writeheader()
        for r in rows:
            w.writerow({**r, "addr": hex(r["addr"])})
    with open(os.path.join(out, "block_mse.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["block_addr", "mse"])
        w.writerows([(hex(a), m) for a, m in zip(addr.tolist(), block_mse.tolist())])

    print(f"\n{args.elf}")
    print(f"  basic blocks {len(vec)} (scored {n}), functions {len(rows)}  "
          f"[features {t_feat:.1f}s, model {t_model:.1f}s, checkpoint epoch {ck.get('epoch', ck.get('state', {}).get('epoch', '?'))}]")
    print(f"\n  {'rank':>4}  {'score (mean MSE)':>16}  {'blocks':>6}  function")
    for r in rows[:args.top]:
        flag = "  <== malicious (ground truth)" if r["label"] else ""
        print(f"  {r['rank']:>4}  {r['score']:>16.6f}  {r['blocks']:>6}  {r['name']} ({hex(r['addr'])}){flag}")

    epoch = ck.get("epoch", ck.get("state", {}).get("epoch"))
    result = {"sample": args.elf, "model": args.model, "epoch": epoch, "val_mse": ck.get("val_mse"),
              "blocks": int(len(vec)), "functions": len(rows),
              "labels_total": len(mal_keys), "labels_matched": sum(r["label"] for r in rows),
              "ranking": [{**r, "addr": hex(r["addr"])} for r in rows]}

    # 5. ROC with ground truth
    if mal_keys and 0 < sum(r["label"] for r in rows) < len(rows):
        rpr = _load("reproduce_paper_results", os.path.join(HERE, "reproduce_paper_results.py"))
        scores = {r["addr"]: r["score"] for r in rows}
        mal = {r["addr"]: r["name"] for r in rows if r["label"]}
        blk = rpr.roc_block(scores, mal)
        s = blk["selected"]
        p, rc, f1 = rpr.prf(s["tp"], s["fp"], s["fn"])
        result.update(roc=[[float(a), float(b)] for a, b, _ in blk["points"]],
                      mal_rank=min(r["rank"] for r in rows if r["label"]),
                      auc=blk["auc_printed"], threshold=s["threshold"], tp=s["tp"], fp=s["fp"], fn=s["fn"],
                      tn=s["tn"], precision=p, recall=rc, f1=f1)
        ref = PAPER.get(stem)
        print(f"\n  ROC AUC {blk['auc_printed']:.4f}   threshold(TPR>=80%) {s['threshold']:.6f}")
        print(f"  Total {s['total']} | TP {s['tp']} | FP {s['fp']} | FN {s['fn']} | TN {s['tn']}   "
              f"P {p:.3f}  R {rc:.3f}  F1 {f1:.3f}")
        if ref:
            print(f"  paper ({ref['name']}, Table 5): {ref['mal']}/{ref['total']} functions  AUC {ref['auc']:.4f}  "
                  f"P {ref['p']:.2f}  R {ref['r']:.2f}  F1 {ref['f1']:.3f}")
            result["paper"] = {k: v for k, v in ref.items() if k not in ("fpr", "tpr")}
        plot(out, stem, blk, ref, rows, rpr)
    with open(os.path.join(out, "result.json"), "w") as f:
        json.dump(result, f, indent=2)
    print(f"\n  saved: {out}/  (total {time.time() - t0:.1f}s)")


def plot(out, stem, blk, ref, rows, rpr):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    pts = blk["points"]
    fig, ax = plt.subplots(figsize=(5.6, 4.6), dpi=150)
    rpr.style_axes(ax, f"{ref['name'] if ref else stem}: function-level ROC")
    if ref:
        ax.plot(ref["fpr"], ref["tpr"], color=C_PAPER, linewidth=2, linestyle=(0, (5, 3)),
                label=f"paper  (AUC {ref['auc']:.4f})", zorder=3)
    ax.plot([p[0] for p in pts], [p[1] for p in pts], color=C_OURS, linewidth=2, solid_capstyle="round",
            label=f"our reproduction  (AUC {blk['auc_printed']:.4f})", zorder=4)
    ax.plot([0, 1], [0, 1], color=rpr.GRID, linewidth=1)
    leg = ax.legend(loc="lower right", frameon=True, fontsize=8.5)
    leg.get_frame().set_edgecolor(rpr.GRID)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "roc.png"))
    plt.close(fig)

    top = rows[:15][::-1]
    fig, ax = plt.subplots(figsize=(6.4, 0.32 * len(top) + 1.2), dpi=150)
    ax.barh(range(len(top)), [r["score"] for r in top], height=0.62,
            color=[C_OURS if r["label"] else C_OTHER for r in top])
    ax.set_yticks(range(len(top)), [f"{r['name']}" for r in top], fontsize=8, color=rpr.INK)
    ax.axvline(blk["selected"]["threshold"], color=rpr.INK_MUTED, linewidth=1, linestyle=(0, (4, 3)))
    ax.text(blk["selected"]["threshold"], len(top) - 0.3, " threshold (TPR 80%)", fontsize=7, color=rpr.INK_MUTED,
            va="bottom")
    ax.set_xlabel("function score = mean reconstruction MSE of its blocks", color=rpr.INK_MUTED, fontsize=8)
    ax.set_title(f"{ref['name'] if ref else stem}: functions ranked by anomaly score (blue = malicious)",
                 color=rpr.INK, fontsize=10, loc="left")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    ax.tick_params(colors=rpr.INK_MUTED, labelsize=8)
    ax.grid(axis="x", color=rpr.GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "ranking.png"))
    plt.close(fig)


if __name__ == "__main__":
    main()
