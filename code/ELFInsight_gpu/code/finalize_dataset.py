#!/usr/bin/env python3
"""
Dataset bookkeeping after feature extraction.

  exclude-failed  move binaries listed in extract_failed.csv to excluded/ and drop them from
                  manifest.csv (recorded in excluded.csv), so the collector can top up
  status          count extracted binaries per architecture
  split           80/20 train/test split (paper Sec. 5.2), grouped by Debian package so the ARM
                  and MIPS builds of one package never end up on different sides
                  -> train.txt / test.txt (one vec17 .npy path per line, DeepReflect format)
  normalize       min-max statistics from the TRAINING split only (paper Eq. 2), first
                  --max-bb blocks of each binary, address column excluded
                  -> normalize_vec17_max.npy (DeepReflect format: divide by max), normalize_vec17_min.npy

Usage
  .venv/bin/python -I finalize_dataset.py exclude-failed --dataset ../dataset/benign_debian
  .venv/bin/python -I finalize_dataset.py split --dataset ../dataset/benign_debian
  .venv/bin/python -I finalize_dataset.py normalize --dataset ../dataset/benign_debian --max-bb 18000
"""
import argparse
import csv
import os
import random
import shutil
import sys
from collections import Counter, defaultdict

FEATURES = ["offspring", "betweenness", "arithmetic", "branch", "comparison", "cond_ctrl_flow",
            "data_movement", "register", "memory", "api_file", "api_config", "api_datatype",
            "api_encryption", "api_memory", "api_network", "api_process", "api_register"]


def read_csv(path):
    if not os.path.exists(path):
        return [], None
    with open(path, newline="") as f:
        r = csv.DictReader(f)
        return list(r), r.fieldnames


def write_csv(path, rows, fields):
    tmp = path + ".tmp"
    with open(tmp, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)
    os.replace(tmp, path)


def vec_path(ds, row):
    stem = os.path.splitext(os.path.basename(row["file"]))[0]
    return os.path.join(ds, "vec17", row["arch"], f"{stem}.npy")


def cmd_exclude_failed(ds):
    failed_path = os.path.join(ds, "extract_failed.csv")
    if not os.path.exists(failed_path):
        print("no extract_failed.csv")
        return
    with open(failed_path, newline="") as f:
        failed = {r[0]: r[1] for r in csv.reader(f) if r}
    rows, fields = read_csv(os.path.join(ds, "manifest.csv"))
    keep, moved = [], []
    for r in rows:
        if r["file"] in failed:
            src = os.path.join(ds, r["file"])
            dst = os.path.join(ds, "excluded", r["file"])
            os.makedirs(os.path.dirname(dst), exist_ok=True)
            if os.path.exists(src):
                shutil.move(src, dst)
            stem = os.path.splitext(os.path.basename(r["file"]))[0]
            for p in (os.path.join(ds, "raw", r["arch"], f"{stem}_raw.txt"), vec_path(ds, r),
                      os.path.join(ds, "apis", r["arch"], f"{stem}.tsv")):
                if os.path.exists(p):
                    os.remove(p)
            moved.append({**r, "reason": failed[r["file"]]})
        else:
            keep.append(r)
    write_csv(os.path.join(ds, "manifest.csv"), keep, fields)
    ex_path = os.path.join(ds, "excluded.csv")
    old, _ = read_csv(ex_path)
    write_csv(ex_path, old + moved, fields + ["reason"])
    os.remove(failed_path)                     # details are kept in excluded.csv
    print(f"excluded {len(moved)} (total excluded {len(old) + len(moved)}); manifest now {Counter(r['arch'] for r in keep)}")


def cmd_status(ds, target):
    rows, _ = read_csv(os.path.join(ds, "manifest.csv"))
    have = Counter(r["arch"] for r in rows if os.path.exists(vec_path(ds, r)))
    listed = Counter(r["arch"] for r in rows)
    print(f"manifest={dict(listed)} extracted={dict(have)}")
    ok = all(have[a] >= target for a in ("armel", "mipsel"))
    sys.exit(0 if ok else 1)


def cmd_split(ds, seed, ratio):
    rows, _ = read_csv(os.path.join(ds, "manifest.csv"))
    rows = [r for r in rows if os.path.exists(vec_path(ds, r))]
    by_pkg = defaultdict(list)
    for r in rows:
        by_pkg[r["package"]].append(r)
    pkgs = sorted(by_pkg)
    random.Random(seed).shuffle(pkgs)
    target = ratio * len(rows)
    train, test, n = [], [], 0
    for p in pkgs:                       # fill train with whole packages until ~80% of binaries
        (train if n < target else test).extend(by_pkg[p])
        if n < target:
            n += len(by_pkg[p])
    for name, part in (("train.txt", train), ("test.txt", test)):
        with open(os.path.join(ds, name), "w") as f:
            for r in sorted(part, key=lambda r: r["file"]):
                f.write(vec_path(ds, r) + "\n")
    with open(os.path.join(ds, "split.csv"), "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["split", "arch", "package", "file"])
        for name, part in (("train", train), ("test", test)):
            for r in part:
                w.writerow([name, r["arch"], r["package"], r["file"]])
    ct = Counter((("train" if r in train else "test"), r["arch"]) for r in rows)
    tp, sp = {r["package"] for r in train}, {r["package"] for r in test}
    print(f"train={len(train)} test={len(test)} ({len(train) / len(rows):.1%} / {len(test) / len(rows):.1%})")
    print(f"  train: armel={ct['train', 'armel']} mipsel={ct['train', 'mipsel']}   "
          f"test: armel={ct['test', 'armel']} mipsel={ct['test', 'mipsel']}")
    print(f"  packages: train={len(tp)} test={len(sp)} overlap={len(tp & sp)}")


def cmd_normalize(ds, max_bb):
    import numpy as np
    with open(os.path.join(ds, "train.txt")) as f:
        files = [l.strip() for l in f if l.strip()]
    mx = np.zeros(len(FEATURES))
    mn = np.full(len(FEATURES), np.inf)
    blocks, truncated = 0, 0
    for i, fn in enumerate(files, 1):
        a = np.load(fn, allow_pickle=False)
        if len(a) == 0:
            continue
        truncated += len(a) > max_bb
        a = a[:max_bb, 1:]                         # first max_bb blocks, drop address column
        blocks += len(a)
        mx = np.maximum(mx, a.max(axis=0))
        mn = np.minimum(mn, a.min(axis=0))
        if i % 200 == 0:
            print(f"  {i}/{len(files)}", flush=True)
    zero = mx == 0
    mx_safe = np.where(zero, 1.0, mx)              # avoid 0/0 for features never seen in training
    np.save(os.path.join(ds, "normalize_vec17_max.npy"), mx_safe)
    np.save(os.path.join(ds, "normalize_vec17_min.npy"), mn)
    print(f"train files={len(files)} blocks used={blocks} (files truncated at {max_bb}: {truncated})")
    print(f"{'feature':<16}{'min':>10}{'max':>12}")
    for k, lo, hi, z in zip(FEATURES, mn, mx, zero):
        print(f"{k:<16}{lo:>10.4g}{hi:>12.4g}{'   (never seen -> divisor 1)' if z else ''}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["exclude-failed", "status", "split", "normalize"])
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--target", type=int, default=1000)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--ratio", type=float, default=0.8)
    ap.add_argument("--max-bb", type=int, default=18000)
    a = ap.parse_args()
    ds = os.path.abspath(a.dataset)
    if a.cmd == "exclude-failed":
        cmd_exclude_failed(ds)
    elif a.cmd == "status":
        cmd_status(ds, a.target)
    elif a.cmd == "split":
        cmd_split(ds, a.seed, a.ratio)
    else:
        cmd_normalize(ds, a.max_bb)


if __name__ == "__main__":
    main()
