#!/usr/bin/env python3
"""
Feature extraction for the benign dataset, two formats from one angr pass:

  raw/<arch>/<name>_raw.txt   the author's format, byte-identical to
                              ELFInsight_work/raw_feature_extraction_26oct2025.py
                              (input of the author's convert_raw_to_npy_*.py, 19 features)
  vec17/<arch>/<name>.npy     the paper's Table 4 vector per basic block (float32, N x 18):
                              col 0 = block address, cols 1-17 = 2 structural + 7 instruction
                              + 8 API counts (not normalized; min-max is fitted on the training split)

Betweenness uses igraph (same values as networkx, see extract_features_fast.py --verify).
Each binary runs in its own subprocess with a timeout; finished outputs are skipped (resumable).
Binaries are analysed statically only.

Usage
  .venv/bin/python -I extract_dataset.py --dataset ../dataset/benign_debian [--workers 2] [--timeout 900]
  .venv/bin/python -I extract_dataset.py --verify <elf> ...      # raw.txt == author's extractor?
"""
import argparse
import contextlib
import csv
import importlib.util
import io
import logging
import os
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

HERE = os.path.dirname(os.path.abspath(__file__))


def _load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def extract_one(binary):
    """Return (raw_text, vec17 ndarray) using the author's per-block logic."""
    logging.disable(logging.WARNING)
    import numpy as np
    import networkx as nx
    import angr
    import pyvex
    fast = _load("extract_features_fast", os.path.join(HERE, "extract_features_fast.py"))
    author = fast.load_author_module()
    demo = _load("vex_ir_demo", os.path.join(HERE, "vex_ir_demo.py"))

    proj = angr.Project(binary, auto_load_libs=False)
    with contextlib.redirect_stdout(io.StringIO()):
        cfg = proj.analyses.CFGFast(normalize=True)
    sym_map = author.build_symbol_map(binary)
    nodes = list(cfg.graph.nodes())
    g = nx.DiGraph()
    for node in nodes:                                   # same graph as the author's extract_features()
        for succ in node.successors:
            g.add_edge(node.addr, succ.addr)
    bet = fast.igraph_betweenness(g, normalized=True) if g.number_of_nodes() > 0 else {}
    funcs = proj.kb.functions

    raw_parts, vecs, api_rows = [], [], []
    for node in nodes:
        bb = author.BasicBlockFeatures(node.addr)
        bb.offspring = len(list(node.successors))
        bb.betweenness = bet.get(node.addr, 0.0)
        irsb, api_names = None, []
        try:
            irsb = proj.factory.block(node.addr).vex
            with contextlib.redirect_stdout(io.StringIO()):
                bb.insts, bb.statements = author.extract_vex_features(irsb)
            if "Call" in getattr(irsb, "jumpkind", ""):
                target = None
                if isinstance(irsb.next, pyvex.IRExpr.Const):
                    target = int(irsb.next.con.value)
                else:
                    succs = list(node.successors)
                    if succs:
                        target = succs[0].addr
                if target:
                    sym = author.resolve_symbol(sym_map, target)
                    bb.api_calls.append(sym if sym else f"call_{hex(target)}")
                    f = funcs.function(addr=target)       # import name via PLT (paper Sec. 5.3.1)
                    if f is not None:
                        api_names.append(f.name)
        except Exception:
            pass
        raw_parts.append(f"{bb}\n")
        if api_names:
            api_rows.append(f"{hex(node.addr)}\t{';'.join(api_names)}\n")
        if irsb is not None:
            v = demo.block_vector(irsb, bb.offspring, bb.betweenness, api_names)
            vecs.append([float(node.addr)] + [v[k] for k in demo.FEATURES])
        else:
            vecs.append([float(node.addr), float(bb.offspring), float(bb.betweenness)] + [0.0] * 15)
    return "".join(raw_parts), np.asarray(vecs, dtype=np.float64), "".join(api_rows)


def run_child(binary, raw_out, vec_out):
    import numpy as np
    raw, vec, apis = extract_one(binary)
    if not raw:
        sys.exit(3)
    api_out = vec_out.replace(f"{os.sep}vec17{os.sep}", f"{os.sep}apis{os.sep}")[:-4] + ".tsv"
    for p in (raw_out, vec_out, api_out):
        os.makedirs(os.path.dirname(p), exist_ok=True)
    with open(api_out, "w") as f:          # block address -> import names (lets the API map change later)
        f.write(apis)
    with open(raw_out + ".tmp", "w") as f:
        f.write(raw)
    np.save(vec_out + ".tmp.npy", vec)
    os.replace(raw_out + ".tmp", raw_out)
    os.replace(vec_out + ".tmp.npy", vec_out)   # written last: its presence marks the binary as done


def verify(paths):
    fast = _load("extract_features_fast", os.path.join(HERE, "extract_features_fast.py"))
    author = fast.load_author_module()
    author.nx.betweenness_centrality = fast.igraph_betweenness
    for p in paths:
        with contextlib.redirect_stdout(io.StringIO()):
            ref = "".join(f"{bb}\n" for bb in author.extract_features(p))
        mine, vec, _ = extract_one(p)
        same = ref == mine
        same_sorted = sorted(ref.split("\n\n")) == sorted(mine.split("\n\n"))
        print(f"{'OK ' if same else ('OK(order) ' if same_sorted else 'BAD')} {os.path.basename(p):30s} "
              f"blocks={ref.count('Basic Block Addr'):6d} vec17={vec.shape}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--timeout", type=int, default=900)
    ap.add_argument("--mem-gb", type=int, default=3, help="address-space limit per binary (GB)")
    ap.add_argument("--verify", nargs="+")
    ap.add_argument("--child", nargs=3, metavar=("BINARY", "RAW_OUT", "VEC_OUT"), help=argparse.SUPPRESS)
    args = ap.parse_args()

    if args.child:
        run_child(*args.child)
        return
    if args.verify:
        verify(args.verify)
        return

    ds = os.path.abspath(args.dataset)
    with open(os.path.join(ds, "manifest.csv")) as f:
        rows = list(csv.DictReader(f))
    jobs = []
    for r in rows:
        stem = os.path.splitext(os.path.basename(r["file"]))[0]
        raw_out = os.path.join(ds, "raw", r["arch"], f"{stem}_raw.txt")
        vec_out = os.path.join(ds, "vec17", r["arch"], f"{stem}.npy")
        if not (os.path.exists(raw_out) and os.path.exists(vec_out)):
            jobs.append((os.path.join(ds, r["file"]), raw_out, vec_out))
    print(f"{time.strftime('%H:%M:%S')} {len(rows)} binaries, {len(jobs)} to extract", flush=True)

    fail_path = os.path.join(ds, "extract_failed.csv")
    t0, done, failed = time.time(), 0, 0

    def limits():
        import resource
        cap = args.mem_gb << 30
        resource.setrlimit(resource.RLIMIT_AS, (cap, cap))   # one huge binary must not swap the machine
        os.nice(10)

    def work(job):
        binary, raw_out, vec_out = job
        t = time.time()
        try:
            r = subprocess.run([sys.executable, "-I", os.path.abspath(__file__), "--child", binary, raw_out, vec_out],
                               capture_output=True, text=True, timeout=args.timeout, preexec_fn=limits)
            status = "ok" if r.returncode == 0 else f"exit{r.returncode}: {r.stderr.strip().splitlines()[-1][:150] if r.stderr.strip() else ''}"
        except subprocess.TimeoutExpired:
            status = f"timeout>{args.timeout}s"
        return binary, status, time.time() - t

    with ThreadPoolExecutor(max_workers=args.workers) as ex, open(fail_path, "a", newline="") as ff:
        fw = csv.writer(ff)
        for fut in as_completed([ex.submit(work, j) for j in jobs]):
            binary, status, dt = fut.result()
            done += 1
            if status != "ok":
                failed += 1
                fw.writerow([os.path.relpath(binary, ds), status, f"{dt:.0f}"])
                ff.flush()
            if done % 20 == 0 or done == len(jobs):
                el = time.time() - t0
                eta = el / done * (len(jobs) - done)
                print(f"{time.strftime('%H:%M:%S')} {done}/{len(jobs)} failed={failed} "
                      f"elapsed={el/60:.0f}m eta={eta/60:.0f}m", flush=True)
    print(f"{time.strftime('%H:%M:%S')} DONE extracted={done - failed} failed={failed} (see {fail_path})", flush=True)


if __name__ == "__main__":
    main()
