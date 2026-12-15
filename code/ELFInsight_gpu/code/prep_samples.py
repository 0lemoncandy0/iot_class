#!/usr/bin/env python3
"""
Prepare one downloaded malware sample for evaluation (static analysis only; the sample is never executed).

  1. run the same feature extraction as evaluate_sample.py (VEX 17 features, native 17 features, functions)
     without loading any model, so label and extraction problems show up before the unattended evaluation
  2. write prep_functions.tsv: every function in address order with its blocks and callees
     (the evidence used to fix labels_fixed.txt before any scoring)

Usage
  .venv/bin/python -I prep_samples.py samples/<name>
"""
import contextlib
import importlib.util
import io
import logging
import os
import resource
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))


def _load(name):
    spec = importlib.util.spec_from_file_location(name, os.path.join(HERE, name + ".py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main():
    d = os.path.abspath(sys.argv[1])
    elf = os.path.join(d, "sample.elf")
    logging.disable(logging.WARNING)
    t0 = time.time()
    _, vec, _ = _load("extract_dataset").extract_one(elf)
    t_vec = time.time() - t0
    nat = _load("extract_native").native_matrix(elf, vec)
    t_nat = time.time() - t0 - t_vec

    import angr
    proj = angr.Project(elf, auto_load_libs=False)
    with contextlib.redirect_stdout(io.StringIO()):
        proj.analyses.CFGFast(normalize=True)
    obj, kb = proj.loader.main_object, proj.kb
    funcs = sorted((f for f in kb.functions.values() if obj.min_addr <= f.addr <= obj.max_addr), key=lambda f: f.addr)
    name_of = {f.addr: f.name for f in kb.functions.values()}
    scored = set(vec[:18000, 0].astype("int64").tolist())
    with open(os.path.join(d, "prep_functions.tsv"), "w") as out:
        out.write("addr\tfunction\tblocks\tscored_blocks\tcallees\n")
        for f in funcs:
            callees = sorted({name_of.get(a, hex(a)) for a in kb.functions.callgraph.successors(f.addr)} - {f.name}) \
                if f.addr in kb.functions.callgraph else []
            out.write(f"{hex(f.addr)}\t{f.name}\t{len(f.block_addrs_set)}\t"
                      f"{len(f.block_addrs_set & scored)}\t{','.join(callees)}\n")
    peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    print(f"{os.path.basename(d)}: blocks {len(vec)}, functions {len(funcs)}, native {nat.shape} "
          f"finite={bool((nat == nat).all())}, vec {t_vec:.0f}s, native {t_nat:.0f}s, "
          f"total {time.time() - t0:.0f}s, peak {peak:.0f} MB", flush=True)


if __name__ == "__main__":
    main()
