#!/usr/bin/env python3
"""Build the final function units and labels (no model and no score is read).
unit = one .symtab range (Thumb bit removed, names at one address are one function); a scored block outside every range stays with its
angr function (benign). Bofishy keeps its angr functions (amendment 3). Writes units.json: for each sample two unit lists, "angr" (old unit) and "merged"."""
import csv, hashlib, io, json, os, sys, tarfile
import numpy as np

ROOT, MB = "/data/lemon/ELFInsight_gpu", "/data/lemon/malware_bazaar"
OUT = sys.argv[1]
MAX_BB = 18000


def tar(p):
    with tarfile.open(p) as t:
        return {m.name.removeprefix("./"): t.extractfile(m).read() for m in t if m.isfile() and m.size < 100_000_000}


def label_names(path):                                   # exact names, "mal-" prefix removed
    out = []
    for line in open(path):
        tok = line.split("#")[0].strip()
        if tok:
            out.append(tok.split()[0].removeprefix("mal-"))
    return out


def ranges(functions):
    rng = {}
    for s, (a, z) in functions.items():
        r = rng.setdefault(a & ~1, [0, []]); r[0] = max(r[0], z); r[1].append(s)
    return sorted((a, z, sorted(ns, key=lambda q: (q.startswith("_"), len(q), q))) for a, (z, ns) in rng.items())


def owner(R, x):                                         # closest start whose range contains the block (same rule as label_draft.py)
    x &= ~1; lo, hi = 0, len(R)
    while lo < hi:
        mid = (lo + hi) // 2
        if R[mid][0] <= x: lo = mid + 1
        else: hi = mid
    for i in range(lo - 1, max(-1, lo - 6), -1):
        if R[i][0] <= x < R[i][0] + R[i][1]: return i
    return None


S1, NEW = tar("/data/lemon/vm/jobs/samples1/out.tar"), tar("/data/lemon/vm/jobs/newsamples1/out.tar")
GS = {e["sha256"]: e for e in json.loads(tar("/data/lemon/vm/jobs/symcheck_gafgyt/out.tar")["features/symcheck.json"])}
NS = {e["sha256"][:6]: e for e in json.load(open(f"{MB}/rule3_pass.json"))}
draft = {}
for r in json.load(open(f"{MB}/labels_draft/all.json")):
    draft.setdefault(r["sample"], {})[int(r["address"], 16)] = r
result = {}
for group, F in (("old7", S1), ("new5", NEW)):
    for n in sorted({k.split("/")[1] for k in F if k.startswith("features/") and k.count("/") == 2}):
        vec = np.load(io.BytesIO(F[f"features/{n}/vec17.npy"]), allow_pickle=False)
        nat = np.load(io.BytesIO(F[f"features/{n}/native17.npy"]), allow_pickle=False)
        assert len(vec) <= MAX_BB and np.array_equal(vec[:, 0], nat[:, 0]) and len(set(vec[:, 0])) == len(vec), n
        funcs = json.loads(F[f"features/{n}/functions.json"])
        scored = {int(a) for a in vec[:, 0]}
        in_func = {b for _, _, bl in funcs for b in bl}
        res = {"group": group, "n_blocks": len(vec), "blocks_not_in_any_angr_function": len(scored - in_func)}
        if group == "old7":
            names = label_names(f"{ROOT}/results/samples/{n}/labels.txt"); low = {x.lower() for x in names}
            angr = []
            for fa, name, bl in funcs:
                v = [b for b in bl if b in scored]       # same as evaluate_fw.py, so old results can be reproduced
                if v:
                    angr.append({"addr": fa, "name": name, "label": int(name.lower() in low or hex(fa) in low), "conf": "clear", "cat": "", "blocks": v})
            res["angr"] = angr
        if n == "bofishy":
            res["merged"], res["note"] = res["angr"], "angr functions kept (amendment 3)"
        else:
            R = ranges(GS[n]["functions"] if group == "old7" else NS[n.split("_")[-1]]["functions"])
            if group == "old7":
                allsym = {q for r in R for q in r[2]}
                assert all(x in allsym for x in names), (n, [x for x in names if x not in allsym])
                lower_only = {q for q in allsym if q.lower() in low} - set(names)
                assert not lower_only, (n, "case-insensitive match differs", lower_only)
            inside, outside = {}, {}
            for fa, name, bl in funcs:
                for b in bl:
                    if b not in scored: continue
                    o = owner(R, b)
                    if o is None: outside.setdefault((fa, name), []).append(b)
                    else: inside.setdefault(o, set()).add(b)
            merged = []
            for i, bs in sorted(inside.items()):
                a, z, ns = R[i]
                if group == "old7":
                    hit = [q for q in ns if q in names]; lab, conf, cat, nm = int(bool(hit)), "clear", "", (hit or ns)[0]
                else:
                    d = draft[n][a]; lab, conf, cat, nm = d["label"], d["confidence"], d["category"], d["function"]
                merged.append({"addr": a, "name": nm, "label": lab, "conf": conf, "cat": cat, "blocks": sorted(bs)})
            for (fa, name), bs in outside.items():
                merged.append({"addr": fa, "name": name + " (outside symbols)", "label": 0, "conf": "clear", "cat": "outside symbol ranges", "blocks": bs})
            res["merged"] = merged
            if group == "new5":
                assert {u["addr"] for u in merged if "outside" not in u["cat"]} == set(draft[n]), n
            else:
                have = {u["name"] for u in merged if u["label"]}
                res["labelled_names_without_blocks"] = sorted(set(names) - have)
                old_bad = [u["name"] for u in res["angr"] if not u["label"] and any(owner(R, b) is not None and set(R[owner(R, b)][2]) & set(names) for b in u["blocks"])]
                res["old_benign_pieces_of_malicious_functions"] = len(old_bad)
        result[n] = res
        c = lambda k: f"{sum(u['label'] for u in res[k])}/{len(res[k])}" if k in res else "-"
        print(f"{n:30s} blocks {len(vec):6d} not in a function {res['blocks_not_in_any_angr_function']:3d} | old unit {c('angr'):>8s} | merged {c('merged'):>8s} | check {sum(u['conf'] == 'check' for u in res['merged']):2d} "
              f"| old benign pieces {res.get('old_benign_pieces_of_malicious_functions', '-')} | labelled without blocks {res.get('labelled_names_without_blocks', '-')} | outside {sum('outside' in u['cat'] for u in res['merged'])}")
s = json.dumps(result)
with open(OUT, "x") as f:                                # never overwrites
    f.write(s)
os.chmod(OUT, 0o400)
print("sha256", hashlib.sha256(s.encode()).hexdigest())
