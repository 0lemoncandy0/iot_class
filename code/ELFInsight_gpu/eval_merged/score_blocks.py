#!/usr/bin/env python3
"""Step 1: block reconstruction errors (same steps as evaluate_fw.py). CPU only; reads features, never a sample file.
  score_blocks.py <part> <parts>     -> block_mse/<run>.npz with one float32 array per "<sample>|<order>", in the order of the sample's vec17 rows"""
import csv, glob, importlib.util, io, os, sys, tarfile, time
import numpy as np
import torch

ROOT = "/data/lemon/ELFInsight_gpu"
OUT, LAP, MAX_BB = f"{ROOT}/eval_merged/block_mse", f"{ROOT}/results/output/evals", 18000
spec = importlib.util.spec_from_file_location("dr17_torch", f"{ROOT}/code/dr17_torch.py")
dr = importlib.util.module_from_spec(spec); spec.loader.exec_module(dr)
part, parts = int(sys.argv[1]), int(sys.argv[2])
torch.set_num_threads(24)
os.makedirs(OUT, exist_ok=True)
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
runs = ["untrained", "untrained_fwnorm"] + sorted(os.path.basename(os.path.dirname(p)) for p in glob.glob(f"{ROOT}/runs_gpu/*_e10/dr17_best.pt"))
for r in runs[2:]:
    assert "DONE best" in open(f"{ROOT}/runs_gpu/{r}/train.log").read(), r
assert len(runs) == 26
t0 = time.time()
for run in runs[part::parts]:
    dst = f"{OUT}/{run}.npz"
    if os.path.exists(dst):
        print(run, "already done", flush=True); continue
    ck = {} if run.startswith("untrained") else torch.load(f"{ROOT}/runs_gpu/{run}/dr17_best.pt", map_location="cpu", weights_only=False, mmap=True)
    cols = ck.get("cols", list(range(dr.N_FEAT)))
    torch.manual_seed(2026)
    model = dr.DR17(n_feat=len(cols))
    if ck:
        model.load_state_dict(ck["model"])
    model.eval()
    if run == "untrained_fwnorm":
        mx = np.load(f"{ROOT}/runs_gpu/fw_main_s2026_e10/normalize_max.npy").astype(np.float32)
    elif "maximum" in ck:
        mx = np.asarray(ck["maximum"], np.float32)
    else:
        mx = np.load(f"{ROOT}/data/benign_debian/normalize_vec17_max.npy").astype(np.float32)[cols]
    assert mx.shape == (len(cols),)
    feat, res = ck.get("feat_dir", "vec17"), {}
    for n, s in S.items():
        for o, idx in s["order"].items():
            f = s[feat][idx]
            x = np.zeros((MAX_BB, len(cols)), np.float32); x[:len(f)] = f[:, 1:][:, cols]; x /= mx
            with torch.no_grad():
                y = model(torch.from_numpy(x[None]))[0].numpy()
            e = ((x - y) ** 2).mean(axis=1)[:len(f)]
            back = np.empty_like(e); back[idx] = e
            assert np.isfinite(back).all()
            res[f"{n}|{o}"] = back
    np.savez(dst + ".tmp.npz", **res); os.replace(dst + ".tmp.npz", dst)
    print(f"{run:30s} {len(res)} arrays  {time.time() - t0:.0f}s", flush=True)
    del model, ck
print("PART DONE", part)
