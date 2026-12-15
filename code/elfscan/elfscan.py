#!/usr/bin/env python3
"""elfscan: rank the functions of one 32-bit ARM or MIPS ELF file by how badly the ELFInsight autoencoder
reconstructs them. Higher score = more suspicious. The file is never executed.

  1. Static feature extraction runs inside the offline VM (vm/run_offline.sh): no network, no GPU.
  2. This host reads only the feature arrays, never the sample, and scores them on the CPU.
     Function score = mean block reconstruction error (MSE over the 17 features) of its basic blocks.

  elfscan.py FILE [--password-file P] [--model NAME] [--top N] [--json OUT]
  elfscan.py --from-tar TAR [--name NAME] [--model NAME] [--top N]     re-score an earlier VM job, no VM run

FILE is a raw ELF, or a password-protected zip (then --password-file is needed; the VM unpacks it).
Output is a ranking only. No threshold is applied, because a threshold would need benign calibration.
"""
import argparse, hashlib, importlib.util, io, json, os, secrets, shutil, struct, subprocess, sys, tarfile, time
import numpy as np

ROOT = "/data/lemon"
ELF_DIR = f"{ROOT}/ELFInsight_gpu"
RUN_OFFLINE = f"{ROOT}/vm/run_offline.sh"
JOBS = f"{ROOT}/vm/jobs"
WORK = f"{ROOT}/tmp/elfscan"
DEFAULT_MODEL = "fw_main_s2026_e10"
MAX_BYTES = 50 * 1024 * 1024  # same limit as the VM extractor
MAX_BB = 18000                # blocks per sample the model was trained with
ARCH = {8: "MIPS", 40: "ARM"}  # e_machine values


def die(msg):
    sys.exit(f"elfscan: {msg}")


def check_elf_header(path):
    """Read only the 20-byte ELF header. Returns the architecture name, or dies with the reason."""
    with open(path, "rb") as f:
        head = f.read(20)
    if len(head) < 20 or head[:4] != b"\x7fELF":
        die("not an ELF file")
    bits, endian = head[4], head[5]
    if endian not in (1, 2):
        die("unknown ELF byte order")
    machine = struct.unpack("<H" if endian == 1 else ">H", head[18:20])[0]
    if bits != 1 or machine not in ARCH:
        die(f"unsupported file: the model was trained on 32-bit ARM and MIPS only "
            f"(class={bits}, machine={machine})")
    return ARCH[machine]


def vm_extract(src, password_file, job):
    """Copy the input into a job folder and run the offline VM extractor. Returns the path of out.tar."""
    inputs = f"{WORK}/{job}/inputs"
    folder = f"{inputs}/sample"
    os.makedirs(folder)
    if src.endswith(".zip"):
        if not password_file:
            die("a zip needs --password-file")
        shutil.copy(src, f"{folder}/sample.zip")
        shutil.copy(password_file, f"{folder}/zip_password.txt")
    else:
        shutil.copy(src, f"{folder}/sample.elf")
    print(f"[vm] offline extraction, job {job} (no network, no GPU, sample not executed)", flush=True)
    r = subprocess.run(["bash", RUN_OFFLINE, job, inputs])
    tar = f"{JOBS}/{job}/out.tar"
    if r.returncode or not os.path.exists(tar):
        die(f"VM job {job} failed (exit {r.returncode}); its folder is kept for inspection: {JOBS}/{job}")
    return tar


def read_features(tar_path, name):
    """Read the three feature files for one sample straight from the VM output tar (nothing is unpacked to disk)."""
    want = ("vec17.npy", "functions.json", "meta.json")
    got = {}
    with tarfile.open(tar_path) as t:
        for m in t:
            parts = m.name.removeprefix("./").split("/")
            if m.isfile() and len(parts) == 3 and parts[0] == "features" and parts[1] == name \
                    and parts[2] in want and m.size < 200_000_000:
                got[parts[2]] = t.extractfile(m).read()
    missing = [w for w in want if w not in got]
    if missing:
        die(f"no features for '{name}' in {tar_path} (missing {missing}); the VM run log is in the same tar")
    return {"vec17": np.load(io.BytesIO(got["vec17.npy"]), allow_pickle=False),
            "functions": json.loads(got["functions.json"]),
            "meta": json.loads(got["meta.json"])}


def load_model(name):
    import torch
    path = f"{ELF_DIR}/runs_gpu/{name}/dr17_best.pt"
    if not os.path.exists(path):
        die(f"no trained model '{name}' ({path})")
    spec = importlib.util.spec_from_file_location("dr17_torch", f"{ELF_DIR}/code/dr17_torch.py")
    dr = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(dr)
    ck = torch.load(path, map_location="cpu", weights_only=False, mmap=True)
    cols = ck.get("cols", list(range(dr.N_FEAT)))
    model = dr.DR17(n_feat=len(cols))
    model.load_state_dict(ck["model"])
    model.eval()
    mx = np.asarray(ck["maximum"], np.float32)[cols]
    return torch, model, cols, mx


def score(feats, bundle):
    """Return (ranked functions, blocks scored, blocks in sample)."""
    torch, model, cols, mx = bundle
    vec = feats["vec17"]
    k = min(len(vec), MAX_BB)
    x = np.zeros((MAX_BB, len(cols)), np.float32)
    x[:k] = vec[:k, 1:][:, cols]
    x /= mx
    with torch.no_grad():
        y = model(torch.from_numpy(x[None]))[0].numpy()
    err = ((x - y) ** 2).mean(axis=1)
    block_mse = {int(a): float(err[i]) for i, a in enumerate(vec[:k, 0].astype(np.int64))}
    rows = []
    for addr, name, blocks in feats["functions"]:
        vals = [block_mse[b] for b in blocks if b in block_mse]
        if vals:
            rows.append({"addr": int(addr), "name": name, "blocks": len(vals), "score": float(np.mean(vals))})
    rows.sort(key=lambda r: -r["score"])
    return rows, k, len(vec)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("file", nargs="?", help="ELF file, or a password-protected zip containing one")
    ap.add_argument("--password-file", help="zip password file (zip input only)")
    ap.add_argument("--from-tar", help="re-score features from an earlier VM output tar")
    ap.add_argument("--name", default="sample", help="sample folder name inside the tar (with --from-tar)")
    ap.add_argument("--model", default=DEFAULT_MODEL, help="trained model folder under runs_gpu/")
    ap.add_argument("--top", type=int, default=10)
    ap.add_argument("--json", help="also write the full ranking to this file")
    a = ap.parse_args()

    if a.from_tar:
        feats = read_features(a.from_tar, a.name)
        source = f"{a.from_tar} ({a.name})"
        sha = "-"
    else:
        if not a.file:
            ap.error("give a file, or --from-tar")
        if not os.path.isfile(a.file):
            die(f"no such file: {a.file}")
        if os.path.getsize(a.file) > MAX_BYTES:
            die("file larger than 50 MB")
        arch = None if a.file.endswith(".zip") else check_elf_header(a.file)
        print(f"[host] input ok: {arch or 'zip (architecture not checked; only raw ELF headers are checked)'}",
              flush=True)
        with open(a.file, "rb") as f:
            sha = hashlib.sha256(f.read()).hexdigest()
        os.makedirs(WORK, exist_ok=True)
        job = "elfscan-" + time.strftime("%Y%m%d%H%M%S") + "-" + secrets.token_hex(3)
        tar = vm_extract(a.file, a.password_file, job)
        feats = read_features(tar, "sample")
        source = os.path.basename(a.file)
        shutil.rmtree(f"{WORK}/{job}", ignore_errors=True)  # copy of the input (contains the sample)
        shutil.rmtree(f"{JOBS}/{job}", ignore_errors=True)  # VM job folder (in.iso holds the sample)
        print(f"[vm] done, features read from the VM output", flush=True)

    print(f"[host] scoring with {a.model} on CPU", flush=True)
    rows, scored, total = score(feats, load_model(a.model))
    meta = feats["meta"]

    print()
    print(f"sample   : {source}")
    print(f"sha256   : {sha}")
    print(f"model    : {a.model}")
    print(f"blocks   : {scored} of {total} scored" + ("  (sample has more than 18,000 blocks; the rest is ignored)"
                                                       if total > MAX_BB else ""))
    print(f"functions: {len(rows)} ranked")
    print("note     : static analysis only; the file was not executed")
    print()
    print(f"{'rank':>4}  {'addr':<10}{'function':<34}{'blocks':>6}  {'score':>10}")
    for i, r in enumerate(rows[:a.top], 1):
        print(f"{i:>4}  {hex(r['addr']):<10}{r['name'][:33]:<34}{r['blocks']:>6}  {r['score']:>10.5f}")
    if a.json:
        with open(a.json, "w") as f:
            json.dump({"sample": source, "sha256": sha, "model": a.model, "meta": meta,
                       "blocks_scored": scored, "blocks_total": total,
                       "ranking": [{**r, "addr": hex(r["addr"])} for r in rows]}, f, indent=1)
        print(f"\nfull ranking: {a.json}")


if __name__ == "__main__":
    main()
