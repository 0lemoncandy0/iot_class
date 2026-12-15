#!/usr/bin/env python3
"""Static feature extraction inside the offline VM. Input files are only parsed, never executed.

  run_extract.py <inputs> <out>
    inputs/<name>/sample.elf   or   inputs/<name>/sample.zip (password: zip_password.txt next to it, or in inputs/)
    out/<name>/vec17.npy, native17.npy (N x 18, column 0 = block address), functions.json, meta.json
Uses the project's own extract_one / native_matrix / functions_of. Each file is processed twice, in separate
processes, to check that the result is repeatable. No part of the binary itself is written to <out>.
"""
import hashlib, importlib.util, json, os, subprocess, sys, time

HERE = os.path.dirname(os.path.abspath(__file__))
TMP = os.environ.get("TMPDIR", "/work/tmp")
MAX_BYTES = 50 * 1024 * 1024


def _load(name):
    spec = importlib.util.spec_from_file_location(name, os.path.join(HERE, name + ".py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def child(elf, out):
    import numpy as np
    _, vec, _ = _load("extract_dataset").extract_one(elf)
    native = _load("extract_native").native_matrix(elf, vec)
    funcs = _load("evaluate_sample").functions_of(elf)
    os.makedirs(out, exist_ok=True)
    np.save(os.path.join(out, "vec17.npy"), vec)
    np.save(os.path.join(out, "native17.npy"), native)
    with open(os.path.join(out, "functions.json"), "w") as f:
        json.dump([[int(a), str(n), [int(b) for b in bl]] for a, n, bl in funcs], f)


def get_bytes(d, root):
    elf, zp = os.path.join(d, "sample.elf"), os.path.join(d, "sample.zip")
    if os.path.exists(elf):
        data = open(elf, "rb").read(MAX_BYTES + 1)
    else:
        import pyzipper
        pw = None
        for p in (os.path.join(d, "zip_password.txt"), os.path.join(root, "zip_password.txt")):
            if os.path.exists(p):
                pw = open(p, "rb").read().rstrip(b"\r\n")
                break
        with pyzipper.AESZipFile(zp) as z:
            members = [m for m in z.infolist() if not m.is_dir()]
            if len(members) != 1 or members[0].file_size > MAX_BYTES:
                raise ValueError(f"expected one file of at most 50 MB in the zip, found {len(members)}")
            with z.open(members[0], pwd=pw) as f:
                data = f.read(MAX_BYTES + 1)
    if len(data) > MAX_BYTES or data[:4] != b"\x7fELF":
        raise ValueError("not an ELF file, or larger than 50 MB")
    return data


def digest(d):
    return {f: hashlib.sha256(open(os.path.join(d, f), "rb").read()).hexdigest()
            for f in ("vec17.npy", "native17.npy", "functions.json")}


def main(root, out):
    failed = 0
    for name in sorted(n for n in os.listdir(root) if os.path.isdir(os.path.join(root, n))):
        t0, d, o = time.time(), os.path.join(root, name), os.path.join(out, name)
        tmp = os.path.join(TMP, "input.elf")
        try:
            data = get_bytes(d, root)
            fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
            with os.fdopen(fd, "wb") as f:
                f.write(data)
            runs = []
            for k, target in enumerate((o, os.path.join(TMP, "repeat"))):
                r = subprocess.run([sys.executable, "-I", os.path.abspath(__file__), "--child", tmp, target],
                                   capture_output=True, text=True, timeout=1200)
                if r.returncode:
                    raise RuntimeError(f"run {k + 1}: " + r.stderr.strip()[-400:])
                runs.append(digest(target))
            same = runs[0] == runs[1]
            meta = {"name": name, "sha256": hashlib.sha256(data).hexdigest(), "size": len(data),
                    "repeatable": same, "digests": runs[0], "seconds": round(time.time() - t0, 1)}
            with open(os.path.join(o, "meta.json"), "w") as f:
                json.dump(meta, f, indent=1)
            print(f"== OK {name} repeatable={same} {meta['seconds']}s", flush=True)
        except Exception as e:
            failed += 1
            print(f"== FAILED {name}: {type(e).__name__}: {e}", flush=True)
        finally:
            if os.path.exists(tmp):
                os.remove(tmp)
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    if sys.argv[1] == "--child":
        child(sys.argv[2], sys.argv[3])
    else:
        main(sys.argv[1], sys.argv[2])
