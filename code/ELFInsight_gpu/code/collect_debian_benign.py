#!/usr/bin/env python3
"""
Collect benign ELF binaries from Debian 12 (bookworm) for the ELFInsight training set.

Mirrors the paper's "Linux distribution binaries" part (Sec. 5.1.1, Table 3: ARM 1000, MIPS 1000)
and applies the paper's filtering (Sec. 5.1.2):
  1. duplicate removal by MD5
  2. size filter: 1 KB <= size <= 5 MB
  3. ELF validation: header parses, expected architecture, executable or shared object

The same randomly ordered package list (fixed seed) is used for every architecture, so most
binaries have a counterpart in the other architecture. At most --per-package ELFs are kept
from one package. Binaries are only stored, never executed.

Output
  <out>/<arch>/<package>__<file>__<md5[:8]>.elf
  <out>/manifest.csv       one row per kept binary
  <out>/processed.txt      packages already handled (the script resumes from here)

Usage
  .venv/bin/python -I collect_debian_benign.py --out ../dataset/benign_debian --per-arch 1000
"""
import argparse
import csv
import hashlib
import lzma
import os
import random
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed

from elftools.elf.elffile import ELFFile

MIRROR = "http://deb.debian.org/debian"
SUITE = "bookworm"
ARCHES = {  # debian arch -> (ELF e_machine, EI_CLASS, EI_DATA)
    "armel":  ("EM_ARM", 1, 1),
    "mipsel": ("EM_MIPS", 1, 1),
}
MIN_SIZE, MAX_SIZE = 1024, 5 * 1024 * 1024
# Paper: "common system utilities, libraries, and applications used in embedded Linux environments"
KEEP_SECTIONS = {"admin", "utils", "net", "libs", "shells", "web", "httpd", "comm", "mail", "misc", "database"}
MAX_DEB_SIZE = 30 * 1024 * 1024
UA = "elf-dataset-collector/1.0"
lock = threading.Lock()


def log(msg):
    with lock:
        print(time.strftime("%H:%M:%S"), msg, flush=True)


def fetch(url, dest=None, tries=3):
    for i in range(tries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": UA})
            with urllib.request.urlopen(req, timeout=60) as r:
                if dest is None:
                    return r.read()
                with open(dest, "wb") as f:
                    shutil.copyfileobj(r, f)
                return dest
        except Exception as e:  # network hiccup: retry with backoff
            if i == tries - 1:
                raise
            time.sleep(2 * (i + 1))


def parse_packages(text):
    pkgs = {}
    for stanza in text.split("\n\n"):
        d = {}
        for line in stanza.splitlines():
            if line and not line[0].isspace() and ":" in line:
                k, v = line.split(":", 1)
                d[k] = v.strip()
        if "Package" in d and "Filename" in d:
            pkgs[d["Package"]] = d
    return pkgs


def load_index(arch, cache_dir):
    path = os.path.join(cache_dir, f"Packages_{SUITE}_{arch}.xz")
    if not os.path.exists(path):
        fetch(f"{MIRROR}/dists/{SUITE}/main/binary-{arch}/Packages.xz", path)
    with lzma.open(path, "rt", encoding="utf-8", errors="replace") as f:
        return parse_packages(f.read())


def candidate(p, arch):
    name = p["Package"]
    if p.get("Architecture") != arch:
        return False
    if p.get("Section", "").split("/")[-1] not in KEEP_SECTIONS:   # also drops contrib/non-free
        return False
    if "/" in p.get("Section", ""):
        return False
    if name.endswith(("-dbg", "-dbgsym", "-doc", "-data", "-common")) or name.startswith(("linux-", "firmware-")):
        return False
    return int(p.get("Size", "0")) <= MAX_DEB_SIZE


def elf_check(path, machine, ei_class, ei_data):
    """Return e_type ('ET_EXEC' / 'ET_DYN') if the file is a valid ELF of the wanted arch, else None."""
    try:
        with open(path, "rb") as f:
            head = f.read(6)
            if head[:4] != b"\x7fELF" or head[4] != ei_class or head[5] != ei_data:
                return None
            f.seek(0)
            elf = ELFFile(f)
            if elf["e_machine"] != machine or elf["e_type"] not in ("ET_EXEC", "ET_DYN"):
                return None
            list(elf.iter_segments())          # integrity: program headers parse
            if elf.num_sections():
                list(elf.iter_sections())      # integrity: section headers parse
            return elf["e_type"]
    except Exception:
        return None


def process_package(pkg, arch, work_dir, per_package):
    """Download one .deb, extract it, return list of (tmp_path, path_in_pkg, e_type)."""
    machine, ei_class, ei_data = ARCHES[arch]
    tmp = tempfile.mkdtemp(prefix=f"{arch}_", dir=work_dir)
    deb = os.path.join(tmp, "pkg.deb")
    fetch(f"{MIRROR}/{pkg['Filename']}", deb)
    with open(deb, "rb") as f:
        if hashlib.sha256(f.read()).hexdigest() != pkg.get("SHA256"):
            shutil.rmtree(tmp, ignore_errors=True)
            raise ValueError("SHA256 mismatch")
    root = os.path.join(tmp, "x")
    subprocess.run(["dpkg-deb", "-x", deb, root], check=True, capture_output=True)
    found = []
    for dp, _, files in os.walk(root):
        for fn in sorted(files):
            p = os.path.join(dp, fn)
            if os.path.islink(p) or not os.path.isfile(p):
                continue
            size = os.path.getsize(p)
            if not (MIN_SIZE <= size <= MAX_SIZE):
                continue
            et = elf_check(p, machine, ei_class, ei_data)
            if et:
                found.append((p, os.path.relpath(p, root), et))
    # prefer programs (bin/sbin) over libraries, deterministic order
    found.sort(key=lambda t: (0 if "/bin/" in "/" + t[1] or "/sbin/" in "/" + t[1] else 1, t[1]))
    return tmp, found


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", required=True)
    ap.add_argument("--per-arch", type=int, default=1000)
    ap.add_argument("--per-package", type=int, default=3)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()

    out = os.path.abspath(args.out)
    cache = os.path.join(out, ".cache")
    work = os.path.join(out, ".work")
    for d in [cache, work] + [os.path.join(out, a) for a in ARCHES]:
        os.makedirs(d, exist_ok=True)

    manifest_path = os.path.join(out, "manifest.csv")
    processed_path = os.path.join(out, "processed.txt")
    fields = ["arch", "file", "md5", "sha256", "size", "e_type", "package", "version", "section", "path_in_package"]
    seen_md5, count = set(), {a: 0 for a in ARCHES}
    if os.path.exists(manifest_path):
        with open(manifest_path) as f:
            for r in csv.DictReader(f):
                seen_md5.add(r["md5"])
                count[r["arch"]] += 1
    excluded_path = os.path.join(out, "excluded.csv")     # binaries angr could not analyse
    if os.path.exists(excluded_path):
        with open(excluded_path) as f:
            seen_md5.update(r["md5"] for r in csv.DictReader(f))
    processed = set()
    if os.path.exists(processed_path):
        processed = set(open(processed_path).read().split())

    indexes = {a: load_index(a, cache) for a in ARCHES}
    common = sorted(set.intersection(*[{n for n, p in idx.items() if candidate(p, a)} for a, idx in indexes.items()]))
    random.Random(args.seed).shuffle(common)
    log(f"candidate packages present in all of {list(ARCHES)}: {len(common)}  already: {count}")

    mf = open(manifest_path, "a", newline="")
    writer = csv.DictWriter(mf, fieldnames=fields)
    if mf.tell() == 0:
        writer.writeheader()
    pf = open(processed_path, "a")

    def done():
        return all(c >= args.per_arch for c in count.values())

    jobs = [(name, a) for name in common for a in ARCHES if f"{a}:{name}" not in processed]
    stats = {"pkgs": 0, "errors": 0, "dup": 0}
    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        it = iter(jobs)
        running = {}

        def submit_next():
            for name, a in it:
                if count[a] >= args.per_arch:
                    continue
                running[ex.submit(process_package, indexes[a][name], a, work, args.per_package)] = (name, a)
                return True
            return False

        for _ in range(args.workers * 2):
            submit_next()
        while running and not done():
            fut = next(as_completed(running))
            name, a = running.pop(fut)
            pkg = indexes[a][name]
            try:
                tmp, found = fut.result()
            except Exception as e:
                stats["errors"] += 1
                log(f"[skip] {a}:{name}: {e}")
                submit_next()
                continue
            kept = 0
            try:
                for path, rel, et in found:
                    if kept >= args.per_package or count[a] >= args.per_arch:
                        break
                    data = open(path, "rb").read()
                    md5 = hashlib.md5(data).hexdigest()
                    if md5 in seen_md5:
                        stats["dup"] += 1
                        continue
                    seen_md5.add(md5)
                    fname = f"{name}__{os.path.basename(rel)}__{md5[:8]}.elf"
                    shutil.copyfile(path, os.path.join(out, a, fname))
                    writer.writerow({"arch": a, "file": f"{a}/{fname}", "md5": md5,
                                     "sha256": hashlib.sha256(data).hexdigest(), "size": len(data), "e_type": et,
                                     "package": name, "version": pkg.get("Version", ""),
                                     "section": pkg.get("Section", ""), "path_in_package": rel})
                    count[a] += 1
                    kept += 1
            finally:
                shutil.rmtree(tmp, ignore_errors=True)
            mf.flush()
            pf.write(f"{a}:{name}\n")
            pf.flush()
            stats["pkgs"] += 1
            if stats["pkgs"] % 25 == 0:
                log(f"packages={stats['pkgs']} kept={count} dup={stats['dup']} errors={stats['errors']}")
            submit_next()
        for f in running:
            f.cancel()

    mf.close()
    pf.close()
    shutil.rmtree(work, ignore_errors=True)
    log(f"DONE kept={count} packages={stats['pkgs']} duplicates_removed={stats['dup']} errors={stats['errors']}")
    log(f"manifest: {manifest_path}")


if __name__ == "__main__":
    sys.exit(main())
