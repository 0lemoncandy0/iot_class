#!/usr/bin/env python3
"""
Architecture-specific ("DR-style") block features for the DR-ARM / DR-MIPS baselines (paper Sec. 5.4, Figs. 13-15).

The paper's baselines are DeepReflect-style models trained per architecture on features taken from the native
assembly instead of VEX-IR. The authors' exact feature definition is not in their repository, so this file
reconstructs it with the same 17-slot layout as vec17:

  cols 1-2   structural: offspring, betweenness          (copied from vec17, same CFG)
  cols 3-9   instruction categories counted on the NATIVE instructions (capstone) of the same block:
             arithmetic, branch, comparison, cond_ctrl_flow, data_movement, register (register operands), memory
  cols 10-17 API categories                               (copied from vec17, same import names)

Only the instruction slots differ from vec17. Blocks are the same and in the same order (same addresses), so a
DR model and an ELFInsight model see the same binary split the same way. No CFG is rebuilt: the binary is loaded
and each block address from vec17 is disassembled. Samples are analysed statically only.

Usage
  .venv/bin/python -I extract_native.py --lists runs/sub480_e10/train_files.txt runs/sub480_e10/test_files.txt
  (writes dataset/benign_debian/native17/<arch>/<stem>.npy next to vec17/)
"""
import argparse
import logging
import os
import re
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
INST = ["arithmetic", "branch", "comparison", "cond_ctrl_flow", "data_movement", "register", "memory"]

# ----------------------------------------------------------------------------- ARM
ARM_CONDS = {"eq", "ne", "cs", "hs", "cc", "lo", "mi", "pl", "vs", "vc", "hi", "ls", "ge", "lt", "gt", "le", "al"}
ARM_ARITH = {"add", "adc", "sub", "sbc", "rsb", "rsc", "mul", "mla", "mls", "umull", "umlal", "smull", "smlal",
             "sdiv", "udiv", "and", "orr", "orn", "eor", "bic", "lsl", "lsr", "asr", "ror", "rrx", "neg", "clz",
             "qadd", "qsub", "smulbb", "smlabb", "rev", "rbit", "bfi", "bfc", "ubfx", "sbfx"}
ARM_MOVE = {"mov", "mvn", "movw", "movt", "uxtb", "uxth", "sxtb", "sxth", "uxtab", "uxtah", "sxtab", "sxtah",
            "adr", "mrs", "msr", "vmov", "cpy"}
ARM_CMP = {"cmp", "cmn", "tst", "teq"}
ARM_BRANCH = ["blx", "bx", "bl", "b"]           # longest first
ARM_REG = re.compile(r"\b(r\d{1,2}|sb|sl|fp|ip|sp|lr|pc)\b")


def _arm_split(m):
    """'addne' -> ('add', 'ne'), 'subs' -> ('sub', ''), 'bls' -> ('b', 'ls'), 'bl' -> ('bl', '')."""
    m = m.split(".")[0]
    for base in sorted(ARM_ARITH | ARM_MOVE | ARM_CMP | set(ARM_BRANCH), key=len, reverse=True):
        if m.startswith(base):
            rest = m[len(base):]
            if rest.startswith("s") and rest[1:] in ARM_CONDS | {""}:
                rest = rest[1:]
            if rest in ARM_CONDS | {""}:
                return base, rest
    return m, ""


def arm_counts(insns):
    c = dict.fromkeys(INST, 0)
    for i in insns:
        m, ops = i.mnemonic.lower(), i.op_str.lower()
        c["register"] += len(ARM_REG.findall(ops))
        if m in ("cbz", "cbnz"):
            c["cond_ctrl_flow"] += 1
            continue
        if m.startswith(("ldr", "str", "ldm", "stm", "push", "pop", "swp", "ldrex", "strex", "vldr", "vstr", "vpush", "vpop")):
            c["memory"] += 1
            if m.startswith(("pop", "ldm")) and "pc" in ops:
                c["branch"] += 1
            continue
        base, cond = _arm_split(m)
        if base in ARM_BRANCH:
            c["cond_ctrl_flow" if cond and cond != "al" else "branch"] += 1
        elif base in ARM_CMP:
            c["comparison"] += 1
        elif base in ARM_ARITH:
            c["arithmetic"] += 1
        elif base in ARM_MOVE:
            c["data_movement"] += 1
            if base == "mov" and ops.startswith("pc"):
                c["branch"] += 1
    return c


# ----------------------------------------------------------------------------- MIPS
MIPS_ARITH = {"add", "addu", "addi", "addiu", "sub", "subu", "mul", "mult", "multu", "div", "divu", "madd", "maddu",
              "msub", "msubu", "and", "andi", "or", "ori", "xor", "xori", "nor", "sll", "srl", "sra", "sllv", "srlv",
              "srav", "rotr", "rotrv", "clz", "clo", "negu", "neg", "not", "seb", "seh", "wsbh", "ext", "ins"}
MIPS_MOVE = {"move", "li", "lui", "mfhi", "mflo", "mthi", "mtlo", "movn", "movz", "mfc0", "mtc0", "mfc1", "mtc1", "rdhwr"}
MIPS_CMP = {"slt", "sltu", "slti", "sltiu", "c.eq.s", "c.lt.s", "c.le.s", "c.eq.d", "c.lt.d", "c.le.d"}
MIPS_BR = {"j", "jal", "jr", "jalr", "b", "bal", "jr.hb", "jalr.hb"}
MIPS_COND = {"beq", "bne", "beqz", "bnez", "bgez", "bgtz", "blez", "bltz", "bgezal", "bltzal", "beql", "bnel",
             "bgezl", "bgtzl", "blezl", "bltzl", "bc1t", "bc1f", "teq", "tne"}
MIPS_MEM_PREFIX = ("lw", "sw", "lb", "sb", "lh", "sh", "ld", "sd", "ll", "sc", "lwc1", "swc1", "ldc1", "sdc1", "pref")
MIPS_REG = re.compile(r"\$\w+")


def mips_counts(insns):
    c = dict.fromkeys(INST, 0)
    for i in insns:
        m, ops = i.mnemonic.lower(), i.op_str.lower()
        c["register"] += len(MIPS_REG.findall(ops))
        if m in MIPS_COND:
            c["cond_ctrl_flow"] += 1
        elif m in MIPS_BR:
            c["branch"] += 1
        elif m in MIPS_CMP:
            c["comparison"] += 1
        elif m.startswith(MIPS_MEM_PREFIX):
            c["memory"] += 1
        elif m in MIPS_ARITH:
            c["arithmetic"] += 1
        elif m in MIPS_MOVE:
            c["data_movement"] += 1
    return c


# ----------------------------------------------------------------------------- per binary
def native_matrix(binary, vec):
    """vec: vec17 array (N x 18) of this binary -> native17 array (N x 18), same rows."""
    logging.disable(logging.WARNING)
    import angr
    proj = angr.Project(binary, auto_load_libs=False)
    arch = proj.arch.name.lower()
    counter = arm_counts if "arm" in arch else mips_counts
    out = np.array(vec, dtype=np.float64, copy=True)
    for r in range(len(out)):
        addr = int(out[r, 0])
        try:
            insns = proj.factory.block(addr).capstone.insns
        except Exception:
            insns = []
        c = counter(insns)
        out[r, 3:10] = [c[k] for k in INST]
    return out


def native_path(vec_path):
    return vec_path.replace(f"{os.sep}vec17{os.sep}", f"{os.sep}native17{os.sep}")


def binary_path(vec_path):
    ds = vec_path.split(f"{os.sep}vec17{os.sep}")[0]
    arch, fn = vec_path.split(f"{os.sep}vec17{os.sep}")[1].split(os.sep)
    return os.path.join(ds, arch, fn[:-4] + ".elf")


def child(vec_path):
    vec = np.load(vec_path)
    out = native_matrix(binary_path(vec_path), vec)
    dst = native_path(vec_path)
    os.makedirs(os.path.dirname(dst), exist_ok=True)
    np.save(dst + ".tmp.npy", out)
    os.replace(dst + ".tmp.npy", dst)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--lists", nargs="+", help="files with one vec17 .npy path per line")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--child", help=argparse.SUPPRESS)
    args = ap.parse_args()
    if args.child:
        child(args.child)
        return
    paths = []
    for lst in args.lists:
        paths += [l.strip() for l in open(lst) if l.strip()]
    todo = [p for p in dict.fromkeys(paths) if not os.path.exists(native_path(p))]
    print(f"{time.strftime('%H:%M:%S')} {len(paths)} listed, {len(todo)} to extract", flush=True)

    def work(p):
        r = subprocess.run([sys.executable, "-I", os.path.abspath(__file__), "--child", p],
                           capture_output=True, text=True, timeout=1800, preexec_fn=lambda: os.nice(15))
        return p, r.returncode, (r.stderr.strip().splitlines() or [""])[-1][:160]

    t0, n, bad = time.time(), 0, 0
    with ThreadPoolExecutor(args.workers) as ex:
        for fut in as_completed([ex.submit(work, p) for p in todo]):
            p, rc, err = fut.result()
            n += 1
            if rc:
                bad += 1
                print(f"  FAIL {os.path.basename(p)}: {err}", flush=True)
            if n % 50 == 0 or n == len(todo):
                print(f"{time.strftime('%H:%M:%S')} {n}/{len(todo)} failed={bad} {(time.time() - t0) / 60:.0f}m", flush=True)


if __name__ == "__main__":
    main()
