#!/usr/bin/env python3
"""
ELFInsight live demo (static analysis only - the sample is never executed).

  Part 1  (paper Fig. 5, Sec. 5.3.2)
          The same operation written in x86 / ARM / MIPS / PPC assembly is lifted
          to VEX-IR with PyVEX: different assembly, the same IR operations.

  Part 2  (paper Fig. 8, Table 4)
          Basic-block features of an ELF binary (default: the Bofishy ARM sample)
          are extracted with angr/PyVEX and turned into the paper's
          17-dimensional vector (2 structural + 7 instruction + 8 API).

The original category mapping files (type/inst, type/api) are not in the
repository, so the instruction/API categories below are reconstructed from
the definitions in Sec. 5.3.2 of the paper.

Usage
  .venv/bin/python vex_ir_demo.py                       # both parts, Bofishy
  .venv/bin/python vex_ir_demo.py --part 1
  .venv/bin/python vex_ir_demo.py --part 2 --binary <elf> [--function main]
"""
import argparse
import csv
import io
import logging
import os
import contextlib

logging.disable(logging.WARNING)
import archinfo   # noqa: E402
import pyvex      # noqa: E402
import angr       # noqa: E402
import networkx as nx  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.join(HERE, "..", "ELFInsight_work")

B, D, R = "\033[1m", "\033[2m", "\033[0m"   # bold / dim / reset
HL = "\033[38;5;33m"                        # highlight (blue)

# ---------------------------------------------------------------------------
# Part 1: one operation, four ISAs
# ---------------------------------------------------------------------------
ARCHES = {
    "x86":  archinfo.ArchX86(),
    "ARM":  archinfo.ArchARMEL(),
    "MIPS": archinfo.ArchMIPS32("Iend_LE"),
    "PPC":  archinfo.ArchPPC32("Iend_BE"),
}
EXAMPLES = {
    "increment (Sec. 5.3.2)": {
        "x86":  bytes.fromhex("40"),          # inc eax
        "ARM":  bytes.fromhex("010080e2"),    # add r0, r0, #1
        "MIPS": bytes.fromhex("01004224"),    # addiu $v0, $v0, 1
        "PPC":  bytes.fromhex("38630001"),    # addi r3, r3, 1
    },
    "load byte (Fig. 5)": {
        "x86":  bytes.fromhex("0fb603"),      # movzx eax, byte ptr [ebx]
        "ARM":  bytes.fromhex("0000d1e5"),    # ldrb r0, [r1]
        "MIPS": bytes.fromhex("00008290"),    # lbu $v0, 0($a0)
        "PPC":  bytes.fromhex("88640000"),    # lbz r3, 0(r4)
    },
}


def disasm(arch, code):
    cs = arch.capstone
    return "; ".join(f"{i.mnemonic} {i.op_str}".strip() for i in cs.disasm(code, 0x1000))


def core_ops(irsb):
    """Architecture-independent view: IR operations + memory access, minus PC/flag bookkeeping."""
    ops = []
    for st in irsb.statements:
        for e in st.expressions:
            if isinstance(e, pyvex.expr.Unop | pyvex.expr.Binop | pyvex.expr.Triop | pyvex.expr.Qop):
                ops.append(e.op.replace("Iop_", ""))
            elif isinstance(e, pyvex.expr.Load):
                ops.append(f"LD{e.ty.replace('Ity_', ':')}")
    return ops


def part1():
    print(f"\n{B}=== Part 1. 같은 연산, 다른 어셈블리 → 같은 VEX-IR (논문 Fig. 5) ==={R}")
    for title, codes in EXAMPLES.items():
        print(f"\n{B}[{title}]{R}")
        for name, arch in ARCHES.items():
            irsb = pyvex.lift(codes[name], 0x1000, arch, max_inst=1, opt_level=1)
            print(f"\n  {B}{name:<4}{R} asm : {disasm(arch, codes[name])}")
            for st in irsb.statements:
                if isinstance(st, pyvex.stmt.IMark):
                    continue
                txt = st.pp_str(arch=arch, tyenv=irsb.tyenv)
                # registers that are pure bookkeeping (pc, x86 flag thunk) are dimmed
                dim = any(r in txt for r in ("cc_op", "cc_dep", "cc_ndep", "pc", "eip", "ip ="))
                hit = any(k in txt for k in ("Add", "LDle", "LDbe", "8Uto32", "Sub"))
                color = D if dim and not hit else (HL if hit else "")
                print(f"        {color}{txt}{R}")
            print(f"        {B}→ 핵심 연산: {', '.join(core_ops(irsb)) or '-'}{R}")
    print(f"\n{D}레지스터 이름(eax / r0 / $v0 / r3)은 GET/PUT 오프셋으로, 연산은 Add32·LD 같은 공통 연산으로 바뀝니다.{R}")


# ---------------------------------------------------------------------------
# Part 2: 17-dimensional feature vector (Table 4)
# ---------------------------------------------------------------------------
FEATURES = (["offspring", "betweenness"]
            + ["arithmetic", "branch", "comparison", "cond_ctrl_flow", "data_movement", "register", "memory"]
            + ["api_file", "api_config", "api_datatype", "api_encryption", "api_memory",
               "api_network", "api_process", "api_register"])

# Reconstructed from Sec. 5.3.2 (original type/api/*.txt not in repository)
API_CATEGORIES = {
    "api_file": "open openat creat read pread write pwrite close fopen fdopen freopen fclose fread fwrite fgets "
                "fputs fputc putc getc fgetc getchar ungetc puts printf fprintf vprintf vfprintf dprintf putchar "
                "fflush fseek fseeko ftell ftello rewind feof ferror clearerr fileno perror unlink unlinkat remove "
                "rename renameat stat fstat lstat fstatat xstat fxstat lxstat statfs fstatfs lseek truncate "
                "ftruncate mkdir mkdirat rmdir opendir fdopendir readdir closedir scandir chmod fchmod chown "
                "fchown access faccessat realpath readlink symlink link fsync fcntl flock dup dup2 dup3 pipe "
                "pipe2 mkstemp tmpfile umask utime utimes utimensat syslog openlog closelog",
    "api_config": "getenv secure_getenv setenv unsetenv putenv sysconf pathconf uname gethostname sethostname "
                  "getuid geteuid getgid getegid setuid setgid setgroups getgroups getpwnam getpwuid getgrnam "
                  "getgrgid getlogin getrlimit setrlimit time gettimeofday clock_gettime localtime gmtime "
                  "mktime strftime ctime tzset setlocale getopt getopt_long nl_langinfo sysinfo",
    "api_datatype": "strlen strnlen strcpy stpcpy strncpy stpncpy strcat strncat strcmp strncmp strcasecmp "
                    "strncasecmp strstr strcasestr strchr strrchr strchrnul strpbrk strspn strcspn strtok strtok_r "
                    "strsep strdup strndup strerror strerror_r atoi atol atoll atof strtol strtoul strtoll "
                    "strtoull strtod strtof strtold strtoimax strtoumax sprintf snprintf vsprintf vsnprintf "
                    "asprintf vasprintf sscanf vsscanf toupper tolower isalpha isdigit isspace iconv "
                    "ctype_b_loc ctype_tolower_loc ctype_toupper_loc mbstowcs wcstombs mbrtowc wcrtomb",
    "api_encryption": "md5 md5_init md5_update md5_final sha1 sha256 sha512 aes_encrypt aes_decrypt rc4 crypt "
                      "crypt_r evp_encryptinit evp_decryptinit evp_digestinit rand srand random srandom "
                      "rand_r drand48 getrandom arc4random",
    "api_memory": "malloc calloc realloc reallocarray free memcpy memmove memset memcmp memchr memrchr memmem "
                  "mempcpy bzero explicit_bzero mmap munmap mprotect mremap posix_memalign aligned_alloc "
                  "memalign valloc brk sbrk alloca",
    "api_network": "socket socketpair connect bind listen accept accept4 send recv sendto recvfrom sendmsg recvmsg "
                   "setsockopt getsockopt getsockname getpeername shutdown inet_addr inet_aton inet_ntoa "
                   "inet_pton inet_ntop htons ntohs htonl ntohl gethostbyname gethostbyname_r gethostbyaddr "
                   "getaddrinfo freeaddrinfo getnameinfo gai_strerror getservbyname select pselect poll ppoll "
                   "epoll_create epoll_create1 epoll_ctl epoll_wait if_nametoindex getifaddrs freeifaddrs fdelt",
    "api_process": "fork vfork clone execve execv execvp execvpe execl execlp execle system popen pclose kill "
                   "killpg raise exit _exit _Exit abort atexit waitpid wait wait3 wait4 waitid setsid setpgid "
                   "getpid getppid getpgrp signal sigaction sigprocmask sigemptyset sigfillset sigaddset "
                   "sigdelset sigismember sigsuspend alarm sleep usleep nanosleep pause prctl daemon chdir "
                   "fchdir chroot posix_spawn posix_spawnp pthread_create pthread_join pthread_detach "
                   "pthread_exit pthread_kill pthread_mutex_lock pthread_mutex_unlock sched_yield nice",
    "api_register": "ioctl ptrace iopl ioperm syscall",
}
API_LOOKUP = {fn: cat for cat, names in API_CATEGORIES.items() for fn in names.split()}


def api_category(name):
    """Map an import name to its category; folds glibc variants (__printf_chk, lstat64, putc_unlocked, ...)."""
    n = name.split("@")[0].lower()
    candidates = [n]
    base = n.lstrip("_")
    for suffix in ("_chk", "_unlocked", "64", "_r", "_time64"):
        if base.endswith(suffix) and base[: -len(suffix)]:
            candidates.append(base[: -len(suffix)])
    candidates.append(base)
    if base.startswith("isoc99_"):          # __isoc99_sscanf -> sscanf
        candidates.append(base[len("isoc99_"):])
    for c in candidates:
        if c in API_LOOKUP:
            return API_LOOKUP[c]
    return None


def block_vector(irsb, offspring, betweenness, api_names):
    v = dict.fromkeys(FEATURES, 0.0)
    v["offspring"], v["betweenness"] = float(offspring), float(betweenness)
    for st in irsb.statements:
        if isinstance(st, pyvex.stmt.Put):
            v["data_movement"] += 1                                   # PUT  (register write)
        elif isinstance(st, pyvex.stmt.WrTmp):
            v["register"] += 1                                        # t_n = ...
        elif isinstance(st, (pyvex.stmt.Store, pyvex.stmt.StoreG, pyvex.stmt.LoadG, pyvex.stmt.CAS, pyvex.stmt.LLSC)):
            v["memory"] += 1
        elif isinstance(st, pyvex.stmt.Exit):
            v["cond_ctrl_flow"] += 1                                  # if (guard) goto
        for e in st.expressions:
            if isinstance(e, pyvex.expr.Get):
                v["data_movement"] += 1                               # GET  (register read)
            elif isinstance(e, pyvex.expr.Load):
                v["memory"] += 1
            elif hasattr(e, "op") and isinstance(e.op, str):
                op = e.op[4:]
                if op.startswith("Cmp") or op.startswith("CasCmp"):
                    v["comparison"] += 1
                elif op.startswith(("Add", "Sub", "Mul", "Div", "Mod", "And", "Or", "Xor", "Not", "Shl", "Shr", "Sar")):
                    v["arithmetic"] += 1
    if irsb.jumpkind in ("Ijk_Boring", "Ijk_Call", "Ijk_Ret"):
        v["branch"] += 1                                              # Goto at block end
    for name in api_names:
        cat = api_category(name)
        if cat:
            v[cat] += 1
    return v


def part2(binary, focus, out_csv):
    print(f"\n{B}=== Part 2. 기본 블록 17차원 특징 추출 (논문 Fig. 8, Table 4) ==={R}")
    proj = angr.Project(binary, auto_load_libs=False)
    print(f"  파일: {os.path.basename(binary)}  |  아키텍처: {proj.arch.name}  |  정적 분석만 수행 (실행 안 함)")
    with contextlib.redirect_stdout(io.StringIO()):
        cfg = proj.analyses.CFGFast(normalize=True)
    g = nx.DiGraph()
    for n in cfg.graph.nodes():
        for s in n.successors:
            g.add_edge(n.addr, s.addr)
    bet = nx.betweenness_centrality(g, normalized=True) if g.number_of_nodes() else {}
    funcs = proj.kb.functions

    rows = []
    for node in cfg.graph.nodes():
        if node.size == 0:
            continue
        irsb = proj.factory.block(node.addr, size=node.size).vex
        apis = []
        if irsb.jumpkind == "Ijk_Call":
            for s in node.successors:
                f = funcs.function(addr=s.addr)
                if f is not None:
                    apis.append(f.name)
        func = funcs.floor_func(node.addr)
        v = block_vector(irsb, len(node.successors), bet.get(node.addr, 0.0), apis)
        rows.append({"function": func.name if func else "?", "block": hex(node.addr), "apis": ";".join(apis), **v})
    rows.sort(key=lambda r: int(r["block"], 16))
    print(f"  기본 블록 {len(rows)}개, 함수 {len({r['function'] for r in rows})}개")

    # --- one function in detail (Fig. 8 style)
    sel = [r for r in rows if r["function"] == focus]
    if sel:
        print(f"\n  {B}[{focus}] 함수의 블록별 특징 벡터{R}")
        short = ["offs", "betw", "arith", "brnch", "cmp", "cond", "move", "reg", "mem",
                 "file", "conf", "dtype", "enc", "mem", "net", "proc", "reg"]
        print("  " + f"{'block':<9}" + "".join(f"{s:>6}" for s in short) + "   APIs")
        print(f"  {D}{'':<9}{'구조(2)':>12}{'명령어 유형(7)':>40}{'API 범주(8)':>44}{R}")
        for r in sel:
            vals = "".join(f"{r[f]:>6.3f}" if f == "betweenness" else f"{int(r[f]):>6d}" for f in FEATURES)
            print(f"  {r['block']:<9}{vals}   {HL}{r['apis']}{R}")

    # --- function-level summary (what the AE scores, Eq. 1 averages per function)
    print(f"\n  {B}함수별 합계 (상위 API 사용 함수){R}")
    agg = {}
    for r in rows:
        a = agg.setdefault(r["function"], {"blocks": 0, **dict.fromkeys(FEATURES, 0.0)})
        a["blocks"] += 1
        for f in FEATURES:
            a[f] += r[f]
    api_cols = [f for f in FEATURES if f.startswith("api_")]
    top = sorted(agg.items(), key=lambda kv: -sum(kv[1][c] for c in api_cols))[:6]
    for name, a in top:
        used = ", ".join(f"{c[4:]}={int(a[c])}" for c in api_cols if a[c]) or "-"
        print(f"  {name:<24} blocks={a['blocks']:<4} API: {used}")

    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=["function", "block", "apis"] + FEATURES)
        w.writeheader()
        w.writerows(rows)
    print(f"\n  {D}전체 블록 특징 저장: {out_csv}{R}")
    print(f"  {D}* 명령어/API 범주 매핑은 논문 5.3.2 정의로 재구성 (원본 type/ 매핑 파일은 저장소에 없음){R}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--part", choices=["1", "2", "all"], default="all")
    ap.add_argument("--binary", default=os.path.join(REPO, "bofishy_output.elf"))
    ap.add_argument("--function", default="main")
    ap.add_argument("--out", default=os.path.join(HERE, "output"))
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    if args.part in ("1", "all"):
        part1()
    if args.part in ("2", "all"):
        stem = os.path.basename(args.binary).split(".")[0]
        part2(args.binary, args.function, os.path.join(args.out, f"{stem}_features17.csv"))


if __name__ == "__main__":
    main()
