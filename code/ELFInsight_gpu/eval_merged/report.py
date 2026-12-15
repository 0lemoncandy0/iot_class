"""Read-only report: every sample, model and seed."""
import csv, numpy as np
E = "/data/lemon/ELFInsight_gpu/eval_merged"
T = {(r["unit"], r["order"], r["sample"], r["run"]): r for r in csv.DictReader(open(f"{E}/summary.csv"))}
S = sorted({k[2] for k in T}); G = [s for s in S if s.startswith("gaf")]; M = [s for s in S if s.startswith("mirai")]; U = [s for s in S if s.startswith("tsu")]
JOBS = {"main": "main", "dr_arm": "dr_arm", "dr_mips": "dr_mips", "no-structural": "abl_no-structural", "no-instruction": "abl_no-instruction", "no-api": "abl_no-api"}
R480 = {k: [f"{v}_e10"] + ([f"{v}_s2027_e10", f"{v}_s2028_e10"] if k in ("main", "dr_arm", "dr_mips") else []) for k, v in JOBS.items()}
MG = 'merged'
R16 = {k: f"full_{k}_s2026_e10" for k in JOBS}; RF = {k: f"fw_{k}_s2026_e10" for k in JOBS}
def g(unit, s, r, f="auc", o=None): return float(T[(unit, o or ("laptop" if s in G or s == "bofishy" else "vm"), s, r)][f])
def mean(unit, ss, r, f="auc", o=None): return float(np.mean([g(unit, s, r, f, o) for s in ss]))
if __name__ == "__main__":
    print("### Gafgyt mean AUC: old unit -> merged unit")
    for r in ("untrained", "untrained_fwnorm"): print(f"{r:20s} {mean('angr', G, r):.4f} -> {mean('merged', G, r):.4f} | P/R/F1@80 merged {mean('merged', G, r, 'precision_80'):.3f}/{mean('merged', G, r, 'recall_80'):.3f}/{mean('merged', G, r, 'f1_80'):.3f} (old F1 {mean('angr', G, r, 'f1_80'):.3f})")
    for k in JOBS:
        for nm, rs in (("480", R480[k]), ("1600", [R16[k]]), ("FirmAE", [RF[k]])):
            o = [mean("angr", G, r) for r in rs]; n = [mean("merged", G, r) for r in rs]; v = [mean("merged", G, r, o="vm") for r in rs]
            print(f"{k:15s}{nm:7s} old {' '.join(f'{x:.4f}' for x in o)} -> merged {' '.join(f'{x:.4f}' for x in n)} (mean {np.mean(n):.4f}; VM order {' '.join(f'{x:.4f}' for x in v)}) | F1 old {np.mean([mean('angr', G, r, 'f1_80') for r in rs]):.3f} merged {np.mean([mean('merged', G, r, 'f1_80') for r in rs]):.3f} | beats untrained {sum(g('merged', s, rs[0]) > g('merged', s, 'untrained') for s in G)}/6 fwnorm {sum(g('merged', s, rs[0]) > g('merged', s, 'untrained_fwnorm') for s in G)}/6")
    print("\n### New samples, AUC (VM order); nocheck = 'check' functions left out")
    for s in M + U:
        x = T[("merged", "vm", s, "untrained")]; y = T[("merged_nocheck", "vm", s, "untrained")]
        print(f"\n{s}  malicious/total {x['malicious']}/{x['functions']}  (nocheck {y['malicious']}/{y['functions']})")
        for r in ("untrained", "untrained_fwnorm"): print(f"  {r:20s} {g('merged', s, r):.4f}  nocheck {g('merged_nocheck', s, r):.4f}  P/R/F1 {g('merged', s, r, 'precision_80'):.3f}/{g('merged', s, r, 'recall_80'):.3f}/{g('merged', s, r, 'f1_80'):.3f}")
        for k in JOBS:
            print(f"  {k:15s} 480 {' '.join(f'{g(MG, s, r):.4f}' for r in R480[k]):22s} | 1600 {g('merged', s, R16[k]):.4f} | FirmAE {g('merged', s, RF[k]):.4f} nocheck {g('merged_nocheck', s, RF[k]):.4f} | FirmAE P/R/F1 {g('merged', s, RF[k], 'precision_80'):.3f}/{g('merged', s, RF[k], 'recall_80'):.3f}/{g('merged', s, RF[k], 'f1_80'):.3f}")
    print("\n### Group means: FirmAE (merged unit)")
    for nm, ss in (("Gafgyt 6", G), ("Mirai 3", M), ("Tsunami 2", U), ("all 11", G + M + U)):
        print(nm, "| untrained", f"{mean('merged', ss, 'untrained'):.4f}", "fwnorm", f"{mean('merged', ss, 'untrained_fwnorm'):.4f}", "|", " ".join(f"{k} {mean('merged', ss, RF[k]):.4f}" for k in JOBS))
        print("    480 seeds main", [round(mean('merged', ss, r), 4) for r in R480['main']], "1600 main", round(mean('merged', ss, R16['main']), 4), "| main > untrained (FirmAE)", sum(g('merged', s, RF['main']) > g('merged', s, 'untrained') for s in ss), "> fwnorm", sum(g('merged', s, RF['main']) > g('merged', s, 'untrained_fwnorm') for s in ss), "of", len(ss))
    print("\n### FirmAE main at TPR 70/80/90: mean TPR, FPR, F1")
    for nm, ss in (("Gafgyt", G), ("Mirai", M), ("Tsunami", U)):
        print(nm, [tuple(round(mean('merged', ss, RF['main'], f'{f}_{t}'), 3) for f in ("tpr", "fpr", "f1")) for t in (70, 80, 90)])
    print("\n### Gafgyt per sample (merged): malicious/total, untrained, fwnorm, FirmAE main/DR-ARM/DR-MIPS | old unit FirmAE main")
    for s in G: print(f"{s:28s} {T[('merged','laptop',s,'untrained')]['malicious']}/{T[('merged','laptop',s,'untrained')]['functions']} {g('merged',s,'untrained'):.4f} {g('merged',s,'untrained_fwnorm'):.4f} | " + " ".join(f"{g('merged', s, RF[k]):.4f}" for k in JOBS) + f" | {g('angr', s, RF['main']):.4f}")
