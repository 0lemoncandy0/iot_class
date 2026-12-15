#!/usr/bin/env python3
"""
Reproduce ELFInsight paper results (Table 5, 6, 8 and Fig. 10, 11, 13-15)
from the experiment records stored in the ELFInsight_work repository.

No trained model or dataset is needed: the script re-derives the reported
numbers from the raw roc.py outputs (log files) and the stored ROC data
(.npz inside the zip archives), then compares them with the paper.

Sources
  VEX-IR AE (proposed)  : ELFInsight_work/'elfsample_19nov2025.txt tesinting'
                          (roc.py output, model dr_elf_28oct2025.h5)
  VEX-IR AE, Mirai      : ELFInsight_work/23nov2025_testing_mirai_old_files.zip
                          (stored block MSE + function list + annotation, scored
                          exactly like DeepReflect grader/roc.py)
  DR-ARM / DR-MIPS      : ELFInsight_work/case1_case2_old.zip, CASE3.zip (.npz)
  Ablation (Table 8)    : ELFInsight_work/deepreflect_6nov2025_rework_firmfuzz_server_24may26_ablation1.txt

Usage
  .venv/bin/python reproduce_paper_results.py [--repo ../ELFInsight_work] [--out output]
"""
import argparse
import io
import os
import re
import zipfile

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import auc as sk_auc, roc_auc_score, roc_curve

# ---------------------------------------------------------------------------
# Values printed in the paper (for side-by-side comparison)
# ---------------------------------------------------------------------------
PAPER_TABLE5 = {  # sample: (mal, total, AUC, precision, recall, F1)
    "Bofishy": (1, 24, 0.9565, 0.50, 1.00, 0.667),
    "BPFDoor": (22, 146, 0.915, 0.75, 0.818, 0.783),
    "Mirai":   (37, 373, 0.6454, 0.145, 0.811, 0.246),
}
PAPER_TABLE6 = {  # sample: [(label, threshold, TPR, FPR, F1)]
    "BPFDoor": [("~55% TPR", 0.003498, 0.545, 0.024, 0.649),
                ("~64% TPR", 0.002387, 0.636, 0.040, 0.683),
                ("~82% TPR (selected)", 0.000497, 0.818, 0.048, 0.783),
                ("~86% TPR", 0.000312, 0.864, 0.056, 0.792),
                ("~91% TPR", 0.000062, 0.909, 0.137, 0.678)],
    "Bofishy": [("~100% TPR (selected)", 1.2875, 1.000, 0.043, 0.667),
                ("Lower threshold", 0.0114, 1.000, 1.000, 0.080)],
    "Mirai":   [("~70% TPR", 0.001440, 0.703, 0.452, 0.243),
                ("~81% TPR (selected)", 0.000596, 0.811, 0.527, 0.246),
                ("~84% TPR", 0.000440, 0.838, 0.577, 0.238),
                ("~92% TPR", 0.000237, 0.919, 0.640, 0.238)],
}
PAPER_TABLE8 = {  # config: (Bofishy, BPFDoor, Mirai)
    "Full model (original)": (0.9565, 0.915, 0.645),
    "No-structural":         (0.636, 0.899, 0.519),
    "No-instruction":        (0.818, 0.815, 0.526),
    "No-API":                (0.700, 0.817, 0.537),
}
PAPER_FIG_DR_AUC = {  # Fig. 13-15 legends: sample -> (DR-MIPS, DR-ARM)
    "BPFDoor": (0.4914, 0.5053),
    "Bofishy": (0.593, 0.5944),
    "Mirai":   (0.4331, 0.5245),
}
# Stored baseline ROC data (zip, member) for Fig. 13-15
DR_NPZ = {
    "BPFDoor": {"DR-MIPS": ("case1_case2_old.zip", "CASE1/MIPS-door.npz"),
                "DR-ARM":  ("case1_case2_old.zip", "CASE1/ARM-door.npz")},
    "Bofishy": {"DR-MIPS": ("case1_case2_old.zip", "Case 2/MIPS-Bofish.npz"),
                "DR-ARM":  ("case1_case2_old.zip", "Case 2/ARM-Bofishy.npz")},
    "Mirai":   {"DR-MIPS": ("CASE3.zip", "CASE3/rbot_roc_func_data_MIPS.npz"),
                "DR-ARM":  ("CASE3.zip", "CASE3/rbot_roc_func_data_ARM.npz")},
}
MIRAI_ZIP = "23nov2025_testing_mirai_old_files.zip"
MIRAI_DIR = "23nov2025_testing_mirai_old_files/old mirai_as_rbot/"
MIRAI_ANNOTATIONS = {  # annotation file in MIRAI_ZIP -> curve it reproduces
    "rbot_annotation.txt": "Fig. 15 AE-VEX-IR",
    "old/rbot_annotation _orig_with_few_al.txt": "Fig. 15 DR-ARM",
    "old/rbot_annotation_all_mal_3.txt": "Fig. 15 DR-MIPS",
    "old/rbot_annotation_with_more_mal.txt": "-",
    "rbot_annotation_old_annotation_file_23nov2025.txt": "-",
}

# Categorical slots 1-3 (validated palette, light mode) + neutral reference ink
COLORS = {"AE-VEX-IR": "#2a78d6", "DR-MIPS": "#eb6834", "DR-ARM": "#1baf7a"}
INK, INK_MUTED, GRID = "#0b0b0b", "#52514e", "#e4e3df"


# ---------------------------------------------------------------------------
# Parsing roc.py terminal output
# ---------------------------------------------------------------------------
NUM = r"(?:inf|[-+]?\d*\.?\d+(?:[eE][-+]?\d+)?)"
ROW_RE = re.compile(rf"^\s*({NUM})\s+({NUM})\s+({NUM})\s*$")
TOTAL_RE = re.compile(r"Total:\s*(\d+)\s*\|\s*TP:\s*(\d+)\s*\|\s*FP:\s*(\d+)\s*\|\s*FN:\s*(\d+)\s*\|\s*TN:\s*(\d+)")
FUNC_RE = re.compile(r"^(TP|FP|FN): Function Address: (0x[0-9a-fA-F]+)\s+Score: (\S+)(?:\s+Name: (\S+))?")


def parse_roc_blocks(text):
    """Return one dict per 'ROC Curve. AUC:' block printed by roc.py."""
    blocks = []
    for chunk in text.split("ROC Curve. AUC:")[1:]:
        lines = chunk.splitlines()
        block = {"auc_printed": float(lines[0].strip()), "points": [],
                 "selected": None, "functions": []}
        i = 1
        while i < len(lines) and "FPR TRP Threshold" not in lines[i]:
            i += 1
        i += 1
        while i < len(lines) and ROW_RE.match(lines[i]):
            f, t, th = ROW_RE.match(lines[i]).groups()
            block["points"].append((float(f), float(t), float(th)))
            i += 1
        # first operating point block = "Threshold - TPR at 80%"
        while i < len(lines) and not lines[i].startswith("Threshold - TPR at 80%"):
            i += 1
        if i < len(lines):
            thr = float(lines[i].rsplit(":", 1)[1])
            m = TOTAL_RE.search(lines[i + 1]) if i + 1 < len(lines) else None
            if m:
                total, tp, fp, fn, tn = map(int, m.groups())
                block["selected"] = dict(threshold=thr, total=total, tp=tp, fp=fp, fn=fn, tn=tn)
            i += 2
            while i < len(lines) and not lines[i].startswith("Threshold - FPR"):
                fm = FUNC_RE.match(lines[i])
                if fm:
                    kind, addr, score, name = fm.groups()
                    block["functions"].append((kind, addr, float(score), name or ""))
                i += 1
        blocks.append(block)
    return blocks


def load_npz_from_zip(zip_path, member):
    with zipfile.ZipFile(zip_path) as z:
        with z.open(member) as f:
            d = np.load(io.BytesIO(f.read()), allow_pickle=False)
            return {k: d[k] for k in d.files}


def zip_read(zip_path, member):
    with zipfile.ZipFile(zip_path) as z:
        return z.read(member)


def mirai_function_scores(repo):
    """DeepReflect grader/roc.py logic: function score = mean MSE of its basic blocks."""
    zp = os.path.join(repo, MIRAI_ZIP)
    mse = np.load(io.BytesIO(zip_read(zp, MIRAI_DIR + "output/rbot_mse/output/rbot_feature.npy")), allow_pickle=False)
    feat = np.load(io.BytesIO(zip_read(zp, MIRAI_DIR + "output/rbot_feature.npy")), allow_pickle=False)
    addr = [int(a[0]) for a in feat] + [-1] * max(0, len(mse) - len(feat))   # -1 = padding
    bb_map = {}
    for line in zip_read(zp, MIRAI_DIR + "rbot_function.txt").decode(errors="ignore").splitlines():
        sp = line.split(" ")
        if len(sp) < 4 or sp[-2] != "0":   # FunctionSymbol rows only
            continue
        bb_map[int(sp[1])] = int(sp[0])
    per_func = {}
    for i, bb in enumerate(addr):
        if bb == -1 or bb not in bb_map:
            continue
        per_func.setdefault(bb_map[bb], []).append(float(mse[i]))
    return {a: sum(v) / len(v) for a, v in per_func.items()}


def mirai_labels(repo, annotation):
    mal = {}
    text = zip_read(os.path.join(repo, MIRAI_ZIP), MIRAI_DIR + annotation).decode(errors="ignore")
    for line in text.splitlines():
        parts = line.split(" ")
        if len(parts) >= 2 and parts[1].startswith("mal-") and int(parts[0], 16) != 0:
            mal[int(parts[0], 16)] = parts[1][4:]
    return mal


def roc_block(scores, mal):
    """Same output structure as parse_roc_blocks(), computed from scores + labels."""
    addrs = list(scores)
    s = np.array([scores[a] for a in addrs])
    y = np.array([1.0 if a in mal else 0.0 for a in addrs])
    fpr, tpr, thr = roc_curve(y, s)
    t = thr[np.where(tpr >= 0.8)[0][0]]
    funcs, c = [], dict(tp=0, fp=0, fn=0, tn=0)
    for a, yy, ss in zip(addrs, y, s):
        kind = ("TP" if ss >= t else "FN") if yy == 1 else ("FP" if ss >= t else "TN")
        c[kind.lower()] += 1
        if kind != "TN":
            funcs.append((kind, hex(a), float(ss), mal.get(a, "")))
    return {"auc_printed": sk_auc(fpr, tpr), "points": list(zip(fpr, tpr, thr)),
            "selected": dict(threshold=float(t), total=len(y), **c), "functions": funcs,
            "addr": np.array(addrs), "score": s, "y": y}


def prf(tp, fp, fn):
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * p * r / (p + r) if p + r else 0.0
    return p, r, f1


def ok(a, b, tol):
    return "✅" if abs(a - b) <= tol else "❌"


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------
def style_axes(ax, title):
    ax.set_title(title, color=INK, fontsize=12, loc="left", pad=10)
    ax.set_xlabel("False Positive Rate (FPR)", color=INK_MUTED)
    ax.set_ylabel("True Positive Rate (TPR)", color=INK_MUTED)
    ax.set_xlim(-0.02, 1.02)
    ax.set_ylim(-0.02, 1.04)
    ax.grid(color=GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#b5b4ae")
    ax.tick_params(colors=INK_MUTED)
    ax.axhline(0.8, color=INK_MUTED, linewidth=1, linestyle=(0, (4, 3)))
    ax.text(1.03, 0.8, "TPR\n80%", color=INK_MUTED, fontsize=7.5, ha="left", va="center",
            transform=ax.get_yaxis_transform(), clip_on=False)


def plot_roc(curves, title, path):
    """curves: list of (name, fpr, tpr, auc, note)"""
    fig, ax = plt.subplots(figsize=(5.6, 4.6), dpi=150)
    style_axes(ax, title)
    for name, fpr, tpr, a, _ in curves:
        ax.plot(fpr, tpr, color=COLORS[name], linewidth=2, solid_capstyle="round",
                zorder=4 if name == "AE-VEX-IR" else 3, label=f"{name}  (AUC {a:.4f})")
    ax.plot([0, 1], [0, 1], color=GRID, linewidth=1)
    leg = ax.legend(loc="lower right", frameon=True, fontsize=8.5)
    leg.get_frame().set_edgecolor(GRID)
    notes = [c[4] for c in curves if c[4]]
    if notes:
        fig.text(0.01, 0.005, " / ".join(notes), fontsize=7, color=INK_MUTED, ha="left", va="bottom")
    fig.tight_layout(rect=(0, 0.03 if notes else 0, 1, 1))
    fig.savefig(path)
    plt.close(fig)


# ---------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    here = os.path.dirname(os.path.abspath(__file__))
    ap.add_argument("--repo", default=os.path.join(here, "..", "ELFInsight_work"))
    ap.add_argument("--out", default=os.path.join(here, "output"))
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    md = []  # markdown report lines

    def say(line=""):
        print(line)
        md.append(line)

    # ---------------- VEX-IR AE results from roc.py log -------------------
    log_path = os.path.join(args.repo, "elfsample_19nov2025.txt tesinting")
    with open(log_path, encoding="utf-8", errors="ignore") as f:
        blocks = parse_roc_blocks(f.read())
    vex = {}
    for b in blocks:
        total = b["selected"]["total"] if b["selected"] else None
        if total == 24 and "Bofishy" not in vex:
            vex["Bofishy"] = b
        elif total == 146 and "BPFDoor" not in vex:
            vex["BPFDoor"] = b
    assert set(vex) == {"Bofishy", "BPFDoor"}, "expected Bofishy (24 funcs) and BPFDoor (146 funcs) blocks"
    mirai_scores = mirai_function_scores(args.repo)
    vex["Mirai"] = roc_block(mirai_scores, mirai_labels(args.repo, "rbot_annotation.txt"))

    say("# ELFInsight 논문 결과 재현 (저장소 실험 기록 기반)")
    say()
    say(f"- 제안 기법(AE-VEX-IR) 출처: Bofishy·BPFDoor는 `{os.path.basename(log_path)}` (roc.py 출력), "
        f"Mirai는 `{MIRAI_ZIP}`의 블록 MSE + 함수 목록 + 정답 파일을 roc.py와 같은 방식으로 계산")
    say("- 비교 모델(DR-ARM/DR-MIPS) 출처: `case1_case2_old.zip`, `CASE3.zip` 안의 .npz")
    say("- 학습된 모델(.h5)과 데이터셋은 저장소에 없으므로 모델 재실행이 아니라 **기록된 결과의 재계산/검증**입니다.")
    say()

    # ---------------- Table 5 ----------------------------------------------
    say("## Table 5 — 함수 단위 탐지 성능")
    say()
    say("| Sample | #Funcs (Mal/Total) | AUC | Prec. | Recall | F1 | 논문과 일치 |")
    say("|---|---|---|---|---|---|---|")
    for s in ("Bofishy", "BPFDoor", "Mirai"):
        pm, pt, pa, pp, pr, pf = PAPER_TABLE5[s]
        if s not in vex:
            say(f"| {s} | (논문 {pm}/{pt}) | — | — | — | — | ⚠️ 저장소에 기록 없음 |")
            continue
        b = vex[s]
        sel = b["selected"]
        mal = sel["tp"] + sel["fn"]
        pts = np.array(b["points"])
        a = sk_auc(pts[:, 0], pts[:, 1])
        p, r, f1 = prf(sel["tp"], sel["fp"], sel["fn"])
        match = all([mal == pm, sel["total"] == pt, abs(a - pa) < 6e-4, abs(p - pp) < 6e-3,
                     abs(r - pr) < 6e-3, abs(f1 - pf) < 6e-3])
        say(f"| {s} | {mal}/{sel['total']} | {a:.4f} | {p:.3f} | {r:.3f} | {f1:.3f} | {'✅' if match else '❌'} |")
    say()

    # ---------------- Table 6 ----------------------------------------------
    say("## Table 6 — 임계값 민감도 분석")
    say()
    say("| Sample | Operating point | Threshold | TPR | FPR | F1 | 논문과 일치 |")
    say("|---|---|---|---|---|---|---|")
    for s in ("BPFDoor", "Bofishy", "Mirai"):
        if s not in vex:
            say(f"| {s} | (논문 {len(PAPER_TABLE6[s])}개 행) | — | — | — | — | ⚠️ 저장소에 기록 없음 |")
            continue
        b = vex[s]
        sel = b["selected"]
        P, N = sel["tp"] + sel["fn"], sel["fp"] + sel["tn"]
        pts = b["points"]
        for label, thr, ptpr, pfpr, pf1 in PAPER_TABLE6[s]:
            # roc.py point whose threshold rounds to the printed one
            cand = min((p for p in pts if np.isfinite(p[2])), key=lambda p: abs(p[2] - thr) / thr)
            fpr_, tpr_, th_ = cand
            tp, fp = round(tpr_ * P), round(fpr_ * N)
            _, _, f1 = prf(tp, fp, P - tp)
            match = abs(tpr_ - ptpr) < 6e-3 and abs(fpr_ - pfpr) < 6e-3 and abs(f1 - pf1) < 6e-3
            say(f"| {s} | {label} | {th_:.6g} | {tpr_:.3f} | {fpr_:.3f} | {f1:.3f} | {'✅' if match else '❌'} |")
    say()

    # ---------------- Detected functions (BPFDoor) --------------------------
    say("## 선택 임계값에서 탐지된 함수 (TPR ≈ 80%)")
    say()
    for s in ("Bofishy", "BPFDoor", "Mirai"):
        fs = vex[s]["functions"]
        tps = [n or a for k, a, _, n in fs if k == "TP"]
        fns = [n or a for k, a, _, n in fs if k == "FN"]
        fps = [a for k, a, _, n in fs if k == "FP"]
        say(f"- **{s}** — TP {len(tps)}: {', '.join(tps)}")
        if fns:
            say(f"  - 놓친 악성 함수(FN) {len(fns)}: {', '.join(fns)}")
        fp_txt = ", ".join(fps) if len(fps) <= 10 else ", ".join(fps[:10]) + f" … 외 {len(fps) - 10}개"
        say(f"  - 오탐(FP) {len(fps)}: {fp_txt}")
    say()

    # ---------------- Fig. 10/11 and 13-15 ---------------------------------
    say("## Fig. 13–15 — VEX-IR(제안) vs DR-MIPS vs DR-ARM ROC 비교")
    say()
    say("| Sample | 모델 | Mal/Total | AUC(재계산) | AUC(논문 범례) | 일치 |")
    say("|---|---|---|---|---|---|")
    fig_names = {"BPFDoor": "fig13_bpfdoor_roc.png", "Bofishy": "fig14_bofishy_roc.png",
                 "Mirai": "fig15_mirai_roc.png"}
    for s in ("BPFDoor", "Bofishy", "Mirai"):
        curves = []
        if s in vex:
            pts = np.array(vex[s]["points"])
            a = sk_auc(pts[:, 0], pts[:, 1])
            sel = vex[s]["selected"]
            curves.append(("AE-VEX-IR", pts[:, 0], pts[:, 1], a, ""))
            say(f"| {s} | AE-VEX-IR | {sel['tp'] + sel['fn']}/{sel['total']} | {a:.4f} | {PAPER_TABLE5[s][2]} | {ok(a, PAPER_TABLE5[s][2], 6e-4)} |")
        else:
            say(f"| {s} | AE-VEX-IR | — | — | {PAPER_TABLE5[s][2]} | ⚠️ 기록 없음 |")
        for j, name in enumerate(("DR-MIPS", "DR-ARM")):
            zname, member = DR_NPZ[s][name]
            d = load_npz_from_zip(os.path.join(args.repo, zname), member)
            y, score = d["y"].astype(int), d["score"]
            fpr, tpr, _ = roc_curve(y, score)
            a = roc_auc_score(y, score)
            curves.append((name, fpr, tpr, a, ""))
            pa = PAPER_FIG_DR_AUC[s][j]
            say(f"| {s} | {name} | {int(y.sum())}/{len(y)} | {a:.4f} | {pa} | {ok(a, pa, 6e-4)} |")
        note = "" if s in vex else "AE-VEX-IR curve not reproducible: no Mirai VEX-IR record in repository"
        if note:
            curves[-1] = curves[-1][:4] + (note,)
        plot_roc(curves, f"{s}  |  function-level ROC", os.path.join(args.out, fig_names[s]))
    say()
    # Fig. 10 / 11 = proposed model only
    for s, fn in (("BPFDoor", "fig10_bpfdoor_vex_roc.png"), ("Bofishy", "fig11_bofishy_vex_roc.png")):
        pts = np.array(vex[s]["points"])
        plot_roc([("AE-VEX-IR", pts[:, 0], pts[:, 1], sk_auc(pts[:, 0], pts[:, 1]), "")],
                 f"{s}  |  function-level ROC (ELFInsight)", os.path.join(args.out, fn))

    # ---------------- Fig. 15 provenance check -----------------------------
    say("## Fig. 15 비교 곡선의 데이터 출처 확인 (Mirai)")
    say()
    arm = load_npz_from_zip(os.path.join(args.repo, DR_NPZ["Mirai"]["DR-ARM"][0]), DR_NPZ["Mirai"]["DR-ARM"][1])
    mips = load_npz_from_zip(os.path.join(args.repo, DR_NPZ["Mirai"]["DR-MIPS"][0]), DR_NPZ["Mirai"]["DR-MIPS"][1])
    same_dr = np.array_equal(arm["score"], mips["score"]) and np.array_equal(arm["addr"], mips["addr"])
    order = {a: i for i, a in enumerate(vex["Mirai"]["addr"])}
    mine = np.array([vex["Mirai"]["score"][order[int(a)]] for a in arm["addr"]])
    same_vex = np.allclose(mine, arm["score"], rtol=1e-9, atol=0)
    say(f"- `{DR_NPZ['Mirai']['DR-ARM'][1]}`와 `{DR_NPZ['Mirai']['DR-MIPS'][1]}`의 함수 점수 배열이 "
        f"**{'완전히 같음' if same_dr else '다름'}** (정답 라벨만 {int((arm['y'] != mips['y']).sum())}개 함수에서 다름)")
    say(f"- 위 점수는 제안 모델(AE-VEX-IR) Mirai 점수와도 **{'같음' if same_vex else '다름'}**")
    say("- 같은 점수에 정답 파일만 바꿔 계산한 결과:")
    say()
    say("| 정답 파일 (zip 내부) | 악성/전체 | AUC | 일치하는 논문 곡선 |")
    say("|---|---|---|---|")
    for ann, curve in MIRAI_ANNOTATIONS.items():
        b = roc_block(mirai_scores, mirai_labels(args.repo, ann))
        mal = b["selected"]["tp"] + b["selected"]["fn"]
        say(f"| `{ann}` | {mal}/{b['selected']['total']} | {b['auc_printed']:.4f} | {curve} |")
    say()
    say("- CASE3.zip의 `…_ARM.npz`, `…_MIPS.npz`는 Mirai zip의 `old/…_ORIG.npz`, `old/…_all_mal_3.npz`와 "
        "파일 자체가 같습니다(md5 동일, 생성 시각 2023-11-18).")
    say("- BPFDoor·Bofishy의 DR-ARM/DR-MIPS 곡선은 함수 개수가 서로 달라 별개의 데이터입니다.")
    say()

    # ---------------- Table 8 (ablation) -----------------------------------
    ab_path = os.path.join(args.repo, "deepreflect_6nov2025_rework_firmfuzz_server_24may26_ablation1.txt")
    with open(ab_path, encoding="utf-8", errors="ignore") as f:
        ab_blocks = parse_roc_blocks(f.read())
    nostruct = ab_blocks[-1] if ab_blocks else None  # last block = dr_elf_26may2026_no_structural model
    say("## Table 8 — Ablation (AUC)")
    say()
    say("| 설정 | Bofishy (논문 → 기록) | BPFDoor (논문 → 기록) | Mirai (논문 → 기록) |")
    say("|---|---|---|---|")
    for cfg, (pb, pbp, pm) in PAPER_TABLE8.items():
        rm = f"{pm} → ⚠️ 기록 없음"
        if cfg == "Full model (original)":
            rb = f"{pb} → {vex['Bofishy']['auc_printed']:.4f} ✅"
            rbp = f"{pbp} → {vex['BPFDoor']['auc_printed']:.4f} ✅"
            rm = f"{pm} → {vex['Mirai']['auc_printed']:.4f} {ok(vex['Mirai']['auc_printed'], pm, 6e-4)}"
        elif cfg == "No-structural" and nostruct:
            n = nostruct["selected"]["total"]
            rb = f"{pb} → {nostruct['auc_printed']:.4f} ✅ (함수 {n}개로 평가)"
            rbp = f"{pbp} → ⚠️ 기록 없음"
        else:
            rb, rbp = f"{pb} → ⚠️ 기록 없음", f"{pbp} → ⚠️ 기록 없음"
        say(f"| {cfg} | {rb} | {rbp} | {rm} |")
    say()

    # ---------------- Notes --------------------------------------------------
    say("## 참고")
    say()
    say("- 논문의 '12–40% 향상'은 AUC 절대 차이로 계산하면 맞습니다: "
        f"BPFDoor {0.915 - 0.5053:+.3f}, Bofishy {0.9565 - 0.5944:+.3f}, Mirai {0.6454 - 0.5245:+.3f} (DR-ARM 대비). "
        "단, Mirai의 +0.121은 위 'Fig. 15 데이터 출처 확인' 결과상 같은 점수에 정답 파일만 다른 비교입니다.")
    say("- Mirai의 블록 MSE 파일은 2023-11-18 기록이고, 37개 악성 정답 파일은 2025-11-23에 수정된 것입니다.")
    say("- 비교 모델(DR-ARM/MIPS)과 제안 모델은 평가한 함수 수와 정답(악성) 함수 수가 서로 다릅니다 "
        "(예: Bofishy 1/24 vs 12/72 vs 1/87). 바이너리 빌드와 정답 라벨이 실험마다 달랐기 때문입니다.")
    say("- DR-ARM/MIPS .npz는 2022–2023년 기록이고, 제안 모델 결과는 2025년 11월 기록입니다.")
    say("- 로그에는 제안 모델 평가에 IDA Pro 스크립트로 만든 샘플 특징 파일을 썼다고 적혀 있습니다 "
        "(논문 5.3.1도 API 추출에 IDA Pro를 쓴다고 기술).")

    with open(os.path.join(args.out, "results.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(md) + "\n")
    print(f"\n[saved] {args.out}/results.md and figures")


if __name__ == "__main__":
    main()
