#!/usr/bin/env python3
"""
Evaluate every finished model on every malware sample (static analysis only; samples are never executed).

  samples/<name>/sample.elf     the malware binary
  samples/<name>/labels.txt     ground truth, fixed BEFORE scoring: one malicious function name or 0x address per line
  runs/<run>/train.log          a run counts as finished when it has a "DONE best" line; its dr17_best.pt is used
  "untrained"                   control: the main run's initial weights (seed 2026)

Results: output/evals/<sample>/<run>/result.json (+ function_scores.csv, roc.png). Existing results are skipped,
so a sample added later is evaluated with all finished models on the next call. The queue calls this between
training jobs: an evaluation needs about 3-4 GB and must not run next to a training job (RAM).

Usage
  .venv/bin/python -I eval_all.py            (refuses to run while a training job is active)
"""
import glob
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))


def training_active():
    """True if a python process runs dr17_torch.py train (a shell that only mentions it does not count)."""
    for p in glob.glob("/proc/[0-9]*/cmdline"):
        try:
            argv = open(p, "rb").read().decode(errors="ignore").split("\0")
        except OSError:
            continue
        if os.path.basename(argv[0]).startswith("python") and "train" in argv \
                and any(os.path.basename(a) == "dr17_torch.py" for a in argv):
            return True
    return False


def main():
    if training_active() and "--force" not in sys.argv:
        print("a training job is running; evaluation skipped (RAM). Use --force to override.")
        return
    os.chdir(HERE)
    runs = sorted(os.path.basename(d) for d in glob.glob("runs/*")
                  if os.path.exists(f"{d}/dr17_best.pt") and "DONE best" in open(f"{d}/train.log").read())
    runs.append("untrained")
    samples = sorted(os.path.basename(d) for d in glob.glob("samples/*")
                     if os.path.exists(f"{d}/sample.elf") and os.path.exists(f"{d}/labels.txt"))
    failed = 0
    for s in samples:
        for r in runs:
            out = f"output/evals/{s}/{r}"
            if os.path.exists(f"{out}/result.json"):
                continue
            model = "untrained" if r == "untrained" else f"runs/{r}/dr17_best.pt"
            cmd = [sys.executable, "-I", "evaluate_sample.py", f"samples/{s}/sample.elf", "--labels",
                   f"samples/{s}/labels.txt", "--model", model, "--threads", "12", "--out", out]
            p = subprocess.run(cmd, capture_output=True, text=True)
            auc = [l for l in p.stdout.splitlines() if "ROC AUC" in l]
            failed += not (p.returncode == 0 and auc)
            print(f"{s:20s} {r:22s} {'ok ' + auc[0].strip() if p.returncode == 0 and auc else 'FAILED ' + p.stderr.strip()[-200:]}",
                  flush=True)
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
