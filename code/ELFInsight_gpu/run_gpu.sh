#!/bin/bash
# DR-ARM and DR-MIPS, 10 epochs each, on one GPU (one after the other).
#   bash run_gpu.sh            both models
#   bash run_gpu.sh dr_arm     one model
# Running the same command again resumes from runs_gpu/<name>/last.pt. Other Python: PY=/path/to/python bash run_gpu.sh
cd "$(dirname "$0")" || exit 1
PY=${PY:-python3}
"$PY" -c 'import sys, torch
ok = torch.cuda.is_available()
print("torch", torch.__version__, "| GPU:", torch.cuda.get_device_name(0) if ok else "not available")
sys.exit(0 if ok else 1)' || { echo "PyTorch cannot use a GPU here; nothing was started."; exit 1; }
[ $# -eq 0 ] && set -- dr_arm dr_mips
for job in "$@"; do
  case "$job" in
    dr_arm)  arch=armel;;
    dr_mips) arch=mipsel;;
    *) echo "unknown model: $job (use dr_arm or dr_mips)"; exit 1;;
  esac
  "$PY" dr17_gpu.py train --device cuda --epochs 10 --log-every 2 --ckpt-min 30 --out "runs_gpu/${job}_e10" \
    --train-list lists/main_train.txt --test-list lists/main_test.txt \
    --arch "$arch" --feat-dir native17 --normalize fit || { echo "$job failed"; exit 1; }
done
echo "all done: runs_gpu/"
