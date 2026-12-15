#!/bin/bash
# usage: run_seeds.sh <gpu> <model>:<seed> [...]   model = main | dr_arm | dr_mips
# Same settings as run_all.sh / run_gpu.sh except --seed and --out. Output: runs_gpu/<model>_s<seed>_e10 (seed 2026 = <model>_e10).
# Re-running the same command resumes every job from its own last.pt. Nothing is deleted.
umask 077
cd /data/lemon/ELFInsight_gpu || exit 1
export CUDA_VISIBLE_DEVICES=$1 TMPDIR=/data/lemon/tmp
PY=/data/lemon/venv/bin/python
gpu=$1; shift
COMMON="--device cuda --epochs 10 --log-every 2 --ckpt-min 30 --train-list lists/main_train.txt --test-list lists/main_test.txt"
for job in "$@"; do
  model=${job%%:*}; seed=${job##*:}
  echo "$(date '+%m-%d %H:%M:%S') JOB START $model seed=$seed (GPU $gpu)"
  case "$model" in
    main)    extra="" ;;
    dr_arm)  extra="--arch armel --feat-dir native17 --normalize fit" ;;
    dr_mips) extra="--arch mipsel --feat-dir native17 --normalize fit" ;;
    *)       echo "unknown model: $model"; continue ;;
  esac
  "$PY" -I dr17_gpu.py train $COMMON $extra --seed "$seed" --out "runs_gpu/${model}_s${seed}_e10"
  echo "$(date '+%m-%d %H:%M:%S') JOB END $model seed=$seed (exit $?)"
done
echo "$(date '+%m-%d %H:%M:%S') QUEUE DONE (GPU $gpu)"
