#!/bin/bash
# usage: run_full.sh <gpu> <seed> [job ...]     Full benign dataset (1,601 train / 399 validation). ONE GPU, jobs one after another.
# Same settings as run_all.sh / run_seeds.sh except the file lists (and --out). Output: runs_gpu/full_<job>_s<seed>_e10
# Re-running the same command resumes each job from its own last.pt; finished jobs are skipped. Nothing is deleted.
umask 077
cd /data/lemon/ELFInsight_gpu || exit 1
export CUDA_VISIBLE_DEVICES=$1 TMPDIR=/data/lemon/tmp
PY=/data/lemon/venv/bin/python
gpu=$1; seed=$2; shift 2
[ $# -eq 0 ] && set -- main dr_arm dr_mips no-structural no-instruction no-api
COMMON="--device cuda --epochs 10 --log-every 10 --ckpt-min 15 --train-list lists/full_train.txt --test-list lists/full_test.txt --seed $seed"
for job in "$@"; do
  out="runs_gpu/full_${job}_s${seed}_e10"
  case "$job" in
    main)    extra="" ;;
    dr_arm)  extra="--arch armel --feat-dir native17 --normalize fit" ;;
    dr_mips) extra="--arch mipsel --feat-dir native17 --normalize fit" ;;
    no-structural|no-instruction|no-api) extra="--features $job" ;;
    *) echo "unknown job: $job"; continue ;;
  esac
  if grep -qs "DONE best" "$out/train.log"; then echo "already finished: $out"; continue; fi
  echo "$(date '+%m-%d %H:%M:%S') JOB START $job seed=$seed (GPU $gpu)"
  "$PY" -I dr17_gpu.py train $COMMON $extra --out "$out"
  echo "$(date '+%m-%d %H:%M:%S') JOB END $job seed=$seed (exit $?)"
done
echo "$(date '+%m-%d %H:%M:%S') QUEUE DONE (GPU $gpu)"
