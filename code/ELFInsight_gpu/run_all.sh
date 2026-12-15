#!/bin/bash
# usage: run_all.sh <gpu> <job> [job ...]   One GPU, jobs one after another. A failed job does not stop the next one.
# Re-running the same command resumes every job from its own last.pt. Nothing is deleted.
umask 077
cd /data/lemon/ELFInsight_gpu || exit 1
export CUDA_VISIBLE_DEVICES=$1 TMPDIR=/data/lemon/tmp
export PY=/data/lemon/venv/bin/python
gpu=$1; shift
COMMON="--device cuda --epochs 10 --log-every 2 --ckpt-min 30 --train-list lists/main_train.txt --test-list lists/main_test.txt"
for job in "$@"; do
  echo "$(date '+%m-%d %H:%M:%S') JOB START $job (GPU $gpu)"
  case "$job" in
    dr_arm|dr_mips) bash run_gpu.sh "$job" ;;
    main)           "$PY" -I dr17_gpu.py train $COMMON --out runs_gpu/main_e10 ;;
    no-structural|no-instruction|no-api)
                    "$PY" -I dr17_gpu.py train $COMMON --features "$job" --out "runs_gpu/abl_${job}_e10" ;;
    *)              echo "unknown job: $job"; false ;;
  esac
  echo "$(date '+%m-%d %H:%M:%S') JOB END $job (exit $?)"
done
echo "$(date '+%m-%d %H:%M:%S') QUEUE DONE (GPU $gpu)"
