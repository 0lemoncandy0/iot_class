#!/bin/bash
# All experiments for the 12/2 presentation, one model at a time (the laptop has RAM for one):
#   0. main ELFInsight training (normally already running as elfinsight-train; resumed here if it stopped early)
#   1. evaluate the main model on Bofishy
#   2. DR-ARM baseline (paper Sec. 5.4, Figs. 13-15): native-assembly features, the ARM half of the main run's
#      exact train/test subsets
#   3. extra experiment: score the downloaded Gafgyt samples (samples/gafgyt_*) with every finished model. Their
#      ground truth (labels_fixed.txt) was fixed before any scoring; it is activated here.
#   4. DR-MIPS baseline (the MIPS half), then score it on the Gafgyt samples too
# Changed on 11/29 at the user's request: the baselines train for 5 epochs (the main model has 10), the Table 8
# ablation is skipped, and the Gafgyt samples come right after DR-ARM. The learning rate depends only on the epoch
# number, so 5 epochs are exactly the first 5 of the 10-epoch run. Everything else is the same as the main run.
# A training job that stops early is resumed from its last checkpoint (up to 3 tries); finished steps are skipped,
# so this script can be restarted at any time. Start it with start_all.sh (also run at login after a reboot).
cd "$(dirname "$0")" || exit 1
MAIN=runs/sub480_e10
LOG=runs/queue.log
TRAIN=".venv-train/bin/python -I dr17_torch.py train --log-every 2 --ckpt-min 30"
MAINLISTS="--train-list $MAIN/train_files.txt --test-list $MAIN/test_files.txt"
BASE_EPOCHS=5
TRIES=3
WAIT=${QUEUE_WAIT:-60}
say() { echo "$(date '+%m-%d %H:%M:%S') $*" >> "$LOG"; }
finished() { grep -q "DONE best" "$1/train.log" 2>/dev/null; }

training_running() {   # a real python training process (not a shell that only mentions it)
  local p
  for p in $(pgrep -f "dr17_torch.py train"); do
    case "$(tr '\0' '\n' < "/proc/$p/cmdline" 2>/dev/null | head -1)" in python*|*/python*) return 0;; esac
  done
  return 1
}
wait_idle() { while training_running; do sleep "$WAIT"; done; }   # never two models at once (RAM)

evaluate() {   # $1 run dir, $2 eval name
  local res="output/eval_bofishy_$2/result.json"
  wait_idle
  if ! finished "$1"; then
    say "$1 did not finish; no evaluation"
  elif [ ! "$res" -nt "$1/dr17_best.pt" ]; then
    .venv/bin/python -I evaluate_sample.py ../ELFInsight_work/bofishy_output.elf --mal main \
      --model "$1/dr17_best.pt" --threads 12 --out "output/eval_bofishy_$2" >> "$LOG" 2>&1 \
      && say "evaluated $1 -> $2" || say "evaluation of $1 FAILED"
  fi
  .venv/bin/python -I eval_all.py >> "$LOG" 2>&1    # every finished model x every activated sample (labels.txt)
  .venv/bin/python -I build_report.py >> "$LOG" 2>&1
}

train_job() {   # $1 run dir, rest = extra args
  local out=$1 try rc; shift
  if finished "$out"; then say "$out already done"; return 0; fi
  for try in $(seq "$TRIES"); do
    wait_idle
    say "start $out (try $try/$TRIES) $*"
    systemd-inhibit --what=sleep:idle:handle-lid-switch --who=ELFInsight --why="training $out" \
      systemd-run --user --wait --collect --unit="elfinsight-$(basename "$out")" -p MemoryMax=12G -p MemorySwapMax=0 \
      --working-directory="$PWD" $TRAIN --out "$out" "$@" >> "$LOG" 2>&1
    rc=$?
    say "end $out (exit $rc)"
    finished "$out" && return 0
    sleep "$WAIT"
  done
  say "$out FAILED $TRIES times; continuing with the next job"
  return 1
}

stop_after_epoch() {   # $1 run dir, $2 epochs: stop a job started earlier with more epochs once epoch $2 is saved
  local unit; unit="elfinsight-$(basename "$1")"
  if finished "$1" || ! systemctl --user is-active -q "$unit"; then return 0; fi
  say "$1 is running; it will be stopped after epoch $2"
  while systemctl --user is-active -q "$unit"; do
    # history.csv is written before last.pt, so a newer last.pt is the checkpoint from the end of the epoch
    if grep -q "EPOCH $2 done" "$1/train.log" && [ "$1/last.pt" -nt "$1/history.csv" ] && [ ! -e "$1/last.pt.tmp" ]; then
      say "stopping $1 after epoch $2"
      systemctl --user stop "$unit"
      return 0
    fi
    sleep "${QUEUE_POLL:-10}"
  done
}

say "queue waiting for main training"
while systemctl --user is-active -q elfinsight-train; do sleep "$WAIT"; done
train_job "$MAIN" --epochs 10 --n-train 480 --n-test 120
if ! finished "$MAIN"; then say "main training did not finish; queue aborted"; exit 1; fi
stop_after_epoch runs/dr_arm $BASE_EPOCHS   # before the first evaluation, which waits until nothing is training
evaluate "$MAIN" trained

train_job runs/dr_arm  --epochs $BASE_EPOCHS $MAINLISTS --arch armel  --feat-dir native17 --normalize fit
evaluate  runs/dr_arm  dr_arm

say "extra experiment: scoring the downloaded samples"
for d in samples/gafgyt_*/; do
  if [ -f "$d/labels_fixed.txt" ] && [ ! -e "$d/labels.txt" ]; then cp "$d/labels_fixed.txt" "$d/labels.txt"; fi
done
score_samples() {   # retries only the failed ones
  local try
  wait_idle
  for try in $(seq "$TRIES"); do .venv/bin/python -I eval_all.py >> "$LOG" 2>&1 && break; done
  .venv/bin/python -I build_report.py >> "$LOG" 2>&1
  say "evaluated extra samples ($1)"
}
score_samples "untrained, main, DR-ARM"

train_job runs/dr_mips --epochs $BASE_EPOCHS $MAINLISTS --arch mipsel --feat-dir native17 --normalize fit
evaluate  runs/dr_mips dr_mips
score_samples "all models"
say "queue finished"
