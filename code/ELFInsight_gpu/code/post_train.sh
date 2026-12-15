#!/bin/bash
# After the training service finishes: score Bofishy with the best checkpoint and rebuild the results page.
# Started as a user service so it runs even when no Claude session is open:
#   systemd-run --user --unit=elfinsight-post --collect bash post_train.sh
cd "$(dirname "$0")" || exit 1
RUN=runs/sub480_e10
LOG=$RUN/post_train.log
until grep -q "DONE best" "$RUN/train.log" 2>/dev/null || ! systemctl --user is-active -q elfinsight-train; do
  sleep 60
done
echo "$(date '+%m-%d %H:%M:%S') training service finished" >> "$LOG"
if grep -q "DONE best" "$RUN/train.log"; then
  .venv/bin/python -I evaluate_sample.py ../ELFInsight_work/bofishy_output.elf --mal main \
    --model "$RUN/dr17_best.pt" --threads 12 --out output/eval_bofishy_trained >> "$LOG" 2>&1
else
  echo "training did not finish (no DONE line); skipping evaluation" >> "$LOG"
fi
.venv/bin/python -I build_report.py >> "$LOG" 2>&1
echo "$(date '+%m-%d %H:%M:%S') post-train steps done" >> "$LOG"
