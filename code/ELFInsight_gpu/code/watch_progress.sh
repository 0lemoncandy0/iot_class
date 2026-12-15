#!/bin/bash
# Wait for the next training/queue event, print it, and exit (one event per run).
# Events: an epoch finished, a model finished, the queue started/ended a job or evaluated, or training stopped.
cd "$(dirname "$0")" || exit 1
events() {   # timestamped event lines from all logs, oldest first (so "tail" below shows the newest events)
  cat runs/*/train.log runs/queue.log 2>/dev/null | grep -E "^[0-9]{2}-[0-9]{2} [0-9:]{8} .*(EPOCH [0-9]+ done|DONE best|queue (finished|aborted|started)|(start|end) runs/|evaluated |FAILED|autostart refused|extra experiment|resumed from)" | sort -s -k1,2
}
n0=$(events | wc -l)
while true; do
  n=$(events | wc -l)
  if [ "$n" -gt "$n0" ]; then
    events | tail -n $((n - n0))
    exit 0
  fi
  if ! pgrep -f "dr17_torch.py train" >/dev/null && ! systemctl --user is-active -q elfinsight-queue; then
    echo "ALERT: no training process is running and the queue is not active"
    tail -3 runs/queue.log 2>/dev/null
    exit 2
  fi
  sleep 30
done
