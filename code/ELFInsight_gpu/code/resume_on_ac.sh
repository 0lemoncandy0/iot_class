#!/bin/bash
# Resume the paused training process ($1) once AC power has been online for 20 s.
PID=$1
ok=0
while kill -0 "$PID" 2>/dev/null; do
  if [ "$(cat /sys/class/power_supply/AC/online)" = "1" ]; then ok=$((ok + 1)); else ok=0; fi
  if [ "$ok" -ge 4 ]; then
    kill -CONT "$PID"
    echo "$(date '+%m-%d %H:%M:%S') AC online, resumed PID $PID (battery $(cat /sys/class/power_supply/BAT0/capacity)%)" >> /home/bob/iot_presentation/reproduction/runs/queue.log
    exit 0
  fi
  sleep 5
done
