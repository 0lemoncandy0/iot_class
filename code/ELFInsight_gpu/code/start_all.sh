#!/bin/bash
# Start, or resume after a crash / reboot, every experiment in run_queue.sh. Safe to run any number of times.
# elfinsight-autostart.service runs this at login. Progress and refusals are written to runs/queue.log.
#   stop everything : systemctl --user stop elfinsight-queue 'elfinsight-*'
#   no autostart    : systemctl --user disable elfinsight-autostart
cd "$(dirname "$0")" || exit 1
LOG=runs/queue.log
say() { echo "$(date '+%m-%d %H:%M:%S') $*" >> "$LOG"; echo "$*"; }
if tail -n 1 "$LOG" 2>/dev/null | grep -q "queue finished"; then echo "all experiments are finished"; exit 0; fi
if systemctl --user is-active -q elfinsight-queue; then echo "queue already running"; exit 0; fi
# The Xen boot entry leaves dom0 8 GB of RAM and 2 vCPUs; training there would only be OOM-killed.
mem=$(awk '/MemTotal/ {print int($2 / 1024)}' /proc/meminfo)
if [ "$(cat /sys/hypervisor/type 2>/dev/null)" = xen ] || [ "$mem" -lt 14000 ]; then
  say "autostart refused: Xen boot or too little RAM (${mem} MB). Boot plain Ubuntu: sudo grub-reboot Ubuntu && sudo reboot"
  exit 0
fi
systemd-run --user --unit=elfinsight-queue --collect --working-directory="$PWD" \
  systemd-inhibit --what=sleep:idle:handle-lid-switch --who=ELFInsight --why="experiment queue" bash "$PWD/run_queue.sh" \
  && say "queue started by start_all.sh"
