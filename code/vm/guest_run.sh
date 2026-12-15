#!/bin/bash
# Runs as root inside the offline VM; the extraction itself runs as the unprivileged user "analyst".
# All output goes to /work/out/run.log (returned with the results). Short status lines also go to the serial console,
# which is reopened for every line because the login prompt on ttyS0 hangs up terminals that are already open.
mkdir -p /work/out /work/tmp
exec > /work/out/run.log 2>&1 < /dev/null
say() { echo "== $*"; { echo "== $*" > /dev/ttyS0; } 2>/dev/null || true; }
systemctl stop serial-getty@ttyS0.service 2>/dev/null
say "OFFLINE RUN START"
say "network interfaces: $(ls /sys/class/net | paste -sd' ')"
if timeout 3 bash -c '</dev/tcp/1.1.1.1/53' 2>/dev/null; then say "internet: REACHABLE, stopping"; poweroff; exit 1; else say "internet: blocked"; fi
cp -r /mnt/in/code/reproduction /mnt/in/code/ELFInsight_work /work/ && chmod -R a+rX /work/reproduction /work/ELFInsight_work
mkdir -p /work/out/features && chown analyst /work/out/features
mount -t tmpfs -o size=1g,noexec,nosuid,nodev,mode=0700,uid=$(id -u analyst) tmpfs /work/tmp
runuser -u analyst -- env -i HOME=/work/tmp TMPDIR=/work/tmp PATH=/usr/bin:/bin /opt/feat/bin/python -I /work/reproduction/run_extract.py /mnt/in/inputs /work/out/features
say "extraction exit code: $?"
grep -E '^== (OK|FAILED)' /work/out/run.log | while read -r l; do say "${l#== }" > /dev/null; done
say "writing output"
tar -cf /dev/disk/by-id/virtio-featout -C /work/out . ; rc=$?
sync
say "OFFLINE RUN END (tar exit $rc)"
