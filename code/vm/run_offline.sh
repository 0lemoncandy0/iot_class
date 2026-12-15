#!/bin/bash
# usage: run_offline.sh <job-name> <inputs-folder>
# Boots the prepared VM with NO network device, NO GPU and NO shared folders. Inputs: read-only disk. Output: one tar file.
# The VM's system disk is opened with snapshot=on, so every change inside the VM is discarded at power-off.
set -e; umask 077; cd /data/lemon/vm; export TMPDIR=/data/lemon/tmp
job=$1; inputs=$(readlink -e "$2"); d=jobs/$job
[[ $job =~ ^[A-Za-z0-9_-]+$ ]] || { echo "bad job name"; exit 1; }
[ ! -e "$d" ] || { echo "job folder already exists: $d"; exit 1; }
mkdir -p "$d/seed"
genisoimage -quiet -f -V FEATIN -r -J -joliet-long -graft-points -o "$d/in.iso" "inputs/=$inputs" code/=code/
truncate -s 1G "$d/out.tar"
printf 'instance-id: feat-%s-%s\nlocal-hostname: feat-vm\n' "$job" "$(date +%s)" > "$d/seed/meta-data"
cat > "$d/seed/user-data" <<'UD'
#cloud-config
ssh_pwauth: false
disable_root: true
users:
  - name: analyst
    lock_passwd: true
    shell: /bin/bash
runcmd:
  - [bash, -c, "mkdir -p /mnt/in && mount -o ro,nosuid,nodev,noexec /dev/disk/by-label/FEATIN /mnt/in && bash /mnt/in/code/guest_run.sh; poweroff"]
UD
cloud-localds "$d/seed.iso" "$d/seed/user-data" "$d/seed/meta-data"
export d
# bootindex=1: always boot the Ubuntu disk, not the empty output disk
sg kvm -c 'exec timeout 60m qemu-system-x86_64 -name feat-offline -enable-kvm -cpu host -smp 4 -m 8192 -nodefaults -display none -no-reboot -sandbox on -nic none -pidfile $d/qemu.pid -serial file:$d/console.log \
 -drive file=feat-vm.qcow2,if=none,id=root,format=qcow2,snapshot=on -device virtio-blk-pci,drive=root,bootindex=1 \
 -drive file=$d/seed.iso,if=none,id=seed,format=raw,readonly=on -device virtio-blk-pci,drive=seed \
 -drive file=$d/in.iso,if=none,id=in,format=raw,readonly=on -device virtio-blk-pci,drive=in \
 -drive file=$d/out.tar,if=none,id=out,format=raw -device virtio-blk-pci,drive=out,serial=featout \
 -device virtio-rng-pci' &
job_pid=$!
sleep 60
if kill -0 $job_pid 2>/dev/null && [ ! -s "$d/console.log" ]; then
  echo "VM did not boot within 60 s; stopping it"; kill "$(cat "$d/qemu.pid")"; wait $job_pid || true; exit 1
fi
wait $job_pid
