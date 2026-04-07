#!/usr/bin/env bash
set -euo pipefail

# Cargo runner compatibility: ignore trailing artifact args.
# shellcheck disable=SC2034
cargo_args=("$@")

timeout_seconds="${AXIOM_QEMU_TIMEOUT_SECONDS:-90}"
if ! [[ "$timeout_seconds" =~ ^[0-9]+$ ]] || [[ "$timeout_seconds" -le 0 ]]; then
  timeout_seconds=90
fi

smp_cores="${AXIOM_QEMU_SMP:-$(nproc)}"
if ! [[ "$smp_cores" =~ ^[0-9]+$ ]] || [[ "$smp_cores" -le 0 ]]; then
  smp_cores=1
fi

tcg_thread_mode="multi"
if [[ "${AXIOM_QEMU_TCG_THREAD:-}" == "single" ]]; then
  tcg_thread_mode="single"
fi

qemu_accel="${AXIOM_QEMU_ACCEL:-auto}"
qemu_cpu="qemu64"
accel_args=("-accel" "tcg,thread=${tcg_thread_mode}")
if [[ "$qemu_accel" == "kvm" ]] || [[ "$qemu_accel" == "auto" && -e "/dev/kvm" ]]; then
  accel_args=("-accel" "kvm")
  qemu_cpu="host"
fi

profile="debug"
if [[ "${AXIOM_BOOT_PROFILE:-}" == "release" ]]; then
  profile="release"
fi

boot_image="target/x86_64-unknown-none/${profile}/bootimage-axiom.bin"
weights="axiom_weights.img"
serial_log="axiom_serial.log"
debug_log="qemu_debug.log"
boottrace_log="axiom_boottrace.log"

if ! command -v qemu-system-x86_64 >/dev/null 2>&1; then
  echo "[SAFE-RUN] qemu-system-x86_64 not found in PATH" >&2
  exit 1
fi

if [[ ! -f "$boot_image" ]]; then
  echo "[SAFE-RUN] Boot image not found: $boot_image" >&2
  echo "[SAFE-RUN] Build first: cargo +nightly bootimage --${profile}" >&2
  exit 1
fi

if [[ ! -f "$weights" ]]; then
  # Safe placeholder for development benches.
  truncate -s 1M "$weights"
fi

rm -f "$serial_log" "$debug_log" "$boottrace_log"

echo "[SAFE-RUN] Boot profile: $profile"
echo "[SAFE-RUN] SMP cores: $smp_cores"
if [[ "${accel_args[1]}" == "kvm" ]]; then
  echo "[SAFE-RUN] Accelerator: kvm"
else
  echo "[SAFE-RUN] Accelerator: tcg (thread=${tcg_thread_mode})"
fi

set +e
timeout --preserve-status "${timeout_seconds}s" \
  qemu-system-x86_64 \
  -drive "format=raw,file=${boot_image}" \
  -drive "file=${weights},if=none,id=weights,format=raw" \
  -device virtio-blk-pci-transitional,drive=weights \
  -m 512M \
  -smp "${smp_cores}" \
  -display none \
  -monitor none \
  -serial "file:${serial_log}" \
  -debugcon "file:${boottrace_log}" \
  -global isa-debugcon.iobase=0xe9 \
  -cpu "${qemu_cpu}" \
  "${accel_args[@]}" \
  -snapshot \
  -no-reboot \
  -d guest_errors \
  -D "$debug_log"
rc=$?
set -e

if [[ "$rc" -eq 124 ]]; then
  echo "[SAFE-RUN] QEMU timed out after ${timeout_seconds}s and was stopped."
  rc=0
fi

if [[ -f "$serial_log" ]]; then
  echo "[SAFE-RUN] Serial log tail (${serial_log}):"
  tail -n 80 "$serial_log"
fi

if [[ -f "$boottrace_log" ]]; then
  echo "[SAFE-RUN] Boot trace tail (${boottrace_log}):"
  tail -n 80 "$boottrace_log"
fi

if [[ "$rc" -ne 0 && -f "$debug_log" ]]; then
  echo "[SAFE-RUN] QEMU exited with code $rc"
  echo "[SAFE-RUN] Debug log: ${debug_log}"
fi

exit "$rc"
