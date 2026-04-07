#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
llama_bin="${1:-$repo_root/benchmarks/llama_bin/llama-cli}"
llama_model="${2:-$repo_root/benchmarks/llama_models/tinyllama-1.1b-chat.Q4_0.gguf}"
prompt="${3:-The laws of physics are}"
tokens="${4:-4}"
threads="${5:-1}"

llama_lib_dir="$(dirname "$llama_bin")"

run_native() {
  env LD_LIBRARY_PATH="$llama_lib_dir" \
    "$llama_bin" \
    -m "$llama_model" \
    -p "$prompt" \
    -n "$tokens" \
    -t "$threads" \
    --no-display-prompt \
    --single-turn \
    --perf
}

run_qemu_user() {
  env LD_LIBRARY_PATH="$llama_lib_dir" \
    qemu-x86_64 -cpu max "$llama_bin" \
    -m "$llama_model" \
    -p "$prompt" \
    -n "$tokens" \
    -t "$threads" \
    --no-display-prompt \
    --single-turn \
    --perf
}

mode="${LLAMA_QEMU_USER_MODE:-auto}"
case "$mode" in
  auto|on|off)
    ;;
  *)
    echo "Invalid LLAMA_QEMU_USER_MODE='$mode' (expected: auto|on|off)" >&2
    exit 2
    ;;
esac

if [[ "$mode" == "off" ]]; then
  echo "[llama-runner] qemu-user disabled (LLAMA_QEMU_USER_MODE=off); running natively."
  run_native
  exit $?
fi

if ! command -v qemu-x86_64 >/dev/null 2>&1; then
  if [[ "$mode" == "on" ]]; then
    echo "qemu-x86_64 not found. Install qemu-user first." >&2
    exit 1
  fi
  echo "[llama-runner] qemu-x86_64 not found; running llama natively."
  run_native
  exit $?
fi

tmp_log="$(mktemp -t axiom-llama-qemu-XXXX.log)"
trap 'rm -f "$tmp_log"' EXIT

set +e
run_qemu_user 2>&1 | tee "$tmp_log"
qemu_rc=${PIPESTATUS[0]}
set -e

if [[ "$qemu_rc" -eq 0 ]]; then
  exit 0
fi

if [[ "$mode" == "on" ]]; then
  echo "[llama-runner] qemu-user failed with exit code ${qemu_rc}." >&2
  exit "$qemu_rc"
fi

if grep -Eiq "illegal instruction|trace/breakpoint trap|unhandled CPU exception" "$tmp_log"; then
  echo "[llama-runner] qemu-user crashed (likely ISA mismatch); falling back to native llama execution."
  run_native
  exit $?
fi

echo "[llama-runner] qemu-user failed with exit code ${qemu_rc}; not falling back automatically."
exit "$qemu_rc"
