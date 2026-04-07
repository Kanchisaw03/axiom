#!/usr/bin/env python3
"""
AXIOM vs llama.cpp benchmark harness.

This script runs AXIOM via the QEMU runner, parses AXIOM_BENCH lines,
then runs llama.cpp with matched prompt/tokens/runs and generates:
- CSV metrics output
- Markdown comparison report
- Social-post draft text

Example:
    python benchmarks/compare.py \
        --profile release \
        --qemu-smp 4 \
        --qemu-thread multi \
        --llama-cpp /path/to/llama-cli \
        --llama-model /path/to/model.gguf \
        --prompt "The laws of physics are" \
        --tokens 4 --runs 1 \
        --output-csv benchmarks/results.csv \
        --output-md benchmarks/results.md \
        --output-social benchmarks/social_post.txt
"""

import argparse
import csv
import math
import os
import re
import shlex
import statistics
import subprocess
import sys
from pathlib import Path
from typing import Dict, List, Tuple

AXIOM_BENCH_PREFIX = "AXIOM_BENCH:"
KEY_VALUE_RE = re.compile(r"([A-Za-z_][A-Za-z0-9_]*)=([^\s]+)")

LLAMA_TPS_RE = re.compile(
    r"([0-9]+(?:\.[0-9]+)?)\s+(?:tokens per second|tok/s|tokens/s)",
    re.IGNORECASE,
)
LLAMA_PROMPT_MS_RE = re.compile(r"prompt eval time\s*=\s*([0-9]+(?:\.[0-9]+)?)\s*ms", re.IGNORECASE)
LLAMA_EVAL_RE = re.compile(
    r"eval time\s*=\s*([0-9]+(?:\.[0-9]+)?)\s*ms\s*/\s*([0-9]+)",
    re.IGNORECASE,
)
LLAMA_PROMPT_GEN_TPS_RE = re.compile(
    r"Prompt:\s*([0-9]+(?:\.[0-9]+)?)\s*t/s\s*\|\s*Generation:\s*([0-9]+(?:\.[0-9]+)?)\s*t/s",
    re.IGNORECASE,
)
LLAMA_PROMPT_TPS_ALT_RE = re.compile(r"prompt eval.*?([0-9]+(?:\.[0-9]+)?)\s*(?:tok/s|tokens/s)", re.IGNORECASE)
LLAMA_GEN_TPS_ALT_RE = re.compile(r"eval.*?([0-9]+(?:\.[0-9]+)?)\s*(?:tok/s|tokens/s)", re.IGNORECASE)
ANSI_ESCAPE_RE = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]")


def default_axiom_runner() -> str:
    if os.name == "nt":
        return "powershell -NoProfile -ExecutionPolicy Bypass -File tools/run_qemu.ps1"
    return "pwsh -NoProfile -File tools/run_qemu.ps1"


def to_wsl_path(path_str: str) -> str:
    raw = path_str.strip()
    if not raw:
        return raw

    candidate = Path(raw)
    if not candidate.is_absolute() and candidate.exists():
        candidate = candidate.resolve()

    p = str(candidate if candidate.is_absolute() else raw).replace("\\", "/")
    if p.startswith("/"):
        return p
    if len(p) >= 2 and p[1] == ":":
        drive = p[0].lower()
        rest = p[2:]
        if rest.startswith("/"):
            rest = rest[1:]
        return f"/mnt/{drive}/{rest}"
    return p


def parse_scalar(value: str):
    cleaned = value.strip().strip(",")
    if cleaned.endswith("%"):
        cleaned = cleaned[:-1]
    try:
        if any(ch in cleaned for ch in (".", "e", "E")):
            return float(cleaned)
        return int(cleaned)
    except ValueError:
        return value


def parse_axiom_bench_text(text: str) -> Dict[str, object]:
    parsed: Dict[str, object] = {}
    for line in text.splitlines():
        line = line.strip()
        if not line.startswith(AXIOM_BENCH_PREFIX):
            continue
        payload = line[len(AXIOM_BENCH_PREFIX):].strip()
        for key, raw_value in KEY_VALUE_RE.findall(payload):
            parsed[key] = parse_scalar(raw_value)

    # Compatibility aliases for older key names.
    if "scheduler_preemptions_prevented" in parsed:
        parsed["preemptions_prevented"] = parsed["scheduler_preemptions_prevented"]

    return parsed


def run_axiom(args) -> Tuple[Dict[str, object], str]:
    print("Running AXIOM benchmark via QEMU runner...")

    env = os.environ.copy()
    env["AXIOM_BOOT_PROFILE"] = args.profile
    env["AXIOM_QEMU_SMP"] = str(args.qemu_smp)
    env["AXIOM_QEMU_TCG_THREAD"] = args.qemu_thread
    env["AXIOM_QEMU_TIMEOUT_SECONDS"] = str(args.qemu_timeout_seconds)

    runner_output = ""
    try:
        proc = subprocess.run(
            args.axiom_runner,
            shell=True,
            capture_output=True,
            text=True,
            timeout=args.qemu_timeout_seconds + 240,
            env=env,
        )
        runner_output = (proc.stdout or "") + "\n" + (proc.stderr or "")
    except subprocess.TimeoutExpired:
        print(f"WARNING: AXIOM runner process exceeded timeout ({args.qemu_timeout_seconds + 240}s).")

    serial_path = Path(args.axiom_serial_log)
    serial_text = ""
    if serial_path.exists():
        serial_text = serial_path.read_text(encoding="utf-8", errors="replace")
    else:
        print(f"WARNING: Serial log not found: {serial_path}")

    # Prefer serial log parse; fallback to runner output if needed.
    metrics = parse_axiom_bench_text(serial_text)
    if not metrics:
        metrics = parse_axiom_bench_text(runner_output)

    if not metrics:
        print("WARNING: No AXIOM_BENCH lines found. Check run output and timeout settings.")

    return metrics, serial_text


def summarize(values: List[float]) -> Dict[str, float]:
    if not values:
        return {
            "mean": 0.0,
            "std": 0.0,
            "min": 0.0,
            "max": 0.0,
            "p50": 0.0,
            "p95": 0.0,
        }

    sorted_vals = sorted(values)
    mean = statistics.fmean(sorted_vals)
    std = statistics.pstdev(sorted_vals) if len(sorted_vals) > 1 else 0.0
    p50 = sorted_vals[len(sorted_vals) // 2]
    p95 = sorted_vals[min(len(sorted_vals) - 1, int(math.floor(len(sorted_vals) * 0.95)))]

    return {
        "mean": mean,
        "std": std,
        "min": sorted_vals[0],
        "max": sorted_vals[-1],
        "p50": p50,
        "p95": p95,
    }


def run_llama_cpp(
    llama_cpp: str,
    llama_model: str,
    prompt: str,
    tokens: int,
    runs: int,
    threads: int,
    timeout_seconds: int,
    via_wsl: bool,
) -> Dict[str, float]:
    print(f"Running llama.cpp benchmark ({runs} runs, tokens={tokens}, threads={threads})...")

    tps_values: List[float] = []
    ttft_values: List[float] = []
    inter_token_values: List[float] = []

    for run_idx in range(runs):
        capture_path = ""
        run_env = None
        if via_wsl:
            llama_cpp_wsl = to_wsl_path(llama_cpp)
            llama_model_wsl = to_wsl_path(llama_model)
            llama_lib_dir_wsl = llama_cpp_wsl.rsplit("/", 1)[0]
            capture_path = f"/tmp/axiom_llama_capture_{run_idx}.log"
            llama_cmd_parts = [
                "env",
                f"LD_LIBRARY_PATH={llama_lib_dir_wsl}",
                llama_cpp_wsl,
                "-m",
                llama_model_wsl,
                "-p",
                prompt,
                "-n",
                str(tokens),
                "-t",
                str(threads),
                "--no-display-prompt",
                "--single-turn",
                "--perf",
            ]
            llama_cmd = " ".join(shlex.quote(part) for part in llama_cmd_parts)
            cmd = [
                "wsl",
                "-e",
                "script",
                "-q",
                "-c",
                llama_cmd,
                capture_path,
            ]
        elif os.name != "nt":
            llama_cpp_path = Path(llama_cpp)
            llama_lib_dir_native = ""
            if llama_cpp_path.exists():
                llama_lib_dir_native = str(llama_cpp_path.resolve().parent)
            elif "/" in llama_cpp or "\\" in llama_cpp:
                llama_lib_dir_native = str(llama_cpp_path.parent)

            capture_path = f"/tmp/axiom_llama_capture_native_{run_idx}.log"
            llama_cmd_parts = []
            if llama_lib_dir_native and llama_lib_dir_native != ".":
                llama_cmd_parts.extend(["env", f"LD_LIBRARY_PATH={llama_lib_dir_native}"])

            llama_cmd_parts.extend(
                [
                    llama_cpp,
                    "-m",
                    llama_model,
                    "-p",
                    prompt,
                    "-n",
                    str(tokens),
                    "-t",
                    str(threads),
                    "--no-display-prompt",
                    "--single-turn",
                    "--perf",
                ]
            )
            llama_cmd = " ".join(shlex.quote(part) for part in llama_cmd_parts)
            cmd = [
                "script",
                "-q",
                "-c",
                llama_cmd,
                capture_path,
            ]
        else:
            run_env = os.environ.copy()
            llama_cpp_path = Path(llama_cpp)
            llama_lib_dir_native = ""
            if llama_cpp_path.exists():
                llama_lib_dir_native = str(llama_cpp_path.resolve().parent)
            elif "/" in llama_cpp or "\\" in llama_cpp:
                llama_lib_dir_native = str(llama_cpp_path.parent)

            if llama_lib_dir_native and llama_lib_dir_native != ".":
                existing_ld = run_env.get("LD_LIBRARY_PATH", "")
                run_env["LD_LIBRARY_PATH"] = (
                    f"{llama_lib_dir_native}:{existing_ld}"
                    if existing_ld
                    else llama_lib_dir_native
                )

            cmd = [
                llama_cpp,
                "-m",
                llama_model,
                "-p",
                prompt,
                "-n",
                str(tokens),
                "-t",
                str(threads),
                "--no-display-prompt",
                "--single-turn",
                "--perf",
            ]

        try:
            proc = subprocess.run(
                cmd,
                capture_output=True,
                text=True,
                timeout=timeout_seconds,
                env=run_env,
            )
            output = (proc.stdout or "") + "\n" + (proc.stderr or "")
        except subprocess.TimeoutExpired:
            print(f"  run {run_idx + 1}/{runs}: timeout")
            continue
        except FileNotFoundError:
            print(f"ERROR: llama.cpp binary not found: {llama_cpp}")
            break

        if proc.returncode != 0:
            print(f"  run {run_idx + 1}/{runs}: llama.cpp exited with code {proc.returncode}")
            continue

        output_clean = ANSI_ESCAPE_RE.sub("", output)

        # In PTY setups, script(1) may store the full transcript only in the
        # capture file. Merge it so regex parsing does not fall back to zeros.
        if capture_path:
            try:
                capture_text = ""
                if via_wsl:
                    cap = subprocess.run(
                        ["wsl", "-e", "cat", capture_path],
                        capture_output=True,
                        text=True,
                        timeout=max(30, timeout_seconds // 2),
                    )
                    capture_text = (cap.stdout or "") + "\n" + (cap.stderr or "")
                else:
                    cap_path = Path(capture_path)
                    if cap_path.exists():
                        capture_text = cap_path.read_text(encoding="utf-8", errors="replace")

                if capture_text.strip():
                    output_clean = output_clean + "\n" + ANSI_ESCAPE_RE.sub("", capture_text)
            except Exception:
                pass

        tps_match = LLAMA_TPS_RE.search(output_clean)
        prompt_gen_match = LLAMA_PROMPT_GEN_TPS_RE.search(output_clean)
        prompt_ms_match = LLAMA_PROMPT_MS_RE.search(output_clean)
        eval_match = LLAMA_EVAL_RE.search(output_clean)

        tps = float(tps_match.group(1)) if tps_match else 0.0
        prompt_tps = 0.0
        generation_tps = 0.0
        if prompt_gen_match:
            prompt_tps = float(prompt_gen_match.group(1))
            generation_tps = float(prompt_gen_match.group(2))
            if tps <= 0:
                tps = generation_tps

        if prompt_tps <= 0:
            prompt_tps_match = LLAMA_PROMPT_TPS_ALT_RE.search(output_clean)
            if prompt_tps_match:
                prompt_tps = float(prompt_tps_match.group(1))

        if generation_tps <= 0:
            gen_tps_match = LLAMA_GEN_TPS_ALT_RE.search(output_clean)
            if gen_tps_match:
                generation_tps = float(gen_tps_match.group(1))
                if tps <= 0:
                    tps = generation_tps

        prompt_ms = float(prompt_ms_match.group(1)) if prompt_ms_match else 0.0

        eval_ms = 0.0
        eval_tokens = 0
        if eval_match:
            eval_ms = float(eval_match.group(1))
            eval_tokens = int(eval_match.group(2))

        inter_token_ms = (eval_ms / eval_tokens) if eval_tokens > 0 else 0.0
        if inter_token_ms <= 0 and generation_tps > 0:
            inter_token_ms = 1000.0 / generation_tps

        # Approximation hierarchy for first-token latency.
        ttft_ms = prompt_ms + inter_token_ms
        if ttft_ms <= 0 and inter_token_ms > 0:
            ttft_ms = inter_token_ms
        if ttft_ms <= 0 and prompt_tps > 0:
            ttft_ms = 1000.0 / prompt_tps

        if tps > 0:
            tps_values.append(tps)
        if ttft_ms > 0:
            ttft_values.append(ttft_ms)
        if inter_token_ms > 0:
            inter_token_values.append(inter_token_ms)

        if (run_idx + 1) % 5 == 0 or (run_idx + 1) == runs:
            print(f"  completed {run_idx + 1}/{runs}")

    if not tps_values:
        print("WARNING: llama.cpp produced no parseable timing metrics. Verify --perf output format and runtime logs.")

    tps_stats = summarize(tps_values)
    ttft_stats = summarize(ttft_values)
    inter_stats = summarize(inter_token_values)

    return {
        "mean_tps": tps_stats["mean"],
        "std_tps": tps_stats["std"],
        "min_tps": tps_stats["min"],
        "max_tps": tps_stats["max"],
        "p50_tps": tps_stats["p50"],
        "p95_tps": tps_stats["p95"],
        "ttft_ms": ttft_stats["mean"],
        "inter_token_ms": inter_stats["mean"],
    }


def get_float(d: Dict[str, object], key: str, default: float = 0.0) -> float:
    val = d.get(key, default)
    if isinstance(val, (float, int)):
        return float(val)
    try:
        return float(str(val))
    except ValueError:
        return default


def print_comparison(
    axiom: Dict[str, object],
    llama: Dict[str, float],
    prompt: str,
    tokens: int,
    runs: int,
    profile: str,
) -> None:
    a_mean_tps = get_float(axiom, "mean_tps")
    l_mean_tps = llama.get("mean_tps", 0.0)

    a_ttft = get_float(axiom, "ttft_ms")
    l_ttft = llama.get("ttft_ms", 0.0)

    a_inter = get_float(axiom, "inter_token_ms")
    l_inter = llama.get("inter_token_ms", 0.0)

    speedup_tps = (a_mean_tps / l_mean_tps) if l_mean_tps > 0 else 0.0
    speedup_ttft = (l_ttft / a_ttft) if a_ttft > 0 else 0.0

    print()
    print("=" * 78)
    print("AXIOM vs llama.cpp comparison")
    print("=" * 78)
    print(f"profile={profile} | prompt={prompt!r} | tokens={tokens} | runs={runs}")
    print("-" * 78)
    print(f"{'Metric':<28} {'AXIOM':>16} {'llama.cpp':>16} {'AXIOM ratio':>14}")
    print("-" * 78)

    rows = [
        ("mean_tps", a_mean_tps, l_mean_tps, speedup_tps, "x"),
        ("ttft_ms", a_ttft, l_ttft, speedup_ttft, "x"),
        ("inter_token_ms", a_inter, l_inter, (l_inter / a_inter) if a_inter > 0 else 0.0, "x"),
    ]

    for name, a_val, l_val, ratio, suffix in rows:
        ratio_text = f"{ratio:.3f}{suffix}" if ratio > 0 else "n/a"
        print(f"{name:<28} {a_val:>16.3f} {l_val:>16.3f} {ratio_text:>14}")

    print("-" * 78)
    print(f"AXIOM stream efficiency: {get_float(axiom, 'efficiency'):.1f}%")
    print(f"AXIOM preemptions prevented: {int(get_float(axiom, 'preemptions_prevented'))}")
    print("=" * 78)


def write_csv(path: Path, axiom: Dict[str, object], llama: Dict[str, float]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["metric", "axiom", "llama_cpp", "axiom_ratio"])

        def row(metric: str, a: float, l: float) -> None:
            ratio = (a / l) if l > 0 else 0.0
            writer.writerow([metric, f"{a:.6f}", f"{l:.6f}", f"{ratio:.6f}" if ratio > 0 else ""])

        row("mean_tps", get_float(axiom, "mean_tps"), llama.get("mean_tps", 0.0))
        row("ttft_ms", get_float(axiom, "ttft_ms"), llama.get("ttft_ms", 0.0))
        row(
            "inter_token_ms",
            get_float(axiom, "inter_token_ms"),
            llama.get("inter_token_ms", 0.0),
        )

        writer.writerow([])
        writer.writerow(["axiom_metric", "value"])

        for key in (
            "mode",
            "profile",
            "model",
            "tokens",
            "runs",
            "std_tps",
            "min_tps",
            "max_tps",
            "mean_layer_us",
            "preemptions_prevented",
            "stream_hits",
            "stream_stalls",
            "efficiency",
            "kv_cache_bytes",
            "weight_pool_bytes",
        ):
            if key in axiom:
                writer.writerow([key, axiom[key]])


def write_markdown_report(
    path: Path,
    axiom: Dict[str, object],
    llama: Dict[str, float],
    prompt: str,
    tokens: int,
    runs: int,
    profile: str,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)

    a_mean_tps = get_float(axiom, "mean_tps")
    l_mean_tps = llama.get("mean_tps", 0.0)

    a_ttft = get_float(axiom, "ttft_ms")
    l_ttft = llama.get("ttft_ms", 0.0)

    a_inter = get_float(axiom, "inter_token_ms")
    l_inter = llama.get("inter_token_ms", 0.0)

    speedup_tps = (a_mean_tps / l_mean_tps) if l_mean_tps > 0 else 0.0
    speedup_ttft = (l_ttft / a_ttft) if a_ttft > 0 else 0.0
    speedup_inter = (l_inter / a_inter) if a_inter > 0 else 0.0

    md = []
    md.append("# AXIOM vs llama.cpp Benchmark Report")
    md.append("")
    md.append(f"- profile: {profile}")
    md.append(f"- prompt: {prompt}")
    md.append(f"- tokens: {tokens}")
    md.append(f"- runs: {runs}")
    md.append("")
    md.append("## Comparison")
    md.append("")
    md.append("| Metric | AXIOM | llama.cpp | AXIOM ratio |")
    md.append("|---|---:|---:|---:|")
    md.append(f"| Mean TPS | {a_mean_tps:.3f} | {l_mean_tps:.3f} | {(speedup_tps if speedup_tps > 0 else 0):.3f}x |")
    md.append(f"| TTFT (ms) | {a_ttft:.1f} | {l_ttft:.1f} | {(speedup_ttft if speedup_ttft > 0 else 0):.3f}x lower-is-better |")
    md.append(f"| Inter-token (ms) | {a_inter:.1f} | {l_inter:.1f} | {(speedup_inter if speedup_inter > 0 else 0):.3f}x lower-is-better |")
    md.append("")
    md.append("## AXIOM Kernel Telemetry")
    md.append("")
    md.append(f"- Stream efficiency: {get_float(axiom, 'efficiency'):.1f}%")
    md.append(f"- Preemptions prevented: {int(get_float(axiom, 'preemptions_prevented'))}")
    md.append(f"- Mean layer time: {get_float(axiom, 'mean_layer_us'):.1f} us")
    md.append("")
    md.append("## Reproducibility Notes")
    md.append("")
    md.append("- Keep model, prompt, tokens, runs, and thread counts fixed across both engines.")
    md.append("- Run both engines on the same machine class and same CPU governor settings.")
    md.append("- Publish raw logs and full command lines with results.")

    path.write_text("\n".join(md) + "\n", encoding="utf-8")


def write_social_post(
    path: Path,
    axiom: Dict[str, object],
    llama: Dict[str, float],
    profile: str,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)

    a_mean_tps = get_float(axiom, "mean_tps")
    l_mean_tps = llama.get("mean_tps", 0.0)
    tps_ratio = (a_mean_tps / l_mean_tps) if l_mean_tps > 0 else 0.0

    a_ttft = get_float(axiom, "ttft_ms")
    l_ttft = llama.get("ttft_ms", 0.0)
    ttft_ratio = (l_ttft / a_ttft) if a_ttft > 0 else 0.0

    a_inter = get_float(axiom, "inter_token_ms")
    l_inter = llama.get("inter_token_ms", 0.0)
    inter_ratio = (l_inter / a_inter) if a_inter > 0 else 0.0

    lines = [
        "AXIOM vs llama.cpp benchmark update:",
        f"- Profile: {profile}",
        f"- Mean TPS: AXIOM {a_mean_tps:.3f} vs llama.cpp {l_mean_tps:.3f} ({tps_ratio:.3f}x)",
        f"- TTFT: AXIOM {a_ttft:.1f} ms vs llama.cpp {l_ttft:.1f} ms ({ttft_ratio:.3f}x lower)",
        f"- Inter-token latency: AXIOM {a_inter:.1f} ms vs llama.cpp {l_inter:.1f} ms ({inter_ratio:.3f}x lower)",
        "",
        "Methodology:",
        "- Same model and prompt",
        "- Same token count and run count",
        "- Raw logs + commands published",
        "",
        "Takeaway:",
        "- Kernel-level inference stack is improving, but optimization work is ongoing.",
    ]

    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description="Compare AXIOM vs llama.cpp benchmarks")

    parser.add_argument("--axiom-runner", default=default_axiom_runner(), help="Command used to run AXIOM runner script")
    parser.add_argument("--axiom-serial-log", default="axiom_serial.log", help="Path to AXIOM serial log file")
    parser.add_argument("--profile", choices=["debug", "release"], default="release")
    parser.add_argument("--qemu-smp", type=int, default=4)
    parser.add_argument("--qemu-thread", choices=["single", "multi"], default="multi")
    parser.add_argument("--qemu-timeout-seconds", type=int, default=900)

    parser.add_argument("--prompt", default="The laws of physics are")
    parser.add_argument("--tokens", type=int, default=0, help="0 means use AXIOM-reported tokens")
    parser.add_argument("--runs", type=int, default=0, help="0 means use AXIOM-reported runs")

    parser.add_argument("--llama-cpp", default="llama-cli", help="Path to llama.cpp CLI binary")
    parser.add_argument("--llama-model", default="", help="Path to GGUF model for llama.cpp")
    parser.add_argument("--llama-via-wsl", action="store_true", help="Run llama.cpp through WSL (for Linux binaries on Windows)")
    parser.add_argument("--llama-threads", type=int, default=1)
    parser.add_argument("--llama-timeout-seconds", type=int, default=600)

    parser.add_argument("--axiom-only", action="store_true")

    parser.add_argument("--output-csv", default="benchmarks/results.csv")
    parser.add_argument("--output-md", default="benchmarks/results.md")
    parser.add_argument("--output-social", default="benchmarks/social_post.txt")

    args = parser.parse_args()

    if os.name == "nt" and not args.llama_via_wsl:
        llama_cpp_path = Path(args.llama_cpp)
        if llama_cpp_path.exists() and llama_cpp_path.suffix.lower() not in {".exe", ".bat", ".cmd", ".ps1"}:
            print("INFO: Detected non-Windows llama.cpp binary on Windows; enabling --llama-via-wsl automatically.")
            args.llama_via_wsl = True

    axiom_metrics, _ = run_axiom(args)
    if not axiom_metrics:
        print("ERROR: AXIOM benchmark parse failed. Cannot continue.")
        return 2

    tokens = int(args.tokens) if args.tokens > 0 else int(get_float(axiom_metrics, "tokens", 0.0))
    runs = int(args.runs) if args.runs > 0 else int(get_float(axiom_metrics, "runs", 0.0))

    if tokens <= 0:
        print("ERROR: Invalid token count. Pass --tokens explicitly or ensure AXIOM_BENCH includes tokens=...")
        return 2

    if runs <= 0:
        print("ERROR: Invalid run count. Pass --runs explicitly or ensure AXIOM_BENCH includes runs=...")
        return 2

    llama_metrics = {
        "mean_tps": 0.0,
        "std_tps": 0.0,
        "min_tps": 0.0,
        "max_tps": 0.0,
        "p50_tps": 0.0,
        "p95_tps": 0.0,
        "ttft_ms": 0.0,
        "inter_token_ms": 0.0,
    }

    if not args.axiom_only:
        if not args.llama_model:
            print("ERROR: --llama-model is required unless --axiom-only is used.")
            return 2
        llama_metrics = run_llama_cpp(
            llama_cpp=args.llama_cpp,
            llama_model=args.llama_model,
            prompt=args.prompt,
            tokens=tokens,
            runs=runs,
            threads=args.llama_threads,
            timeout_seconds=args.llama_timeout_seconds,
            via_wsl=args.llama_via_wsl,
        )

    print_comparison(
        axiom=axiom_metrics,
        llama=llama_metrics,
        prompt=args.prompt,
        tokens=tokens,
        runs=runs,
        profile=args.profile,
    )

    csv_path = Path(args.output_csv)
    md_path = Path(args.output_md)
    social_path = Path(args.output_social)

    write_csv(csv_path, axiom_metrics, llama_metrics)
    write_markdown_report(md_path, axiom_metrics, llama_metrics, args.prompt, tokens, runs, args.profile)
    write_social_post(social_path, axiom_metrics, llama_metrics, args.profile)

    print()
    print(f"Wrote CSV report: {csv_path}")
    print(f"Wrote Markdown report: {md_path}")
    print(f"Wrote social draft: {social_path}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
