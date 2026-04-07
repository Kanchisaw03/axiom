import re
import subprocess

cmd = [
    "wsl",
    "-e",
    "env",
    "LD_LIBRARY_PATH=/mnt/c/Users/kanch/Desktop/axiom/benchmarks/llama_bin",
    "/mnt/c/Users/kanch/Desktop/axiom/benchmarks/llama_bin/llama-cli",
    "-m",
    "/mnt/c/Users/kanch/Desktop/axiom/benchmarks/llama_models/tinyllama-1.1b-chat.Q4_0.gguf",
    "-p",
    "The laws of physics are",
    "-n",
    "4",
    "-t",
    "1",
    "--no-display-prompt",
    "--single-turn",
]

p = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
out = (p.stdout or "") + "\n" + (p.stderr or "")
print("returncode:", p.returncode)
print("output_len:", len(out))
print("has_prompt_generation:", bool(re.search(r"Prompt:\\s*([0-9]+(?:\\.[0-9]+)?)\\s*t/s\\s*\\|\\s*Generation:\\s*([0-9]+(?:\\.[0-9]+)?)\\s*t/s", out, re.IGNORECASE)))
print("tokens_per_second_matches:", re.findall(r"([0-9]+(?:\\.[0-9]+)?)\\s+tokens per second", out, re.IGNORECASE))
print("prompt_gen_matches:", re.findall(r"Prompt:\\s*([0-9]+(?:\\.[0-9]+)?)\\s*t/s\\s*\\|\\s*Generation:\\s*([0-9]+(?:\\.[0-9]+)?)\\s*t/s", out, re.IGNORECASE))
print("---OUTPUT START---")
print(out)
print("---OUTPUT END---")
