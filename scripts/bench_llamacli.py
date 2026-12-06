#!/usr/bin/env python3
"""
Benchmark llama-cli inference: prefill + decode throughput.

Runs llama-cli one-shot for each config, parses llama_perf_* timing, and
appends results to .inference/results/llamacli.json while printing a table.

Usage:
    python3 bench_llamacli.py --models model1.gguf,model2.gguf [--ngl 99] \
        [--cpu] [--batch 256] [--env GGML_CUDA_FORCE_MMQ=1] [--label foo]
"""
import argparse
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

IMAGE = "llama-cpp:sm50"
MODELS_DIR = "/mnt/hdd/llama-models"
PROMPT = "Explain what inference engineering is in two sentences."
N_TOKENS = 128
CTX = 2048
RESULTS = Path(__file__).resolve().parent / "results" / "llamacli.json"


def bench(model, ngl, batch, env_extra, label):
    env = os.environ.copy()
    if env_extra:
        env.update(env_extra)

    cmd = [
        "docker", "run", "--rm", "--gpus", "all",
        "-v", f"{MODELS_DIR}:/models",
        "--entrypoint", "llama-cli", IMAGE,
        "-m", f"/models/{model}",
        "-p", PROMPT, "-n", str(N_TOKENS),
        "-ngl", str(ngl), "-c", str(CTX),
        "--no-display-prompt",
    ]
    if batch:
        cmd += ["-b", str(batch)]

    t0 = time.monotonic()
    p = subprocess.run(cmd, capture_output=True, text=True, env=env, timeout=900)
    wall = time.monotonic() - t0
    txt = (p.stdout or "") + "\n" + (p.stderr or "")

    def _f(pat):
        m = re.search(pat, txt)
        return float(m.group(1)) if m else None

    # new llama.cpp (v1.1.x) prints "[ Prompt: X t/s | Generation: Y t/s ]"
    pe_tps = _f(r'Prompt:\s*([\d.]+)\s*t/s')
    ev_tps = _f(r'Generation:\s*([\d.]+)\s*t/s')

    return {
        "label": label or model,
        "model": model,
        "ngl": ngl,
        "batch": batch,
        "env": env_extra or {},
        "wall_s": round(wall, 2),
        "prefill_tps": round(pe_tps, 1) if pe_tps else None,
        "decode_tps": round(ev_tps, 1) if ev_tps else None,
        "returncode": p.returncode,
        "error": (p.stderr or "")[-300:] if p.returncode != 0 else None,
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", required=True, help="comma-separated gguf files")
    ap.add_argument("--ngl", type=int, default=99)
    ap.add_argument("--batch", type=int, default=None)
    ap.add_argument("--env", action="append", default=[],
                    help="KEY=VAL env overrides (repeatable)")
    ap.add_argument("--label", default=None)
    args = ap.parse_args()

    env_extra = {}
    for kv in args.env:
        k, _, v = kv.partition("=")
        env_extra[k] = v

    results = []
    if RESULTS.exists():
        try:
            results = json.loads(RESULTS.read_text())
        except Exception:
            results = []

    for model in [m.strip() for m in args.models.split(",") if m.strip()]:
        label = args.label or model
        r = bench(model, args.ngl, args.batch, env_extra, label)
        results.append(r)
        print(f"{r['label']:42s} prefill={r['prefill_tps']} t/s  "
              f"decode={r['decode_tps']} t/s  wall={r['wall_s']}s  "
              f"rc={r['returncode']}")

    RESULTS.parent.mkdir(parents=True, exist_ok=True)
    RESULTS.write_text(json.dumps(results, indent=2))
    print(f"\nsaved -> {RESULTS}")


if __name__ == "__main__":
    main()
