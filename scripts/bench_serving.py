#!/usr/bin/env python3
"""Measure serving concurrency: aggregate throughput, per-request speed, TTFT."""
import argparse, json, time, threading
import urllib.request

def one_request(base, prompt, max_tokens, results, idx):
    payload = {"model": "qwen2.5-3b",
               "messages": [{"role": "user", "content": prompt}],
               "max_tokens": max_tokens, "stream": True}
    req = urllib.request.Request(base, data=json.dumps(payload).encode(),
                                 headers={"Content-Type": "application/json"})
    t0 = time.monotonic(); ttft = None; ntokens = 0
    with urllib.request.urlopen(req, timeout=300) as r:
        for raw in r:
            line = raw.decode().strip()
            if line.startswith("data:"):
                try:
                    d = json.loads(line[5:])
                except Exception:
                    continue
                if d.get("choices") and d["choices"][0].get("delta", {}).get("content"):
                    ntokens += 1
                    if ttft is None:
                        ttft = time.monotonic() - t0
    total = time.monotonic() - t0
    results[idx] = {"ttft": ttft, "tokens": ntokens, "total": total}

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8080/v1/chat/completions")
    ap.add_argument("--n", type=int, default=4)
    ap.add_argument("--tokens", type=int, default=64)
    ap.add_argument("--prompt", default="Explain inference engineering in a few sentences.")
    args = ap.parse_args()

    results = [None] * args.n
    t0 = time.monotonic()
    threads = [threading.Thread(target=one_request,
                args=(args.url, args.prompt, args.tokens, results, i)) for i in range(args.n)]
    for t in threads: t.start()
    for t in threads: t.join()
    wall = time.monotonic() - t0

    total_tokens = sum(r["tokens"] for r in results)
    ttf = [r["ttft"] for r in results if r["ttft"] is not None]
    per_req_tps = [r["tokens"]/r["total"] for r in results if r["total"] > 0]
    print(f"concurrency={args.n}  wall={wall:.1f}s  total_tokens={total_tokens}")
    print(f"  aggregate = {total_tokens/wall:.1f} tok/s")
    print(f"  per-request = {sum(per_req_tps)/len(per_req_tps):.1f} tok/s (mean)")
    print(f"  TTFT mean = {sum(ttf)/len(ttf):.2f}s  max = {max(ttf):.2f}s")

if __name__ == "__main__":
    main()
