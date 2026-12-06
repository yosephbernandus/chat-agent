#!/usr/bin/env python3
"""
Concurrent request benchmark against llama-server /v1/chat/completions.

Fires N simultaneous streaming requests and reports:
- aggregate throughput (total tokens / wall time)
- per-request TTFT and total time
"""
import argparse
import concurrent.futures
import json
import time
import urllib.request


def one_request(base, model, prompt, n_tokens, idx):
    url = base.rstrip("/") + "/v1/chat/completions"
    payload = {"model": model,
               "messages": [{"role": "user", "content": prompt}],
               "max_tokens": n_tokens, "stream": True}
    req = urllib.request.Request(
        url, data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"})
    t0 = time.monotonic()
    ttft = None
    tok = 0
    with urllib.request.urlopen(req, timeout=300) as r:
        for raw in r:
            line = raw.decode().strip()
            if not line.startswith("data:"):
                continue
            d = line[5:].strip()
            if d == "[DONE]":
                break
            try:
                delta = json.loads(d)["choices"][0].get("delta", {}).get("content")
            except Exception:
                continue
            if delta:
                if ttft is None:
                    ttft = time.monotonic() - t0
                tok += 1
    total = time.monotonic() - t0
    return ttft, total, tok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="http://127.0.0.1:8080")
    ap.add_argument("--model", default="qwen2.5-3b")
    ap.add_argument("--prompt", default="Explain what inference engineering is.")
    ap.add_argument("--tokens", type=int, default=128)
    ap.add_argument("--n", type=int, default=1, help="concurrent requests")
    args = ap.parse_args()

    t0 = time.monotonic()
    with concurrent.futures.ThreadPoolExecutor(max_workers=args.n) as ex:
        futs = [ex.submit(one_request, args.base, args.model,
                          args.prompt, args.tokens, i)
                for i in range(args.n)]
        results = [f.result() for f in futs]
    wall = time.monotonic() - t0

    total_tok = sum(r[2] for r in results)
    ttfts = [r[0] for r in results if r[0] is not None]
    agg = total_tok / wall if wall else 0.0
    print(f"n={args.n}  wall={wall:.2f}s  tokens={total_tok}  "
          f"aggregate={agg:.1f} t/s")
    if ttfts:
        print(f"  TTFT: min={min(ttfts):.2f}s max={max(ttfts):.2f}s "
              f"avg={sum(ttfts)/len(ttfts):.2f}s")
    for i, (ttft, total, tok) in enumerate(results):
        print(f"  req{i}: ttft={ttft and round(ttft,2)}s "
              f"total={round(total,2)}s tok={tok}")


if __name__ == "__main__":
    main()
