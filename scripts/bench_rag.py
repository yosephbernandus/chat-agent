#!/usr/bin/env python3
"""
Benchmark RAG vs non-RAG streaming latency on the chat-agent backend.

Hits /chat/stream (direct) and /chat/rag/stream (RAG) and reports
TTFT, total time, tokens, and decode speed.
"""
import argparse
import json
import time
import urllib.request


def stream(base, message):
    url = base.rstrip("/") + "/chat/rag/stream"
    payload = {"message": message}
    req = urllib.request.Request(
        url, data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"})
    t0 = time.monotonic()
    ttft = None
    tok = 0
    nsrc = None
    with urllib.request.urlopen(req, timeout=120) as r:
        for raw in r:
            line = raw.decode().strip()
            if not line.startswith("data:"):
                continue
            d = json.loads(line[5:].strip())
            t = d.get("type")
            if t == "sources":
                nsrc = len(d.get("content", []))
            elif t == "token":
                if ttft is None:
                    ttft = time.monotonic() - t0
                tok += 1
            elif t == "done":
                break
    total = time.monotonic() - t0
    return ttft, total, tok, nsrc


def direct(base, message):
    url = base.rstrip("/") + "/chat/stream"
    payload = {"message": message}
    req = urllib.request.Request(
        url, data=json.dumps(payload).encode(),
        headers={"Content-Type": "application/json"})
    t0 = time.monotonic()
    ttft = None
    tok = 0
    with urllib.request.urlopen(req, timeout=120) as r:
        for raw in r:
            line = raw.decode().strip()
            if not line.startswith("data:"):
                continue
            d = json.loads(line[5:].strip())
            if d.get("type") == "token":
                if ttft is None:
                    ttft = time.monotonic() - t0
                tok += 1
            elif d.get("type") == "done":
                break
    total = time.monotonic() - t0
    return ttft, total, tok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="http://127.0.0.1:8000")
    ap.add_argument("--message", default="Who is Yoseph Bernandus and what does he do?")
    ap.add_argument("--runs", type=int, default=3)
    args = ap.parse_args()

    print(f"message: {args.message!r}\n")
    for i in range(args.runs):
        ttft, total, tok = direct(args.base, args.message)
        dec = tok / (total - ttft) if (ttft and total > ttft) else 0.0
        print(f"[{i+1}] NON-RAG  TTFT={ttft:.2f}s total={total:.2f}s "
              f"tok={tok} decode={dec:.1f} t/s")
    print()
    for i in range(args.runs):
        ttft, total, tok, nsrc = stream(args.base, args.message)
        dec = tok / (total - ttft) if (ttft and total > ttft) else 0.0
        print(f"[{i+1}] RAG      TTFT={ttft:.2f}s total={total:.2f}s "
              f"tok={tok} src={nsrc} decode={dec:.1f} t/s")


if __name__ == "__main__":
    main()
