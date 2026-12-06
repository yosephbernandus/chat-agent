#!/usr/bin/env python3
"""Quality benchmark: RAG answers across a fixed question set, keyword-scored."""
import argparse
import json
import urllib.request

QUESTIONS = [
    ("Who is Yoseph Bernandus?", ["software engineer", "jakarta", "engineer"]),
    ("Where does Yoseph work now?", ["revcomm"]),
    ("What are Yoseph's skills?", ["backend", "python", "go", "web", "android"]),
    ("What did Yoseph do at JULO?", ["lead software engineer", "julo", "software"]),
    ("What projects has Yoseph built?", ["project", "github", "built", "build"]),
    ("What is Yoseph's education?", ["nusantara", "computer science", "bachelor"]),
]

FALLBACK = "i'm sya, yoseph's personal assistant"


def ask(base, q):
    url = base.rstrip("/") + "/chat/rag"
    req = urllib.request.Request(
        url, data=json.dumps({"message": q}).encode(),
        headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=120) as r:
        return json.loads(r.read()).get("answer", "")


def score(answer, keywords):
    a = answer.lower()
    if a.strip().startswith(FALLBACK) and not any(k in a for k in keywords):
        return 0  # generic fallback, no substance
    hits = sum(1 for k in keywords if k in a)
    return 2 if hits >= 1 else 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True)
    ap.add_argument("--label", required=True)
    args = ap.parse_args()

    total = 0
    rows = []
    for q, kw in QUESTIONS:
        ans = ask(args.base, q)
        sc = score(ans, kw)
        total += sc
        rows.append({"question": q, "score": sc, "answer": ans[:140]})

    mx = len(QUESTIONS) * 2
    print(f"{args.label}: {total}/{mx} ({total/mx*100:.0f}%)")
    for r in rows:
        print(f"  [{r['score']}] {r['question']}\n      -> {r['answer']}")

    out = {"label": args.label, "total": total, "max": mx,
           "pct": round(total/mx*100), "rows": rows}
    path = f"/home/yoseph/yosephbernandus-blog/.inference/results/quality_{args.label}.json"
    with open(path, "w") as f:
        json.dump(out, f, indent=2)
    print(f"saved -> {path}")


if __name__ == "__main__":
    main()
