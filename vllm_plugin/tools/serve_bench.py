#!/usr/bin/env python3
"""Served decode speed for the README tables: four fixed greedy prompts (code, math, prose, SQL), one at a time,
against a running server (stdlib only).

  python3 vllm_plugin/tools/serve_bench.py [--max-tokens 256] [--repeats 3] [--extra '{"reasoning_effort":"low"}']

Decode speed is tokens after the first streamed chunk / time after it, so prefill is not in it. Each prompt reports
the median of its repeats; "average" is the mean of the four medians. Step time and accepted tokens per step come
from the server's speculative-decoding counters. Reads VLLM_API_KEY.
"""
import argparse
import json
import os
import statistics
import time
import urllib.request

PROMPTS = {
    "code": "Write a Python class for an LRU cache with get, put and delete methods, type hints, docstrings and unit tests.",
    "math": "Solve step by step: a train leaves A at 9:00 at 80 km/h, another leaves B, 350 km away, at 9:30 at 120 km/h "
            "towards it. When and where do they meet? Then check the result.",
    "prose": "Write a long story about a lighthouse keeper who finds a message in a bottle.",
    "sql": "Write a PostgreSQL schema for a library (books, authors, members, loans) and five useful queries with "
           "explanations.",
}


def request(base, path, body=None):
    head = {"Content-Type": "application/json", "Authorization": f"Bearer {os.environ.get('VLLM_API_KEY', 'none')}"}
    return urllib.request.urlopen(
        urllib.request.Request(base + path, json.dumps(body).encode() if body else None, head), timeout=600)


def drafts(base):
    """(speculative steps, accepted draft tokens) so far; zeros without a drafter."""
    out = {"vllm:spec_decode_num_drafts_total": 0.0, "vllm:spec_decode_num_accepted_tokens_total": 0.0}
    for line in request(base, "/metrics").read().decode().splitlines():
        name = line.split("{")[0].split(" ")[0]
        if name in out:
            out[name] += float(line.rsplit(" ", 1)[1])
    return tuple(out.values())


def run(base, model, prompt, max_tokens, extra):
    body = {"model": model, "messages": [{"role": "user", "content": prompt}], "max_tokens": max_tokens,
            "temperature": 0, "ignore_eos": True, "stream": True,
            "stream_options": {"include_usage": True, "continuous_usage_stats": True}, **extra}
    first = last = None
    for raw in request(base, "/v1/chat/completions", body):
        line = raw.decode().strip()
        if not line.startswith("data:") or line.endswith("[DONE]"):
            continue
        ev = json.loads(line[5:])
        n = (ev.get("usage") or {}).get("completion_tokens", 0)
        if ev.get("choices") and n:
            now = (time.perf_counter(), n)
            first = first or now
            if n > (last or (0, 0))[1]:
                last = now
    if last[1] != max_tokens:
        raise SystemExit(f"expected {max_tokens} tokens, got {last[1]}")
    return last[1] - first[1], last[0] - first[0]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--base", default="http://127.0.0.1:8000")
    ap.add_argument("--max-tokens", type=int, default=256)
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--extra", type=json.loads, default={}, help="JSON merged into each request")
    a = ap.parse_args()
    model = json.load(request(a.base, "/v1/models"))["data"][0]["id"]
    run(a.base, model, "Count from one to fifty in words.", 64, a.extra)  # warm up
    speeds, tokens, seconds = {k: [] for k in PROMPTS}, 0, 0.0
    d0 = drafts(a.base)
    for _ in range(a.repeats):
        for k, p in PROMPTS.items():
            n, dt = run(a.base, model, p, a.max_tokens, a.extra)
            speeds[k].append(n / dt)
            tokens, seconds = tokens + n, seconds + dt
    steps, accepted = (y - x for x, y in zip(d0, drafts(a.base)))
    med = {k: statistics.median(v) for k, v in speeds.items()}
    for k, v in speeds.items():
        print(f"{k:6} {med[k]:6.1f} tok/s   ({' '.join(f'{x:.1f}' for x in v)})")
    tail = f", {1000 * seconds / steps:.2f} ms/step, {accepted / steps + 1:.2f} tokens/step" if steps else ""
    print(f"average {statistics.mean(med.values()):.1f} tok/s{tail}  [{model}, {a.max_tokens} tokens x {a.repeats}]")


if __name__ == "__main__":
    main()
