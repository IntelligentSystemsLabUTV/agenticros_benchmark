"""Endpoint availability and latency over time: one minimal request per model every period.

Usage: python3 availability.py <period_s> <rounds>  -> results/availability.jsonl
"""
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor

from llm_parse_bench import FAST
from nebius_common import HERE, chat, client

OUT = os.path.join(HERE, "results", "availability.jsonl")
os.makedirs(os.path.dirname(OUT), exist_ok=True)


def ping(model):
    r = chat(client(timeout=30), model, [{"role": "user", "content": "Reply with the single word OK."}], 50, FAST.get(model, {}), timeout=30)
    return {"wall": time.time(), "model": model, "ok": r["ok"], "latency": round(r["latency"], 3), "error": (r.get("error") or "")[:160],
            "content": (r.get("content") or "")[:20]}


def main():
    period, rounds = float(sys.argv[1]), int(sys.argv[2])
    models = sorted(FAST)
    for _ in range(rounds):
        t0 = time.time()
        with ThreadPoolExecutor(8) as ex, open(OUT, "a") as out:
            for rec in ex.map(ping, models):
                out.write(json.dumps(rec) + "\n")
        time.sleep(max(0, period - (time.time() - t0)))


if __name__ == "__main__":
    main()
