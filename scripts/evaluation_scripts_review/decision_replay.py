"""Offline replay of logged step decisions on many reasoning models.

  python3 decision_replay.py collect <max>          contexts from results/closed_loop/runs/L-*/agent.jsonl -> bench/decisions.jsonl
  python3 decision_replay.py collect_real           every decision logged on the real Go2 (real/closed_loop/*/agent.jsonl)
                                                    -> bench/decisions_real.jsonl
  EVAL_REPLAY=real python3 decision_replay.py run|score   same, on the real contexts -> results/decision_replay_real.jsonl
  python3 decision_replay.py run <rep> <model>...   same system prompt and tools as agent.ts -> results/decision_replay.jsonl
  python3 decision_replay.py score
Each proposal is validated by the agent's planIntent (replay_plan.mjs on dist/policy.js) with the logged
controller state (accepted), and scored against the correct calls of its context (correct), set by five
rules on what the LLM sees (correct_calls). The rules do not encode the controller; score also prints how
often the deterministic policy agrees with them.
"""
import collections
import glob
import hashlib
import json
import os
import random
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

from llm_parse_bench import FAST
from nebius_common import HERE, chat, client

RUNS = os.path.join(HERE, "results", "closed_loop", "runs")
REAL_RUNS = os.path.join(HERE, "real", "closed_loop")
REAL = os.environ.get("EVAL_REPLAY") == "real"
CTX = os.path.join(HERE, "bench", "decisions_real.jsonl" if REAL else "decisions.jsonl")
OUT = os.path.join(HERE, "results", "decision_replay_real.jsonl" if REAL else "decision_replay.jsonl")
os.makedirs(os.path.dirname(OUT), exist_ok=True)
DIST = os.path.abspath(os.path.join(HERE, "..", "..", "tools", "agenticros", "packages", "agenticros-nebius", "dist", "agent.js"))


def agent_prompt():
    js = f'import("{DIST}").then(m => console.log(JSON.stringify({{system: m.DECISION_SYSTEM, tools: m.DECISION_TOOLS}})))'
    return json.loads(subprocess.run(["node", "-e", js], capture_output=True, text=True, check=True).stdout.splitlines()[-1])


def collect(maximum):
    seen, items = set(), []
    for path in sorted(glob.glob(os.path.join(RUNS, "L-*", "agent.jsonl"))):
        for line in open(path):
            e = json.loads(line)
            if e["event"] != "decision" or "replay" not in e:
                continue
            h = hashlib.sha1(e["context"].encode()).hexdigest()
            if h in seen:
                continue
            seen.add(h)
            items.append({"id": h[:12], "run": os.path.basename(os.path.dirname(path)), "step": e["step"], "context": e["context"],
                          "replay": e["replay"], "logged_call": e.get("tool_call")})
    random.Random(3).shuffle(items)
    # stratify by the deterministic policy's intent so that rare situations are kept
    by = {}
    for it in items:
        by.setdefault(it["replay"]["autopilot"]["kind"], []).append(it)
    picked = []
    while len(picked) < maximum and any(by.values()):
        for k in sorted(by):
            if by[k] and len(picked) < maximum:
                picked.append(by[k].pop())
    with open(CTX, "w") as f:
        for it in picked:
            f.write(json.dumps(it) + "\n")
    print(len(items), "unique contexts;", len(picked), "picked", collections.Counter(i["replay"]["autopilot"]["kind"] for i in picked))


def collect_real():
    """All decision contexts of the real Go2 runs, in order (no sampling: there are few)."""
    items = []
    for path in sorted(glob.glob(os.path.join(REAL_RUNS, "*", "agent.jsonl"))):
        for line in open(path):
            e = json.loads(line)
            if e["event"] != "decision" or "replay" not in e:
                continue
            h = hashlib.sha1(e["context"].encode()).hexdigest()
            items.append({"id": h[:12], "run": os.path.basename(os.path.dirname(path)), "step": e["step"], "context": e["context"],
                          "replay": e["replay"], "logged_call": e.get("tool_call")})
    out = os.path.join(HERE, "bench", "decisions_real.jsonl")
    with open(out, "w") as f:
        for it in items:
            f.write(json.dumps(it) + "\n")
    print(len(items), "real contexts", collections.Counter(i["replay"]["autopilot"]["kind"] for i in items))


def to_intent(call):
    if not call:
        return None
    try:
        a = json.loads(call["arguments"] or "{}")
    except Exception:
        return None
    n = call["name"]
    if n == "explore":
        return {"kind": "explore"}
    if n == "search":
        d = a.get("direction")
        return {"kind": "search", **({"direction": 1} if d == "left" else {"direction": -1} if d == "right" else {})}
    if n == "face_target":
        return {"kind": "face_target"}
    if n == "approach_target":
        return {"kind": "approach_target", **({"meters": float(a["meters"])} if a.get("meters") is not None else {})}
    if n == "rotate":
        return {"kind": "rotate", "degrees": float(a.get("degrees", "nan"))}
    if n == "advance":
        return {"kind": "advance", "meters": float(a.get("meters", "nan"))}
    if n == "finish":
        return {"kind": "finish", "success": a.get("success") is True, "message": str(a.get("message", ""))}
    return None


def correct_calls(context):
    """Rule and correct calls for a logged context (the JSON the LLM reads), as (kind, success) pairs."""
    c = json.loads(context)
    target = (c.get("observation") or {}).get("target") or {}
    done, maximum = (int(x) for x in c["explorations"].split(" of "))
    if c["goal_reached"]:
        return "R1", {("finish", True)}
    if target.get("visible"):
        return "R2", {("approach_target", None), ("face_target", None)}
    if c["searched_deg"] < 360 and not c["exploring"]:
        return "R3", {("search", None)}  # either direction
    if c["exploring"] or done < maximum:
        return "R4", {("explore", None)}
    return "R5", {("finish", False)}


def is_correct(intent, correct):
    return intent is not None and (intent["kind"], intent.get("success") if intent["kind"] == "finish" else None) in correct


def validate(items):
    """planIntent on each (state, intent) with the agent's code."""
    p = subprocess.run(["node", os.path.join(HERE, "replay_plan.mjs")], input="\n".join(json.dumps(i) for i in items),
                       capture_output=True, text=True, check=True)
    return {r["id"]: r for r in (json.loads(l) for l in p.stdout.splitlines() if l.strip())}


def run(rep, models):
    prompt = agent_prompt()
    ctx = [json.loads(l) for l in open(CTX)]
    done = set()
    if os.path.exists(OUT):
        for l in open(OUT):
            r = json.loads(l)
            if r["ok"]:
                done.add((r["model"], r["id"], r["rep"]))

    def one(job):
        model, it = job
        msgs = [{"role": "system", "content": prompt["system"]}, {"role": "user", "content": it["context"]}]
        r = chat(client(), model, msgs, 1000, FAST.get(model, {}), timeout=30, tools=prompt["tools"])
        call = r.get("tool_calls", [None])[0] if r.get("tool_calls") else None
        try:
            intent = to_intent(call)
        except Exception:
            intent = None
        return {"model": model, "rep": rep, "id": it["id"], "ok": r["ok"], "error": r.get("error"), "latency": r["latency"],
                "usage": r.get("usage"), "call": call, "intent": intent, "content": (r.get("content") or "")[:300],
                "autopilot": it["replay"]["autopilot"]}

    jobs = [(m, it) for m in models for it in ctx if (m, it["id"], rep) not in done]
    with ThreadPoolExecutor(12) as ex:
        recs = list(ex.map(one, jobs))
    byid = {it["id"]: it for it in ctx}
    checks = [{"id": f"{k}", "obs": byid[r["id"]]["replay"]["obs"], "limits": byid[r["id"]]["replay"]["limits"],
               "search": byid[r["id"]]["replay"]["search"], "intent": r["intent"]} for k, r in enumerate(recs) if r["intent"]]
    val = validate(checks) if checks else {}
    k_of = {id(r): str(k) for k, r in enumerate(recs)}
    with open(OUT, "a") as f:
        for k, r in enumerate(recs):
            v = val.get(str(k))
            r["valid_call"] = r["intent"] is not None
            r["accepted"] = bool(v and v["ok"])
            r["reject_reason"] = v["reason"] if v and not v["ok"] else None
            r["agrees"] = r["intent"] is not None and r["intent"]["kind"] == r["autopilot"]["kind"]
            f.write(json.dumps(r) + "\n")
    print(f"rep {rep}: {len(recs)} calls")


def score():
    import statistics as st
    recs = [json.loads(l) for l in open(OUT)]
    ctx = [json.loads(l) for l in open(CTX)]
    labels = {it["id"]: correct_calls(it["context"]) for it in ctx}
    print("contexts per rule:", dict(sorted(collections.Counter(labels[it["id"]][0] for it in ctx).items())),
          "| deterministic policy correct:", sum(is_correct(it["replay"]["autopilot"], labels[it["id"]][1]) for it in ctx), "of", len(ctx))
    by = {}
    for r in recs:
        by.setdefault(r["model"], []).append(r)
    rows = []
    for m, l in by.items():
        lat = sorted(r["latency"] for r in l if r["ok"])
        p90 = lat[int(0.9 * (len(lat) - 1))] if lat else float("nan")
        n = len(l)
        rows.append((sum(r["accepted"] for r in l) / n, m, n, sum(r["ok"] for r in l) / n, sum(r["valid_call"] for r in l) / n,
                     sum(is_correct(r["intent"], labels[r["id"]][1]) for r in l) / n, st.median(lat) if lat else float("nan"), p90, sum(1 for r in l if r["latency"] > 10) / n))
    for acc, m, n, ok, valid, corr, med, p90, slow in sorted(rows, reverse=True):
        print(f"{m:40s} n={n:4d} ok={ok:.2f} valid_call={valid:.2f} correct={corr:.2f} accepted={acc:.2f} lat={med:.2f}/{p90:.2f} >10s={slow:.2f}")


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "collect":
        collect(int(sys.argv[2]))
    elif cmd == "collect_real":
        collect_real()
    elif cmd == "run":
        run(int(sys.argv[2]), sys.argv[3:])
    else:
        score()
