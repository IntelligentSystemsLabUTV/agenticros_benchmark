"""Summary of the real Go2 closed-loop runs (E5) from the agent logs.

  python3 real_closed_loop.py [real_closed_loop_dir]

The rosbags of these runs were not recorded: every number comes from agent.jsonl
(observations, decisions, controller verdicts, model calls with latency and tokens).
Prices in $/M tokens (input, output) as listed by the endpoint on 18 November 2026.
"""
import glob
import json
import os
import statistics as st
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
PRICES = {
    "thinkingmachines/Inkling-2-Small": (0.30, 1.00),
    "nvidia/Nemotron-3_5-Lightning": (0.06, 0.24),
    "nvidia/Nemotron-3.5-Super-VL": (0.30, 0.90),
    "nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B": (0.06, 0.24),
}


def summarize(path):
    ev = [json.loads(l) for l in open(path) if l.strip()]
    cfg = next(e for e in ev if e["event"] == "config")
    fin = next((e for e in ev if e["event"] == "finish"), None)
    steps = [e for e in ev if e["event"] == "step"]
    vlm = [e for e in ev if e["event"] == "vlm_call"]
    llm = [e for e in ev if e["event"] == "llm_call"]
    obs = [e for e in ev if e["event"] == "observation"]
    acts = [e for e in ev if e["event"] == "action"]
    navs = [e for e in ev if e["event"] == "nav"]
    ver = [e for e in ev if e["event"] == "verify"]
    cost = 0.0
    for e in vlm + llm:
        pin, pout = PRICES[e["model"]]
        cost += e["usage"][0] * pin / 1e6 + e["usage"][1] * pout / 1e6
    proposals = [s for s in steps if s.get("proposed")]
    rejected = [s for s in proposals if not s["accepted"]]
    unstick = [s for s in steps if "unstick" in (s.get("outcome") or "")]
    detour = [s for s in steps if (s.get("outcome") or "").startswith("blocked")]
    last_t = max(e["t"] for e in ev)
    # mission time starts after the request is parsed (as the finish event's "seconds")
    t0 = next((e["t"] for e in ev if e["event"] == "goal_raw"), 0.0)
    sight = [o for o in obs if o["observation"]["target"].get("visible")]
    return {
        "run": os.path.basename(os.path.dirname(path)),
        "prompt": cfg["prompt"],
        "vision": cfg["vision_model"], "reasoning": cfg["reasoning_model"], "policy": cfg["policy"],
        "max_steps": cfg["max_steps"], "max_seconds": cfg["max_seconds"],
        "finish": fin and {k: fin[k] for k in ("success", "reason", "message", "seconds", "step")},
        "duration_s": fin["seconds"] if fin else round(last_t - t0, 1),
        "interrupted": fin is None,
        "last_event_t": last_t,
        "steps": len(steps),
        "proposals": len(proposals), "rejected": len(rejected),
        "rejections": [(s["step"], s["proposed"], s["rejected_reason"], s["action"]) for s in rejected],
        "unstick": [(s["step"], s["outcome"]) for s in unstick],
        "detours": [(s["step"], s["outcome"]) for s in detour],
        "nav": [{k: n.get(k) for k in ("step", "kind", "ok", "status", "moved_m", "seconds", "requested_m", "target_m", "text")} for n in navs],
        "vlm_calls": len(vlm), "vlm_fallback": sum(e["fallback"] for e in vlm),
        "vlm_s": (round(st.median(e["seconds"] for e in vlm), 2), round(max(e["seconds"] for e in vlm), 2)),
        "llm_calls": len(llm), "llm_fallback": sum(e["fallback"] for e in llm),
        "llm_s": (round(st.median(e["seconds"] for e in llm), 2), round(max(e["seconds"] for e in llm), 2)),
        "verify": [(v["object"], v["match"]) for v in ver],
        "sightings": len(sight), "observations": len(obs),
        "goal_reached_at_s": [round(o["t"] - t0, 1) for o in obs if o.get("goal_reached")],
        "ranges_m": [o["observation"]["target"].get("distance_m") for o in sight],
        "action_s_total": round(sum(a["seconds"] for a in acts), 1),
        "cost_usd": round(cost, 4),
    }


def main():
    root = sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "real", "closed_loop")
    out = [summarize(p) for p in sorted(glob.glob(os.path.join(root, "*", "agent.jsonl")))]
    for r in out:
        print(json.dumps(r, indent=1))
    with open(os.path.join(root, "summary.json"), "w") as f:
        json.dump(out, f, indent=1)


if __name__ == "__main__":
    main()
