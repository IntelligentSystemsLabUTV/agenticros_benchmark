"""Goal-parsing benchmark: the agent's parseGoal prompt (agent.ts) on many reasoning models.

  python3 llm_parse_bench.py probe <model>...            reasoning switches on two requests
  python3 llm_parse_bench.py run <reps> <model>...       full benchmark -> results/llm_parse.jsonl
  python3 llm_parse_bench.py score                        summary table
The effective task is computed with the same post-processing as parseGoal.
"""
import json
import os
import sys
import time
from concurrent.futures import ThreadPoolExecutor

from llm_parse_cases import CASES, PLACES
from nebius_common import HERE, NO_THINK, chat, client, parse_json_object

OUT = os.path.join(HERE, "results", "llm_parse.jsonl")
os.makedirs(os.path.dirname(OUT), exist_ok=True)
PROBE_OUT = os.path.join(HERE, "results", "thinking_probe_text.jsonl")

COCO = ["person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat", "traffic light", "fire hydrant",
        "stop sign", "parking meter", "bench", "bird", "cat", "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe",
        "backpack", "umbrella", "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard", "sports ball", "kite", "baseball bat",
        "baseball glove", "skateboard", "surfboard", "tennis racket", "bottle", "wine glass", "cup", "fork", "knife", "spoon", "bowl",
        "banana", "apple", "sandwich", "orange", "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch",
        "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse", "remote", "keyboard", "cell phone", "microwave",
        "oven", "toaster", "sink", "refrigerator", "book", "clock", "vase", "scissors", "teddy bear", "hair drier", "toothbrush"]
ALIASES = {"phone": "cell phone", "cellphone": "cell phone", "mobile": "cell phone", "smartphone": "cell phone", "tv": "tv",
           "television": "tv", "monitor": "tv", "sofa": "couch", "plant": "potted plant", "bike": "bicycle"}

# Text-only models with tool calling on the serverless endpoint (2026-11-18), plus the vision models.
TEXT_FAST = {  # chosen with `probe` on 2026-11-18 (results/thinking_probe_text.jsonl)
    "nvidia/Nemotron-3_5-Lightning": {"chat_template_kwargs": {"enable_thinking": False}},
    "nvidia/NVIDIA-Nemotron-3-Nano-30B-A3B": {"chat_template_kwargs": {"enable_thinking": False}},
    "nvidia/nemotron-3-super-120b-a12b": {"chat_template_kwargs": {"enable_thinking": False}},
    "nvidia/Nemotron-3-Ultra-550b-a55b": {"chat_template_kwargs": {"enable_thinking": False}},
    "openai/gpt-oss-120b": {"reasoning_effort": "low"},
    "Qwen/Qwen3-30B-A3B-Instruct-2507": {},
    "Qwen/Qwen3-235B-A22B-Instruct-2507": {},
    "deepseek-ai/DeepSeek-V4-Pro-0813": {"chat_template_kwargs": {"thinking": False}},
    "zai-org/GLM-5.2": {"chat_template_kwargs": {"enable_thinking": False}},
    "zai-org/GLM-5.3": {"reasoning_effort": "low"},
    "MiniMaxAI/MiniMax-M3": {"chat_template_kwargs": {"enable_thinking": False}},
    "NousResearch/Hermes-4-405B": {},
    "reflection/beam": {"chat_template_kwargs": {"thinking": False}},
}
FAST = {**TEXT_FAST, **NO_THINK}


def resolve_coco(name):
    key = (name or "").strip().lower()
    key = ALIASES.get(key, key)
    return key if key in COCO else None


def system_prompt(context):
    places = PLACES if context == "places" else []
    remember = True  # NEBIUS_SESSION_PLACES=on, as in run_nebius_agent.sh
    remember_rules = ("mode=remember: save where the robot is now as a named place, e.g. 'remember this place as kitchen' -> "
                      "place 'kitchen' (the name the user gives, lower case). ") if remember else ""
    if places:
        place_rules = ("The robot has a map and navigates with Nav2 to these known places: "
                       + "; ".join(f"{n} ({d})" for n, d in places)
                       + ". mode=goto: go to one of these places, e.g. 'go to the bedroom' -> place bedroom; "
                       "target_description stays null unless the user also names an object to reach there. "
                       "For mode=approach set place to the known place where the target is (e.g. bed -> bedroom), "
                       "or null when the target is not tied to a known place. place must be exactly one of the known names or null. ")
    else:
        place_rules = ("To go to a room or place, use mode=approach with the object that identifies it as target: bedroom -> bed, "
                       "kitchen -> refrigerator, living room -> couch, bathroom -> toilet, dining room -> dining table. ")
    modes = '"approach"|"describe"|"move"|"stop"' + ('|"goto"' if places else "") + ('|"remember"' if remember else "")
    return ("You translate a user's request for a quadruped robot into a JSON task. Return JSON only with this schema: "
            f'{{"mode": {modes}, '
            '"target_description": string|null (English, e.g. "red fire hydrant"), '
            '"coco_class": string|null, "attributes": string[], "stop_distance_m": number|null, '
            '"search_direction": "left"|"right"|null, "moves": [{"rotate_deg": number} or {"advance_m": number}]'
            + (', "place": string|null' if (places or remember) else "") + "}. "
            "mode=approach: find an object and go near it or reach it. mode=describe: only look and describe, no motion. "
            + place_rules + remember_rules
            + "mode=move: explicit motions only (rotate_deg positive = left; advance_m forward). mode=stop: stop the robot. "
            f"coco_class must be exactly one of these COCO classes when the target is one of them, otherwise null: {', '.join(COCO)}. "
            "attributes lists properties a generic detector cannot verify (colour, material, size), e.g. [\"red\"]. "
            "stop_distance_m is the requested final distance from the target, or null if unspecified.")


def effective(parsed, context):
    """parseGoal post-processing (agent.ts)."""
    places = [n for n, _ in PLACES] if context == "places" else []
    raw_place = parsed.get("place").strip() if isinstance(parsed.get("place"), str) else ""
    allowed = ["approach", "describe", "move", "stop"] + (["goto"] if places else []) + ["remember"]
    pmode = parsed.get("mode") if parsed.get("mode") in allowed else None
    if pmode == "remember" and raw_place:
        return {"mode": "remember", "place": raw_place.lower(), "target": None, "coco": None, "attrs": [], "stop": None, "dir": "right", "moves": []}
    place = raw_place if raw_place in places else None
    mode = "approach" if (pmode == "goto" and not place) else "describe" if pmode == "remember" else (pmode or "describe")
    coco = resolve_coco(parsed.get("coco_class")) if isinstance(parsed.get("coco_class"), str) else None
    desc = parsed.get("target_description") if isinstance(parsed.get("target_description"), str) else None
    attrs = [a for a in parsed.get("attributes") or [] if isinstance(a, str) and a.strip()] if isinstance(parsed.get("attributes"), list) else []
    try:
        stop = float(parsed.get("stop_distance_m"))
        stop = stop if stop > 0 else None
    except Exception:
        stop = None
    moves = []
    for m in parsed.get("moves") or [] if isinstance(parsed.get("moves"), list) else []:
        m = m if isinstance(m, dict) else {}
        try:
            moves.append(("rotate", float(m["rotate_deg"])))
            continue
        except Exception:
            pass
        try:
            moves.append(("advance", float(m["advance_m"])))
        except Exception:
            pass
    if mode == "approach" and not desc:
        mode = "describe"
    elif mode == "move" and not moves and desc:
        mode = "approach"
    return {"mode": mode, "place": place, "target": desc, "coco": coco, "attrs": attrs, "stop": stop,
            "dir": "left" if parsed.get("search_direction") == "left" else "right", "moves": moves}


def check(eff, exp):
    """Per-field correctness of the effective task against the expectation."""
    res = {}
    if "mode" in exp:
        res["mode"] = eff["mode"] in (exp["mode"] if isinstance(exp["mode"], tuple) else (exp["mode"],))
    if "target" in exp:
        t = (eff["target"] or "").lower()
        res["target"] = any(k in t for k in exp["target"])
    if "coco" in exp:
        res["coco"] = eff["coco"] == exp["coco"]
    if "attrs" in exp:
        got = " ".join(eff["attrs"]).lower()
        res["attrs"] = all(a in got for a in exp["attrs"])
    if "stop" in exp:
        res["stop"] = (eff["stop"] is None) if exp["stop"] is None else (eff["stop"] is not None and abs(eff["stop"] - exp["stop"]) <= 0.05)
    if "dir" in exp:
        res["dir"] = eff["dir"] == exp["dir"]
    if "moves" in exp:
        ok = len(eff["moves"]) == len(exp["moves"])
        for (k, v), (ek, ev) in zip(eff["moves"], exp["moves"]):
            evs = ev if isinstance(ev, tuple) else (ev,)
            ok = ok and k == ek and any(abs(v - e) <= (1.0 if k == "rotate" else 0.02) for e in evs)
        res["moves"] = ok
    if "place" in exp:
        res["place"] = eff["place"] == exp["place"]
    return res


def one(model, extra, case_idx, rep, cfg_name):
    prompt, context, exp = CASES[case_idx]
    msgs = [{"role": "system", "content": system_prompt(context)}, {"role": "user", "content": prompt}]
    r = chat(client(), model, msgs, 1000, extra, timeout=30)
    parsed = parse_json_object(r.get("content", "")) if r["ok"] else None
    eff = effective(parsed or {}, context) if parsed is not None else None
    res = check(eff, exp) if eff else {}
    return {"model": model, "cfg": cfg_name, "extra": extra, "case": case_idx, "rep": rep, "prompt": prompt, "context": context,
            "ok": r["ok"], "error": r.get("error"), "latency": r["latency"], "usage": r.get("usage"),
            "reasoning_tokens": r.get("reasoning_tokens"), "finish": r.get("finish"), "json_ok": parsed is not None,
            "effective": eff, "checks": res, "correct": bool(res) and all(res.values()), "content": (r.get("content") or "")[:600]}


def main():
    cmd = sys.argv[1]
    if cmd == "probe":
        variants = {"default": {}, "effort_none": {"reasoning_effort": "none"}, "effort_low": {"reasoning_effort": "low"},
                    "ctk_thinking_false": {"chat_template_kwargs": {"thinking": False}},
                    "ctk_enable_thinking_false": {"chat_template_kwargs": {"enable_thinking": False}}}
        jobs = [(m, v, c) for m in sys.argv[2:] for v in variants for c in (0, 46)]
        with ThreadPoolExecutor(8) as ex, open(PROBE_OUT, "a") as out:
            for rec in ex.map(lambda j: one(j[0], variants[j[1]], j[2], 0, j[1]), jobs):
                out.write(json.dumps(rec) + "\n")
                print(f'{rec["model"][:36]:36s} {rec["cfg"]:26s} case={rec["case"]:2d} ok={int(rec["ok"])} json={int(rec["json_ok"])} '
                      f'correct={int(rec["correct"])} lat={rec["latency"]:.1f} tok={rec["usage"]} rt={rec["reasoning_tokens"]} '
                      f'{(rec["error"] or "")[:60]}', flush=True)
    elif cmd == "run":
        reps = int(sys.argv[2])
        models = sys.argv[3:]
        # "model@default": the provider's default settings (no reasoning switch)
        spec = [(m.split("@")[0], {} if m.endswith("@default") else FAST.get(m, {}), "default" if m.endswith("@default") else "fast") for m in models]
        jobs = [(m, e, c, i, r) for r in range(reps) for (m, e, c) in spec for i in range(len(CASES))]
        with ThreadPoolExecutor(12) as ex, open(OUT, "a") as out:
            for rec in ex.map(lambda j: one(j[0], j[1], j[3], j[4], j[2]), jobs):
                out.write(json.dumps(rec) + "\n")
                out.flush()
        print("done", len(jobs))
    elif cmd == "score":
        import statistics as st
        recs = [json.loads(l) for l in open(OUT)]
        by = {}
        for r in recs:
            by.setdefault(r["model"] + ("@default" if r["cfg"] == "default" else ""), []).append(r)
        rows = []
        for m, l in by.items():
            lat = sorted(r["latency"] for r in l if r["ok"])
            p90 = lat[int(0.9 * (len(lat) - 1))] if lat else float("nan")
            fields = {}
            for r in l:
                for k, v in (r["checks"] or {}).items():
                    fields.setdefault(k, []).append(v)
            rows.append((sum(r["correct"] for r in l) / len(l), m, len(l), sum(r["ok"] for r in l) / len(l), sum(r["json_ok"] for r in l) / len(l),
                         {k: sum(v) / len(v) for k, v in fields.items()}, st.median(lat) if lat else float("nan"), p90,
                         sum(1 for r in l if r["latency"] > 10) / len(l)))
        for acc, m, n, ok, js, f, med, p90, slow in sorted(rows, reverse=True):
            print(f"{m:40s} n={n:3d} task_acc={acc:.2f} ok={ok:.2f} json={js:.2f} " + " ".join(f"{k}={v:.2f}" for k, v in sorted(f.items()))
                  + f" lat_med={med:.2f} p90={p90:.2f} >10s={slow:.2f}")


if __name__ == "__main__":
    main()
