"""Ablations of the VLM call on a fixed subset of the benchmark queries.

  python3 vlm_ablation.py run <variant> <model>...   variant: think | k1000 | px
  python3 vlm_ablation.py score
think  provider defaults (reasoning on) instead of the profile's switch, same prompt and 500-token budget
k1000  boxes asked on a 0-1000 grid; px: boxes asked in pixels of the sent image
Boxes are read with the agent's normalize_box, i.e. what the robot would act on.
"""
import json
import os
import random
import sys
from concurrent.futures import ThreadPoolExecutor

from nebius_common import HERE, NO_THINK, box_reply_schema, chat, client, describe_box_messages, normalize_box, parse_json_object
from vlm_bench import BENCH, frame_url, load_gt, summarize

OUT = os.path.join(HERE, "results", "vlm_ablation")
SUBSET = 120


def subset():
    q = json.load(open(os.path.join(BENCH, "queries.json")))
    rng = random.Random(11)
    pos = [x for x in q if x["positive"]]
    neg = [x for x in q if not x["positive"]]
    rng.shuffle(pos)
    rng.shuffle(neg)
    return pos[:80] + neg[:40]


def messages(q, variant):
    msgs = describe_box_messages(frame_url(q["frame"]), f"go to the {q['target']}", q["target"])
    if variant in ("k1000", "px"):
        t = msgs[1]["content"][0]["text"]
        old = ("Coordinates are fractions of the image width and height: 0.0 = left/top edge, 1.0 = right/bottom edge "
               "(e.g. [0.12, 0.40, 0.25, 0.61]). ")
        new = ("Coordinates are on a 0-1000 grid: 0 = left/top edge, 1000 = right/bottom edge (e.g. [120, 400, 250, 610]). " if variant == "k1000"
               else "Coordinates are pixels of the image, which is 1024x576: x from 0 (left) to 1024, y from 0 (top) to 576. ")
        assert old in t
        msgs[1]["content"][0]["text"] = t.replace(old, new)
    return msgs


def one(model, variant, q):
    extra = {} if variant == "think" else NO_THINK.get(model, {})
    r = chat(client(), model, messages(q, variant), 500, extra, box_reply_schema(), timeout=60)
    parsed = parse_json_object(r.get("content", "")) if r["ok"] else None
    t = (parsed or {}).get("target") or {}
    box = normalize_box(t.get("bbox")) if t.get("visible") is True else None
    return {**q, "model": model, "variant": variant, "rep": 0, "ok": r["ok"], "error": r.get("error"), "latency": r["latency"],
            "usage": r.get("usage"), "reasoning_tokens": r.get("reasoning_tokens"), "finish": r.get("finish"),
            "parse_ok": parsed is not None, "visible": box is not None or (t.get("visible") is True and variant != "unit" and False),
            "said_visible": t.get("visible") is True, "box": box, "raw_bbox": t.get("bbox")}


def run(variant, models):
    os.makedirs(OUT, exist_ok=True)
    qs = subset()
    for m in models:
        with ThreadPoolExecutor(4) as ex, open(os.path.join(OUT, f"{m.replace('/', '__')}__{variant}.jsonl"), "a") as f:
            for rec in ex.map(lambda q: one(m, variant, q), qs):
                f.write(json.dumps(rec) + "\n")
        print(m, variant, "done", flush=True)


def score():
    gt = load_gt()
    keys = {(q["frame"], q["target"]) for q in subset()}
    rows = []
    for p in sorted(os.listdir(OUT)):
        recs = [json.loads(l) for l in open(os.path.join(OUT, p))]
        ok = [r for r in recs if r["ok"]]
        s = summarize(ok, gt)
        rt = [r["reasoning_tokens"] or 0 for r in ok]
        rows.append((p[:-6], len(recs), sum(1 for r in recs if not r["ok"]), sum(1 for r in ok if not r["parse_ok"]),
                     sum(1 for r in ok if r.get("finish") == "length"), s))
    # the same subset from the main benchmark ("unit" = agent prompt, reasoning off)
    from vlm_bench import RESULTS
    for p in sorted(os.listdir(RESULTS)):
        recs = [json.loads(l) for l in open(os.path.join(RESULTS, p)) if json.loads(l)["rep"] == 0]
        recs = [r for r in recs if (r["frame"], r["target"]) in keys and r["ok"]]
        if recs:
            rows.append((p[:-6] + "__unit", len(recs), 0, sum(1 for r in recs if not r["parse_ok"]), 0, summarize(recs, gt)))
    for name, n, err, pf, trunc, s in sorted(rows):
        print(f"{name:52s} n={n:3d} err={err:3d} parse_fail={pf:3d} truncated={trunc:3d} TPR={s['TPR']:.2f} FPR={s['FPR']:.2f} "
              f"IoU={s['iou_med']:.2f} bear={s['bearing_med']:.1f} lat={s['lat_med']:.2f}/{s['lat_p90']:.2f}")


if __name__ == "__main__":
    if sys.argv[1] == "run":
        run(sys.argv[2], sys.argv[3:])
    else:
        score()
