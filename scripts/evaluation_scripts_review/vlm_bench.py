"""VLM grounding benchmark on the Go2-camera frames (capture_go2.py + gt3.py).

  python3 vlm_bench.py queries                     build bench/queries.json from bench/gt.json
  python3 vlm_bench.py run <rep> <model>...        agent's describeBox prompt -> results/vlm/<model>.jsonl
  python3 vlm_bench.py score [--csv out.csv]       summary per model
Range is sampled like the agent (12th percentile in the inner box) on the lidar depth image
(what the agent reads) and on the ground-truth depth (box error only).
"""
import json
import math
import os
import random
import sys
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from PIL import Image

from nebius_common import HERE, NO_THINK, bearing_from_x, box_reply_schema, chat, client, describe_box_messages, jpeg_data_url, normalize_box, parse_json_object

# EVAL_BENCH selects the data set: "bench" (simulation, default) or e.g. "bench_real" (real Go2 frames, your own gt.json)
BENCH_NAME = os.environ.get("EVAL_BENCH", "bench")
BENCH = os.path.join(HERE, BENCH_NAME)
FRAMES = os.path.join(BENCH, "frames")
RESULTS = os.path.join(HERE, "results", "vlm" if BENCH_NAME == "bench" else f"vlm_{BENCH_NAME}")
HFOV = float(os.environ.get("EVAL_HFOV_DEG", 94.7))
POS_MIN_PX = 120          # visible pixels (640x360) for a target to count as visible
TARGETS = ["refrigerator", "bed", "sofa", "television", "dining table", "chair", "wardrobe", "fitness machine", "barbell",
           "trash can", "nightstand", "desk", "front door", "shoe rack", "coffee table"]
if os.environ.get("EVAL_TARGETS"):  # real frames: the annotated categories
    TARGETS = [t.strip() for t in os.environ["EVAL_TARGETS"].split(",") if t.strip()]
LOOKALIKE = {"bed": ["sofa"], "sofa": ["bed"], "desk": ["coffee table", "dining table"], "coffee table": ["desk", "dining table"],
             "refrigerator": ["wardrobe"], "wardrobe": ["refrigerator", "front door"], "front door": ["wardrobe"],
             "dining table": ["desk", "coffee table"], "nightstand": ["trash can"], "trash can": ["nightstand"],
             # real frames: annotated look-alikes that are not targets, and a false positive seen in the pre-screen
             "shoulder bag": ["backpack"], "extension cord": ["toolbox"], "fire extinguisher": ["fire hydrant"]}
COCO_MAP = {"refrigerator": "refrigerator", "bed": "bed", "sofa": "couch", "television": "tv", "dining table": "dining table", "chair": "chair",
            # real frames
            "backpack": "backpack", "person": "person", "bottle": "bottle", "fire hydrant": "fire hydrant"}


def load_gt():
    return json.load(open(os.path.join(BENCH, "gt.json")))


def build_queries():
    gt = load_gt()
    rng = random.Random(7)
    queries = []
    for frame, g in sorted(gt.items()):
        vis = {}
        for o in g["objects"]:
            vis[o["category"]] = max(vis.get(o["category"], 0), o["visible_px"])
        pos = [c for c in TARGETS if vis.get(c, 0) >= POS_MIN_PX]
        other = [c for c in sorted(vis) if c not in TARGETS and vis[c] >= POS_MIN_PX]  # visible non-targets (look-alikes)
        absent = [c for c in TARGETS if vis.get(c, 0) == 0]
        rng.shuffle(pos)
        for c in pos[:3]:
            queries.append({"frame": frame, "target": c, "positive": True})
        # one negative per frame: a look-alike of a visible object when there is one
        look = [l for c in pos + other for l in LOOKALIKE.get(c, []) if l in absent]
        if look:
            queries.append({"frame": frame, "target": rng.choice(look), "positive": False, "lookalike": True})
        elif absent:
            queries.append({"frame": frame, "target": rng.choice(absent), "positive": False, "lookalike": False})
    json.dump(queries, open(os.path.join(BENCH, "queries.json"), "w"), indent=0)
    npos = sum(q["positive"] for q in queries)
    print(f"{len(queries)} queries: {npos} positive, {len(queries) - npos} negative "
          f"({sum(1 for q in queries if q.get('lookalike'))} look-alikes) on {len(gt)} frames")


_img_cache = {}


def frame_url(frame, width=1024):
    key = (frame, width)
    if key not in _img_cache:
        _img_cache[key] = jpeg_data_url(Image.open(os.path.join(FRAMES, f"{frame}.png")), width)[0]
    return _img_cache[key]


def run_one(model, q, rep):
    extra = NO_THINK.get(model, {})
    msgs = describe_box_messages(frame_url(q["frame"]), f"go to the {q['target']}", q["target"])
    r = chat(client(), model, msgs, 500, extra, box_reply_schema(), timeout=60)
    parsed = parse_json_object(r.get("content", "")) if r["ok"] else None
    t = (parsed or {}).get("target") or {}
    box = normalize_box(t.get("bbox")) if t.get("visible") is True else None
    return {**q, "model": model, "rep": rep, "ok": r["ok"], "error": r.get("error"), "latency": r["latency"],
            "usage": r.get("usage"), "reasoning_tokens": r.get("reasoning_tokens"), "parse_ok": parsed is not None,
            "visible": box is not None, "box": box, "raw_bbox": t.get("bbox"), "summary": (parsed or {}).get("summary"),
            "doorways": (parsed or {}).get("doorways"), "content": (r.get("content") or "")[:800]}


def run(rep, models):
    queries = json.load(open(os.path.join(BENCH, "queries.json")))
    os.makedirs(RESULTS, exist_ok=True)
    for model in models:
        path = os.path.join(RESULTS, model.replace("/", "__") + ".jsonl")
        done = set()
        if os.path.exists(path):
            for l in open(path):
                r = json.loads(l)
                if r["ok"]:
                    done.add((r["frame"], r["target"], r["rep"]))
        todo = [q for q in queries if (q["frame"], q["target"], rep) not in done]
        with ThreadPoolExecutor(8) as ex, open(path, "a") as out:
            for rec in ex.map(lambda q: run_one(model, q, rep), todo):
                out.write(json.dumps(rec) + "\n")
                out.flush()
        print(f"{model}: rep {rep}, {len(todo)} queries", flush=True)


def inner(b):
    w, h = b[2] - b[0], b[3] - b[1]
    return [b[0] + w * 0.25, b[1] + h * 0.15, b[2] - w * 0.25, b[3] - h * 0.15]


def roi_depth(depth, box, pct=12):
    H, W = depth.shape
    x0, y0 = int(math.floor(box[0] * W)), int(math.floor(box[1] * H))
    x1, y1 = max(x0 + 1, int(math.ceil(box[2] * W))), max(y0 + 1, int(math.ceil(box[3] * H)))
    v = depth[y0:y1, x0:x1]
    v = v[np.isfinite(v) & (v > 0) & (v <= 40)]
    if v.size == 0:
        return None
    v = np.sort(v)
    return float(v[min(len(v) - 1, int(pct / 100 * len(v)))])


def iou(a, b):
    x0, y0, x1, y1 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    inter = max(0, x1 - x0) * max(0, y1 - y0)
    u = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / u if u > 0 else 0


_depth = {}


def depth(frame, kind):
    if (frame, kind) not in _depth:
        _depth[(frame, kind)] = np.load(os.path.join(FRAMES, f"{frame}.{kind}.npy"))
    return _depth[(frame, kind)]


def score_box(frame, target, box, gt):
    """Geometry of one predicted box against the visible instances of the target."""
    inst = [o for o in gt[frame]["objects"] if o["category"] == target and o.get("visible_box") and o["visible_px"] >= 20]
    if not inst or box is None:
        return {}
    cx = (box[0] + box[2]) / 2
    pb = bearing_from_x(cx, HFOV)
    k = int(np.argmin([abs(pb - o["bearing_deg"]) for o in inst]))
    o = inst[k]
    out = {"bearing_err": abs(pb - o["bearing_deg"]), "iou": max(iou(box, i["visible_box"]) for i in inst),
           "hit": any(i["visible_box"][0] - 0.02 <= cx <= i["visible_box"][2] + 0.02 for i in inst)}
    gds = [i["distance_m"] for i in inst if i.get("distance_m")]
    for kind in ("lidardepth", "gtdepth"):
        if not os.path.exists(os.path.join(FRAMES, f"{frame}.{kind}.npy")):
            continue  # real frames: no ground-truth depth image
        d = roi_depth(depth(frame, kind), inner(box))
        if d is not None and gds:
            out[f"range_err_{kind}"] = min(abs(d - g) for g in gds)
            out["gt_dist"] = o.get("distance_m") or min(gds)
        elif gds:
            out[f"range_none_{kind}"] = True
    return out


def summarize(recs, gt):
    tp = sum(1 for r in recs if r["positive"] and r["visible"])
    fn = sum(1 for r in recs if r["positive"] and not r["visible"])
    fp = sum(1 for r in recs if not r["positive"] and r["visible"])
    tn = sum(1 for r in recs if not r["positive"] and not r["visible"])
    look = [r for r in recs if not r["positive"] and r.get("lookalike")]
    geo = [score_box(r["frame"], r["target"], r["box"], gt) for r in recs if r["positive"] and r["visible"]]
    g = lambda k: np.array([x[k] for x in geo if k in x])
    lat = np.array([r["latency"] for r in recs if r["ok"]])
    toks = [r["usage"][0] for r in recs if r.get("usage")]
    otoks = [r["usage"][1] for r in recs if r.get("usage")]
    be, io, rl, rg = g("bearing_err"), g("iou"), g("range_err_lidardepth"), g("range_err_gtdepth")
    gd = g("gt_dist")
    n_range_none = sum(1 for x in geo if x.get("range_none_lidardepth"))
    return {
        "n": len(recs), "errors": sum(1 for r in recs if not r["ok"]), "parse_fail": sum(1 for r in recs if r["ok"] and not r["parse_ok"]),
        "TPR": tp / max(1, tp + fn), "FPR": fp / max(1, fp + tn),
        "FPR_lookalike": sum(1 for r in look if r["visible"]) / max(1, len(look)),
        "bearing_med": float(np.median(be)) if be.size else float("nan"), "bearing_p90": float(np.percentile(be, 90)) if be.size else float("nan"),
        "within_alignment_12deg": float((be <= 12).mean()) if be.size else float("nan"),
        "iou_med": float(np.median(io)) if io.size else float("nan"), "iou_ge_05": float((io >= 0.5).mean()) if io.size else float("nan"),
        "hit": float(np.mean([x["hit"] for x in geo if "hit" in x])) if geo else float("nan"),
        "range_err_lidar_med": float(np.median(rl)) if rl.size else float("nan"),
        "range_ok_lidar": float(((rl <= 0.3) | (rl <= 0.2 * np.maximum(gd[: rl.size] if gd.size >= rl.size else rl, 0.3))).mean()) if rl.size else float("nan"),
        "range_missing_lidar": n_range_none / max(1, len(geo)),
        "range_err_gt_med": float(np.median(rg)) if rg.size else float("nan"),
        "lat_med": float(np.median(lat)) if lat.size else float("nan"), "lat_p90": float(np.percentile(lat, 90)) if lat.size else float("nan"),
        "over_20s": float((lat > 20).mean()) if lat.size else float("nan"),
        "tok_in": int(np.median(toks)) if toks else 0, "tok_out": int(np.median(otoks)) if otoks else 0,
    }


def score(csv=None):
    gt = load_gt()
    rows = []
    for path in sorted(os.listdir(RESULTS)):
        if not path.endswith(".jsonl"):
            continue
        recs = [json.loads(l) for l in open(os.path.join(RESULTS, path))]
        recs = [r for r in recs if r["ok"]] + [r for r in recs if not r["ok"]]
        seen, uniq = set(), []
        for r in recs:  # one record per (query, rep): successful one first
            key = (r["frame"], r["target"], r["rep"])
            if key not in seen:
                seen.add(key)
                uniq.append(r)
        ok = [r for r in uniq if r["ok"]]
        s = summarize(ok, gt)
        s["errors"] = sum(1 for r in uniq if not r["ok"])
        s["model"] = path[:-6].replace("__", "/")
        s["reps"] = len({r["rep"] for r in uniq})
        # per-rep TPR spread
        reps = sorted({r["rep"] for r in ok})
        if len(reps) > 1:
            s["TPR_reps"] = [round(summarize([r for r in ok if r["rep"] == k], gt)["TPR"], 3) for k in reps]
        rows.append(s)
    rows.sort(key=lambda s: -s["iou_med"] if s["iou_med"] == s["iou_med"] else 0)
    for s in rows:
        print(f"{s['model']:38s} n={s['n']:4d} err={s['errors']:3d} TPR={s['TPR']:.2f} FPR={s['FPR']:.2f} look={s['FPR_lookalike']:.2f} "
              f"bear={s['bearing_med']:.1f}/{s['bearing_p90']:.1f} IoU={s['iou_med']:.2f} hit={s['hit']:.2f} "
              f"rangeL={s['range_err_lidar_med']:.2f} miss={s['range_missing_lidar']:.2f} rangeGT={s['range_err_gt_med']:.2f} "
              f"lat={s['lat_med']:.2f}/{s['lat_p90']:.2f} >20s={s['over_20s']:.2f} tok={s['tok_in']}/{s['tok_out']} {s.get('TPR_reps', '')}")
    if csv:
        import csv as _csv
        with open(csv, "w", newline="") as f:
            w = _csv.DictWriter(f, fieldnames=sorted({k for s in rows for k in s}))
            w.writeheader()
            w.writerows(rows)


if __name__ == "__main__":
    cmd = sys.argv[1]
    if cmd == "queries":
        build_queries()
    elif cmd == "run":
        run(int(sys.argv[2]), sys.argv[3:])
    elif cmd == "score":
        score(sys.argv[sys.argv.index("--csv") + 1] if "--csv" in sys.argv else None)
