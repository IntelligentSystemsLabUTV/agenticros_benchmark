"""Local detector benchmark on the same frames and queries as vlm_bench.py.

  python3 det_bench.py run <detector>...      detections on every frame -> results/det/<detector>.json
  python3 det_bench.py score [--csv out]       per-detector summary on the COCO-mappable queries
Closed-vocabulary detectors (COCO): yolov8n (AgenticROS default), yolo11s, yolo26n/s/m, rfdetr-nano/small/medium/base/large,
with the agent's tiling. Open-vocabulary detectors prompted with the 15 target names: yoloe-26s-seg, yoloe-26m-seg,
gdino-tiny (Grounding DINO), owlv2 (OWLv2 base); scored on every query.
"""
import json
import os
import sys
import time

import numpy as np
from PIL import Image

from vlm_bench import BENCH, COCO_MAP, FRAMES, TARGETS, load_gt, score_box, summarize

_B = os.environ.get("EVAL_BENCH", "bench")
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results", "det" if _B == "bench" else f"det_{_B}")
THRESHOLD = 0.35  # NEBIUS_DETECTION_MIN_CONFIDENCE default
OPEN_VOCAB = ("yoloe", "gdino", "owlv2")


class OpenVocab:
    """Text-prompted detectors returning (target_index, conf, x, y, w, h) in pixels."""

    def __init__(self, name):
        self.name = name
        if name.startswith("yoloe"):
            from ultralytics import YOLO
            self.model = YOLO(f"{name}.pt")
            self.model.set_classes(TARGETS, self.model.get_text_pe(TARGETS))
        else:
            import torch
            from transformers import AutoModelForZeroShotObjectDetection, AutoProcessor
            mid = {"gdino-tiny": "IDEA-Research/grounding-dino-tiny", "owlv2": "google/owlv2-base-patch16-ensemble"}[name]
            self.proc = AutoProcessor.from_pretrained(mid)
            self.model = AutoModelForZeroShotObjectDetection.from_pretrained(mid).to("cuda").eval()
            self.torch = torch

    def detect(self, img):
        img = img.convert("RGB")
        W, H = img.size
        out = []
        if self.name.startswith("yoloe"):
            r = self.model.predict(img, conf=0.05, device=0, verbose=False, imgsz=640)[0]
            for (x0, y0, x1, y1), c, k in zip(r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy(), r.boxes.cls.cpu().numpy()):
                out.append((int(k), float(c), float(x0), float(y0), float(x1 - x0), float(y1 - y0)))
            return out
        torch = self.torch
        if self.name == "gdino-tiny":
            text = ". ".join(TARGETS) + "."
            inputs = self.proc(images=img, text=text, return_tensors="pt").to("cuda")
            with torch.no_grad():
                o = self.model(**inputs)
            res = self.proc.post_process_grounded_object_detection(o, inputs.input_ids, threshold=0.05, text_threshold=0.05,
                                                                   target_sizes=[(H, W)])[0]
            labels = res.get("text_labels", res.get("labels"))
            for b, s, lab in zip(res["boxes"].cpu().numpy(), res["scores"].cpu().numpy(), labels):
                lab = str(lab)
                k = next((i for i, t in enumerate(TARGETS) if t == lab), None)
                if k is None:
                    k = next((i for i, t in enumerate(TARGETS) if t in lab or lab in t), None)
                if k is not None and lab:
                    out.append((k, float(s), float(b[0]), float(b[1]), float(b[2] - b[0]), float(b[3] - b[1])))
            return out
        inputs = self.proc(text=[[f"a photo of a {t}" for t in TARGETS]], images=img, return_tensors="pt").to("cuda")
        with torch.no_grad():
            o = self.model(**inputs)
        res = self.proc.post_process_grounded_object_detection(o, threshold=0.05, target_sizes=[(max(H, W), max(H, W))])[0]
        for b, s, k in zip(res["boxes"].cpu().numpy(), res["scores"].cpu().numpy(), res["labels"].cpu().numpy()):
            out.append((int(k), float(s), float(b[0]), float(b[1]), float(b[2] - b[0]), float(b[3] - b[1])))
        return out


def run(names):
    os.makedirs(OUT, exist_ok=True)
    frames = sorted(load_gt())
    for name in names:
        if name.startswith(OPEN_VOCAB):
            det = OpenVocab(name)
            fn = lambda img: (det.detect(img), 1)
            labels = TARGETS
        else:
            from detect_lib import COCO80, Detector
            det = Detector(name)
            fn = lambda img: det.detect(img, tiled=True)
            labels = COCO80
        imgs = {f: Image.open(os.path.join(FRAMES, f"{f}.png")).convert("RGB") for f in frames}
        for f in frames[:3]:  # warm-up
            fn(imgs[f])
        res, times, tiles = {}, [], 1
        for f in frames:
            t = time.time()
            dets, tiles = fn(imgs[f])
            times.append(time.time() - t)
            W, H = imgs[f].size
            res[f] = [{"cls": labels[k], "conf": round(c, 4), "box": [x / W, y / H, (x + w) / W, (y + h) / H]} for (k, c, x, y, w, h) in dets]
        # untiled timing for closed-vocabulary detectors
        t_full = None
        if not name.startswith(OPEN_VOCAB):
            t0 = time.time()
            for f in frames[:30]:
                det.detect(imgs[f], tiled=False)
            t_full = (time.time() - t0) / 30
        json.dump({"name": name, "open_vocab": name.startswith(OPEN_VOCAB), "tiles": tiles, "sec_per_frame": float(np.median(times)),
                   "sec_per_frame_p90": float(np.percentile(times, 90)), "sec_per_frame_untiled": t_full, "detections": res},
                  open(os.path.join(OUT, f"{name}.json"), "w"))
        print(f"{name}: {np.median(times):.3f} s/frame (tiles={tiles}), untiled {t_full}", flush=True)
        del det
        try:
            import torch
            torch.cuda.empty_cache()
        except Exception:
            pass


def as_records(data, queries, thr):
    """Queries answered by a detector: visible = a box of the class above thr; box = most confident one."""
    recs = []
    for q in queries:
        cls = q["target"] if data["open_vocab"] else COCO_MAP.get(q["target"])
        if cls is None:
            continue
        cand = [d for d in data["detections"][q["frame"]] if d["cls"] == cls and d["conf"] >= thr]
        best = max(cand, key=lambda d: d["conf"]) if cand else None
        recs.append({**q, "ok": True, "parse_ok": True, "visible": best is not None, "box": best["box"] if best else None,
                     "latency": data["sec_per_frame"], "usage": None})
    return recs


def score(csv=None):
    gt = load_gt()
    queries = json.load(open(os.path.join(BENCH, "queries.json")))
    rows = []
    for path in sorted(os.listdir(OUT)):
        data = json.load(open(os.path.join(OUT, path)))
        for thr in (0.25, THRESHOLD, 0.5):
            s = summarize(as_records(data, queries, thr), gt)
            s.update(model=data["name"], threshold=thr, subset="all15" if data["open_vocab"] else "coco6",
                     sec_tiled=data["sec_per_frame"], sec_untiled=data["sec_per_frame_untiled"])
            rows.append(s)
    # the VLMs on the COCO-mappable subset, for the same comparison
    from vlm_bench import RESULTS
    for path in sorted(os.listdir(RESULTS)):
        recs = [json.loads(l) for l in open(os.path.join(RESULTS, path))]
        recs = [r for r in recs if r["ok"] and r["target"] in COCO_MAP]
        if recs:
            s = summarize(recs, gt)
            s.update(model=path[:-6].replace("__", "/"), threshold=None, subset="coco6")
            rows.append(s)
    for s in rows:
        print(f"{s['model']:38s} {s['subset']:5s} thr={s['threshold']} n={s['n']:4d} TPR={s['TPR']:.2f} FPR={s['FPR']:.2f} "
              f"look={s['FPR_lookalike']:.2f} bear={s['bearing_med']:.1f} IoU={s['iou_med']:.2f} rangeL={s['range_err_lidar_med']:.2f} "
              f"lat={s.get('sec_tiled', s['lat_med']):.3f}")
    if csv:
        import csv as _csv
        with open(csv, "w", newline="") as f:
            w = _csv.DictWriter(f, fieldnames=sorted({k for s in rows for k in s}))
            w.writeheader()
            w.writerows(rows)


if __name__ == "__main__":
    if sys.argv[1] == "run":
        run(sys.argv[2:])
    else:
        score(sys.argv[sys.argv.index("--csv") + 1] if "--csv" in sys.argv else None)
