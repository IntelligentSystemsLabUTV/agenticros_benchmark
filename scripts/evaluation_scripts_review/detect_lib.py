"""Local COCO detectors (Ultralytics YOLO/YOLOE, Roboflow RF-DETR) with the agent's tiling.

The tiling mirrors @agenticros/object-detection tiled.ts: a full-frame pass plus square
tiles of max(320, 0.25 W) px on a horizontal band centred on the horizon, 25% overlap,
boxes cut by an inner tile edge dropped, greedy NMS at IoU 0.4.
Detections are (coco80_id, confidence, x, y, w, h) in pixels of the full frame.
"""
import os
import time

import numpy as np
from PIL import Image

COCO80 = ["person", "bicycle", "car", "motorcycle", "airplane", "bus", "train", "truck", "boat", "traffic light", "fire hydrant",
          "stop sign", "parking meter", "bench", "bird", "cat", "dog", "horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe",
          "backpack", "umbrella", "handbag", "tie", "suitcase", "frisbee", "skis", "snowboard", "sports ball", "kite", "baseball bat",
          "baseball glove", "skateboard", "surfboard", "tennis racket", "bottle", "wine glass", "cup", "fork", "knife", "spoon", "bowl",
          "banana", "apple", "sandwich", "orange", "broccoli", "carrot", "hot dog", "pizza", "donut", "cake", "chair", "couch",
          "potted plant", "bed", "dining table", "toilet", "tv", "laptop", "mouse", "remote", "keyboard", "cell phone", "microwave",
          "oven", "toaster", "sink", "refrigerator", "book", "clock", "vase", "scissors", "teddy bear", "hair drier", "toothbrush"]
# COCO category id of each COCO80 class (the dataset's 1..90 numbering with gaps).
COCO91_IDS = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23, 24, 25, 27, 28, 31, 32, 33, 34,
              35, 36, 37, 38, 39, 40, 41, 42, 43, 44, 46, 47, 48, 49, 50, 51, 52, 53, 54, 55, 56, 57, 58, 59, 60, 61, 62, 63, 64,
              65, 67, 70, 72, 73, 74, 75, 76, 77, 78, 79, 80, 81, 82, 84, 85, 86, 87, 88, 89, 90]
assert len(COCO91_IDS) == 80
# Class name spellings of other datasets.
NAME_FIX = {"sofa": "couch", "tvmonitor": "tv", "diningtable": "dining table", "motorbike": "motorcycle", "aeroplane": "airplane",
            "pottedplant": "potted plant", "television": "tv"}
WEIGHTS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "weights")


class Detector:
    def __init__(self, name, device="cuda", min_conf=0.05):
        self.name, self.device, self.min_conf = name, device, min_conf
        os.makedirs(WEIGHTS, exist_ok=True)
        if name.startswith("rfdetr"):
            import rfdetr
            cls = {"rfdetr-nano": rfdetr.RFDETRNano, "rfdetr-small": rfdetr.RFDETRSmall, "rfdetr-medium": rfdetr.RFDETRMedium,
                   "rfdetr-base": rfdetr.RFDETRBase, "rfdetr-large": rfdetr.RFDETRLarge}[name]
            cwd = os.getcwd()
            os.chdir(WEIGHTS)
            try:
                self.model = cls(device=device)
            finally:
                os.chdir(cwd)
            try:
                self.model.optimize_for_inference()
            except Exception as e:  # pragma: no cover
                print(f"[detector] {name}: optimize_for_inference failed ({e}); unoptimized", flush=True)
            # predict() returns COCO category ids (1..90, with gaps), not indices of class_names.
            self.to80 = {cid: i for i, cid in enumerate(COCO91_IDS)}
            self.kind = "rfdetr"
        else:
            from ultralytics import YOLO
            path = os.path.join(WEIGHTS, f"{name}.pt")
            self.model = YOLO(path if os.path.exists(path) else f"{name}.pt")
            if name.startswith("yoloe"):
                self.model.set_classes(COCO80, self.model.get_text_pe(COCO80)) if hasattr(self.model, "get_text_pe") else self.model.set_classes(COCO80)
            self.kind = "yolo"

    def _raw(self, img):
        """One pass on a PIL image -> list of (coco80, conf, x, y, w, h)."""
        out = []
        if self.kind == "rfdetr":
            d = self.model.predict(img, threshold=self.min_conf)
            for (x0, y0, x1, y1), c, k in zip(d.xyxy, d.confidence, d.class_id):
                if int(k) in self.to80:
                    out.append((self.to80[int(k)], float(c), float(x0), float(y0), float(x1 - x0), float(y1 - y0)))
        else:
            r = self.model.predict(img, conf=self.min_conf, device=0 if self.device == "cuda" else "cpu", verbose=False, imgsz=640)[0]
            names = r.names
            for (x0, y0, x1, y1), c, k in zip(r.boxes.xyxy.cpu().numpy(), r.boxes.conf.cpu().numpy(), r.boxes.cls.cpu().numpy()):
                n = NAME_FIX.get(str(names[int(k)]).lower(), str(names[int(k)]).lower())
                if n in COCO80:
                    out.append((COCO80.index(n), float(c), float(x0), float(y0), float(x1 - x0), float(y1 - y0)))
        return out

    def detect(self, img, tiled=True):
        """Full frame (+ tiles): detections of every COCO class, NMS per class."""
        img = img.convert("RGB")
        W, H = img.size
        dets = list(self._raw(img))
        tiles = 1
        if tiled:
            tile = min(H, W, max(320, round(W * 0.25)))
            stride = max(1, tile * 0.75)
            top = round(max(0, min(H - tile, 0.5 * H - tile / 2)))
            origins = []
            if tile < W:
                o = 0.0
                while o + tile < W:
                    origins.append(round(o))
                    o += stride
                origins.append(W - tile)
            for left in origins:
                crop = img.crop((left, top, left + tile, top + tile))
                tiles += 1
                for k, c, x, y, w, h in self._raw(crop):
                    cut = (left > 0 and x <= 2) or (left + tile < W and x + w >= tile - 2) or (top > 0 and y <= 2) or (top + tile < H and y + h >= tile - 2)
                    if not cut:
                        dets.append((k, c, x + left, y + top, w, h))
        dets.sort(key=lambda d: -d[1])
        kept = []
        for d in dets:
            if all(k[0] != d[0] or iou(k, d) < 0.4 for k in kept):
                kept.append(d)
        return kept, tiles


def iou(a, b):
    x0, y0 = max(a[2], b[2]), max(a[3], b[3])
    x1, y1 = min(a[2] + a[4], b[2] + b[4]), min(a[3] + a[5], b[3] + b[5])
    inter = max(0, x1 - x0) * max(0, y1 - y0)
    u = a[4] * a[5] + b[4] * b[5] - inter
    return inter / u if u > 0 else 0


def timed_detect(det, img, tiled=True):
    t = time.time()
    dets, tiles = det.detect(img, tiled)
    return dets, tiles, time.time() - t
