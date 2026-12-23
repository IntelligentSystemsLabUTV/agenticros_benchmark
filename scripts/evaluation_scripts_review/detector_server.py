"""HTTP detector for the agent (NEBIUS_DETECTOR_URL): POST JSON {image_b64, class_id, min_confidence}
-> {width, height, detections: [{x, y, width, height, cx, confidence}]} for that COCO class,
highest confidence first, with the agent's tiling. Usage: python3 detector_server.py <model> [port]
"""
import base64
import io
import json
import sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from threading import Lock

from PIL import Image

from detect_lib import Detector

det = Detector(sys.argv[1])
lock = Lock()


class H(BaseHTTPRequestHandler):
    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["content-length"])))
        img = Image.open(io.BytesIO(base64.b64decode(body["image_b64"])))
        with lock:
            dets, _ = det.detect(img, tiled=True)
        k, thr = int(body["class_id"]), float(body.get("min_confidence", 0.35))
        out = [{"x": x, "y": y, "width": w, "height": h, "cx": x + w / 2, "confidence": c} for (c80, c, x, y, w, h) in dets if c80 == k and c >= thr]
        data = json.dumps({"width": img.size[0], "height": img.size[1], "detections": out}).encode()
        self.send_response(200)
        self.send_header("content-type", "application/json")
        self.send_header("content-length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *a):
        pass


if __name__ == "__main__":
    port = int(sys.argv[2]) if len(sys.argv) > 2 else 8765
    print(f"detector {sys.argv[1]} on 127.0.0.1:{port}", flush=True)
    ThreadingHTTPServer(("127.0.0.1", port), H).serve_forever()
