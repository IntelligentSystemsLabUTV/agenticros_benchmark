"""Ground truth for the Go2-camera frames (capture_go2.py), as gt2.py for the old ZED frames.

Each object's visual mesh is rasterized into the ground-truth depth image (640x360, same
pose and HFOV as the front camera) and compared with the scene depth pixel by pixel, so
occluded parts and objects behind walls do not count. Per frame and object: visible mask,
visible box (image fractions), visible fraction, near-surface distance (12th percentile of
the scene depth on the visible pixels, as the agent's ros2_depth_distance), bearing.
Usage: python3 gt3.py <frames_dir> <out_gt.json> <masks_dir>
"""
import glob
import json
import math
import os
import sys

import cv2
import numpy as np

from _gt_mesh import load_objects, quat_matrix

DW, DH = 640, 360
HFOV = 94.7
DF = (DW / 2) / math.tan(math.radians(HFOV / 2))
DCX, DCY = DW / 2, DH / 2
CAM_OFFSET = np.array([0.33, 0.0, 0.04])  # base_link -> front camera (go2_sim.launch.py REAL_CAMERA_POSE)

uu, vv = np.meshgrid(np.arange(DW) + 0.5, np.arange(DH) + 0.5)
RAY_Y = -(uu - DCX) / DF
RAY_Z = -(vv - DCY) / DF


def bearing_from_x(xn):
    half = math.tan(math.radians(HFOV / 2))
    return -math.degrees(math.atan((xn - 0.5) * 2 * half))


def raster_depth(tris_cam):
    """Object depth buffer (planar x) for camera-frame triangles (x fwd, y left, z up)."""
    keep = (tris_cam[:, :, 0] > 0.1).all(axis=1)
    t = tris_cam[keep]
    if len(t) == 0:
        return None
    u = DCX - DF * t[:, :, 1] / t[:, :, 0]
    v = DCY - DF * t[:, :, 2] / t[:, :, 0]
    inside = ~(((u < 0).all(1)) | ((u > DW).all(1)) | ((v < 0).all(1)) | ((v > DH).all(1)))
    t, u, v = t[inside], u[inside], v[inside]
    if len(t) == 0:
        return None
    order = np.argsort(-t[:, :, 0].max(axis=1))
    ids = np.full((DH, DW), -1, dtype=np.int32)
    for i in order:
        pts = np.round(np.stack([u[i], v[i]], axis=1) * 16).astype(np.int32)
        cv2.fillConvexPoly(ids, pts, int(i), lineType=cv2.LINE_8, shift=4)
    mask = ids >= 0
    if not mask.any():
        return None
    p0 = t[:, 0, :]
    n = np.cross(t[:, 1, :] - p0, t[:, 2, :] - p0)
    c = (n * p0).sum(1)
    sel = ids[mask]
    nd = n[sel, 0] + n[sel, 1] * RAY_Y[mask] + n[sel, 2] * RAY_Z[mask]
    with np.errstate(divide="ignore", invalid="ignore"):
        d = c[sel] / nd
    bad = ~np.isfinite(d) | (d <= 0)
    d[bad] = t[sel[bad], :, 0].mean(1)
    out = np.full((DH, DW), np.inf)
    out[mask] = d
    return out


def main():
    frames, out_json, masks = sys.argv[1], sys.argv[2], sys.argv[3]
    os.makedirs(masks, exist_ok=True)
    objs = load_objects()
    print("objects:", len(objs), "triangles:", sum(len(o["tris"]) for o in objs), flush=True)
    gt = {}
    for meta_path in sorted(glob.glob(os.path.join(frames, "*.json"))):
        meta = json.load(open(meta_path))
        name = meta["name"]
        scene = np.load(os.path.join(frames, f"{name}.gtdepth.npy")).astype(np.float64)
        assert scene.shape == (DH, DW), scene.shape
        scene_far = ~np.isfinite(scene) | (scene <= 0)
        P = meta["pose"]
        Rb = quat_matrix(P["qx"], P["qy"], P["qz"], P["qw"])
        cam = np.array([P["x"], P["y"], P["z"]]) + Rb @ CAM_OFFSET
        items = []
        for o in objs:
            tc = ((o["tris"].reshape(-1, 3) - cam) @ Rb).reshape(-1, 3, 3)
            od = raster_depth(tc)
            if od is None:
                continue
            obj_px = np.isfinite(od)
            tol = 0.05 + 0.01 * od
            vis = obj_px & ((~scene_far & (np.abs(scene - od) < tol)) | (scene_far & (od > 30)))
            occl = obj_px & ~scene_far & (scene < od - tol)
            n_obj, n_vis = int(obj_px.sum()), int(vis.sum())
            if n_vis < 4:
                items.append({"name": o["name"], "category": o["category"], "visible_px": n_vis, "object_px": n_obj, "visible_box": None})
                continue
            ys, xs = np.nonzero(vis)
            box = [xs.min() / DW, ys.min() / DH, (xs.max() + 1) / DW, (ys.max() + 1) / DH]
            oys, oxs = np.nonzero(obj_px)
            full = [oxs.min() / DW, oys.min() / DH, (oxs.max() + 1) / DW, (oys.max() + 1) / DH]
            sd = np.sort(scene[vis & ~scene_far])
            dist = float(sd[int(0.12 * len(sd))]) if len(sd) else None
            items.append({
                "name": o["name"], "category": o["category"],
                "visible_px": n_vis, "object_px": n_obj, "occluded_px": int(occl.sum()),
                "visible_frac": round(n_vis / max(1, n_obj), 3),
                "visible_box": [round(b, 4) for b in box], "full_box": [round(b, 4) for b in full],
                "distance_m": round(dist, 2) if dist is not None else None,
                "bearing_deg": round(bearing_from_x((box[0] + box[2]) / 2), 1),
            })
            np.save(os.path.join(masks, f"{name}__{o['name']}.npy"), np.packbits(vis))
        gt[name] = {"pose": P, "room": meta.get("room"), "objects": items}
        print(name, sorted({i["category"] for i in items if i.get("visible_box") and i["visible_px"] >= 120}), flush=True)
    json.dump(gt, open(out_json, "w"), indent=1)


if __name__ == "__main__":
    main()
