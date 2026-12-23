"""Closed-loop simulation campaign (run inside the container).

  python3 campaign.py <plan.json> [--only <config>]
plan.json: {"tasks": [...], "configs": [...], "reps": N}. Each trial: fresh sim at the start pose,
Nav2, ground-truth pose recorder, agent with the config's environment, evaluation of the final
pose against the target's meshes. Results: results/closed_loop/trials.jsonl and one directory
per trial with the agent's JSONL log, stderr, answer and pose track.
"""
import json
import math
import os
import signal
import subprocess
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
WS = os.path.abspath(os.path.join(HERE, "..", ".."))
OUT = os.path.join(HERE, "results", "closed_loop")
SIM = ["bash", os.path.join(HERE, "sim.sh")]
CAM_OFFSET = np.array([0.33, 0.0, 0.04])
STOP_M, TOL_M, FACING_DEG = 1.0, 0.5, 45.0

_objects = None


def objects():
    global _objects
    if _objects is None:
        sys.path.insert(0, HERE)
        from _gt_mesh import load_objects
        _objects = load_objects()
    return _objects


def footprint_distance(px, py, tris):
    """2D distance from a point to the union of triangles projected on the floor (band 0.02-1.2 m)."""
    # triangles whose height range overlaps the band (large faces have no vertex inside it)
    keep = (tris[:, :, 2].min(axis=1) < 1.2) & (tris[:, :, 2].max(axis=1) > 0.02)
    t = tris[keep][:, :, :2]
    if len(t) == 0:
        return float("inf")
    p = np.array([px, py])
    a, b, c = t[:, 0], t[:, 1], t[:, 2]

    def seg(p0, p1):
        d = p1 - p0
        L = (d * d).sum(1)
        s = np.clip(((p - p0) * d).sum(1) / np.where(L > 0, L, 1), 0, 1)
        q = p0 + d * s[:, None]
        return np.sqrt(((p - q) ** 2).sum(1))

    dist = np.minimum(np.minimum(seg(a, b), seg(b, c)), seg(c, a))
    cross = lambda u, v, w: (v[:, 0] - u[:, 0]) * (w[1] - u[:, 1]) - (v[:, 1] - u[:, 1]) * (w[0] - u[:, 0])
    s1, s2, s3 = cross(a, b, p), cross(b, c, p), cross(c, a, p)
    inside = ((s1 >= 0) & (s2 >= 0) & (s3 >= 0)) | ((s1 <= 0) & (s2 <= 0) & (s3 <= 0))
    dist[inside] = 0
    return float(dist.min())


def evaluate(pose, category):
    """Camera-to-target distance and bearing for the nearest instance of the category."""
    yaw = pose["yaw"]
    R = np.array([[math.cos(yaw), -math.sin(yaw), 0], [math.sin(yaw), math.cos(yaw), 0], [0, 0, 1]])
    cam = np.array([pose["x"], pose["y"], pose["z"]]) + R @ CAM_OFFSET
    best = None
    for o in objects():
        if o["category"] != category:
            continue
        d = footprint_distance(cam[0], cam[1], o["tris"])
        tz = o["tris"]
        band = tz[(tz[:, :, 2].min(axis=1) < 1.2) & (tz[:, :, 2].max(axis=1) > 0.02)].reshape(-1, 3)
        cx, cy = (band[:, 0].mean(), band[:, 1].mean()) if len(band) else (o["tris"][:, :, 0].mean(), o["tris"][:, :, 1].mean())
        bearing = math.degrees(math.atan2(cy - cam[1], cx - cam[0]) - yaw)
        bearing = (bearing + 180) % 360 - 180
        if best is None or d < best["distance_m"]:
            best = {"instance": o["name"], "distance_m": round(d, 3), "bearing_deg": round(bearing, 1)}
    return best


def sh(args, timeout=None, env=None):
    return subprocess.run(args, capture_output=True, text=True, timeout=timeout, env=env)


def rtf():
    try:
        out = sh(["bash", "-c", f"source {HERE}/rosenv.sh; timeout 8 gz topic -e -n 1 -t /stats"], timeout=15).stdout
        for line in out.splitlines():
            if "real_time_factor" in line:
                return round(float(line.split(":")[1]), 3)
    except Exception:
        pass
    return None


def path_length(track):
    return float(sum(math.hypot(b["x"] - a["x"], b["y"] - a["y"]) for a, b in zip(track, track[1:])))


def run_trial(task, cfg, rep, trial_dir):
    os.makedirs(trial_dir, exist_ok=True)
    x, y, yaw = task["start"]
    r = sh(SIM + ["start", f"x:={x}", f"y:={y}", f"yaw:={yaw}"], timeout=300)
    if "sim ready" not in r.stdout:
        return {"error": "sim not ready", "detail": r.stdout[-300:]}
    r = sh(SIM + ["nav"], timeout=200)
    if "nav ready" not in r.stdout:
        return {"error": "nav not ready", "detail": r.stdout[-300:]}
    rtf_start = rtf()
    pose_file = os.path.join(trial_dir, "pose.jsonl")
    rec = subprocess.Popen(["bash", "-c", f"source {HERE}/rosenv.sh; exec python3 {HERE}/record_pose.py {pose_file}"],
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
    env = dict(os.environ)
    env.update({k: str(v) for k, v in cfg["env"].items()})
    if env.get("GO2_AGENTICROS_CONFIG"):  # plans give it relative to the repository root
        env["GO2_AGENTICROS_CONFIG"] = os.path.join(WS, env["GO2_AGENTICROS_CONFIG"])
    env.update({"NEBIUS_RUN_LOG": os.path.join(trial_dir, "agent.jsonl"), "NEBIUS_MAX_STEPS": str(cfg.get("max_steps", 40)),
                "NEBIUS_MAX_SECONDS": str(cfg.get("max_seconds", 360)), "GO2_TARGET": "sim"})
    proxy = None
    if cfg.get("proxy_cut_s") is not None:
        proxy = subprocess.Popen([sys.executable, os.path.join(HERE, "cut_proxy.py"), "8899"], cwd=HERE,
                                 stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
        env["NEBIUS_BASE_URL"] = "http://127.0.0.1:8899/v1/"
        time.sleep(2)
    events_wall = {}
    started = time.time()
    with open(os.path.join(trial_dir, "agent.stderr"), "w") as err, open(os.path.join(trial_dir, "answer.txt"), "w") as ans:
        p = subprocess.Popen(["bash", "-c", f"source {HERE}/rosenv.sh; cd {WS}; exec ./scripts/evaluation_scripts_review/run_nebius_agent.sh \"$0\"", task["request"]],
                             stdout=ans, stderr=err, env=env, start_new_session=True)
        killed = False
        deadline = started + cfg.get("max_seconds", 360) + 120
        while p.poll() is None:
            now = time.time()
            if proxy is not None and "cut" not in events_wall and now - started >= cfg["proxy_cut_s"]:
                os.killpg(proxy.pid, signal.SIGKILL)
                events_wall["cut"] = time.time()
            if cfg.get("sigint_s") is not None and "sigint" not in events_wall and now - started >= cfg["sigint_s"]:
                os.killpg(p.pid, signal.SIGINT)  # like Ctrl-C in the terminal: agent and MCP server
                events_wall["sigint"] = time.time()
            if now > deadline:
                os.killpg(p.pid, signal.SIGINT)
                time.sleep(5)
                os.killpg(p.pid, signal.SIGKILL)
                killed = True
                break
            time.sleep(0.2)
    if proxy is not None and proxy.poll() is None:
        os.killpg(proxy.pid, signal.SIGKILL)
    wall = time.time() - started
    time.sleep(2)
    rtf_end = rtf()
    os.killpg(rec.pid, signal.SIGINT)
    time.sleep(1)
    try:
        os.killpg(rec.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    track = [json.loads(l) for l in open(pose_file)] if os.path.exists(pose_file) else []
    events = []
    log_path = os.path.join(trial_dir, "agent.jsonl")
    if os.path.exists(log_path):
        events = [json.loads(l) for l in open(log_path)]
    fin = next((e for e in reversed(events) if e["event"] == "finish"), None)
    steps = [e for e in events if e["event"] == "step"]
    vlm = [e for e in events if e["event"] == "vlm_call"]
    llm = [e for e in events if e["event"] == "llm_call"]
    final = evaluate(track[-1], task["category"]) if track else None
    start_eval = evaluate(track[0], task["category"]) if track else None
    declared = bool(fin and fin.get("success"))
    verified = bool(final and final["distance_m"] <= STOP_M + TOL_M and abs(final["bearing_deg"]) <= FACING_DEG)
    tok = lambda calls, i: int(sum((c.get("usage") or [0, 0, 0])[i] for c in calls))
    after = {}
    for name, tw in events_wall.items():
        # motion after the event, from the ground-truth track
        post = [s for s in track if s["wall"] >= tw]
        pre = [s for s in track if s["wall"] < tw][-3:]
        if post and pre:
            v0 = math.hypot(pre[-1]["x"] - pre[0]["x"], pre[-1]["y"] - pre[0]["y"]) / max(1e-3, pre[-1]["wall"] - pre[0]["wall"])
            moving = [s for a, s in zip(post, post[1:]) if math.hypot(s["x"] - a["x"], s["y"] - a["y"]) / max(1e-3, s["wall"] - a["wall"]) > 0.05]
            after[name] = {"t_rel_s": round(tw - started, 2), "speed_before_mps": round(v0, 3),
                           "moved_after_m": round(path_length([pre[-1]] + post), 3),
                           "last_motion_after_s": round(moving[-1]["wall"] - tw, 2) if moving else 0.0}
    return {
        "events_after": after,
        "declared_success": declared, "verified_success": declared and verified, "false_arrival": declared and not verified,
        "reached_without_declaring": (not declared) and verified, "finish_reason": fin.get("reason") if fin else ("killed" if killed else "no_log"),
        "final": final, "start": start_eval, "steps": fin.get("step") if fin else None, "agent_seconds": fin.get("seconds") if fin else None,
        "wall_seconds": round(wall, 1), "path_m": round(path_length(track), 2), "rtf": [rtf_start, rtf_end],
        "llm_calls": len(llm), "llm_fallback_calls": sum(1 for c in llm if c.get("fallback")),
        "llm_errors": sum(1 for e in events if e["event"] == "llm_error"),
        "vlm_calls": len(vlm), "vlm_fallback_calls": sum(1 for c in vlm if c.get("fallback")),
        "tokens": {"llm_in": tok(llm, 0), "llm_out": tok(llm, 1), "vlm_in": tok(vlm, 0), "vlm_out": tok(vlm, 1)},
        "llm_s_med": float(np.median([c["seconds"] for c in llm])) if llm else None,
        "vlm_s_med": float(np.median([c["seconds"] for c in vlm])) if vlm else None,
        "proposals": sum(1 for s in steps if s.get("proposed")), "rejected": sum(1 for s in steps if s.get("rejected_reason")),
        "nav_goals": sum(1 for e in events if e["event"] == "nav"), "killed": killed,
    }


def main():
    plan = json.load(open(sys.argv[1]))
    only = sys.argv[sys.argv.index("--only") + 1].split(",") if "--only" in sys.argv else None
    os.makedirs(OUT, exist_ok=True)
    results_path = os.path.join(OUT, "trials.jsonl")
    done = set()
    if os.path.exists(results_path):
        for l in open(results_path):
            r = json.loads(l)
            if not r.get("error"):
                done.add((r["task"], r["config"], r["rep"]))
    detector = None
    for rep in range(plan["reps"]):
        for cfg in plan["configs"]:
            if only and cfg["name"] not in only:
                continue
            for task in plan["tasks"]:
                if cfg.get("tasks") and task["name"] not in cfg["tasks"]:
                    continue
                key = (task["name"], cfg["name"], rep)
                if key in done:
                    continue
                if cfg.get("detector") != (detector[0] if detector else None):
                    if detector:
                        os.killpg(detector[1].pid, signal.SIGKILL)
                        detector = None
                    if cfg.get("detector"):
                        proc = subprocess.Popen(["bash", "-c", f"mkdir -p {HERE}/weights && cd {HERE}/weights && PYTHONPATH={HERE} YOLO_CONFIG_DIR=/tmp/yolo exec {sys.executable} {HERE}/detector_server.py {cfg['detector']} 8765"],
                                                stdout=open(os.path.join(OUT, "detector_server.log"), "a"), stderr=subprocess.STDOUT, start_new_session=True)
                        time.sleep(25)
                        detector = (cfg["detector"], proc)
                trial_dir = os.path.join(OUT, "runs", f"{cfg['name']}__{task['name']}__r{rep}")
                t0 = time.time()
                try:
                    res = run_trial(task, cfg, rep, trial_dir)
                except Exception as e:  # keep the campaign going
                    res = {"error": f"{type(e).__name__}: {e}"}
                rec = {"task": task["name"], "config": cfg["name"], "rep": rep, "time": time.strftime("%Y-%m-%d %H:%M:%S"),
                       "trial_s": round(time.time() - t0, 1), **res}
                with open(results_path, "a") as f:
                    f.write(json.dumps(rec) + "\n")
                fin = rec.get("final") or {}
                print(f"[{rec['time']}] {cfg['name']:24s} {task['name']:12s} r{rep} declared={rec.get('declared_success')} "
                      f"verified={rec.get('verified_success')} d={fin.get('distance_m')} b={fin.get('bearing_deg')} "
                      f"steps={rec.get('steps')} t={rec.get('agent_seconds')} {rec.get('finish_reason')} {rec.get('error', '')}", flush=True)
    if detector:
        os.killpg(detector[1].pid, signal.SIGKILL)
    sh(SIM + ["stop"], timeout=60)


if __name__ == "__main__":
    main()
