"""Requests run one after the other in the same simulation session, with the ground-truth pose
recorded before and after each (evaluation only).

  python3 sequence.py motions <reps>   "turn right 90 degrees" / "move forward one meter"
  python3 sequence.py places <reps>    remember the start, go to the refrigerator, go back to the start,
                                       go back to the refrigerator (place saved on arrival)
Output: results/sequences.jsonl
"""
import json
import math
import os
import signal
import subprocess
import sys
import time

from campaign import HERE, OUT, SIM, WS, evaluate, sh

ROOTCFG = os.path.join(WS, "config", "agenticros.rootnav2.json")
ENV = {"GO2_AGENTICROS_CONFIG": ROOTCFG, "NEBIUS_PERCEPTION": "vlm", "NEBIUS_POLICY": "auto",
       "NEBIUS_REASONING_MODEL": "nvidia/Nemotron-3_5-Lightning", "NEBIUS_REASONING_EXTRA": json.dumps({"chat_template_kwargs": {"enable_thinking": False}}),
       "NEBIUS_VISION_MODEL": "thinkingmachines/Inkling-2-Small", "NEBIUS_MAX_STEPS": "40", "NEBIUS_MAX_SECONDS": "300", "GO2_TARGET": "sim"}


def gt_pose():
    out = sh(["bash", "-c", f"source {HERE}/rosenv.sh; timeout 10 ros2 topic echo --once /gz/go2robot/pose geometry_msgs/msg/PoseStamped"], timeout=20).stdout
    v = {}
    sec = None
    for line in out.splitlines():
        s = line.strip()
        if s.startswith("position:"):
            sec = "p"
        elif s.startswith("orientation:"):
            sec = "o"
        elif ":" in s and sec:
            k, val = s.split(":", 1)
            try:
                v[sec + k.strip()] = float(val)
            except ValueError:
                pass
    yaw = math.atan2(2 * (v["ow"] * v["oz"] + v["ox"] * v["oy"]), 1 - 2 * (v["oy"] ** 2 + v["oz"] ** 2))
    return {"x": v["px"], "y": v["py"], "z": v["pz"], "yaw": yaw}


def agent(request, log):
    env = dict(os.environ)
    env.update(ENV)
    env["NEBIUS_RUN_LOG"] = log
    t = time.time()
    p = subprocess.run(["bash", "-c", f"source {HERE}/rosenv.sh; cd {WS}; exec ./scripts/evaluation_scripts_review/run_nebius_agent.sh \"$0\"", request],
                       capture_output=True, text=True, env=env, timeout=420)
    return p.stdout.strip(), round(time.time() - t, 1)


def main():
    kind, reps = sys.argv[1], int(sys.argv[2])
    out_dir = os.path.join(OUT, "sequences")
    os.makedirs(out_dir, exist_ok=True)
    for rep in range(reps):
        r = sh(SIM + ["start", "x:=0.0", "y:=1.5", "yaw:=0.0"], timeout=300)
        assert "sim ready" in r.stdout, r.stdout
        r = sh(SIM + ["nav"], timeout=200)
        assert "nav ready" in r.stdout, r.stdout
        rec = {"kind": kind, "rep": rep, "time": time.strftime("%Y-%m-%d %H:%M:%S"), "steps": []}
        reqs = (["turn right 90 degrees", "move forward one meter", "turn left 90 degrees", "move forward one meter"] if kind == "motions"
                else ["remember this place as start", "go near the refrigerator", "go back to the start", "go back to the refrigerator"])
        for i, q in enumerate(reqs):
            before = gt_pose()
            ans, secs = agent(q, os.path.join(out_dir, f"{kind}_r{rep}_{i}.jsonl"))
            time.sleep(2)
            after = gt_pose()
            dyaw = math.degrees((after["yaw"] - before["yaw"] + math.pi) % (2 * math.pi) - math.pi)
            step = {"request": q, "answer": ans[:300], "seconds": secs, "before": before, "after": after,
                    "turned_deg": round(dyaw, 1), "moved_m": round(math.hypot(after["x"] - before["x"], after["y"] - before["y"]), 3)}
            if "refrigerator" in q:
                step["fridge"] = evaluate(after, "refrigerator")
            rec["steps"].append(step)
            print(kind, rep, q, "->", step["turned_deg"], "deg", step["moved_m"], "m", step.get("fridge", ""), flush=True)
        if kind == "places":
            start, back = rec["steps"][0]["before"], rec["steps"][2]["after"]
            arrive, back2 = rec["steps"][1]["after"], rec["steps"][3]["after"]
            rec["return_start_err_m"] = round(math.hypot(back["x"] - start["x"], back["y"] - start["y"]), 3)
            rec["return_start_yaw_err_deg"] = round(math.degrees((back["yaw"] - start["yaw"] + math.pi) % (2 * math.pi) - math.pi), 1)
            rec["return_fridge_err_m"] = round(math.hypot(back2["x"] - arrive["x"], back2["y"] - arrive["y"]), 3)
        with open(os.path.join(HERE, "results", "sequences.jsonl"), "a") as f:
            f.write(json.dumps(rec) + "\n")
    sh(SIM + ["stop"], timeout=60)


if __name__ == "__main__":
    main()
