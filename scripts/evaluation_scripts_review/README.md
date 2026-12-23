# Evaluation scripts

Scripts for evaluating the agent in the Gazebo **House** world (AWS RoboMaker Small House), plus offline model benchmarks.

Before starting, build the workspace and set `NEBIUS_API_KEY` in `.env` (see the main README). Run the scripts from this folder:

```bash
./fetch_house_world.sh                  # once: download the House models
python3 campaign.py plans/example.json  # closed-loop trials
```

| Scripts | Purpose |
| --- | --- |
| `run_nebius_agent.sh` | Run the agent on one request (`GO2_TARGET=sim` or `real`) |
| `sim.sh`, `rosenv.sh`, `record_pose.py` | Simulation control, ROS environment, ground-truth pose |
| `campaign.py` | Closed-loop evaluation |
| `capture_go2.py`, `gt3.py`, `_gt_mesh.py` | Camera frames and their ground truth (start the simulation with `gt_depth:=true`) |
| `vlm_bench.py`, `vlm_ablation.py`, `det_bench.py` | Vision-language model and detector benchmarks on those frames |
| `llm_parse_bench.py`, `decision_replay.py` | Goal parsing, step decisions (accepted and correct calls) |

The other files are shared helpers. Usage details are at the top of each script. Results are written to `results/`, which is not versioned.
