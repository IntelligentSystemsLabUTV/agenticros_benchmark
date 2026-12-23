# Evaluation scripts

Scripts for evaluating the agent in the Gazebo **House** world (AWS RoboMaker Small House), plus offline model benchmarks and the analysis of the real Go2 logs.

Before starting, build the workspace and set `NEBIUS_API_KEY` in `.env` (see the main README). Run the simulation scripts inside the container, from this folder:

```bash
./fetch_house_world.sh                  # once: download the House models
python3 campaign.py plans/main.json     # closed-loop trials
python3 sequence.py places 3            # consecutive requests in one session (or: motions)
```

| Scripts | Purpose |
| --- | --- |
| `run_nebius_agent.sh` | Run the agent on one request (`GO2_TARGET=sim` or `real`) |
| `sim.sh`, `rosenv.sh`, `record_pose.py`, `cut_proxy.py` | Simulation control, ROS environment, ground-truth pose, cloud outage |
| `campaign.py`, `sequence.py` | Closed-loop evaluation |
| `capture_go2.py`, `gt3.py`, `_gt_mesh.py` | Camera frames and their ground truth (start the simulation with `gt_depth:=true`) |
| `vlm_bench.py`, `vlm_ablation.py`, `det_bench.py` | Vision-language model and detector benchmarks on those frames |
| `llm_parse_bench.py`, `decision_replay.py`, `availability.py` | Goal parsing, step decisions, endpoint latency |
| `real_closed_loop.py` | Summary of the real Go2 runs |

The other files are shared helpers. Usage details are at the top of each script. Results are written to `results/`, which is not versioned.
