# Benchmarking VLMs and LLMs as Modules of a ROS 2 Quadruped

Code of the paper *Benchmarking VLMs and LLMs as Modules of a ROS 2 Quadruped: From Robot Frames to Real Missions*. This is the anonymized copy for double-anonymous review: names of people, lab, robot and project are removed or replaced (the robot namespace is `go2robot`).

A Unitree Go2 receives a request such as *"go to the refrigerator"*. An LLM parses it, a VLM finds the target in the camera frames, the LiDAR gives its distance, and a deterministic controller turns each decision into Nav2 motions. The same agent runs in simulation and on the robot.

This repository contains the code, items S1 (ROS 2 workspace), S2 (AgenticROS extension) and S3 (simulation) of the supplementary material. The data sets (S4) and the evaluation scripts (S5) are provided separately.

## Layout

| Path | Content |
|---|---|
| `src/go2_sim` | Gazebo Harmonic twin of the Go2: house world, sensors, topics and frames of the real robot |
| `src/go2_real` | Robot side, also used in simulation: LiDAR-to-camera depth, obstacle scan, reduced cloud for the costmaps, Nav2 launch, RViz |
| `src/go2robot_description`, `src/go2_description` | Robot model and meshes |
| `src/champ*` | CHAMP gait controller, used by the simulation |
| `src/agenticros` | Link to the ROS 2 packages of AgenticROS (messages, frontier exploration) |
| `tools/agenticros` | AgenticROS with the model-agnostic agent |
| `config` | Agent configuration and Nav2 skill |
| `scripts` | Agent launcher and download of the house models |

The agent is in `tools/agenticros/packages/agenticros-nebius/src`:

| File | Role |
|---|---|
| `agent.ts` | Goal loop: request parsing, decisions, tool calls |
| `policy.ts` | Deterministic controller: validates and bounds every decision |
| `perception.ts` | VLM calls, box checks, fusion with the LiDAR depth |
| `vision.ts` | Per-model profiles: box format, image width, JSON-schema support, reasoning switch |
| `robot.ts` | Robot tools and Nav2 motions |

## Installation

Install the following from their official instructions:

- [ROS 2 Jazzy](https://docs.ros.org/en/jazzy/Installation.html), with [rmw_zenoh](https://github.com/ros2/rmw_zenoh)
- [Nav2](https://github.com/ros-navigation/navigation2)
- [Gazebo Harmonic](https://gazebosim.org/docs/harmonic/install/), with [ros_gz](https://github.com/gazebosim/ros_gz) (simulation only)
- [spark-fast-lio](https://github.com/MIT-SPARK/spark-fast-lio) (real robot only)
- [Node.js](https://nodejs.org/) 20 or later and [pnpm](https://pnpm.io/installation) 9

This repository is a ROS 2 workspace. Clone it and build:

```bash
git clone <this repository> ~/workspace && cd ~/workspace
./bin/setup_agenticros.sh         # builds the ROS 2 workspace and AgenticROS
./scripts/evaluation_scripts_review/fetch_house_world.sh    # simulation only: house models (about 105 MB)
cp .env.example .env              # then set NEBIUS_API_KEY
```

## Simulation

One terminal each, from `~/workspace` after `source install/setup.bash`:

```bash
# 1. Zenoh router
ros2 run rmw_zenoh_cpp rmw_zenohd

# 2. simulation (gui:=true to watch it, slower)
RMW_IMPLEMENTATION=rmw_zenoh_cpp ros2 launch go2_sim go2_sim.launch.py world:=house gui:=false

# 3. Nav2 and exploration
RMW_IMPLEMENTATION=rmw_zenoh_cpp ros2 launch go2_real go2_real_nav.launch.py use_sim_time:=true

# 4. agent, one request per run
./scripts/evaluation_scripts_review/run_nebius_agent.sh "go to the refrigerator"
```

## Models

Models are chosen in `.env` or per run. `NEBIUS_POLICY=auto` leaves the decisions to the controller, so the LLM only parses the request; `NEBIUS_POLICY=llm` (default) lets the LLM decide each step.

```bash
NEBIUS_POLICY=auto NEBIUS_VISION_MODEL=google/gemma-3-27b-it ./scripts/evaluation_scripts_review/run_nebius_agent.sh "go to the chair"
```

To add a vision model, add its profile to `vision.ts` and rebuild with `pnpm build` in `tools/agenticros`. `NEBIUS_VISION_BASE_URL` and the related variables in `.env.example` serve the vision model from a second endpoint.

If a model fails or times out, the agent uses a fallback model for the next calls and logs it. To test one model alone, discard the runs in which the fallback answered.

## Real robot

The robot is a Go2 with a Jetson Orin and a Livox Mid-360. Its driver and its localization are not in this repository. Localization uses the ROS 2 port of FAST-LIO2 in [spark-fast-lio](https://github.com/MIT-SPARK/spark-fast-lio) (topic names checked at commit `17b36d2`). Together they must provide the topics under `/go2robot/go2_control`, `/go2robot/sensors` and `/go2robot/slam`, which the simulation reproduces.

```bash
# Jetson: depth image, obstacle scan, reduced cloud
ros2 launch go2_real go2_real.launch.py

# Jetson: Nav2 and exploration
ros2 launch go2_real go2_real_nav.launch.py

# Jetson: agent
GO2_TARGET=real ./scripts/evaluation_scripts_review/run_nebius_agent.sh "find the backpack"
```

## Tests

Unit tests of the controller and of the vision parsing, without robot, simulator or model calls:

```bash
cd tools/agenticros
pnpm install --frozen-lockfile && pnpm build
pnpm --filter @agenticros/nebius test
```

## Licence

Apache License 2.0, see [LICENSE](LICENSE). Third-party code keeps its own licence: the CHAMP packages in `src/champ*` are BSD-3-Clause and [AgenticROS](https://github.com/agenticros/agenticros) is Apache-2.0. The house is a port of the AWS RoboMaker Small House World, downloaded by the script and not included here.
