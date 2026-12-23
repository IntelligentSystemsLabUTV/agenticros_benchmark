#!/usr/bin/env bash
# Simulation control for the RA-P campaign, run inside the container:
#   sim.sh start [launch args...]   zenoh router + headless house sim (waits for the camera)
#   sim.sh nav                      Nav2 + explore (go2_real_nav.launch.py use_sim_time:=true)
#   sim.sh stop                     kill sim, Nav2, agent (patterns safe for pkill)
#   sim.sh status
# (no set -u: the ROS setup scripts read unset variables)
HERE="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
LOG="$HERE/results/sim"
mkdir -p "$LOG"
source /opt/dua-venv/bin/activate
source "$HOME/.ros2.sh" >/dev/null 2>&1
ros2init >/dev/null 2>&1
export RMW_IMPLEMENTATION=rmw_zenoh_cpp
unset ZENOH_CONFIG_OVERRIDE

router() {
  if ! pgrep -f "[z]enohd" >/dev/null && ! pgrep -f "[r]mw_zenohd" >/dev/null; then
    setsid nohup zenohd -c /etc/zenoh/rmw/DEFAULT_RMW_ZENOH_ROUTER_CONFIG.json5 >"$LOG/zenohd.log" 2>&1 &
    sleep 2
  fi
}

wait_topic() {  # topic timeout_s
  local end=$((SECONDS + $2))
  while ((SECONDS < end)); do
    if timeout 8 ros2 topic echo --once --no-arr "$1" >/dev/null 2>&1; then return 0; fi
    sleep 2
  done
  return 1
}

stop() {
  pkill -INT -f "[a]genticros-nebius/dist/index.js" 2>/dev/null
  sleep 1
  pkill -9 -f "[a]genticros-nebius/dist/index.js" 2>/dev/null
  pkill -9 -f "[a]genticros-claude-code/dist/index.js" 2>/dev/null
  pkill -INT -f "[g]o2_real_nav.launch.py" 2>/dev/null
  pkill -INT -f "[g]o2_sim.launch.py" 2>/dev/null
  sleep 3
  for p in "[g]z sim" "[d]ua_component_container" "[q]uadruped_controller" "[r]os_gz_republish" "[c]omponent_container" \
           "[b]t_navigator" "[c]ontroller_server" "[p]lanner_server" "[b]ehavior_server" "[l]ifecycle_manager" \
           "[s]moother_server" "[v]elocity_smoother" "[c]ollision_monitor" "[e]xplore_node" "[g]round_truth_odom" \
           "[l]idar_camera_depth" "[l]idar_obstacle_scan" "[l]idar_nav_cloud" "[r]obot_state_publisher" "[p]arameter_bridge" \
           "[g]o2_sim.launch.py" "[g]o2_real_nav.launch.py" "[w]aypoint_follower" "[r]oute_server" "[d]ocking_server"; do
    pkill -9 -f "$p" 2>/dev/null
  done
  sleep 1
}

case "${1:-}" in
  start)
    shift
    stop
    router
    setsid nohup ros2 launch go2_sim go2_sim.launch.py world:=house gui:=false "$@" >"$LOG/sim.log" 2>&1 &
    if wait_topic /go2robot/go2_control/frontvideo/image_rect_color 120 && wait_topic /go2robot/agent/depth 60; then
      sleep 5
      echo "sim ready"
    else
      echo "sim NOT ready (see $LOG/sim.log)"; exit 1
    fi
    ;;
  nav)
    setsid nohup ros2 launch go2_real go2_real_nav.launch.py use_sim_time:=true >"$LOG/nav.log" 2>&1 &
    end=$((SECONDS + 120))
    while ((SECONDS < end)); do
      if ros2 action list 2>/dev/null | grep -q "^/navigate_to_pose$"; then
        if grep -q "Managed nodes are active" "$LOG/nav.log"; then sleep 3; echo "nav ready"; exit 0; fi
      fi
      sleep 3
    done
    echo "nav NOT ready (see $LOG/nav.log)"; exit 1
    ;;
  stop) stop; echo stopped ;;
  status)
    ps -eo pid,etime,cmd | grep -E "[g]z sim|[z]enohd|[g]o2_|[b]t_navigator|[a]genticros" | cut -c1-160
    timeout 10 gz topic -e -n 1 -t /stats 2>/dev/null | grep -E "real_time_factor" ;;
  *) echo "usage: sim.sh start|nav|stop|status"; exit 2 ;;
esac
