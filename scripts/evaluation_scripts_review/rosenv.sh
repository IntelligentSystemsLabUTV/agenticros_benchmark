# Source in container scripts: ROS 2 Jazzy + Gazebo + DUA + workspace, rmw_zenoh like the robot.
source /opt/dua-venv/bin/activate
source "$HOME/.ros2.sh" >/dev/null 2>&1
ros2init >/dev/null 2>&1
export RMW_IMPLEMENTATION=rmw_zenoh_cpp
unset ZENOH_CONFIG_OVERRIDE
