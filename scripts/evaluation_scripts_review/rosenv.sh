# Source in the evaluation scripts: ROS 2 Jazzy and this workspace, with rmw_zenoh like the robot.
# Python packages: activate your virtual environment, if any, before running the scripts.
_ws="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
# Binary installations are in /opt/ros/jazzy, source builds in /opt/ros/jazzy/install.
if [ -f /opt/ros/jazzy/setup.bash ]; then
  source /opt/ros/jazzy/setup.bash
else
  source /opt/ros/jazzy/install/setup.bash
fi
source "$_ws/install/setup.bash"
unset _ws
export RMW_IMPLEMENTATION=rmw_zenoh_cpp
unset ZENOH_CONFIG_OVERRIDE
