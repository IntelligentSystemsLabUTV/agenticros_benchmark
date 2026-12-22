"""Nav2 for the real Go2, on its Jetson, without a prior map.

    ros2 launch go2_real go2_real_nav.launch.py
    ros2 launch go2_real go2_real_nav.launch.py map_topic:=<OccupancyGrid>
    ros2 launch go2_real go2_real_nav.launch.py robot:=<host or IP>   # from another machine

Runs on the Jetson through the local zenoh router; with robot:= it is a client of
the router of the robot, like rviz.launch.py. On the Jetson, before:
the bringup of the robot (FAST-LIO2 pose
and odometry) and go2_real.launch.py, which publishes the obstacle scan
/go2robot/agent/scan_obstacles from the Mid-360.

Started here:
  - Nav2: planner, controller, behaviors, BT navigator, velocity smoother and
    collision monitor, which writes /go2robot/go2_control/cmd_vel (arm first);
  - agenticros_explore: the `explore` action (frontier goals sent to Nav2) on the
    global costmap, or on map_topic when given.

The AgenticROS agent on the Jetson finds navigate_to_pose and explore on the ROS
graph by itself. Nodes use wall-clock time: from another machine the two clocks
must agree (chrony/NTP), or TF lookups fail.
"""

import os
import tempfile

import yaml
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction, SetEnvironmentVariable
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node

PACKAGE = 'go2_real'

# An underlay may ship another version of BehaviorTree.CPP than the one of /opt/ros/jazzy
# that Nav2 is built against: /opt/ros/jazzy/lib goes first for the Nav2 processes.
NAV2_ENV = {'LD_LIBRARY_PATH': ':'.join(
    p for p in ['/opt/ros/jazzy/lib', os.environ.get('LD_LIBRARY_PATH', '')] if p)}

NAVIGATION_NODES = [
    ('nav2_controller', 'controller_server', [('cmd_vel', 'cmd_vel_nav')]),
    ('nav2_planner', 'planner_server', []),
    ('nav2_behaviors', 'behavior_server', [('cmd_vel', 'cmd_vel_nav')]),
    ('nav2_bt_navigator', 'bt_navigator', []),
    ('nav2_velocity_smoother', 'velocity_smoother', [('cmd_vel', 'cmd_vel_nav')]),
    ('nav2_collision_monitor', 'collision_monitor', []),
]


def static_map_overrides(map_topic):
    """Global costmap with the SLAM OccupancyGrid as static layer, still rolling."""
    overrides = {'global_costmap': {'global_costmap': {'ros__parameters': {
        'plugins': ['static_layer', 'obstacle_layer', 'inflation_layer'],
        'static_layer': {
            'plugin': 'nav2_costmap_2d::StaticLayer',
            'map_topic': map_topic,
            'map_subscribe_transient_local': True,
        },
    }}}}
    tmp = tempfile.NamedTemporaryFile('w', prefix='go2_real_nav_', suffix='.yaml', delete=False)
    with tmp:
        yaml.safe_dump(overrides, tmp)
    return tmp.name


def launch_setup(context):
    actions = [SetEnvironmentVariable('RMW_IMPLEMENTATION', 'rmw_zenoh_cpp')]
    robot = LaunchConfiguration('robot').perform(context)
    if robot:
        endpoint = robot if '/' in robot else f'tcp/{robot}:7447'
        actions.append(SetEnvironmentVariable(
            'ZENOH_CONFIG_OVERRIDE',
            f'mode="client";connect/endpoints=["{endpoint}"];scouting/multicast/enabled=false'))

    params = LaunchConfiguration('params_file').perform(context)
    map_topic = LaunchConfiguration('map_topic').perform(context)
    common = {'use_sim_time': LaunchConfiguration('use_sim_time').perform(context).lower() == 'true'}
    for package, executable, remappings in NAVIGATION_NODES:
        node_params = [params, common]
        if map_topic and executable == 'planner_server':
            node_params.append(static_map_overrides(map_topic))
        actions.append(Node(
            package=package,
            executable=executable,
            name=executable,
            output='screen',
            additional_env=NAV2_ENV,
            parameters=node_params,
            remappings=remappings))
    actions.append(Node(
        package='nav2_lifecycle_manager',
        executable='lifecycle_manager',
        name='lifecycle_manager_navigation',
        output='screen',
        additional_env=NAV2_ENV,
        parameters=[params, common]))

    if LaunchConfiguration('explore').perform(context).lower() == 'true':
        actions.append(Node(
            package='agenticros_explore',
            executable='explore_node',
            name='agenticros_explore',
            output='screen',
            parameters=[common, {
                # The global costmap is an OccupancyGrid too: free, occupied (inflated
                # cells included) and unknown where the lidar has not looked yet.
                'map_topic': map_topic or '/global_costmap/costmap',
                'navigate_action': 'navigate_to_pose',
                'map_frame': LaunchConfiguration('map_frame').perform(context),
                'base_frame': 'go2robot/base_link',
                'base_frame_fallback': 'go2robot/base_link',
                'goal_timeout_s': 75.0,
                'min_frontier_m': 0.5,
                # The tilted Mid-360 leaves unknown cells next to the body: skip them.
                'min_goal_distance_m': 1.0,
            }]))
    return actions


def generate_launch_description():
    share = get_package_share_directory(PACKAGE)
    return LaunchDescription([
        DeclareLaunchArgument(
            'robot', default_value='',
            description='Zenoh router of the robot: host, IP or endpoint like tcp/<ip>:7447 '
                        '(empty: the local router)'),
        DeclareLaunchArgument(
            'map_topic', default_value='',
            description='nav_msgs/OccupancyGrid of the SLAM, as static layer and for '
                        'explore (empty: the global costmap)'),
        DeclareLaunchArgument(
            'map_frame', default_value='map',
            description='Frame of the map explore reads (header.frame_id of the costmap)'),
        DeclareLaunchArgument(
            'use_sim_time', default_value='false',
            description='Simulation clock (go2_sim.launch.py)'),
        DeclareLaunchArgument(
            'explore', default_value='true',
            description='Start agenticros_explore (the explore action)'),
        DeclareLaunchArgument(
            'params_file', default_value=os.path.join(share, 'config', 'nav2_go2_real.yaml'),
            description='Nav2 parameters'),
        OpaqueFunction(function=launch_setup),
    ])
