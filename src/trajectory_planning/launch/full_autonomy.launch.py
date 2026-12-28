import glob
import os
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, SetEnvironmentVariable
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    cur_pp = os.environ.get("PYTHONPATH", "")
    venv_dir = os.environ.get("VIRTUAL_ENV", "")
    extra_pp = []
    if venv_dir:
        extra_pp.extend(sorted(glob.glob(os.path.join(venv_dir, "lib", "python*", "site-packages"))))
    if cur_pp:
        extra_pp.append(cur_pp)
    merged_pp = ":".join(extra_pp)

    carla_share = get_package_share_directory("carla_interface")
    obj_share = get_package_share_directory("object_detection")
    lane_share = get_package_share_directory("lane_detection")
    lidar_share = get_package_share_directory("sensor_processing")
    fusion_share = get_package_share_directory("sensor_fusion")
    traj_share = get_package_share_directory("trajectory_planning")
    ctrl_share = get_package_share_directory("vehicle_control")

    return LaunchDescription([
        SetEnvironmentVariable(name="PYTHONPATH", value=merged_pp),
        DeclareLaunchArgument("use_rviz", default_value="true"),
        DeclareLaunchArgument("town", default_value="Town05_Opt"),
        DeclareLaunchArgument("follow_spectator", default_value="true"),
        DeclareLaunchArgument("enable_traffic", default_value="true"),
        DeclareLaunchArgument("num_vehicles", default_value="48"),
        DeclareLaunchArgument("num_pedestrians", default_value="20"),

        Node(
            package="carla_interface",
            executable="carla_bridge_node",
            name="carla_bridge_node",
            output="screen",
            parameters=[
                os.path.join(carla_share, "config", "carla_interface.yaml"),
                {
                    "town": LaunchConfiguration("town"),
                    "follow_spectator": LaunchConfiguration("follow_spectator"),
                    "control_topic": "/vehicle/cmd_final",
                    "enable_traffic_manager": LaunchConfiguration("enable_traffic"),
                },
            ],
        ),
        Node(
            package="object_detection",
            executable="object_detector_node",
            name="object_detector_node",
            output="screen",
            parameters=[os.path.join(obj_share, "config", "object_detection.yaml")],
        ),
        Node(
            package="lane_detection",
            executable="lane_detector_node",
            name="lane_detector_node",
            output="screen",
            parameters=[os.path.join(lane_share, "config", "lane_detection.yaml")],
        ),
        Node(
            package="sensor_processing",
            executable="lidar_processor_node",
            name="lidar_processor_node",
            output="screen",
            parameters=[os.path.join(lidar_share, "config", "sensor_processing.yaml")],
        ),
        Node(
            package="object_tracking",
            executable="object_tracker_node",
            name="object_tracker_node",
            output="screen",
        ),
        Node(
            package="sensor_fusion",
            executable="sensor_fusion_node",
            name="sensor_fusion_node",
            output="screen",
            parameters=[os.path.join(fusion_share, "config", "sensor_fusion.yaml")],
        ),
        Node(
            package="localization",
            executable="localization_node",
            name="localization_node",
            output="screen",
        ),
        Node(
            package="behavior_planning",
            executable="behavior_planner_node",
            name="behavior_planner_node",
            output="screen",
            parameters=[{"town": LaunchConfiguration("town")}],
        ),
        Node(
            package="trajectory_planning",
            executable="waypoint_planner_node",
            name="waypoint_planner_node",
            output="screen",
            parameters=[
                os.path.join(traj_share, "config", "trajectory_planning.yaml"),
                {"town": LaunchConfiguration("town")},
            ],
        ),
        Node(
            package="vehicle_control",
            executable="vehicle_control_node",
            name="vehicle_control_node",
            output="screen",
            parameters=[os.path.join(ctrl_share, "config", "vehicle_control.yaml")],
        ),
        Node(
            package="safety_supervisor",
            executable="safety_supervisor_node",
            name="safety_supervisor_node",
            output="screen",
        ),
        Node(
            condition=IfCondition(LaunchConfiguration("enable_traffic")),
            package="scenario_manager",
            executable="traffic_demo_node",
            name="traffic_demo_node",
            output="screen",
            parameters=[
                {
                    "num_vehicles": LaunchConfiguration("num_vehicles"),
                    "num_pedestrians": LaunchConfiguration("num_pedestrians"),
                },
            ],
        ),
        Node(
            condition=IfCondition(LaunchConfiguration("use_rviz")),
            package="rviz2",
            executable="rviz2",
            name="rviz2",
            output="screen",
            arguments=["-d", os.path.join(traj_share, "config", "full_autonomy.rviz")],
        ),
    ])
