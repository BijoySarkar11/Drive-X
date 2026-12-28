import os
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.conditions import IfCondition
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    carla_share = get_package_share_directory("carla_interface")
    traj_share = get_package_share_directory("trajectory_planning")
    ctrl_share = get_package_share_directory("vehicle_control")

    return LaunchDescription([
        DeclareLaunchArgument("use_rviz", default_value="true"),
        DeclareLaunchArgument("town", default_value="Town01"),
        DeclareLaunchArgument("follow_spectator", default_value="true"),

        IncludeLaunchDescription(
            PythonLaunchDescriptionSource(
                os.path.join(carla_share, "launch", "carla_interface.launch.py")
            ),
            launch_arguments={
                "use_rviz": "false",
                "town": LaunchConfiguration("town"),
                "follow_spectator": LaunchConfiguration("follow_spectator"),
            }.items(),
        ),
        Node(
            package="trajectory_planning",
            executable="waypoint_planner_node",
            name="waypoint_planner_node",
            output="screen",
            parameters=[os.path.join(traj_share, "config", "trajectory_planning.yaml")],
        ),
        Node(
            package="vehicle_control",
            executable="vehicle_control_node",
            name="vehicle_control_node",
            output="screen",
            parameters=[os.path.join(ctrl_share, "config", "vehicle_control.yaml")],
        ),
        Node(
            condition=IfCondition(LaunchConfiguration("use_rviz")),
            package="rviz2",
            executable="rviz2",
            name="rviz2",
            output="screen",
            arguments=["-d", os.path.join(traj_share, "config", "phase3_autonomy.rviz")],
        ),
    ])
