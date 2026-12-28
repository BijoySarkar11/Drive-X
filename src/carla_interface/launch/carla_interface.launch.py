import os
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    pkg_share = get_package_share_directory("carla_interface")
    params_file = os.path.join(pkg_share, "config", "carla_interface.yaml")
    rviz_file = os.path.join(pkg_share, "config", "phase2_sensors.rviz")

    return LaunchDescription([
        DeclareLaunchArgument("use_rviz", default_value="true"),
        DeclareLaunchArgument("town", default_value="Town01"),
        DeclareLaunchArgument("follow_spectator", default_value="true"),
        Node(
            package="carla_interface",
            executable="carla_bridge_node",
            name="carla_bridge_node",
            output="screen",
            parameters=[
                params_file,
                {
                    "town": LaunchConfiguration("town"),
                    "follow_spectator": LaunchConfiguration("follow_spectator"),
                },
            ],
        ),
        Node(
            condition=IfCondition(LaunchConfiguration("use_rviz")),
            package="rviz2",
            executable="rviz2",
            name="rviz2",
            output="screen",
            arguments=["-d", rviz_file],
        ),
    ])
