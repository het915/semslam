"""
SemSLAM mapping launch file.

Launches the semantic_mapper node only. The simulation, SLAM Toolbox,
and nav2 are launched separately in their own terminals (see phase1_recreate.md).

Usage:
    ros2 launch semslam mapping.launch.py

    # Override defaults:
    ros2 launch semslam mapping.launch.py use_sim_time:=true \
        db_path:=/path/to/semantic_map.db
"""

import os
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    pkg_semslam = get_package_share_directory("semslam")
    params_file = os.path.join(pkg_semslam, "config", "semslam_params.yaml")

    return LaunchDescription([
        DeclareLaunchArgument(
            "use_sim_time",
            default_value="true",
            description="Use simulation (Gazebo) clock",
        ),
        DeclareLaunchArgument(
            "db_path",
            default_value=os.path.join(
                os.path.expanduser("~"),
                "vla_projects/project_15feb/semslam_ws/data/semantic_map.db",
            ),
            description="Path to semantic anchor database (.db file)",
        ),

        Node(
            package="semslam",
            executable="semantic_mapper",
            name="semantic_mapper",
            output="screen",
            parameters=[
                params_file,
                {
                    "use_sim_time": LaunchConfiguration("use_sim_time"),
                    "db_path":      LaunchConfiguration("db_path"),
                },
            ],
            # Clearpath robots publish TF under their namespace, not on /tf.
            # Remap so tf2_ros.TransformListener receives the correct frames.
            remappings=[
                ("/tf",        "/cpr_a200_0000/tf"),
                ("/tf_static", "/cpr_a200_0000/tf_static"),
            ],
        ),
    ])
