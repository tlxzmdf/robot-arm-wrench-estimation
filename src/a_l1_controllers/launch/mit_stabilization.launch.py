import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch_ros.actions import Node


def generate_launch_description():
    package_share = get_package_share_directory("a_l1_controllers")
    config_path = os.path.join(
        package_share,
        "config",
        "mit_stabilization.yaml",
    )

    return LaunchDescription(
        [
            Node(
                package="a_l1_controllers",
                executable="mit_stabilization_node",
                name="mit_stabilization_node",
                output="screen",
                parameters=[config_path],
            )
        ]
    )
