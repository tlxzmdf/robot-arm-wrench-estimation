import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node


def generate_launch_description():
    package_share = get_package_share_directory('a_l1_world_control')
    description_share = get_package_share_directory('a_l1_description')
    default_config = os.path.join(package_share, 'config', 'world_controller.yaml')
    default_urdf = os.path.join(description_share, 'urdf', 'a_l1_sim.urdf')

    return LaunchDescription([
        DeclareLaunchArgument(
            'config_file',
            default_value=default_config,
            description='World controller parameter file',
        ),
        DeclareLaunchArgument(
            'urdf_path',
            default_value=default_urdf,
            description='Six-joint arm URDF containing the fixed tool frame',
        ),
        Node(
            package='a_l1_world_control',
            executable='world_controller_node',
            name='a_l1_world_controller',
            output='screen',
            parameters=[
                LaunchConfiguration('config_file'),
                {'urdf_path': LaunchConfiguration('urdf_path')},
            ],
        ),
    ])
