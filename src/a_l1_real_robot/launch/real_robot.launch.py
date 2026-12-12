import os

from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument
from launch.conditions import IfCondition
from launch.substitutions import LaunchConfiguration
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def generate_launch_description():
    real_robot_share = get_package_share_directory("a_l1_real_robot")
    description_share = get_package_share_directory("a_l1_description")

    config_path = os.path.join(
        real_robot_share,
        "config",
        "hardware_bridge.yaml",
    )
    urdf_path = os.path.join(
        description_share,
        "urdf",
        "a_l1_sim.urdf",
    )
    rviz_config_path = os.path.join(
        real_robot_share,
        "rviz",
        "a_l1_real_robot.rviz",
    )

    with open(urdf_path, "r", encoding="utf-8") as urdf_file:
        robot_description = urdf_file.read()

    return LaunchDescription(
        [
            DeclareLaunchArgument(
                "port_name",
                default_value="/dev/ttyUSB0",
                description="Serial port connected to the arm controller",
            ),
            DeclareLaunchArgument(
                "enable_motor_output",
                default_value="false",
                description="Permit arming when true; startup remains DISARMED",
            ),
            DeclareLaunchArgument(
                "use_rviz",
                default_value="true",
                description="Start RViz2 with the real-robot model",
            ),
            DeclareLaunchArgument(
                "use_fk",
                default_value="false",
                description="Start the optional forward-kinematics node",
            ),
            Node(
                package="a_l1_real_robot",
                executable="hardware_bridge_node",
                name="a_l1_hardware_bridge",
                output="screen",
                parameters=[
                    config_path,
                    {
                        "port_name": LaunchConfiguration("port_name"),
                        "enable_motor_output": ParameterValue(
                            LaunchConfiguration("enable_motor_output"),
                            value_type=bool,
                        ),
                    },
                ],
            ),
            Node(
                package="robot_state_publisher",
                executable="robot_state_publisher",
                name="robot_state_publisher",
                output="screen",
                parameters=[
                    {
                        "robot_description": robot_description,
                        "use_sim_time": False,
                    }
                ],
            ),
            Node(
                package="a_l1_controllers",
                executable="fk_node",
                name="a_l1_fk_node",
                output="screen",
                parameters=[{"use_sim_time": False}],
                condition=IfCondition(LaunchConfiguration("use_fk")),
            ),
            Node(
                package="rviz2",
                executable="rviz2",
                name="rviz2",
                output="screen",
                arguments=["-d", rviz_config_path],
                condition=IfCondition(LaunchConfiguration("use_rviz")),
            ),
        ]
    )
