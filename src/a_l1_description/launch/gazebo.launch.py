import os
from pathlib import Path

from ament_index_python.packages import get_package_share_directory

from launch import LaunchDescription
from launch.actions import IncludeLaunchDescription, TimerAction
from launch.launch_description_sources import PythonLaunchDescriptionSource
from launch_ros.actions import Node


def generate_launch_description():
    description_share = get_package_share_directory(
        "a_l1_description"
    )

    ros_gz_sim_share = get_package_share_directory(
        "ros_gz_sim"
    )

    urdf_path = os.path.join(
        description_share,
        "urdf",
        "a_l1_sim.urdf",
    )

    world_path = os.path.join(
        description_share,
        "worlds",
        "arm_world.sdf",
    )
    controllers_path = os.path.join(
        description_share,
        "config",
        "controllers.yaml",
    )
    bridge_config_path = os.path.join(
        get_package_share_directory("a_l1_sim_bridge"),
        "config",
        "a_l1_bridge.yaml",
    )

    with open(urdf_path, "r") as urdf_file:
        robot_description = urdf_file.read()

    mesh_uri = Path(
        os.path.join(description_share, "meshes")
    ).as_uri()

    robot_description = robot_description.replace(
        "package://a_l1_description/meshes/",
        mesh_uri + "/",
    )
    robot_description = robot_description.replace(
        "__A_L1_CONTROLLERS_FILE__",
        controllers_path,
    )

    gazebo = IncludeLaunchDescription(
        PythonLaunchDescriptionSource(
            os.path.join(
                ros_gz_sim_share,
                "launch",
                "gz_sim.launch.py",
            )
        ),
        launch_arguments={
            "gz_args": f"-r {world_path}",
        }.items(),
    )

    robot_state_publisher = Node(
        package="robot_state_publisher",
        executable="robot_state_publisher",
        name="robot_state_publisher",
        parameters=[
            {
                "robot_description": robot_description,
                "use_sim_time": True,
            }
        ],
        output="screen",
    )

    clock_bridge = Node(
        package="ros_gz_bridge",
        executable="parameter_bridge",
        arguments=[
            "/clock@rosgraph_msgs/msg/Clock[gz.msgs.Clock"
        ],
        output="screen",
    )

    spawn_robot = TimerAction(
        period=2.0,
        actions=[
            Node(
                package="ros_gz_sim",
                executable="create",
                arguments=[
                    "-world",
                    "empty",
                    "-topic",
                    "/robot_description",
                    "-name",
                    "a_l1",
                    "-z",
                    "1.0",
                ],
                output="screen",
            )
        ],
    )

    joint_state_broadcaster_spawner = Node(
        package="controller_manager",
        executable="spawner",
        arguments=[
            "joint_state_broadcaster",
            "--controller-manager",
            "/controller_manager",
        ],
        output="screen",
    )

    arm_effort_controller_spawner = Node(
        package="controller_manager",
        executable="spawner",
        arguments=[
            "arm_effort_controller",
            "--controller-manager",
            "/controller_manager",
        ],
        output="screen",
    )

    start_controllers = TimerAction(
        period=4.0,
        actions=[
            joint_state_broadcaster_spawner,
            arm_effort_controller_spawner,
        ],
    )

    command_to_effort_node = Node(
        package="a_l1_sim_bridge",
        executable="command_to_effort_node",
        name="command_to_effort_node",
        parameters=[
            bridge_config_path,
            {
                "use_sim_time": True,
            }
        ],
        output="screen",
    )

    start_command_bridge = TimerAction(
        period=5.0,
        actions=[
            command_to_effort_node,
        ],
    )

    return LaunchDescription(
        [
            gazebo,
            robot_state_publisher,
            clock_bridge,
            spawn_robot,
            start_controllers,
            start_command_bridge,
        ]
    )
