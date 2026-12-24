"""Go1 version of NVIDIA's unitree_g1_controller_manager.launch.py (G1 parts removed)."""

import tempfile
from pathlib import Path

import yaml
from ament_index_python.packages import get_package_share_directory
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, OpaqueFunction
from launch.substitutions import Command
from launch_ros.actions import Node
from launch_ros.parameter_descriptions import ParameterValue


def launch_setup(context):
    arg = context.launch_configurations
    bringup = Path(get_package_share_directory("go1_bringup"))
    description = Path(get_package_share_directory("go1_description"))

    group_name = arg["initial_controller_group"]
    group = yaml.safe_load((bringup / "config/controller_groups.yaml").read_text())[group_name]

    # Settings from the controller group, added on top of controller_manager.yaml
    runtime_params = {
        "inference_controller": {
            "ros__parameters": {
                "config_path": str(Path(arg["inference_controller_config_path"]).resolve()),
                "source_to_topic": group["source_to_topic"],
                "topic_input_sources": list(group["source_to_topic"]),
                "command_prefix": group["command_prefix"],
                "command_suffix": group["command_suffix"],
            }
        }
    }
    with tempfile.NamedTemporaryFile("w", suffix=".yaml", delete=False) as f:
        yaml.dump(runtime_params, f)

    mock = "true" if arg["hardware_type"] == "mock" else "false"
    xacro = f"xacro {description}/xacro/robot.xacro use_mock_hardware:={mock}"
    robot_description = {"robot_description": ParameterValue(Command(xacro), value_type=str)}
    param_files = [str(bringup / "config/controller_manager.yaml"), f.name]

    def spawner(name, controllers, *extra):
        files = [a for p in param_files for a in ("--param-file", p)]
        return Node(
            package="controller_manager",
            executable="spawner",
            name=name,
            arguments=[*controllers, *files, "--controller-manager-timeout", "60",
                       "--service-call-timeout", "60", *extra],
            output="screen",
        )

    return [
        Node(
            package="controller_manager",
            executable="ros2_control_node",
            parameters=[robot_description, *param_files],
            output="both",
        ),
        Node(
            package="robot_state_publisher",
            executable="robot_state_publisher",
            parameters=[robot_description],
            output="both",
        ),
        spawner("spawner_active", ["joint_state_broadcaster", "imu_sensor_broadcaster"]),
        # Loaded but not started: the robot stays in damping until you activate one
        spawner(
            "spawner_inactive",
            ["stand_controller", "position_controller", "velocity_controller",
             "effort_controller", "kp_controller", "kd_controller",
             "freeze_controller", "disable_controller", *group["controllers"]],
            "--inactive",
        ),
    ]


def generate_launch_description():
    return LaunchDescription([
        DeclareLaunchArgument("hardware_type", default_value="real", choices=["real", "mock"]),
        DeclareLaunchArgument("initial_controller_group", default_value="go1_velocity"),
        DeclareLaunchArgument(
            "inference_controller_config_path",
            description="Full path to the policy's LEAPP .yaml file",
        ),
        OpaqueFunction(function=launch_setup),
    ])
