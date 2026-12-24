"""Driver and policy together: go1_low.launch.py from unitree_go1_ros, plus the policy controller, INACTIVE.

    ros2 launch go1_policy_controller robot.launch.py params_file:=/cfg/params.low.yaml
    ros2 launch go1_policy_controller robot.launch.py params_file:=/cfg/params.low.yaml use_mock_hardware:=true
"""

from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, IncludeLaunchDescription
from launch.substitutions import EnvironmentVariable, LaunchConfiguration, PathJoinSubstitution
from launch_ros.substitutions import FindPackageShare


def generate_launch_description():
    share = FindPackageShare("go1_policy_controller")
    arguments = {
        "namespace": "go1",
        "params_file": "/cfg/params.low.yaml",
        "use_mock_hardware": "false",
        "policy": EnvironmentVariable("GO1_POLICY", default_value=""),  # folder in policies_dir, or a path
        "policies_dir": "/policies",
        "policy_params": PathJoinSubstitution([share, "config", "policy_controller.yaml"]),
    }

    def include(package, file, *names):
        return IncludeLaunchDescription(
            PathJoinSubstitution([package, "launch", file]),
            launch_arguments={name: LaunchConfiguration(name) for name in names}.items(),
        )

    return LaunchDescription(
        [
            *[DeclareLaunchArgument(name, default_value=value) for name, value in arguments.items()],
            include(
                FindPackageShare("go1_bringup"), "go1_low.launch.py", "namespace", "params_file", "use_mock_hardware"
            ),
            include(share, "policy.launch.py", "namespace", "policy", "policies_dir", "policy_params"),
        ]
    )
