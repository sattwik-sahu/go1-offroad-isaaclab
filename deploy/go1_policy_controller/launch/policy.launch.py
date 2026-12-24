"""Load the policy controller, INACTIVE, into the controller manager started by go1_low.launch.py.

    ros2 launch go1_policy_controller policy.launch.py policy:=payload_3800

`policy` is a folder in `policies_dir`, or a path to an exported bundle. Default: the environment variable GO1_POLICY.
"""

import os
import tempfile
from pathlib import Path

import yaml
from launch import LaunchDescription
from launch.actions import DeclareLaunchArgument, LogInfo, OpaqueFunction
from launch.substitutions import EnvironmentVariable, LaunchConfiguration, PathJoinSubstitution
from launch_ros.actions import Node
from launch_ros.substitutions import FindPackageShare


def bundle_file(folder):
    """The one .yaml of an exported policy, or None if the folder does not hold exactly one."""
    files = [f for f in Path(folder).glob("*.yaml") if f.name != "deploy.yaml"]
    return files[0] if len(files) == 1 else None


def find_bundle(policy, policies_dir):
    """Description file of the chosen policy. Fails with the list of available ones, never picks one by itself."""
    bundle = policy and bundle_file(policy if "/" in policy else Path(policies_dir) / policy)
    if not bundle:
        available = sorted(p.name for p in Path(policies_dir).glob("*") if bundle_file(p))
        raise RuntimeError(f"No policy '{policy}' in {policies_dir}. Available: {', '.join(available) or 'none'}")
    return bundle


def spawn(context):
    bundle = find_bundle(*(LaunchConfiguration(n).perform(context) for n in ("policy", "policies_dir")))
    params = yaml.safe_load(Path(LaunchConfiguration("policy_params").perform(context)).read_text())
    for node in params.values():
        node["ros__parameters"]["bundle"] = str(bundle)
    handle, path = tempfile.mkstemp(prefix="policy_controller_", suffix=".yaml")
    with os.fdopen(handle, "w") as file:
        yaml.safe_dump(params, file)
    checkpoint = bundle.parent / "checkpoint.txt"
    checkpoint = checkpoint.read_text().strip() if checkpoint.is_file() else "unknown checkpoint"
    return [
        LogInfo(msg=f"POLICY: {bundle.parent.name} ({checkpoint})"),
        Node(
            package="controller_manager",
            executable="spawner",
            namespace=LaunchConfiguration("namespace"),
            arguments=[
                "policy_controller",
                "--controller-manager",
                "controller_manager",
                "--param-file",
                path,
                "--inactive",
            ],
            output="screen",
        ),
    ]


def generate_launch_description():
    params = PathJoinSubstitution([FindPackageShare("go1_policy_controller"), "config", "policy_controller.yaml"])
    return LaunchDescription(
        [
            DeclareLaunchArgument("namespace", default_value="go1"),
            DeclareLaunchArgument("policy", default_value=EnvironmentVariable("GO1_POLICY", default_value="")),
            DeclareLaunchArgument("policies_dir", default_value="/policies"),
            DeclareLaunchArgument("policy_params", default_value=params),
            OpaqueFunction(function=spawn),
        ]
    )
