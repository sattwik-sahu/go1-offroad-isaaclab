# Copyright (c) 2025, Unitree Robotics. Licensed under the Apache License, Version 2.0.
# Copyright (c) 2026, The go1_offroad authors.
# SPDX-License-Identifier: Apache-2.0
#
# energy, joint_position_penalty and air_time_variance_penalty are ported from
# https://github.com/unitreerobotics/unitree_rl_lab (tasks/locomotion/mdp/rewards.py).
# Changes: Isaac Lab 3 data access, and joint_position_penalty takes the command name as a parameter.

"""Reward terms that Isaac Lab does not already provide. See ``docs/observations_and_rewards.md``."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from isaaclab.managers import SceneEntityCfg

if TYPE_CHECKING:
    from isaaclab.assets import Articulation
    from isaaclab.envs import ManagerBasedRLEnv
    from isaaclab.sensors import ContactSensor


def energy(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    """Mechanical power of the motors, |speed| x |torque| summed over the joints [W]."""
    asset: Articulation = env.scene[asset_cfg.name]
    return torch.sum(torch.abs(asset.data.joint_vel.torch) * torch.abs(asset.data.applied_torque.torch), dim=-1)


def joint_position_penalty(
    env: ManagerBasedRLEnv,
    stand_still_scale: float,
    velocity_threshold: float,
    command_name: str = "base_velocity",
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Distance from the default pose, counted ``stand_still_scale`` times while the robot should stand still."""
    asset: Articulation = env.scene[asset_cfg.name]
    command = torch.linalg.norm(env.command_manager.get_command(command_name), dim=1)
    speed = torch.linalg.norm(asset.data.root_lin_vel_b.torch[:, :2], dim=1)
    ids = asset_cfg.joint_ids
    error = torch.linalg.norm(asset.data.joint_pos.torch[:, ids] - asset.data.default_joint_pos.torch[:, ids], dim=1)
    return torch.where((command > 0.0) | (speed > velocity_threshold), error, stand_still_scale * error)


def air_time_variance_penalty(env: ManagerBasedRLEnv, sensor_cfg: SceneEntityCfg) -> torch.Tensor:
    """Difference between the feet in swing and stance time, to discourage limping."""
    sensor: ContactSensor = env.scene.sensors[sensor_cfg.name]
    air = sensor.data.last_air_time.torch[:, sensor_cfg.body_ids]
    contact = sensor.data.last_contact_time.torch[:, sensor_cfg.body_ids]
    return torch.var(air.clamp(max=0.5), dim=1) + torch.var(contact.clamp(max=0.5), dim=1)
