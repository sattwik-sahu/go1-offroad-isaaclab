# Copyright (c) 2026, The go1_offroad authors.
# SPDX-License-Identifier: BSD-3-Clause

"""Curriculum terms."""

from __future__ import annotations

from collections.abc import Sequence
from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def terrain_levels_by_tracking(
    env: ManagerBasedRLEnv,
    env_ids: Sequence[int],
    reward_name: str = "track_lin_vel_xy",
    move_up: float = 0.75,
    move_down: float = 0.5,
) -> dict[str, float]:
    """Give a robot harder ground when it follows its velocity command well, and easier ground when it does not.

    The score is the share of the largest possible tracking reward collected in the episode. A fall ends the episode
    early and so lowers the score. Isaac Lab's default judges by distance walked, which misreads robots whose command
    changes direction or is slow.

    The first ``env.cfg.video_envs`` robots stay on one fixed patch, so all videos show the same ground.
    """
    terrain = env.scene.terrain
    if isinstance(env_ids, slice):  # a full reset passes slice(None)
        env_ids = torch.arange(env.num_envs, device=env.device)[env_ids]
    weight = env.reward_manager.get_term_cfg(reward_name).weight
    score = env.reward_manager._episode_sums[reward_name][env_ids] / (weight * env.max_episode_length_s)
    started = env.episode_length_buf[env_ids] > 0  # the very first reset has no episode to judge
    terrain.update_env_origins(env_ids, (score > move_up) & started, (score < move_down) & started)

    num_video = env.cfg.video_envs
    if num_video:
        row, col = env.cfg.video_patch
        terrain.terrain_levels[:num_video] = row
        terrain.terrain_types[:num_video] = col
        terrain.env_origins[:num_video] = terrain.terrain_origins[row, col]
    levels = terrain.terrain_levels[num_video:].float()
    return {"mean": levels.mean().item(), "max": levels.max().item()} if levels.numel() else {"mean": 0.0, "max": 0.0}


def ground_report(env: ManagerBasedRLEnv, env_ids: Sequence[int]) -> dict[str, float]:
    """Not a curriculum, only a report: tracking error and falls on slippery, grippy, firm and soft ground.

    Lives here because Isaac Lab logs whatever a curriculum term returns.
    """
    if isinstance(env_ids, slice):
        return {}
    ground = env.ground_contact.properties.mean(dim=1)  # average over the feet
    robot = env.scene["robot"]
    command = env.command_manager.get_command("base_velocity")
    error = torch.linalg.norm(command[:, :2] - robot.data.root_lin_vel_b.torch[:, :2], dim=1)
    ended = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
    ended[env_ids] = True
    fell = env.termination_manager.terminated
    groups = {
        "slippery": ground[:, 0] < 0.5,
        "grippy": ground[:, 0] > 0.9,
        "firm": ground[:, 2] < 0.003,
        "soft": ground[:, 2] > 0.008,
    }
    report = {}
    for name, member in groups.items():
        report[f"velocity_error_{name}"] = (error * member).sum() / member.sum()
        report[f"falls_{name}"] = (fell & ended & member).sum() / (ended & member).sum()
    values = torch.stack(list(report.values())).tolist()
    return {name: value for name, value in zip(report, values, strict=True) if value == value}  # drop empty groups
