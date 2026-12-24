# Copyright (c) 2026, The go1_offroad authors.
# SPDX-License-Identifier: BSD-3-Clause

"""Payload on the robot's back, delay between sensor and motor, and resets."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
from scipy.ndimage import maximum_filter

from isaaclab.actuators.newton import write_group_parameter
from isaaclab.managers import ManagerTermBase
from isaaclab.utils.math import quat_from_euler_xyz, sample_uniform

from go1_offroad.tasks.locomotion.mdp.ground import sample_map
from go1_offroad.terrains.world import build_world

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv
    from isaaclab.managers import EventTermCfg


def combine_bodies(m1, c1, i1, m2, c2, i2):
    """Join two rigid bodies. Masses [N], centres of mass [N, 3], inertias about the own centre [N, 3, 3]."""
    mass = m1 + m2
    centre = (m1[:, None] * c1 + m2[:, None] * c2) / mass[:, None]
    inertia = i1 + i2
    for m, c in ((m1, c1), (m2, c2)):  # parallel axis theorem
        d = c - centre
        inertia = inertia + m[:, None, None] * (
            (d * d).sum(-1)[:, None, None] * torch.eye(3, device=d.device) - d[:, :, None] * d[:, None, :]
        )
    return mass, centre, inertia


def mount_payload(
    env: ManagerBasedRLEnv,
    env_ids: torch.Tensor | None,
    mass: tuple[float, float],
    position: dict[str, tuple[float, float]],
    size: tuple[float, float, float],
) -> None:
    """Fix a box of random mass and position to every robot's trunk. Call it once, at startup.

    Mass, centre of mass and inertia of the trunk change together, as they do with a real box. ``position`` is the
    centre of the box relative to the trunk's origin [m], ``size`` its edge lengths [m].
    """
    asset = env.scene["robot"]
    trunk, n, device = asset.find_bodies("trunk")[0], env.num_envs, env.device
    box_mass = sample_uniform(*mass, (n,), device=device)
    low, high = torch.tensor([position[k] for k in "xyz"], device=device).unbind(-1)
    box_centre = low + (high - low) * torch.rand(n, 3, device=device)
    a, b, c = (s * s for s in size)
    box_inertia = box_mass[:, None, None] / 12 * torch.diag(torch.tensor([b + c, a + c, a + b], device=device))

    com = asset.data.body_com_pose_b.torch[:, trunk].clone()
    new_mass, new_centre, new_inertia = combine_bodies(
        asset.data.body_mass.torch[:, trunk[0]].clone(),
        com[:, 0, :3],
        asset.data.body_inertia.torch[:, trunk[0]].reshape(n, 3, 3).clone(),
        box_mass,
        box_centre,
        box_inertia,
    )
    com[:, 0, :3] = new_centre
    asset.set_masses_index(masses=new_mass[:, None], body_ids=trunk)
    asset.set_coms_index(coms=com, body_ids=trunk)
    asset.set_inertias_index(inertias=new_inertia.reshape(n, 1, 9), body_ids=trunk)
    env.payload_mass = box_mass


def randomize_delay(env: ManagerBasedRLEnv, env_ids: torch.Tensor | None, steps: tuple[int, int]) -> None:
    """Give all motors of a robot a new delay of ``steps[0]`` to ``steps[1]`` physics steps (both included).

    Reading the sensors, running the policy and sending the result all take time. The policy only notices the sum, so
    one delay in front of the motors stands for all of them.
    """
    actuators = env.scene["robot"].actuators
    if env_ids is None or isinstance(env_ids, slice):
        env_ids = torch.arange(env.num_envs, device=env.device)[env_ids or slice(None)]
    value = torch.randint(steps[0], steps[1] + 1, (len(env_ids), 1), device=env.device)
    for group in env.scene["robot"].cfg.actuators:  # legs, and the tail if there is one
        width = len(actuators._newton_group_columns(group))
        write_group_parameter(actuators, group, "delay", "delay_steps", value.expand(-1, width), env_ids=env_ids)


def video_grid(num_envs: int, spacing: float, device: str) -> torch.Tensor:
    """Square grid of start positions around a patch centre, so the filmed robots do not overlap."""
    side = max(1, int(round(num_envs**0.5 + 0.499)))
    index = torch.arange(num_envs, device=device)
    return (torch.stack([index // side, index % side], dim=-1) - (side - 1) / 2) * spacing


class reset_on_terrain(ManagerTermBase):
    """Place the robot at a random spot on its terrain patch, just above the highest ground under its body.

    The first ``env.cfg.video_envs`` robots start on a fixed grid instead, because they are the ones being filmed.
    """

    def __init__(self, cfg: EventTermCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        world = build_world(env.cfg.scene.terrain.terrain_generator)
        # Highest ground within 0.35 m, which covers the feet of a standing Go1.
        size = 2 * int(round(0.35 / world.spacing)) + 1
        highest = maximum_filter(world.heights, size=size)
        self.highest = torch.from_numpy(highest).to(env.device).unsqueeze(-1)
        self.spacing = world.spacing

    def __call__(
        self,
        env: ManagerBasedRLEnv,
        env_ids: torch.Tensor | None,
        position_range: float = 1.5,
        velocity_range: float = 0.5,
        video_spacing: float = 1.5,
    ) -> None:
        asset = env.scene["robot"]
        if env_ids is None or isinstance(env_ids, slice):  # a full reset passes slice(None)
            env_ids = torch.arange(env.num_envs, device=env.device)[env_ids or slice(None)]
        num, device = len(env_ids), env.device

        offset = sample_uniform(-position_range, position_range, (num, 2), device=device)
        filmed = env_ids < env.cfg.video_envs
        if filmed.any():
            grid = video_grid(env.cfg.video_envs, video_spacing, device)
            offset = torch.where(filmed[:, None], grid[env_ids.clamp(max=env.cfg.video_envs - 1)], offset)

        pose = asset.data.default_root_pose.torch[env_ids].clone()
        pose[:, :2] = env.scene.env_origins[env_ids, :2] + offset
        pose[:, 2] += sample_map(self.highest, self.spacing, pose[:, :2]).squeeze(-1)
        yaw = sample_uniform(-torch.pi, torch.pi, (num,), device=device)
        zero = torch.zeros_like(yaw)
        pose[:, 3:7] = quat_from_euler_xyz(zero, zero, yaw)
        velocity = sample_uniform(-velocity_range, velocity_range, (num, 6), device=device)
        asset.write_root_pose_to_sim_index(root_pose=pose, env_ids=env_ids)
        asset.write_root_velocity_to_sim_index(root_velocity=velocity, env_ids=env_ids)
