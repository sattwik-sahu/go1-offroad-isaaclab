# Copyright (c) 2026, The go1_offroad authors.
# SPDX-License-Identifier: BSD-3-Clause

"""Observation terms.

Actor terms may only use what the real robot measures: joint encoders and the IMU. Critic terms may use anything
the simulator knows, because the critic is thrown away after training.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from isaaclab.managers import SceneEntityCfg

from go1_offroad.terrains.world import GROUND_CHANNELS

if TYPE_CHECKING:
    from isaaclab.assets import Articulation
    from isaaclab.envs import ManagerBasedRLEnv


def ground_under_feet(env: ManagerBasedRLEnv) -> torch.Tensor:
    """Privileged: friction, rolling resistance, sink depth and damping ratio under each foot, roughly in [-1, 1]."""
    value = env.ground_contact.properties
    cfg = env.cfg.scene.terrain.terrain_generator.ground
    channels = []
    for index, name in enumerate(GROUND_CHANNELS[:4]):
        low, high = getattr(cfg, name)
        x = value[..., index]
        if name == "sink_depth":
            x = torch.log(x)
            low, high = torch.log(torch.tensor([low, high])).tolist()
        channels.append(2.0 * (x - low) / max(high - low, 1e-6) - 1.0)
    return torch.cat(channels, dim=-1)


def foot_contact_forces(env: ManagerBasedRLEnv, sensor_cfg: SceneEntityCfg, scale: float = 0.01) -> torch.Tensor:
    """Privileged: contact force vector of each foot, in units of ``1 / scale`` newtons."""
    forces = env.scene.sensors[sensor_cfg.name].data.net_forces_w.torch[:, sensor_cfg.body_ids]
    return (forces * scale).clamp(-5.0, 5.0).flatten(1)


def randomized_dynamics(env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")) -> torch.Tensor:
    """Privileged: how this robot differs from the average one (body masses, kp, kd), as a relative change."""
    asset: Articulation = env.scene[asset_cfg.name]
    mass = asset.data.body_mass.torch
    kp, kd = read_gains(asset)
    nominal = asset.cfg.actuators["legs"]
    return torch.cat(
        [mass / mass.mean(dim=0, keepdim=True) - 1.0, kp / nominal.stiffness - 1.0, kd / nominal.damping - 1.0], dim=-1
    )


def read_gains(asset: Articulation) -> tuple[torch.Tensor, torch.Tensor]:
    """Current kp and kd of the leg motors, whether Isaac Lab or Newton runs the motor model."""
    actuators = asset.actuators
    if "legs" in getattr(actuators, "_native_group_names", ()):
        from isaaclab.actuators.newton import read_group_parameter

        return tuple(read_group_parameter(actuators, "legs", "controller", name) for name in ("kp", "kd"))
    return actuators["legs"].stiffness, actuators["legs"].damping
