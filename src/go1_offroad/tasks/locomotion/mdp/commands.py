# Copyright (c) 2026, The go1_offroad authors.
# SPDX-License-Identifier: BSD-3-Clause

"""Velocity command with a chosen share of backward commands, and arrows for the videos."""

from __future__ import annotations

import math

import torch

from isaaclab.envs.mdp import UniformVelocityCommandCfg
from isaaclab.envs.mdp.commands.velocity_command import UniformVelocityCommand
from isaaclab.utils import configclass

from go1_offroad.terrains import video_ground


class ArrowVelocityCommand(UniformVelocityCommand):
    """Draws the commanded velocity in green and the actual velocity in blue, one above the other."""

    _decorated = False

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        if cfg.heading_command:
            raise NotImplementedError("Heading commands are not supported together with gradual changes.")
        self._start = torch.zeros_like(self.vel_command_b)  # command at the moment of the last change
        self._target = torch.zeros_like(self.vel_command_b)  # command being moved to
        self._elapsed = torch.zeros(self.num_envs, 1, device=self.device)
        self._duration = torch.zeros(self.num_envs, 1, device=self.device)
        self._wobble = torch.zeros_like(self.vel_command_b)  # small corrections on top of the target
        self._period = torch.ones(self.num_envs, dtype=torch.long, device=self.device)  # policy steps per message
        self._age = torch.zeros_like(self._period)  # policy steps since the last message
        self._wobble_std = torch.tensor(cfg.wobble_std, device=self.device)
        ranges = torch.tensor([cfg.ranges.lin_vel_x, cfg.ranges.lin_vel_y, cfg.ranges.ang_vel_z], device=self.device)
        self._low, self._high = ranges.unbind(-1)

    def reset(self, env_ids=None):
        extras = super().reset(env_ids)
        env_ids = slice(None) if env_ids is None else env_ids
        self._duration[env_ids] = 0.0  # a new episode starts at its command
        self._wobble[env_ids] = 0.0
        self._period[env_ids] = torch.randint_like(self._period[env_ids], 1, self.cfg.max_message_steps + 1)
        self._age[env_ids] = 0
        self.vel_command_b[env_ids] = self._target[env_ids]
        return extras

    def _resample_command(self, env_ids):
        self._start[env_ids] = self.vel_command_b[env_ids]
        super()._resample_command(env_ids)
        target = self.vel_command_b[env_ids]
        low, high = self.cfg.ranges.lin_vel_x
        if self.cfg.backward_share is not None and low < 0.0 < high:
            u, v = torch.rand((2, len(target)), device=self.device)
            target[:, 0] = torch.where(u < self.cfg.backward_share, v * low, v * high)
        target[self.is_standing_env[env_ids]] = 0.0
        self._target[env_ids] = target
        # Some changes are sudden, the others take up to ``ramp_time``, like a robot told to speed up gently.
        u, v = torch.rand((2, len(target), 1), device=self.device)
        self._duration[env_ids] = torch.where(u < self.cfg.sudden_share, 0.0, v * self.cfg.ramp_time)
        self._elapsed[env_ids] = 0.0
        # The new target takes effect with the next message, see _update_command.
        self.vel_command_b[env_ids] = self._start[env_ids]

    def _update_command(self):
        dt = self._env.step_dt
        self._elapsed += dt
        # Corrections drift randomly around zero (Ornstein-Uhlenbeck process) with a fixed standard deviation.
        keep = math.exp(-dt / self.cfg.wobble_time)
        noise = torch.randn_like(self._wobble) * self._wobble_std * math.sqrt(1.0 - keep**2)
        self._wobble = self._wobble * keep + noise

        done = torch.where(self._duration > 0, self._elapsed / self._duration.clamp(min=1e-6), 1.0).clamp(max=1.0)
        wanted = torch.lerp(self._start, self._target, done)
        moving = (self._target != 0).any(dim=1, keepdim=True)  # robots told to stand get an exact zero
        wanted = torch.clamp(wanted + self._wobble * moving, self._low, self._high)
        # A navigation stack sends messages more slowly than the policy runs. In between, the last one counts.
        self._age += 1
        send = self._age >= self._period
        self._age[send] = 0
        self.vel_command_b[:] = torch.where(send[:, None], wanted, self.vel_command_b)

    def _debug_vis_callback(self, event):
        if not self.robot.is_initialized:
            return
        if self._env.cfg.video_envs and not self._decorated:
            self._decorated = True
            video_ground.decorate(self._env)
        num = self._env.cfg.video_envs or self.num_envs
        base = self.robot.data.root_pos_w.torch[:num]
        ids = self._env.scene._ALL_INDICES[:num]
        arrows = (
            (self.goal_vel_visualizer, self.command[:num, :2], 0.45),
            (self.current_vel_visualizer, self.robot.data.root_lin_vel_b.torch[:num, :2], 0.35),
        )
        for marker, velocity, height in arrows:
            scale, quat = self._arrow(velocity, num)
            position = base.clone()
            position[:, 2] += height
            marker.visualize(position, quat, scale, environment_ids=ids)

    def _arrow(self, velocity, num):
        padded = torch.zeros(self.num_envs, 2, device=self.device)
        padded[:num] = velocity
        scale, quat = self._resolve_xy_velocity_to_arrow(padded)
        # Shrink slow arrows evenly. Otherwise only their length shrinks and they turn into flat discs.
        scale[:, 1:] *= (torch.linalg.norm(padded, dim=1, keepdim=True) / 0.3).clamp(0.02, 1.0)
        return scale[:num], quat[:num]


@configclass
class ArrowVelocityCommandCfg(UniformVelocityCommandCfg):
    """Configuration of :class:`ArrowVelocityCommand`."""

    class_type: type | str = ArrowVelocityCommand

    backward_share: float | None = None
    """Share of the commands that go backwards, from 0 to 1. None draws evenly from ``ranges.lin_vel_x``."""

    sudden_share: float = 0.25
    """Share of new targets that apply at once. The others are approached gradually."""

    ramp_time: float = 1.0
    """Longest time a gradual change takes [s]."""

    wobble_std: tuple[float, float, float] = (0.08, 0.04, 0.2)
    """Size of the constant small corrections: forward, sideways [m/s], turning [rad/s]."""

    wobble_time: float = 0.5
    """How quickly the corrections change [s]."""

    max_message_steps: int = 5
    """Each robot receives a message every 1 to this many policy steps: 5 means 10 to 50 messages per second."""
