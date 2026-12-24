# Copyright (c) 2026, The go1_offroad authors.
# SPDX-License-Identifier: BSD-3-Clause

"""Share of backward commands and how commands change over time. Needs no simulator."""

from types import SimpleNamespace

import torch

from go1_offroad.tasks.locomotion.mdp.commands import ArrowVelocityCommand, ArrowVelocityCommandCfg


def make_command(num_envs: int = 20000, **cfg) -> ArrowVelocityCommand:
    ranges = ArrowVelocityCommandCfg.Ranges(lin_vel_x=(-1.0, 1.0), lin_vel_y=(-0.5, 0.5), ang_vel_z=(-1.0, 1.0))
    settings = ArrowVelocityCommandCfg(asset_name="robot", resampling_time_range=(1.0, 8.0), ranges=ranges, **cfg)
    data = SimpleNamespace(
        root_lin_vel_b=SimpleNamespace(torch=torch.zeros(num_envs, 3)),
        root_ang_vel_b=SimpleNamespace(torch=torch.zeros(num_envs, 3)),
    )
    robot = SimpleNamespace(data=data)
    sim = SimpleNamespace(vis_marker_registry=SimpleNamespace(clear_debug_vis_callback=lambda term: None))
    env = SimpleNamespace(
        num_envs=num_envs, device="cpu", step_dt=0.02, scene={"robot": robot}, extras={}, sim=sim
    )
    return ArrowVelocityCommand(settings, env)


def test_a_quarter_goes_backwards():
    command = make_command(backward_share=0.25, rel_standing_envs=0.1)
    command.reset()
    x = command.command[:, 0]
    moving = x[command.command.abs().sum(dim=1) > 0]
    assert abs((x == 0).float().mean() - 0.1) < 0.02
    assert abs((moving < 0).float().mean() - 0.25) < 0.02
    assert moving.min() < -0.95 and moving.max() > 0.95


def test_commands_change_like_a_navigation_stack():
    command = make_command(num_envs=4000, backward_share=0.25, rel_standing_envs=0.1)
    command.reset()
    history = [command.command.clone()]
    for _ in range(1000):  # 20 s
        command.compute(0.02)
        history.append(command.command.clone())
    x = torch.stack(history)  # [time, robot, channel]
    limit = torch.tensor([1.0, 0.5, 1.0])
    assert (x.abs() <= limit + 1e-6).all()
    moving = (x != 0).any(dim=2)
    changed = (x[1:] != x[:-1]).any(dim=2)
    assert 0.3 < changed[moving[1:]].float().mean() < 0.6  # messages arrive every 1 to 5 steps
    assert abs((~moving).float().mean() - 0.1) < 0.03  # standing robots get an exact zero
    backwards = (x[..., 0] < 0)[moving].float().mean()
    assert abs(backwards - 0.25) < 0.05
    # The command differs across the policy's 0.2 s of history most of the time.
    spread = (x[10:] - x[:-10]).abs().amax(dim=2)[moving[10:]]
    print("median change within 0.2 s:", spread.median().item())
    assert spread.median() > 0.03
