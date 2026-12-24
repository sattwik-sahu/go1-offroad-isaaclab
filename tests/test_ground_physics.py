# Copyright (c) 2026, The go1_offroad authors.
# SPDX-License-Identifier: BSD-3-Clause

"""Checks in the simulator that the configured ground properties do what their names say."""

import pytest
import torch

from go1_offroad.assets.go1 import FOOT_NAMES

pytestmark = pytest.mark.integration

FOOT_RADIUS = 0.02
NUM_ENVS = 256
GROUPS = 4


@pytest.fixture(scope="module")
def env():
    from isaaclab.envs import ManagerBasedRLEnv

    from go1_offroad.tasks.locomotion.config.go1.env_cfg import LocomotionEnvCfg

    cfg = LocomotionEnvCfg()
    cfg.scene.num_envs = NUM_ENVS
    terrain = cfg.scene.terrain.terrain_generator
    terrain.num_rows = terrain.num_cols = 4
    terrain.slope_deg, terrain.roughness_std = (0.0, 0.0), (0.0, 0.0)
    # Only the ground differs between robots, and the test writes it by hand.
    cfg.events.ground.interval_range_s = (1.0e9, 1.0e9)
    for name in ("trunk_mass", "leg_mass", "trunk_com", "joint_friction", "motor_gains", "push", "payload", "delay", "delay_change"):
        setattr(cfg.events, name, None)
    cfg.events.reset_base.params = {"velocity_range": 0.0}
    cfg.events.reset_joints.params["position_range"] = (1.0, 1.0)
    cfg.terminations.trunk_contact = cfg.terminations.tipped_over = None
    cfg.episode_length_s = 1.0e4
    env = ManagerBasedRLEnv(cfg)
    yield env
    env.close()


def set_ground(env, friction=0.9, sink_depth=0.001, damping_ratio=1.0):
    """Give each of the four groups of robots its own value. Scalars apply to all."""
    group = torch.arange(env.num_envs, device=env.device) % GROUPS
    for channel, value in ((0, friction), (2, sink_depth), (3, damping_ratio)):
        value = torch.as_tensor(value, device=env.device, dtype=torch.float32).expand(GROUPS)
        env.ground_contact.properties[..., channel] = value[group, None]
    env.ground_contact.properties[..., 1] = 0.001
    env.ground_contact.write(load=64.0, mass=6.5, max_damping=800.0)


def roll(env, steps, push=None):
    """Hold the default pose for ``steps`` control steps. Returns foot height and foot xy position over time."""
    robot = env.scene["robot"]
    height, position = [], []
    trunk_id = robot.find_bodies("trunk")[0]
    for _ in range(steps):
        if push is not None:
            force = torch.zeros(env.num_envs, 1, 3, device=env.device)
            force[..., 0] = push
            robot.permanent_wrench_composer.set_forces_and_torques_index(
                forces=force, torques=torch.zeros_like(force), body_ids=trunk_id, is_global=True
            )
        env.step(torch.zeros(env.num_envs, 12, device=env.device))
        feet = robot.data.body_pos_w.torch[:, env.ground_contact.foot_ids]
        height.append(feet[..., 2] - FOOT_RADIUS)
        position.append(feet[..., :2].clone())
    return torch.stack(height), torch.stack(position)


def by_group(value):
    return torch.stack([value[g::GROUPS].mean() for g in range(GROUPS)])


def test_sink_depth_matches_config(env):
    env.reset()
    target = torch.tensor([0.002, 0.010, 0.015, 0.025], device=env.device)
    set_ground(env, sink_depth=target)
    feet, _ = roll(env, 150)
    weight = env.scene["robot"].data.body_mass.torch[0].sum() * 9.81
    expected = target * weight / 4 / 64.0  # four feet share the weight; the config value is for 64 N per foot
    sink = by_group(-feet[-25:].mean(dim=(0, 2)))
    print("expected sink [mm]", (expected * 1000).tolist(), "measured", (sink * 1000).tolist())
    assert torch.allclose(sink, expected, rtol=0.25, atol=3e-4)


def test_friction_limits_the_sideways_force(env):
    env.reset()
    friction = torch.tensor([0.15, 0.25, 0.4, 1.2], device=env.device)
    set_ground(env, friction=friction)
    roll(env, 100)
    weight = (env.scene["robot"].data.body_mass.torch[0].sum() * 9.81).item()
    sensor = env.scene.sensors["contact_forces"]
    ids = sensor.find_sensors(FOOT_NAMES, preserve_order=True)[0]
    ratios = []
    for _ in range(15):
        roll(env, 1, push=0.4 * weight)
        force = sensor.data.net_forces_w.torch[:, ids]
        loaded = force[..., 2] > 5.0
        ratios.append(torch.where(loaded, force[..., :2].norm(dim=-1) / force[..., 2].clamp(min=1.0), 0.0))
    roll(env, 1, push=0.0)
    ratios = torch.stack(ratios)
    # 90th percentile over the loaded feet: single steps can overshoot while the solver catches a new contact.
    limit = torch.stack([r[r > 0].quantile(0.9) for r in (ratios[:, g::GROUPS] for g in range(GROUPS))])
    print("friction", friction.tolist(), "sideways / normal force", limit.tolist())
    # Slippery ground: the feet slip, so the ratio sits at the friction coefficient. Grippy ground: it stays below.
    assert torch.allclose(limit[:3], friction[:3], rtol=0.1)
    assert friction[2] < limit[3] < friction[3]


def test_low_damping_rebounds_more(env):
    env.reset()
    set_ground(env, sink_depth=0.010, damping_ratio=[0.1, 0.3, 0.7, 1.2])
    feet, _ = roll(env, 60)
    landed = (feet < 0).any(dim=2).float().argmax(dim=0)
    time = torch.arange(len(feet), device=env.device)[:, None]
    rebound = torch.where(time > landed + 2, feet.mean(dim=2), -1.0).max(dim=0).values
    rebound = by_group(rebound)
    print("highest foot position after landing [mm]", (rebound * 1000).tolist())
    assert rebound[0] > rebound[2] and rebound[0] > rebound[3]


def test_hard_landing_on_soft_ground_does_not_fall_through(env):
    env.reset()
    robot = env.scene["robot"]
    set_ground(env, sink_depth=0.025, damping_ratio=[0.3, 0.6, 0.9, 1.2])
    pose = robot.data.root_pose_w.torch.clone()
    pose[:, 2] += 0.5
    robot.write_root_pose_to_sim_index(root_pose=pose)
    feet, _ = roll(env, 120)
    print("deepest foot during landing [mm]", (feet.min() * 1000).item(), "after 2.4 s", (feet[-1].min() * 1000).item())
    assert feet[-1].min() > -0.03


def test_payload_is_carried_by_the_feet(env):
    from go1_offroad.tasks.locomotion.mdp.events import mount_payload

    env.reset()
    set_ground(env)
    robot, sensor = env.scene["robot"], env.scene.sensors["contact_forces"]
    ids = sensor.find_sensors(FOOT_NAMES, preserve_order=True)[0]
    before = robot.data.body_mass.torch.sum(dim=1).mean().item()
    place = {"x": (0.1, 0.1), "y": (0.0, 0.0), "z": (0.12, 0.12)}
    mount_payload(env, None, (3.0, 3.0), place, (0.2, 0.12, 0.08))
    env.reset()
    set_ground(env)
    roll(env, 150)
    force = torch.stack([(roll(env, 1), sensor.data.net_forces_w.torch[:, ids, 2].clone())[1] for _ in range(25)])
    total, front = force.sum(-1).mean().item(), force[..., :2].sum(-1).mean().item()
    print("mass [kg]", before, "weight carried [kg]", total / 9.81, "front share", front / total, FOOT_NAMES)
    assert abs(total / 9.81 - before - 3.0) < 0.4


def test_motor_command_arrives_after_the_delay(env):
    from isaaclab.actuators.newton import read_group_parameter, write_group_parameter

    env.reset()
    set_ground(env)
    roll(env, 100)
    actuators = env.scene["robot"].actuators
    delay = (torch.arange(env.num_envs, device=env.device) % 5)[:, None].expand(-1, 12)
    write_group_parameter(actuators, "legs", "delay", "delay_steps", delay)
    assert (read_group_parameter(actuators, "legs", "delay", "delay_steps") == delay).all()
    roll(env, 2)
    start = env.scene["robot"].data.joint_pos.torch.clone()
    action = torch.zeros(env.num_envs, 12, device=env.device)
    action[:, :] = 0.8
    env.step(action)
    moved = (env.scene["robot"].data.joint_pos.torch - start).abs().mean(dim=1)
    moved = torch.stack([moved[k::5].mean() for k in range(5)])
    print("joint travel after 20 ms, by delay 0..20 ms [mrad]", (moved * 1000).tolist())
    assert (moved[:-1] > moved[1:]).all()  # later command, less travel
    assert moved[4] < 0.1 * moved[0]  # 20 ms late: nothing has arrived yet
