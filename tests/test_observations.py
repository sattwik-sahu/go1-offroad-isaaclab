# Copyright (c) 2026, The go1_offroad authors.
# SPDX-License-Identifier: BSD-3-Clause

"""The actor may only use what the real robot can measure."""

from go1_offroad.tasks.locomotion.config.go1.agents.rsl_rl_ppo_cfg import PPORunnerCfg
from go1_offroad.tasks.locomotion.config.go1.env_cfg import LocomotionEnvCfg

ALLOWED = {"base_ang_vel", "gravity", "velocity_command", "joint_pos", "joint_vel", "last_action"}


def terms(group) -> set[str]:
    return {name for name, value in vars(group).items() if hasattr(value, "func")}


def test_actor_uses_only_real_sensors():
    assert PPORunnerCfg().obs_groups["actor"] == ["policy"]
    assert terms(LocomotionEnvCfg().observations.policy) == ALLOWED


def test_critic_is_privileged_and_noise_free():
    observations = LocomotionEnvCfg().observations
    assert {"base_lin_vel", "height_scan", "foot_forces", "ground", "dynamics"} <= terms(observations.critic)
    assert observations.policy.enable_corruption and not observations.critic.enable_corruption
