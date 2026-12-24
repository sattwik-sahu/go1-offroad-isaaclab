# Copyright (c) 2026, The go1_offroad authors.
# SPDX-License-Identifier: BSD-3-Clause

"""C1-continuous joint targets: the policy outputs an acceleration, a double integrator makes the targets.

Each policy step (dt = 20 ms), for every joint:

    a     = clip(scale * action, -max_acceleration, max_acceleration) - w^2 (q - q0) - 2 zeta w v
    v'    = clip(v + a dt, -max_velocity, max_velocity)
    q'    = q + (v + v') / 2 dt                 (exact for constant a when v' is not clipped)
    q'    = clip(q', soft joint limits);  v' = 0 where q' was clipped

The spring term (w = 2 pi spring_frequency_hz, q0 = standing pose) makes a zero output settle back to standing. Without
it (spring_frequency_hz = 0, a pure double integrator) a zero output keeps the target moving and random exploration
throws the legs around: in a 1024-robot test the untrained robots fell after 0.4 to 0.8 s, against 1.5 to 2.5 s with
position targets. With the spring the first 100 iterations follow the position policy closely.

The motor receives q' (and optionally v'). The target velocity v is continuous from step to step, so the target
position is a sampled C1 curve; a single network output changes the target position by at most a dt^2 / 2. The motor
still holds each target for 20 ms, on the robot and in simulation, like the position policy.

``q`` and ``v`` are memory carried from step to step. The LEAPP export stores them as state in the exported file, the
same way Isaac Lab stores the memory of its own smoothing action (``EMAJointPositionToLimitsAction``).
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import MISSING
from typing import TYPE_CHECKING

import torch

from isaaclab.envs.mdp.actions import JointAction, JointActionCfg
from isaaclab.utils import configclass

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedEnv, ManagerBasedRLEnv

STATE_POS = "{name}_target_pos"
STATE_VEL = "{name}_target_vel"


def _exporting() -> bool:
    """True while LEAPP traces the policy; ordinary training never imports LEAPP's tracer."""
    try:
        from leapp import ExportManager
    except ImportError:
        return False
    return ExportManager.is_interpret_graph_enabled()


class JointAccelerationAction(JointAction):
    """Joint position (and optionally velocity) targets from integrated acceleration commands."""

    cfg: JointAccelerationActionCfg

    def __init__(self, cfg: JointAccelerationActionCfg, env: ManagerBasedEnv) -> None:
        super().__init__(cfg, env)
        self._default = self._asset.data.default_joint_pos.torch[:, self._joint_ids].clone()
        limits = self._asset.data.soft_joint_pos_limits.torch[:, self._joint_ids]
        self._low, self._high = limits[..., 0].clone(), limits[..., 1].clone()
        self._dt = env.step_dt
        self.target_pos = self._default.clone()
        self.target_vel = torch.zeros_like(self._default)
        self._names = {"pos": STATE_POS.format(name=cfg.state_name), "vel": STATE_VEL.format(name=cfg.state_name)}
        self._state_declared = False

    @property
    def task_name(self) -> str:
        """Name LEAPP gives the exported policy: the gym task ID."""
        return str(self._env.unwrapped.spec.id)

    def declare_state(self) -> tuple[torch.Tensor, torch.Tensor]:
        """During export, turn the integrator memory into LEAPP state; otherwise return it unchanged."""
        if _exporting() and not self._state_declared:
            from leapp import annotate

            state = annotate.state_tensors(
                self.task_name, {self._names["pos"]: self.target_pos, self._names["vel"]: self.target_vel}
            )
            self.target_pos, self.target_vel = state  # LEAPP returns the tensors in the order given
            self._state_declared = True
        return self.target_pos, self.target_vel

    def process_actions(self, actions: torch.Tensor) -> None:
        self._raw_actions[:] = actions
        q, v = self.declare_state()
        w = 2.0 * math.pi * self.cfg.spring_frequency_hz
        a = torch.clamp(actions * self._scale, -self.cfg.max_acceleration, self.cfg.max_acceleration)
        a = a - w * w * (q - self._default) - 2.0 * self.cfg.damping_ratio * w * v
        v_new = torch.clamp(v + a * self._dt, -self.cfg.max_velocity, self.cfg.max_velocity)
        q_new = q + 0.5 * (v + v_new) * self._dt
        q_clipped = torch.minimum(torch.maximum(q_new, self._low), self._high)
        v_new = torch.where(q_clipped != q_new, torch.zeros_like(v_new), v_new)
        if _exporting():
            from leapp import annotate

            state = annotate.update_state(self.task_name, {self._names["pos"]: q_clipped, self._names["vel"]: v_new})
            q_clipped, v_new = state
            self._state_declared = False
        self.target_pos, self.target_vel = q_clipped, v_new
        self._processed_actions = q_clipped

    def apply_actions(self) -> None:
        self._asset.set_joint_position_target_index(target=self.target_pos, joint_ids=self._joint_ids)
        if self.cfg.velocity_target:
            self._asset.set_joint_velocity_target_index(target=self.target_vel, joint_ids=self._joint_ids)

    def reset(self, env_ids: Sequence[int] | None = None) -> None:
        super().reset(env_ids)
        ids = slice(None) if env_ids is None else env_ids
        self.target_pos[ids] = self._default[ids]
        self.target_vel[ids] = 0.0


@configclass
class JointAccelerationActionCfg(JointActionCfg):
    """Configuration of :class:`JointAccelerationAction`. ``scale`` is in rad/s^2 per unit of network output."""

    class_type: type = JointAccelerationAction
    scale: float = 30.0
    max_acceleration: float = 150.0
    """[rad/s^2] Largest target acceleration."""
    max_velocity: float = 12.0
    """[rad/s] Largest target velocity. The Go1 motors reach about 20 to 30 rad/s."""
    spring_frequency_hz: float = 1.0
    """Natural frequency of the pull towards the standing pose. 0 gives a pure double integrator."""
    damping_ratio: float = 1.0
    """Damping of that pull; 1 = critically damped."""
    velocity_target: bool = False
    """Also send the target velocity to the motor: tau = kp (q* - q) + kd (v* - v). False keeps tau = kp (q* - q) - kd v,
    which the current robot setup uses. True needs the ``velocity`` command interface on the robot."""
    state_name: str = MISSING
    """Prefix of the two LEAPP state tensors. Set to the action term's name."""


def joint_targets(
    env: ManagerBasedRLEnv, action_name: str = "joint_pos", velocity_scale: float = 0.1, export_state: bool = True
) -> torch.Tensor:
    """Integrator memory seen by the networks: target position relative to the default pose, and target velocity.

    Only the actor's copy (``export_state=True``) becomes LEAPP state; the critic is not exported.
    """
    term: JointAccelerationAction = env.action_manager.get_term(action_name)
    q, v = term.declare_state() if export_state else (term.target_pos, term.target_vel)
    return torch.cat((q - term._default, v * velocity_scale), dim=-1)
