# Copyright (c) 2026, The go1_offroad authors.
# SPDX-License-Identifier: BSD-3-Clause

"""Left-right mirror of observations and actions, for RSL-RL's symmetry augmentation.

Every sample is also trained on in its mirrored form (y -> -y): a robot walking left with a load on the right is as
valid as one walking right with a load on the left. The maps are built from the observation manager's term names and
the joint and body names, so they fit the robot with and without tail. An unknown term is an error, not a guess.

Mirror rules (reflection in the x-z plane):
    vectors (velocity, gravity, forces)   y flips
    angular velocity                      x and z flip (a reflection reverses rotation sense)
    command (vx, vy, wz)                  vy and wz flip
    joints                                FR <-> FL, RR <-> RL; joints turning about x or z (hips, tail roll and
                                          yaw) flip, joints turning about y (thighs, calves, tail pitch) keep
"""

from __future__ import annotations

import re
from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from tensordict import TensorDict

    from isaaclab.envs import ManagerBasedRLEnv


def mirror_name(name: str) -> str:
    """FR_x <-> FL_x and RR_x <-> RL_x; everything else (trunk, tail) maps to itself."""
    return re.sub(r"^([FR])([RL])_", lambda m: m[1] + {"R": "L", "L": "R"}[m[2]] + "_", name)


def joint_sign(name: str) -> float:
    """-1 for joints that turn about the x or z axis."""
    return -1.0 if re.search(r"_hip_joint$|^tail_(roll|yaw\d*)_joint$", name) else 1.0


def _name_map(names: list[str], sign=lambda n: 1.0) -> tuple[list[int], list[float]]:
    index = {n: i for i, n in enumerate(names)}
    return [index[mirror_name(n)] for n in names], [sign(n) for n in names]


def _blocks(block: int, count: int, perm: list[int], sign: list[float]) -> tuple[list[int], list[float]]:
    """``count`` blocks of ``block`` values whose order is permuted by ``perm`` (and multiplied by ``sign``)."""
    return [perm[b] * block + k for b in range(count) for k in range(block)], [sign[b] for b in range(count)
                                                                               for _ in range(block)]


def _term_map(env: ManagerBasedRLEnv, name: str, cfg, dim: int) -> tuple[list[int], list[float]]:
    """Permutation and sign for one observation term (one history entry)."""
    robot = env.scene["robot"]
    vec, axial = ([0, 1, 2], [1.0, -1.0, 1.0]), ([0, 1, 2], [-1.0, 1.0, -1.0])
    if name in ("base_lin_vel", "gravity"):
        return vec
    if name == "base_ang_vel":
        return axial
    if name == "velocity_command":
        return [0, 1, 2], [1.0, -1.0, -1.0]
    if name in ("joint_pos", "joint_vel"):
        ids = cfg.params["asset_cfg"].joint_ids
        names = [robot.joint_names[i] for i in (range(robot.num_joints) if ids == slice(None) else ids)]
        return _name_map(names, joint_sign)
    if name == "last_action":
        names = [n for term in env.action_manager._terms.values() for n in term._joint_names]
        return _name_map(names, joint_sign)
    if name == "height_scan":
        starts = env.scene.sensors["height_scanner"].ray_starts[0, :, :2]
        target = starts * torch.tensor([1.0, -1.0], device=starts.device)
        perm = torch.cdist(target, starts).argmin(dim=1)
        if not torch.allclose(starts[perm], target, atol=1e-4):
            raise ValueError("The height-scan pattern is not left-right symmetric.")
        return perm.tolist(), [1.0] * dim
    feet = env.cfg.observations.critic.foot_forces.params["sensor_cfg"].body_names
    if name == "foot_forces":  # foot after foot, (x, y, z) each
        perm, sign = _blocks(3, len(feet), _name_map(feet)[0], [1.0] * len(feet))
        return perm, [s * (-1.0 if k % 3 == 1 else 1.0) for k, s in enumerate(sign)]
    if name == "ground":  # channel after channel, one value per foot
        channels = dim // len(feet)
        foot_perm = _name_map(feet)[0]
        return [c * len(feet) + foot_perm[f] for c in range(channels) for f in range(len(feet))], [1.0] * dim
    if name == "dynamics":  # body masses, then kp and kd of the leg motors
        bodies = _name_map(robot.body_names)[0]
        legs = robot.find_joints(robot.cfg.actuators["legs"].joint_names_expr)[1]
        motors = [len(bodies) + i for i in _name_map(legs)[0]]
        return bodies + motors + [len(legs) + i for i in motors], [1.0] * dim
    if name == "joint_targets":  # C1 action: target offset and velocity per joint
        names = env.action_manager.get_term(cfg.params.get("action_name", "joint_pos"))._joint_names
        perm, sign = _name_map(names, joint_sign)
        return perm + [len(names) + i for i in perm], sign + sign
    raise KeyError(f"No mirror rule for observation term '{name}'. Add one in learning/symmetry.py.")


def build_maps(env: ManagerBasedRLEnv) -> dict[str, tuple[torch.Tensor, torch.Tensor]]:
    """Permutation and sign for each observation group and for the actions."""
    manager = env.observation_manager
    maps = {}
    for group, names in manager.active_terms.items():
        perm, sign, offset = [], [], 0
        for name, cfg, shape in zip(
            names, manager._group_obs_term_cfgs[group], manager.group_obs_term_dim[group], strict=True
        ):
            history = max(cfg.history_length, 1)
            dim = shape[-1] // history
            term_perm, term_sign = _term_map(env, name, cfg, dim)
            if len(term_perm) != dim:
                raise ValueError(f"Mirror of '{group}/{name}' has {len(term_perm)} entries, the term has {dim}.")
            for h in range(history):  # flattened history: oldest first, each a full copy of the term
                perm += [offset + h * dim + i for i in term_perm]
                sign += term_sign
            offset += history * dim
        maps[group] = (torch.tensor(perm, device=env.device), torch.tensor(sign, device=env.device))
    names = [n for term in env.action_manager._terms.values() for n in term._joint_names]
    perm, sign = _name_map(names, joint_sign)
    maps["actions"] = (torch.tensor(perm, device=env.device), torch.tensor(sign, device=env.device))
    for key, (perm, sign) in maps.items():  # mirroring twice must give the original back exactly
        ok = torch.equal(torch.sort(perm).values, torch.arange(len(perm), device=env.device))
        if not (ok and torch.equal(perm[perm], torch.arange(len(perm), device=env.device)) and bool((sign * sign[perm] == 1).all())):
            raise ValueError(f"The mirror map of '{key}' is not its own inverse.")
    print("[symmetry] " + ", ".join(f"{k}: {len(p)} values, {int((s < 0).sum())} flipped" for k, (p, s) in maps.items()))
    return maps


@torch.no_grad()
def mirror_left_right(env, obs: TensorDict | None = None, actions: torch.Tensor | None = None):
    """RSL-RL ``data_augmentation_func``: returns the originals followed by their mirror images."""
    env = env.unwrapped
    if not hasattr(env, "_mirror_maps"):
        env._mirror_maps = build_maps(env)
    maps = env._mirror_maps
    obs_aug = actions_aug = None
    if obs is not None:
        n = obs.batch_size[0]
        obs_aug = obs.repeat(2)
        for group in obs.keys():
            perm, sign = maps[group]
            obs_aug[group][n:] = obs[group][:, perm] * sign
    if actions is not None:
        perm, sign = maps["actions"]
        actions_aug = torch.cat([actions, actions[:, perm] * sign])
    return obs_aug, actions_aug
