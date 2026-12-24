# Copyright (c) 2026, The go1_offroad authors.
# SPDX-License-Identifier: BSD-3-Clause

"""Roll out a trained policy on terrain it has never seen, measure how well it walks, and film it.

    python scripts/play.py                                 newest checkpoint
    python scripts/play.py <run folder or .pt>             a particular one
    python scripts/play.py latest --seed 7 --no-video      other terrain, numbers only
    python scripts/play.py latest env.commands.base_velocity.ranges.lin_vel_x=[0.5,0.5]

Sensor noise, pushes and randomized bodies stay on, as in training. Robots are spread over all difficulty rows and do
not move between them. Results: ``<run>/evaluation_seed<N>.json`` and ``<run>/videos/play/``.
"""

import argparse
import json
import os

import numpy as np
import torch
from omegaconf import OmegaConf

from isaaclab_rl.entrypoints.backends import play_rsl_rl

import go1_offroad.tasks  # noqa: F401  registers the task
from go1_offroad.learning.config import PROJECT_DIR, find_checkpoint, iteration_of, to_overrides
from go1_offroad.terrains.world import build_world

TASK = "Go1Offroad-Locomotion-GO1"


def evaluate(env, step, num_steps: int, skip: int) -> dict:
    """Run one episode per robot. Returns fall and tracking figures, in total and by difficulty and ground."""
    from go1_offroad.tasks.locomotion.mdp.ground import sample_map

    robot = env.scene["robot"]
    n, device = env.num_envs, env.device
    alive = torch.ones(n, dtype=torch.bool, device=device)  # still in its first episode
    fell = torch.zeros_like(alive)
    sums = {k: torch.zeros(n, device=device) for k in ("xy", "yaw", "friction", "sink", "count")}
    world = build_world(env.cfg.scene.terrain.terrain_generator)
    heights = torch.from_numpy(world.heights).to(device).unsqueeze(-1)
    depths = []  # how far each foot is below the surface [m]
    for i in range(num_steps):
        with torch.inference_mode():
            command = env.command_manager.get_command("base_velocity").clone()
            step()
            alive &= ~env.termination_manager.dones | env.termination_manager.terminated
            fell |= alive & env.termination_manager.terminated
            alive &= ~env.termination_manager.dones
            if i < skip:
                continue
            feet = robot.data.body_pos_w.torch[:, env.ground_contact.foot_ids]
            depths.append((sample_map(heights, world.spacing, feet[..., :2]).squeeze(-1) - feet[..., 2] + 0.02)[alive])
            ground = env.ground_contact.properties.mean(dim=1)
            velocity = robot.data.root_lin_vel_b.torch[:, :2]
            sums["xy"] += alive * torch.linalg.norm(command[:, :2] - velocity, dim=1)
            sums["yaw"] += alive * (command[:, 2] - robot.data.root_ang_vel_b.torch[:, 2]).abs()
            sums["friction"] += alive * ground[:, 0]
            sums["sink"] += alive * ground[:, 2]
            sums["count"] += alive

    count = sums["count"].clamp(min=1)
    friction, sink = sums["friction"] / count, sums["sink"] / count
    level = env.scene.terrain.terrain_levels
    measured = sums["count"] > 0
    groups = {"all": torch.ones(n, dtype=torch.bool, device=device)}
    groups |= {f"difficulty {k}": level == k for k in range(int(level.max()) + 1)}
    groups |= {
        "slippery (friction < 0.5)": measured & (friction < 0.5),
        "grippy (friction > 0.9)": measured & (friction > 0.9),
        "firm (sinks < 3 mm)": measured & (sink < 0.003),
        "soft (sinks > 8 mm)": measured & (sink > 0.008),
    }
    depth = torch.cat([d.flatten() for d in depths]).cpu().numpy() * 1000
    print("foot below the surface [mm]: 99%% of the time less than %.0f, 99.99%% %.0f, deepest %.0f" % (
        *np.percentile(depth, [99, 99.99]), depth.max()
    ))
    report = {}
    for name, member in groups.items():
        if member.any():
            steps = sums["count"][member].sum().clamp(min=1)
            report[name] = {
                "robots": int(member.sum()),
                "fell": round(fell[member].float().mean().item(), 4),
                "velocity_error": round((sums["xy"][member].sum() / steps).item(), 3),
                "yaw_rate_error": round((sums["yaw"][member].sum() / steps).item(), 3),
            }
    return report


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("checkpoint", nargs="?", default="latest")
    parser.add_argument("--seed", type=int, default=1042, help="terrain seed; training uses 42")
    parser.add_argument("--envs", type=int, default=2048)
    parser.add_argument("--no-video", action="store_true")
    args, overrides = parser.parse_known_args()
    os.chdir(PROJECT_DIR)
    checkpoint = find_checkpoint(args.checkpoint, PROJECT_DIR / "logs/rsl_rl/go1_offroad")
    conf = OmegaConf.load(checkpoint.parent / "conf.yaml")  # the settings this policy was trained with
    print(f"[play] {checkpoint}, terrain seed {args.seed}")

    resolve, create = play_rsl_rl.resolve_task_config, play_rsl_rl.create_isaaclab_env
    holder = {}

    def resolve_for_play(*a, **k):
        env_cfg, agent_cfg = resolve(*a, **k)
        env_cfg.scene.num_envs = args.envs
        env_cfg.scene.terrain.terrain_generator.seed = args.seed
        env_cfg.scene.terrain.max_init_terrain_level = None  # all rows
        env_cfg.curriculum.terrain_levels.params.update(move_up=2.0, move_down=-1.0)  # nobody changes rows
        env_cfg.size_contact_buffers()
        if not args.no_video:
            env_cfg.video_patch = (9, 10)
            env_cfg.enable_video(16, (1280, 720), (4.8, 4.0, 4.8))
            env_cfg.sim.visualizer_cfgs = [env_cfg.sim.visualizer_cfgs]  # the play command only accepts a list
        return env_cfg, agent_cfg

    def create_and_keep(*a, **k):
        holder["env"] = create(*a, **k)
        return holder["env"]

    create_runner = play_rsl_rl.create_rsl_rl_runner

    def create_runner_without_export(*a, **k):
        runner = create_runner(*a, **k)
        # The play command also writes plain network exports. This project exports with LEAPP instead.
        runner.export_policy_to_jit = runner.export_policy_to_onnx = lambda **_: None
        return runner

    def measure(step, **_):
        env = holder["env"].unwrapped
        report = evaluate(env, step, env.max_episode_length, skip=50)
        print(f"\n{'':28s}{'robots':>7s}{'fell':>8s}{'vel. error':>12s}{'yaw error':>11s}")
        for name, r in report.items():
            print(
                f"{name:28s}{r['robots']:7d}{r['fell']:8.1%}{r['velocity_error']:8.3f} m/s"
                f"{r['yaw_rate_error']:6.3f} rad/s"
            )
        path = checkpoint.parent / f"evaluation_seed{args.seed}.json"
        path.write_text(json.dumps({"iteration": iteration_of(checkpoint), "seed": args.seed, **report}, indent=2))
        print(f"[play] Saved {path.relative_to(PROJECT_DIR)}")

    play_rsl_rl.resolve_task_config = resolve_for_play
    play_rsl_rl.create_isaaclab_env = create_and_keep
    play_rsl_rl.create_rsl_rl_runner = create_runner_without_export
    play_rsl_rl.run_playback = measure
    argv = ["--task", conf.get("task", TASK), "--checkpoint", str(checkpoint), "--train_env_cfg"]
    if not args.no_video:
        argv += ["--video", "--video_length", "400"]
    play_rsl_rl.run([*argv, *to_overrides(conf.env, "env"), *to_overrides(conf.agent, "agent"), *overrides])


if __name__ == "__main__":
    main()
