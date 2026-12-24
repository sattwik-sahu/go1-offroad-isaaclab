# Copyright (c) 2026, The go1_offroad authors.
# SPDX-License-Identifier: BSD-3-Clause

"""Train the Go1 policy with the settings in ``conf/``.

    python scripts/train.py                                  full run
    python scripts/train.py experiment=smoke                 quick check
    python scripts/train.py ground=uniform seed=1            choose other YAML files or values
    python scripts/train.py resume=latest                    continue an earlier run

It translates the YAML files to Isaac Lab's configuration and starts Isaac Lab's standard RSL-RL training. The plain
command ``isaaclab train --rl_library rsl_rl --task Go1Offroad-Locomotion-GO1`` also works, without ``conf/``.
"""

import os
import signal
import sys
from datetime import datetime, timezone

from omegaconf import OmegaConf

from go1_offroad.learning.config import PROJECT_DIR, find_checkpoint, iteration_of, load_config, renumber, to_overrides
from go1_offroad.learning.config import video_schedule
from go1_offroad.learning.wandb_resume import previous_run_id, use_run


def main() -> None:
    cfg = load_config(sys.argv[1:])
    os.chdir(PROJECT_DIR)
    experiment = cfg.agent.get("experiment_name", "go1_offroad")
    timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    argv = ["--task", cfg.task, "--seed", str(cfg.seed), "--run_timestamp", timestamp]

    wandb_run = None if cfg.wandb_run in ("auto", "new") else cfg.wandb_run
    if cfg.resume:
        checkpoint = find_checkpoint(cfg.resume, PROJECT_DIR / "logs/rsl_rl" / experiment)
        start = cfg.start_iteration or iteration_of(checkpoint)
        remaining = cfg.agent.max_iterations - start
        if remaining <= 0:
            raise SystemExit(f"{checkpoint} starts at iteration {start}. Raise max_iterations.")
        print(f"[train] Resuming from {checkpoint}, {remaining} iterations left.")
        cfg.agent.max_iterations = remaining
        # The difficulty each robot had reached is not stored, so spread the robots over all levels.
        OmegaConf.update(cfg, "env.scene.terrain.max_init_terrain_level", None)
        if cfg.wandb_run == "auto":
            wandb_run = previous_run_id(checkpoint)
    if cfg.video.enabled:
        argv.append("--video")
    argv += to_overrides(cfg.env, "env") + to_overrides(cfg.agent, "agent")

    run_dir = PROJECT_DIR / "logs/rsl_rl" / experiment / "_".join(filter(None, [timestamp, cfg.agent.run_name]))
    run_dir.mkdir(parents=True)
    OmegaConf.save(cfg, run_dir / "conf.yaml")
    if cfg.resume:
        if cfg.start_iteration:
            print(f"[train] {checkpoint.name} continues as iteration {cfg.start_iteration}.")
            checkpoint = renumber(checkpoint, cfg.start_iteration, run_dir)
        argv += ["--checkpoint", str(checkpoint)]
    print(f"[train] Results: {run_dir.relative_to(PROJECT_DIR)}")

    use_run(wandb_run, run_dir)
    print(f"[train] W&B run: {wandb_run or 'new'}")

    from isaaclab_rl.entrypoints.backends import train_rsl_rl

    import go1_offroad.tasks  # noqa: F401  registers the task

    resolve = train_rsl_rl.resolve_task_config

    def resolve_and_finish(*args, **kwargs):
        """Size the contact buffer and add the camera and the clip schedule after Isaac Lab has applied all overrides."""
        env_cfg, agent_cfg = resolve(*args, **kwargs)
        env_cfg.size_contact_buffers()
        if cfg.video.enabled:
            from isaaclab.envs.utils.video_recorder_cfg import VideoRecorderCfg

            env_cfg.video_patch = tuple(cfg.video.patch)
            env_cfg.enable_video(cfg.video.num_envs, tuple(cfg.video.size), tuple(cfg.video.eye))
            step_dt = env_cfg.sim.dt * env_cfg.decimation
            offset, interval, length = video_schedule(
                agent_cfg.max_iterations * agent_cfg.num_steps_per_env,
                cfg.video.clips,
                round(cfg.video.length_s / step_dt),
                cfg.video.get("every") and cfg.video.every * agent_cfg.num_steps_per_env,
            )
            env_cfg.video_recorders = [
                VideoRecorderCfg(
                    source="visualizer:newton", step_offset=offset, video_interval=interval, video_length=length
                )
            ]
            if cfg.video.at_start:
                env_cfg.video_recorders.append(
                    VideoRecorderCfg(
                        source="visualizer:newton",
                        step_offset=0,
                        video_interval=0,
                        video_length=length,
                        output_filename_prefix="start",
                    )
                )
        # `docker stop` sends SIGTERM. Treat it like Ctrl+C so the logger can finish its upload.
        signal.signal(signal.SIGTERM, signal.default_int_handler)
        return env_cfg, agent_cfg

    train_rsl_rl.resolve_task_config = resolve_and_finish
    if cfg.get("profile"):
        from go1_offroad.learning import profiling

        profiling.enable()
    if cfg.get("deadline"):
        # The container runs on UTC: give the time zone, e.g. 2026-12-22T08:00+05:30. Without one, UTC is assumed.
        deadline = datetime.fromisoformat(str(cfg.deadline))
        stop_at_deadline(deadline if deadline.tzinfo else deadline.replace(tzinfo=timezone.utc))
    train_rsl_rl.run(argv)


class _DeadlineReached(Exception):
    pass


def stop_at_deadline(deadline: datetime) -> None:
    """End training after the first iteration that finishes past ``deadline``: save it, close W&B, exit normally."""
    from rsl_rl.runners import OnPolicyRunner

    print(f"[train] Stops after the first iteration that ends after {deadline.isoformat()}.")
    learn = OnPolicyRunner.learn

    def learn_until_deadline(self, *args, **kwargs):
        log = self.logger.log

        def log_and_check(*log_args, **log_kwargs):
            log(*log_args, **log_kwargs)
            if datetime.now(timezone.utc) >= deadline:
                raise _DeadlineReached

        self.logger.log = log_and_check
        try:
            learn(self, *args, **kwargs)
        except _DeadlineReached:
            it = self.current_learning_iteration
            print(f"[train] Deadline reached at iteration {it}.")
            if self.logger.writer is not None:
                self.save(os.path.join(self.logger.log_dir, f"model_{it}.pt"))
                self.logger.stop_logging_writer()

    OnPolicyRunner.learn = learn_until_deadline


if __name__ == "__main__":
    main()
