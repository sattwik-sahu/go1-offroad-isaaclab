# Copyright (c) 2026, The go1_offroad authors.
# SPDX-License-Identifier: BSD-3-Clause

"""Tests of the YAML configuration and the launcher helpers. They need no simulator."""

from pathlib import Path

import pytest

from go1_offroad.learning.config import CONF_DIR, find_checkpoint, load_config, to_overrides, video_schedule


def test_every_experiment_composes():
    for path in (CONF_DIR / "experiment").glob("*.yaml"):
        cfg = load_config([f"experiment={path.stem}"])
        assert cfg.env.scene.num_envs > 0 and cfg.agent.max_iterations > 0


def test_experiment_wins_over_groups():
    assert load_config(["experiment=smoke"]).agent.save_interval == 10
    assert load_config(["experiment=smoke", "agent.save_interval=7"]).agent.save_interval == 7


def test_unknown_keys_are_rejected_by_isaac_lab_config():
    """Every key in conf/ must exist in the Python configuration classes."""
    from go1_offroad.tasks.locomotion.config.go1.agents.rsl_rl_ppo_cfg import PPORunnerCfg
    from go1_offroad.tasks.locomotion.config.go1.env_cfg import LocomotionEnvCfg

    cfg = load_config([])
    for root, target in (("env", LocomotionEnvCfg()), ("agent", PPORunnerCfg())):
        for override in to_overrides(cfg[root], root):
            node = target
            for key in override.split("=")[0].split(".")[1:]:
                assert key in node if isinstance(node, dict) else hasattr(node, key), f"unknown key: {override}"
                node = node[key] if isinstance(node, dict) else getattr(node, key)


def test_override_format():
    tree = {"a": {"b": [1.0, 2], "c": None, "d": True}, "e": "x y"}
    assert to_overrides(tree, "env") == ["env.a.b=[1.0,2]", "env.a.c=null", "env.a.d=true", "env.e='x y'"]


def test_video_clips_end_at_each_tenth():
    offset, interval, length = video_schedule(total_steps=72000, clips=10, length=400)
    assert [offset + k * interval + length for k in range(10)] == [7200 * (k + 1) for k in range(10)]
    assert video_schedule(total_steps=100, clips=10, length=400) == (0, 10, 10)


def test_find_checkpoint(tmp_path: Path):
    for run, iterations in (("2026-01-01_a", (0, 100, 1000)), ("2026-01-02_b", ())):
        (tmp_path / run).mkdir()
        for it in iterations:
            (tmp_path / run / f"model_{it}.pt").touch()
    assert find_checkpoint("latest", tmp_path).name == "model_1000.pt"  # skips the run without checkpoints
    assert find_checkpoint("2026-01-01_a", tmp_path).name == "model_1000.pt"
    with pytest.raises(FileNotFoundError):
        find_checkpoint("2026-01-02_b", tmp_path)
