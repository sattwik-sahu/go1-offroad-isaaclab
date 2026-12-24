# Copyright (c) 2026, The go1_offroad authors.
# SPDX-License-Identifier: BSD-3-Clause

"""Turns the YAML files in ``conf/`` into arguments for Isaac Lab's own training command."""

from __future__ import annotations

import re
from pathlib import Path

from hydra import compose, initialize_config_dir
from omegaconf import DictConfig, OmegaConf

PROJECT_DIR = Path(__file__).resolve().parents[3]
CONF_DIR = PROJECT_DIR / "conf"


def load_config(overrides: list[str], conf_dir: Path = CONF_DIR) -> DictConfig:
    """Compose ``conf/config.yaml`` with command-line overrides such as ``ground=uniform`` or ``seed=1``."""
    with initialize_config_dir(str(conf_dir)):
        return compose("config", overrides=overrides)


def to_overrides(node: DictConfig | dict, prefix: str) -> list[str]:
    """Flatten a config tree into ``prefix.path.to.field=value`` strings."""
    if isinstance(node, DictConfig):
        node = OmegaConf.to_container(node, resolve=True)
    result = []
    for key, value in node.items():
        path = f"{prefix}.{key}"
        if isinstance(value, dict):
            result += to_overrides(value, path)
        else:
            result.append(f"{path}={format_value(value)}")
    return result


def format_value(value) -> str:
    """Write a Python value the way Hydra expects it on the command line."""
    if value is None:
        return "null"
    if isinstance(value, bool):
        return str(value).lower()
    if isinstance(value, list):
        return "[" + ",".join(format_value(v) for v in value) + "]"
    if isinstance(value, str):
        return "'" + value.replace("'", "\\'") + "'"
    return repr(value)


def video_schedule(total_steps: int, clips: int, length: int, every: int | None = None) -> tuple[int, int, int]:
    """Return ``(offset, interval, length)`` in control steps so that clip k ends at k/clips of training.

    ``every`` (in control steps) instead makes a clip end every ``every`` steps.
    """
    interval = every if every else total_steps // clips
    length = min(length, interval)
    return interval - length, interval, length


def iteration_of(checkpoint: Path) -> int:
    """Training iteration stored in a ``model_<N>.pt`` file name."""
    return int(re.fullmatch(r"model_(\d+)\.pt", checkpoint.name).group(1))


def find_checkpoint(which: str, log_root: Path) -> Path:
    """Resolve ``latest``, a run folder name, or a file path to a checkpoint."""
    path = Path(which)
    if path.suffix == ".pt":
        return path.resolve()
    runs = [log_root / which] if which != "latest" else sorted(p for p in log_root.glob("*") if p.is_dir())
    for run in reversed(runs):
        checkpoints = sorted((p for p in run.glob("model_*.pt")), key=iteration_of)
        if checkpoints:
            return checkpoints[-1]
    raise FileNotFoundError(f"No checkpoint found for '{which}' in {log_root}.")


def renumber(checkpoint: Path, iteration: int, folder: Path) -> Path:
    """Copy a checkpoint into ``folder`` with another iteration number."""
    import torch

    data = torch.load(checkpoint, map_location="cpu", weights_only=False)
    data["iter"] = iteration
    target = folder / f"model_{iteration}.pt"
    torch.save(data, target)
    return target
