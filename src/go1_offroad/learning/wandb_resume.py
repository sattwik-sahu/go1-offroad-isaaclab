# Copyright (c) 2026, The go1_offroad authors.
# SPDX-License-Identifier: BSD-3-Clause

"""Continue an existing W&B run after a resume, instead of starting a new one."""

from __future__ import annotations

from pathlib import Path

ID_FILE = "wandb_run_id.txt"


def previous_run_id(checkpoint: Path) -> str | None:
    """W&B run that a checkpoint belongs to, if known."""
    file = checkpoint.parent / ID_FILE
    return file.read_text().strip() if file.exists() else None


def use_run(run_id: str | None, run_dir: Path) -> None:
    """Make RSL-RL's logger continue ``run_id`` (or start a new run for None) and note the id in ``run_dir``."""
    import wandb

    original_init, original_update = wandb.init, wandb.Config.update

    def init(*args, **kwargs):
        if run_id:
            kwargs.pop("name", None)  # keep the run's name
            kwargs.update(id=run_id, resume="must")
        run = original_init(*args, **kwargs)
        (run_dir / ID_FILE).write_text(run.id + "\n")
        return run

    def update(self, d, allow_val_change=None):
        # Settings may differ from before the resume. W&B refuses such changes unless told otherwise.
        return original_update(self, d, allow_val_change=True)

    wandb.init, wandb.Config.update = init, update
