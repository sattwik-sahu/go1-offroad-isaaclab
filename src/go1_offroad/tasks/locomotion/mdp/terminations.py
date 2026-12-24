# Copyright (c) 2026, The go1_offroad authors.
# SPDX-License-Identifier: BSD-3-Clause

"""Termination terms."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def video_start(env: ManagerBasedRLEnv) -> torch.Tensor:
    """Restart the filmed robots one step before a clip begins, so every clip shows the same start.

    Counted as a time-out, so learning does not see it as a failure.
    """
    done = torch.zeros(env.num_envs, dtype=torch.bool, device=env.device)
    for recorder in env.cfg.video_recorders or ():
        since_first = env.common_step_counter + 1 - recorder.step_offset
        period = recorder.video_interval
        if since_first == 0 or (since_first > 0 and period > 0 and since_first % period == 0):
            done[: env.cfg.video_envs] = True
    return done
