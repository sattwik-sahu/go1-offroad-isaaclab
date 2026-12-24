# Copyright (c) 2026, The go1_offroad authors.
# SPDX-License-Identifier: BSD-3-Clause

"""Time the parts of an environment step (``profile=true`` in scripts/train.py). For finding slow parts only:
the GPU is synchronised around every part, which itself costs time."""

from __future__ import annotations

import atexit
import time
from collections import defaultdict
from functools import wraps

import torch

TOTALS: dict[str, float] = defaultdict(float)
COUNTS: dict[str, int] = defaultdict(int)


def _timed(cls, method: str, label: str) -> None:
    original = getattr(cls, method)

    @wraps(original)
    def wrapper(*args, **kwargs):
        torch.cuda.synchronize()
        start = time.perf_counter()
        result = original(*args, **kwargs)
        torch.cuda.synchronize()
        TOTALS[label] += time.perf_counter() - start
        COUNTS[label] += 1
        return result

    setattr(cls, method, wrapper)


def _report() -> None:
    steps = max(COUNTS["env step (total)"], 1)
    print(f"[profile] milliseconds per environment step, over {steps} steps:")
    for label, total in sorted(TOTALS.items(), key=lambda kv: -kv[1]):
        print(f"[profile] {label:40s} {1000 * total / steps:8.2f}   ({COUNTS[label] / steps:.0f} calls per step)")


KERNELS: dict[str, float] = defaultdict(float)


def _kernel_timing(cls, first: int = 60, count: int = 10) -> None:
    """Time every GPU kernel of ``count`` physics steps after ``first``. Needs ``use_cuda_graph=false``."""
    import warp as wp

    original, calls = cls.step, [0]

    @wraps(original)
    def wrapper(*args, **kwargs):
        calls[0] += 1
        if not first <= calls[0] < first + count:
            return original(*args, **kwargs)
        with wp.ScopedTimer("physics", cuda_filter=wp.TIMING_KERNEL, synchronize=True, print=False) as timer:
            result = original(*args, **kwargs)
        for r in timer.timing_results:
            KERNELS[r.name] += r.elapsed / count
        return result

    cls.step = wrapper


def _report_kernels() -> None:
    if KERNELS:
        total = sum(KERNELS.values())
        print(f"[profile] GPU kernels per physics call: {total:.1f} ms in total, the largest:")
        for name, ms in sorted(KERNELS.items(), key=lambda kv: -kv[1])[:20]:
            print(f"[profile]   {ms:7.2f} ms  {100 * ms / total:4.1f}%  {name[:90]}")


def enable() -> None:
    from isaaclab.envs import ManagerBasedRLEnv
    from isaaclab.managers import (
        ActionManager, CommandManager, CurriculumManager, EventManager, ObservationManager, RewardManager,
        TerminationManager,
    )  # fmt: skip
    from isaaclab.scene import InteractiveScene
    from isaaclab.sim import SimulationContext

    _timed(ManagerBasedRLEnv, "step", "env step (total)")
    _timed(SimulationContext, "step", "physics step")
    _kernel_timing(SimulationContext)
    _timed(InteractiveScene, "update", "scene update (sensors)")
    _timed(InteractiveScene, "write_data_to_sim", "write to sim")
    _timed(ActionManager, "apply_action", "actions: apply")
    _timed(ObservationManager, "compute", "observations")
    _timed(RewardManager, "compute", "rewards")
    _timed(TerminationManager, "compute", "terminations")
    _timed(EventManager, "apply", "events")
    _timed(CurriculumManager, "compute", "curriculum")
    _timed(CommandManager, "compute", "commands")
    _timed(ManagerBasedRLEnv, "_reset_idx", "resets")
    atexit.register(_report)
    atexit.register(_report_kernels)
