# Copyright (c) 2026, The go1_offroad authors.
# SPDX-License-Identifier: BSD-3-Clause

"""RSL-RL network that runs its hidden layers in bfloat16 and everything sensitive in float32."""

from __future__ import annotations

import torch

from rsl_rl.models import MLPModel
from rsl_rl.modules import MLP


class Bf16MLP(MLP):
    """MLP whose hidden layers use bfloat16 while the weights stay float32.

    bfloat16 keeps only about 3 significant digits. That is fine inside the network, but not for the action mean,
    the value and the KL divergence: rounding them would disturb the adaptive learning rate. The last layer
    therefore runs in float32, and so does all the loss maths that follows it.

    The same precision is used for collecting data and for learning. Otherwise the two would disagree slightly and
    PPO would see a policy change that never happened.
    """

    bf16: bool = True

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self.bf16 or x.device.type != "cuda":
            return super().forward(x)
        *hidden, last = self
        with torch.autocast("cuda", dtype=torch.bfloat16):
            for layer in hidden:
                x = layer(x)
        with torch.autocast("cuda", enabled=False):
            return last(x.float())


class Bf16MLPModel(MLPModel):
    """Standard RSL-RL MLP model with :class:`Bf16MLP` as its network. Checkpoints are interchangeable."""

    def __init__(self, *args, bf16: bool = True, **kwargs) -> None:
        super().__init__(*args, **kwargs)
        self.mlp.__class__ = Bf16MLP
        self.mlp.bf16 = bf16
