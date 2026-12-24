# Copyright (c) 2026, The go1_offroad authors.
# SPDX-License-Identifier: BSD-3-Clause

"""Payload arithmetic."""

import torch

from go1_offroad.tasks.locomotion.mdp.events import combine_bodies


def test_combining_two_halves_gives_the_whole_box():
    def box(m, a, b, c):
        return m / 12 * torch.diag(torch.tensor([b * b + c * c, a * a + c * c, a * a + b * b]))[None]

    one, half = torch.tensor([1.0]), box(1.0, 0.2, 0.1, 0.1)
    left, right = torch.tensor([[-0.1, 0.0, 0.3]]), torch.tensor([[0.1, 0.0, 0.3]])
    mass, centre, inertia = combine_bodies(one, left, half, one, right, half)
    assert mass.item() == 2.0
    assert torch.allclose(centre, torch.tensor([[0.0, 0.0, 0.3]]))
    assert torch.allclose(inertia, box(2.0, 0.4, 0.1, 0.1), atol=1e-6)
