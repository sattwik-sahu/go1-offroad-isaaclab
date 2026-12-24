# Copyright (c) 2026, The go1_offroad authors.
# SPDX-License-Identifier: BSD-3-Clause

"""Ground properties under each foot, written into the Newton contact model every control step.

Friction and rolling resistance are used directly. Squishiness and bounciness become a spring and a damper:

* ``ke = load / sink_depth``: the stiffness at which ``load`` newtons press the foot in by ``sink_depth``.
* ``kd = 2 * damping_ratio * sqrt(ke * mass)``: the damping that gives the requested damping ratio.

See ``docs/terrain_and_ground.md`` for the physics and its limits.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch
import warp as wp
from newton import ModelFlags, ShapeFlags

from isaaclab.managers import ManagerTermBase

from go1_offroad.assets.go1 import FOOT_NAMES
from go1_offroad.terrains.world import GROUND_CHANNELS, build_world

if TYPE_CHECKING:
    from isaaclab.assets import Articulation
    from isaaclab.envs import ManagerBasedRLEnv
    from isaaclab.managers import EventTermCfg

SOLREF_MODE_FORCE_SPACE = 0
"""Newton's code for "ke and kd are forces", see ``newton/_src/solvers/mujoco``."""


def sample_map(grid: torch.Tensor, spacing: float, xy: torch.Tensor) -> torch.Tensor:
    """Bilinear lookup of ``grid[ix, iy, channel]`` at world positions ``xy[..., 2]``."""
    nx, ny = grid.shape[:2]
    limit = torch.tensor([nx - 1.001, ny - 1.001], device=grid.device)
    position = torch.clamp(xy / spacing + torch.tensor([(nx - 1) / 2, (ny - 1) / 2], device=grid.device), min=0.0)
    position = torch.minimum(position, limit)
    index = position.long()
    fx, fy = (position - index).unbind(-1)
    ix, iy = index.unbind(-1)
    fx, fy = fx.unsqueeze(-1), fy.unsqueeze(-1)
    return (
        grid[ix, iy] * (1 - fx) * (1 - fy)
        + grid[ix + 1, iy] * fx * (1 - fy)
        + grid[ix, iy + 1] * (1 - fx) * fy
        + grid[ix + 1, iy + 1] * fx * fy
    )


class ground_contact(ManagerTermBase):
    """Look up the ground under each foot and write it to that foot's contact properties.

    Runs as an ``interval`` event with a zero interval, i.e. once per control step (20 ms). The foot moves at most
    a few centimetres in that time, far less than the width of a ground region.
    """

    def __init__(self, cfg: EventTermCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        self.asset: Articulation = env.scene["robot"]
        self.manager = env.sim.physics_manager
        model = self.manager.get_model()

        world = build_world(env.cfg.scene.terrain.terrain_generator)
        self.ground_map = torch.from_numpy(world.ground).to(env.device)
        self.ground_spacing = world.ground_spacing

        # Views into the solver's arrays, one column per foot in FOOT_NAMES order.
        self.foot_ids, _ = self.asset.find_bodies(FOOT_NAMES, preserve_order=True)
        view = self.asset._root_view
        body_shapes = view.body_shapes
        collides = wp.to_torch(view.get_attribute("shape_flags", model)[:, 0])[0] & int(ShapeFlags.COLLIDE_SHAPES)
        shapes = [
            [s for s in body_shapes[i] if collides[s]]  # skip shapes that are only drawn
            for i in self.asset.map_body_ids_to_backend(self.foot_ids)
        ]
        if any(len(s) != 1 for s in shapes):
            raise RuntimeError(f"Expected exactly one collision shape per foot, found {shapes}.")
        self.foot_shapes = torch.tensor([s[0] for s in shapes], device=env.device)

        def bind(name: str) -> torch.Tensor:
            return wp.to_torch(view.get_attribute(name, model)[:, 0])

        self.mu = bind("shape_material_mu")
        self.mu_rolling = bind("shape_material_mu_rolling")
        self.ke = bind("shape_material_ke")
        self.kd = bind("shape_material_kd")

        # Interpret ke [N/m] and kd [N s/m] as real forces. Both shapes of a contact must opt in.
        mode = wp.to_torch(model.mujoco.solref_mode)
        is_static = wp.to_torch(model.shape_body) < 0
        mode[is_static] = SOLREF_MODE_FORCE_SPACE
        foot_mode = wp.to_torch(view.get_attribute("mujoco.solref_mode", model)[:, 0])
        foot_mode[:, self.foot_shapes] = SOLREF_MODE_FORCE_SPACE

        if getattr(model, "shape_color", None) is not None:
            wp.to_torch(model.shape_color)[is_static] = torch.tensor([0.36, 0.28, 0.19], device=env.device)

        self.properties = torch.zeros(env.num_envs, len(FOOT_NAMES), len(GROUND_CHANNELS), device=env.device)
        """Ground properties under each foot, ``[env, foot, channel]``. Read by the critic and the metrics."""
        env.ground_contact = self
        self(env, None)

    def __call__(
        self,
        env: ManagerBasedRLEnv,
        env_ids: torch.Tensor | None,
        load: float = 64.0,
        mass: float = 6.5,
        max_damping: float = 800.0,
    ) -> None:
        feet = self.asset.data.body_pos_w.torch[:, self.foot_ids, :2]
        self.properties[:] = sample_map(self.ground_map, self.ground_spacing, feet)
        self.write(load, mass, max_damping)

    def write(self, load: float, mass: float, max_damping: float) -> None:
        """Convert :attr:`properties` to contact parameters and hand them to the solver."""
        friction, rolling, sink_depth, damping_ratio, _ = self.properties.unbind(-1)
        ke = load / sink_depth
        kd = torch.clamp(2.0 * damping_ratio * torch.sqrt(ke * mass), max=max_damping)
        self.mu[:, self.foot_shapes] = friction
        self.mu_rolling[:, self.foot_shapes] = rolling
        self.ke[:, self.foot_shapes] = ke
        self.kd[:, self.foot_shapes] = kd
        self.manager.add_model_change(ModelFlags.SHAPE_PROPERTIES)
