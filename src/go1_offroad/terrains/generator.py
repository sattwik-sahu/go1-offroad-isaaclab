# Copyright (c) 2026, The go1_offroad authors.
# SPDX-License-Identifier: BSD-3-Clause

"""Isaac Lab terrain generator that turns the off-road height map into one mesh."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import trimesh

from isaaclab.terrains import TerrainGenerator

from go1_offroad.terrains.world import OffroadWorld, build_world

if TYPE_CHECKING:
    from go1_offroad.terrains.cfg import OffroadTerrainCfg


def height_map_to_mesh(world: OffroadWorld) -> trimesh.Trimesh:
    """Connect the height samples with triangles, two per grid square."""
    nx, ny = world.heights.shape
    hx, hy = world.half_extent
    x, y = np.meshgrid(np.linspace(-hx, hx, nx), np.linspace(-hy, hy, ny), indexing="ij")
    vertices = np.stack([x, y, world.heights], axis=-1).reshape(-1, 3)
    corner = (np.arange(nx - 1)[:, None] * ny + np.arange(ny - 1)[None, :]).ravel()
    faces = np.concatenate(
        [
            np.stack([corner, corner + ny, corner + ny + 1], axis=-1),
            np.stack([corner, corner + ny + 1, corner + 1], axis=-1),
        ]
    )
    return trimesh.Trimesh(vertices=vertices, faces=faces, process=False)


class OffroadTerrainGenerator(TerrainGenerator):
    """Builds one continuous landscape instead of separate tiles, so there are no seams between difficulty levels.

    It fills the same attributes as Isaac Lab's generator, so the importer, the curriculum and the viewers work
    unchanged.
    """

    def __init__(self, cfg: OffroadTerrainCfg, device: str = "cpu"):
        self.cfg = cfg
        self.device = device
        self.np_rng = np.random.default_rng(cfg.seed)
        self.flat_patches = {}

        self.world = build_world(cfg)
        self.terrain_mesh = height_map_to_mesh(self.world)
        self.terrain_meshes = [self.terrain_mesh]

        hx, hy = self.world.half_extent
        x = (np.arange(cfg.num_rows) + 0.5) * cfg.size[0] + cfg.border_width - hx
        y = (np.arange(cfg.num_cols) + 0.5) * cfg.size[1] + cfg.border_width - hy
        ix = np.round((x + hx) / self.world.spacing).astype(int)
        iy = np.round((y + hy) / self.world.spacing).astype(int)
        self.terrain_origins = np.zeros((cfg.num_rows, cfg.num_cols, 3))
        self.terrain_origins[..., 0] = x[:, None]
        self.terrain_origins[..., 1] = y[None, :]
        self.terrain_origins[..., 2] = self.world.heights[np.ix_(ix, iy)]
