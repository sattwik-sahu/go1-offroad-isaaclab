# Copyright (c) 2026, The go1_offroad authors.
# SPDX-License-Identifier: BSD-3-Clause

"""Tests of the off-road landscape. They need no simulator."""

import numpy as np
import pytest

from go1_offroad.terrains import GROUND_CHANNELS, GroundMapCfg, OffroadTerrainCfg, build_world
from go1_offroad.terrains.generator import OffroadTerrainGenerator
from go1_offroad.terrains.world import slope_tangent, voronoi_blend


def small_cfg(**kwargs) -> OffroadTerrainCfg:
    return OffroadTerrainCfg(num_rows=6, num_cols=6, border_width=4.0, **kwargs)


def test_same_seed_gives_same_world():
    first, second, other = build_world(small_cfg()), build_world(small_cfg()), build_world(small_cfg(seed=1))
    assert np.array_equal(first.heights, second.heights) and np.array_equal(first.ground, second.ground)
    assert not np.allclose(first.heights, other.heights)


def test_slope_grows_with_level_and_respects_limit():
    cfg = small_cfg(roughness_std=(0.0, 0.0))
    world = build_world(cfg)
    slope = np.degrees(np.arctan(slope_tangent(world.heights, world.spacing)))
    rows = np.array_split(slope[40:-40], cfg.num_rows)
    p95 = [np.percentile(row, 95) for row in rows]
    assert p95[0] < 6.0
    assert p95[-1] > 2.5 * p95[0]
    assert p95[-1] < 1.3 * cfg.slope_deg[1]


def test_ground_values_stay_in_range_and_vary():
    cfg = GroundMapCfg()
    ground = build_world(small_cfg()).ground
    for channel, name in enumerate(GROUND_CHANNELS):
        low, high = getattr(cfg, name)
        values = ground[..., channel]
        assert values.min() >= low - 1e-6 and values.max() <= high + 1e-6
        assert np.ptp(values) > 0.5 * (high - low)


def test_voronoi_blend_is_pure_inside_and_mixed_on_border():
    centres = np.array([[-2.0, 0.0], [2.0, 0.0]])
    values = np.array([[0.0], [1.0]])
    points = np.array([[-2.0, 0.0], [-0.15, 0.0], [0.0, 0.0], [0.15, 0.0], [2.0, 0.0]])
    left, p10, middle, p90, right = voronoi_blend(points, centres, values, blend_width=0.3)[:, 0]
    assert left < 0.01 and right > 0.99
    assert middle == pytest.approx(0.5)
    assert p10 == pytest.approx(0.1, abs=0.01) and p90 == pytest.approx(0.9, abs=0.01)


def test_mesh_and_origins_match_height_map():
    cfg = small_cfg()
    terrain = OffroadTerrainGenerator(cfg)
    nx, ny = terrain.world.heights.shape
    assert terrain.terrain_mesh.vertices.shape == (nx * ny, 3)
    assert terrain.terrain_mesh.face_normals[:, 2].min() > 0.5
    assert terrain.terrain_origins.shape == (cfg.num_rows, cfg.num_cols, 3)
    assert np.allclose(terrain.terrain_origins[..., :2].mean(axis=(0, 1)), 0.0)


def test_ditches_are_carved_within_depth_and_leave_the_rest_unchanged():
    plain = build_world(small_cfg())
    cfg = small_cfg(ditches_per_patch=2.0)
    ditched = build_world(cfg)
    removed = plain.heights - ditched.heights
    assert removed.min() >= -1e-6, "ditches only remove ground"
    assert removed.max() <= cfg.ditch_depth[1] + 1e-6
    assert 0.02 < np.mean(removed > 0.01) < 0.3, "a sensible share of the ground lies in ditches"
    rows = np.array_split(removed[40:-40], cfg.num_rows)
    assert rows[0].max() < 0.05 and rows[-1].max() > 0.1, "depth grows with the difficulty"
