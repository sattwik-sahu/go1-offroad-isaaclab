# Copyright (c) 2026, The go1_offroad authors.
# SPDX-License-Identifier: BSD-3-Clause

"""Pure NumPy construction of the height map and the ground-property map.

``build_world(cfg)`` depends only on the configuration and its seed. The terrain generator and the ground-contact
code therefore rebuild the same world independently, and the functions can be tested without a simulator.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates
from scipy.spatial import cKDTree

if TYPE_CHECKING:
    from go1_offroad.terrains.cfg import GroundMapCfg, OffroadTerrainCfg

GROUND_CHANNELS = ("friction", "rolling", "sink_depth", "damping_ratio", "roughness")
"""Order of the channels in :attr:`OffroadWorld.ground`."""


@dataclass
class OffroadWorld:
    """Height map and ground properties, centred on the world origin."""

    heights: np.ndarray
    """Ground height [m], indexed ``[ix, iy]``."""

    spacing: float
    """Distance between height samples [m]."""

    ground: np.ndarray
    """Ground properties, indexed ``[ix, iy, channel]``. See :data:`GROUND_CHANNELS`."""

    ground_spacing: float
    """Distance between ground-property samples [m]."""

    @property
    def half_extent(self) -> tuple[float, float]:
        """Half of the map size along x and y [m]."""
        return tuple((n - 1) * self.spacing / 2 for n in self.heights.shape)


def smooth_noise(rng: np.random.Generator, shape: tuple[int, int], wavelength: float, spacing: float) -> np.ndarray:
    """Smooth random field with features of about ``wavelength`` metres, zero mean and unit deviation."""
    field = gaussian_filter(rng.standard_normal(shape), sigma=wavelength / (4 * spacing), mode="reflect")
    return (field - field.mean()) / field.std()


def slope_tangent(heights: np.ndarray, spacing: float) -> np.ndarray:
    """Steepness of a height map as rise over run."""
    return np.hypot(*np.gradient(heights, spacing))


def voronoi_blend(points: np.ndarray, centres: np.ndarray, values: np.ndarray, blend_width: float) -> np.ndarray:
    """Give each point the value of its nearest centre, mixed smoothly near cell borders.

    Each of the four nearest centres gets the weight ``exp(-(d - d_nearest) / width)``. Inside a cell the nearest
    centre dominates. On a border the two distances are equal and both cells count the same.
    """
    distance, index = cKDTree(centres).query(points, k=min(4, len(centres)))
    # Moving 1 m away from a border changes d - d_nearest by about 2 m, hence the factor 2; ln(9) = 10%..90% width.
    scale = max(blend_width, 1e-6) * 2 / np.log(81)
    weight = np.exp(-(distance - distance[:, :1]) / scale)
    weight /= weight.sum(axis=1, keepdims=True)
    return np.einsum("pk,pkc->pc", weight, values[index])


def build_ground(cfg: GroundMapCfg, half_extent: tuple[float, float], rng: np.random.Generator) -> np.ndarray:
    """Sample the Voronoi cells and rasterize them. Returns ``[ix, iy, channel]``."""
    shape = [int(round(2 * h / cfg.resolution)) + 1 for h in half_extent]
    axes = [np.linspace(-h, h, n) for h, n in zip(half_extent, shape, strict=True)]
    points = np.stack(np.meshgrid(*axes, indexing="ij"), axis=-1).reshape(-1, 2)

    num_cells = max(1, int(round(4 * half_extent[0] * half_extent[1] / cfg.cell_size**2)))
    centres = rng.uniform([-half_extent[0], -half_extent[1]], half_extent, size=(num_cells, 2))
    values = np.empty((num_cells, len(GROUND_CHANNELS)))
    for channel, name in enumerate(GROUND_CHANNELS):
        low, high = getattr(cfg, name)
        if name == "sink_depth":  # stiffness spans orders of magnitude, so sample and blend its logarithm
            low, high = np.log(low), np.log(high)
        values[:, channel] = rng.uniform(low, high, num_cells)

    ground = voronoi_blend(points, centres, values, cfg.blend_width).reshape(*shape, -1)
    sink = GROUND_CHANNELS.index("sink_depth")
    ground[..., sink] = np.exp(ground[..., sink])
    return ground.astype(np.float32)


def build_world(cfg: OffroadTerrainCfg) -> OffroadWorld:
    """Build the landscape described by ``cfg``."""
    if cfg.seed is None:
        raise ValueError("The off-road terrain needs a fixed seed, because the ground map is rebuilt from it.")
    if len(cfg.undulation_wavelengths) != len(cfg.undulation_weights):
        raise ValueError("undulation_wavelengths and undulation_weights must have the same length.")
    # Independent streams: changing the ground ranges never changes the shape of the hills.
    height_rng, rough_rng, ground_rng = (np.random.default_rng([cfg.seed, stream]) for stream in range(3))

    half_extent = (
        cfg.num_rows * cfg.size[0] / 2 + cfg.border_width,
        cfg.num_cols * cfg.size[1] / 2 + cfg.border_width,
    )
    shape = tuple(int(round(2 * h / cfg.horizontal_scale)) + 1 for h in half_extent)

    # 1. Hills: add noise of several sizes, then scale so that 95% of the ground has a slope below 45 deg (tan = 1).
    hills = sum(
        weight * smooth_noise(height_rng, shape, wavelength, cfg.horizontal_scale)
        for wavelength, weight in zip(cfg.undulation_wavelengths, cfg.undulation_weights, strict=True)
    )
    hills = hills / np.percentile(slope_tangent(hills, cfg.horizontal_scale), 95)

    # 2. Difficulty grows along x, from the centre of the first row to the centre of the last row.
    x = np.linspace(-half_extent[0], half_extent[0], shape[0])
    first = -half_extent[0] + cfg.border_width + cfg.size[0] / 2
    level = np.clip((x - first) / max((cfg.num_rows - 1) * cfg.size[0], 1e-6), 0.0, 1.0)
    low, high = cfg.difficulty_range
    level = (low + (high - low) * level)[:, None]
    slope_low, slope_high = np.tan(np.radians(cfg.slope_deg))
    heights = hills * (slope_low + (slope_high - slope_low) * level)

    # 3. Ground properties, then small bumps whose size depends on the local roughness.
    ground = build_ground(cfg.ground, half_extent, ground_rng)
    ratio = cfg.horizontal_scale / cfg.ground.resolution
    grid = np.meshgrid(*(np.arange(n) * ratio for n in shape), indexing="ij")
    local_roughness = map_coordinates(ground[..., GROUND_CHANNELS.index("roughness")], grid, order=1, mode="nearest")
    rough_low, rough_high = cfg.roughness_std
    bumps = smooth_noise(rough_rng, shape, cfg.roughness_wavelength, cfg.horizontal_scale)
    heights = heights + bumps * local_roughness * (rough_low + (rough_high - rough_low) * level)

    # 4. Ditches, carved into the finished surface so they follow the hills.
    heights = heights - carve_ditches(cfg, shape, half_extent, level[:, 0], np.random.default_rng([cfg.seed, 3]))

    return OffroadWorld(heights.astype(np.float32), cfg.horizontal_scale, ground, cfg.ground.resolution)


def carve_ditches(
    cfg: OffroadTerrainCfg,
    shape: tuple[int, int],
    half_extent: tuple[float, float],
    level: np.ndarray,
    rng: np.random.Generator,
) -> np.ndarray:
    """Depth to remove at every grid point: straight trenches with a flat bottom and steep walls.

    Centres lie anywhere on the patches (not the border). The depth follows the difficulty ``level`` at the centre.
    """
    carve = np.zeros(shape)
    count = rng.poisson(cfg.ditches_per_patch * cfg.num_rows * cfg.num_cols)
    if count == 0:
        return carve
    spacing = cfg.horizontal_scale
    inner = np.array([cfg.num_rows * cfg.size[0] / 2, cfg.num_cols * cfg.size[1] / 2])
    centres = rng.uniform(-inner, inner, (count, 2))
    angles = rng.uniform(0.0, np.pi, count)
    lengths = rng.uniform(*cfg.ditch_length, count)
    widths = rng.uniform(*cfg.ditch_width, count)
    shares = rng.uniform(0.7, 1.0, count)
    low, high = cfg.ditch_depth
    for centre, angle, length, width, share in zip(centres, angles, lengths, widths, shares, strict=True):
        index = np.round((centre + half_extent) / spacing).astype(int)
        depth = share * (low + (high - low) * level[np.clip(index[0], 0, shape[0] - 1)])
        direction = np.array([np.cos(angle), np.sin(angle)])
        reach = length / 2 + width / 2 + cfg.ditch_wall
        lo = np.maximum(np.floor((centre - reach + half_extent) / spacing).astype(int), 0)
        hi = np.minimum(np.ceil((centre + reach + half_extent) / spacing).astype(int) + 1, shape)
        x, y = np.meshgrid(*(np.arange(a, b) * spacing - h for a, b, h in zip(lo, hi, half_extent)), indexing="ij")
        offset = np.stack([x - centre[0], y - centre[1]], axis=-1)
        along = np.clip(offset @ direction, -length / 2, length / 2)
        distance = np.linalg.norm(offset - along[..., None] * direction, axis=-1)
        profile = np.clip((width / 2 + cfg.ditch_wall - distance) / cfg.ditch_wall, 0.0, 1.0) * depth
        window = carve[lo[0] : hi[0], lo[1] : hi[1]]
        np.maximum(window, profile, out=window)
    return carve
