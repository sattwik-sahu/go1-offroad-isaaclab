# Copyright (c) 2026, The go1_offroad authors.
# SPDX-License-Identifier: BSD-3-Clause

"""Configuration of the off-road terrain. Every value can be set from ``conf/terrain`` and ``conf/ground``."""

from __future__ import annotations

from isaaclab.terrains import TerrainGeneratorCfg
from isaaclab.terrains.trimesh import MeshPlaneTerrainCfg
from isaaclab.utils import configclass


@configclass
class GroundMapCfg:
    """Regional ground properties: Voronoi cells with random values and blended borders."""

    cell_size: float = 2.5
    """Average distance between cell centres [m]."""

    blend_width: float = 0.3
    """Width over which two neighbouring cells mix [m]. Small values give sharp borders."""

    resolution: float = 0.1
    """Pixel size of the property map [m]."""

    friction: tuple[float, float] = (0.3, 1.2)
    """Sliding friction coefficient range. Same range as Unitree's Go2 task."""

    rolling: tuple[float, float] = (0.0001, 0.005)
    """Rolling resistance range [m]. The resisting torque is this length times the normal force."""

    sink_depth: tuple[float, float] = (0.001, 0.015)
    """Squishiness: how far a foot sinks when two feet carry the robot [m]. Sampled log-uniformly."""

    damping_ratio: tuple[float, float] = (0.3, 1.2)
    """Bounciness: below 1 the ground springs back, at 1 and above it is dead."""

    roughness: tuple[float, float] = (0.0, 1.0)
    """Share of the fine surface roughness that a cell receives."""


@configclass
class OffroadTerrainCfg(TerrainGeneratorCfg):
    """One continuous noise landscape, split into rows of rising difficulty for the curriculum."""

    class_type: type | str = "go1_offroad.terrains.generator:OffroadTerrainGenerator"

    seed: int | None = 42
    curriculum: bool = True
    size: tuple[float, float] = (8.0, 8.0)
    num_rows: int = 10
    num_cols: int = 16
    border_width: float = 10.0
    horizontal_scale: float = 0.1

    slope_deg: tuple[float, float] = (2.0, 20.0)
    """Slope that 95% of the ground stays below, for the first and the last row [deg]."""

    undulation_wavelengths: tuple[float, ...] = (8.0, 4.0, 2.0)
    """Sizes of the hills and dips that are added together [m]."""

    undulation_weights: tuple[float, ...] = (1.0, 0.4, 0.15)
    """Relative height of each hill size."""

    roughness_wavelength: float = 0.5
    """Size of the small bumps [m]."""

    roughness_std: tuple[float, float] = (0.0, 0.012)
    """Standard deviation of the small bumps for the first and the last row [m]."""

    ditches_per_patch: float = 0.0
    """Average number of ditches per patch. 0 = none (the default, so older runs keep their terrain)."""

    ditch_depth: tuple[float, float] = (0.03, 0.15)
    """Depth below the surrounding ground for the first and the last row [m]. Each ditch gets 70 to 100% of it."""

    ditch_width: tuple[float, float] = (0.3, 0.8)
    """Width at the bottom, drawn per ditch [m]."""

    ditch_length: tuple[float, float] = (2.0, 6.0)
    """Length, drawn per ditch [m]. The ends are rounded."""

    ditch_wall: float = 0.1
    """Horizontal run of the side walls [m]. One grid cell gives near-vertical walls."""

    ground: GroundMapCfg = GroundMapCfg()

    # Isaac Lab needs at least one entry here. It is only used to ask for height-field collision.
    sub_terrains: dict = {"offroad": MeshPlaneTerrainCfg(convert_to_heightfield=True)}
