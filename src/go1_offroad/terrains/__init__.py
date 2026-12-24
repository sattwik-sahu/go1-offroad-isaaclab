# Copyright (c) 2026, The go1_offroad authors.
# SPDX-License-Identifier: BSD-3-Clause

"""Off-road terrain: a noise height map with a matching map of ground properties."""

from go1_offroad.terrains.cfg import GroundMapCfg, OffroadTerrainCfg
from go1_offroad.terrains.world import GROUND_CHANNELS, OffroadWorld, build_world
