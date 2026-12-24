# Copyright (c) 2026, The go1_offroad authors.
# SPDX-License-Identifier: BSD-3-Clause

"""Colours the ground by type and adds a legend, for the videos only. The physics never sees any of this."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from go1_offroad.terrains.world import GROUND_CHANNELS, OffroadWorld, build_world

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv

GROUND_TYPES = {
    "firm, grippy": (150, 115, 75),
    "slippery": (225, 240, 250),
    "squishy": (125, 45, 140),
    "squishy + bouncy": (240, 130, 30),
    "squishy + slippery": (225, 110, 175),
}
"""Colour of each ground type [RGB]. Arrow colours (green, blue) are avoided."""

SLIPPERY = 0.5
"""Friction below this counts as slippery."""
SQUISHY = 0.006
"""Sink depth above this counts as squishy [m]."""
BOUNCY = 0.6
"""Damping ratio below this counts as bouncy. Only visible on squishy ground: firm ground hardly moves."""


def ground_type(ground: np.ndarray) -> np.ndarray:
    """Index into :data:`GROUND_TYPES` for each entry of ``ground[..., channel]``."""
    friction, sink, damping = (
        ground[..., GROUND_CHANNELS.index(n)] for n in ("friction", "sink_depth", "damping_ratio")
    )
    squishy, slippery = sink > SQUISHY, friction < SLIPPERY
    return np.select([squishy & slippery, squishy & (damping < BOUNCY), squishy, slippery], [4, 3, 2, 1], 0)


def ground_colors(ground: np.ndarray) -> np.ndarray:
    """RGB colour of each entry of ``ground[..., channel]``, as uint8."""
    return np.array(list(GROUND_TYPES.values()), dtype=np.uint8)[ground_type(ground)]


def patch_mesh(world: OffroadWorld, centre: tuple[float, float], radius: float, lift: float = 0.01):
    """Surface of the world around ``centre``. Returns points, triangle indices, normals, UVs and texture."""
    spans = []
    for c, half, n in zip(centre, world.half_extent, world.heights.shape, strict=True):
        low, high = (int(round((c + s * radius + half) / world.spacing)) for s in (-1, 1))
        spans.append(np.arange(max(low, 0), min(high, n - 1) + 1))
    ix, iy = spans
    nx, ny = len(ix), len(iy)
    z = world.heights[np.ix_(ix, iy)]
    x, y = np.meshgrid(
        ix * world.spacing - world.half_extent[0], iy * world.spacing - world.half_extent[1], indexing="ij"
    )
    points = np.stack([x, y, z + lift], axis=-1).reshape(-1, 3)
    dzdx, dzdy = np.gradient(z, world.spacing)
    normals = np.stack([-dzdx, -dzdy, np.ones_like(z)], axis=-1).reshape(-1, 3)
    normals /= np.linalg.norm(normals, axis=1, keepdims=True)
    corner = (np.arange(nx - 1)[:, None] * ny + np.arange(ny - 1)[None, :]).ravel()
    a, b, c, d = corner, corner + ny, corner + ny + 1, corner + 1
    indices = np.stack([a, b, c, a, c, d], axis=-1).ravel()
    # Texture rows run along x, columns along y. The viewer flips images vertically, so v runs against the rows.
    u, v = np.meshgrid((np.arange(ny) + 0.5) / ny, 1.0 - (np.arange(nx) + 0.5) / nx)
    uvs = np.stack([u, v], axis=-1).reshape(-1, 2)
    step = world.spacing / world.ground_spacing
    gx, gy = (np.clip(np.round(i * step).astype(int), 0, m - 1) for i, m in zip((ix, iy), world.ground.shape))
    # Darkened, because the viewer's light is strong and would wash the colours out.
    texture = (ground_colors(world.ground[np.ix_(gx, gy)]) * 0.65).astype(np.uint8)
    return tuple(v.astype(t) for v, t in ((points, "f4"), (indices, "i4"), (normals, "f4"), (uvs, "f4"))) + (texture,)


def legend(width: int, height: int) -> tuple[np.ndarray, np.ndarray]:
    """Legend image and its opacity, both the size of a video frame."""
    from PIL import Image, ImageDraw, ImageFont

    image, draw_height = Image.new("RGBA", (width, height), (0, 0, 0, 0)), 26
    draw, font = ImageDraw.Draw(image), ImageFont.load_default(size=17)
    entries = [(name, color) for name, color in GROUND_TYPES.items()]
    entries += [("commanded velocity", (0, 255, 0)), ("actual velocity", (0, 0, 255))]
    draw.rectangle((12, 12, 222, 24 + draw_height * len(entries)), fill=(0, 0, 0, 150))
    for i, (name, color) in enumerate(entries):
        top = 20 + i * draw_height
        draw.rectangle((22, top, 40, top + 16), fill=(*color, 255))
        draw.text((50, top - 2), name, fill=(255, 255, 255, 255), font=font)
    pixels = np.asarray(image, dtype=np.float32)
    return pixels[..., :3], pixels[..., 3:] / 255.0


def decorate(env: ManagerBasedRLEnv, radius: float = 30.0) -> None:
    """Put the coloured ground and the legend into the running viewer. Call once."""
    import warp as wp

    viewers = [v for v in env.sim.visualizers if hasattr(v, "render_rgb_array") and hasattr(v, "log_mesh")]
    if not viewers:
        return
    viewer = viewers[0]
    row, col = env.cfg.video_patch
    centre = env.scene.terrain.terrain_origins[row, col, :2].tolist()
    points, indices, normals, uvs, texture = patch_mesh(
        build_world(env.cfg.scene.terrain.terrain_generator), centre, radius
    )
    device = str(env.device)
    viewer.log_mesh(
        "/ground_types",
        wp.array(points, dtype=wp.vec3, device=device),
        wp.array(indices, dtype=wp.int32, device=device),
        normals=wp.array(normals, dtype=wp.vec3, device=device),
        uvs=wp.array(uvs, dtype=wp.vec2, device=device),
        texture=texture,
        roughness=1.0,
        metallic=0.0,
    )
    render = viewer.render_rgb_array
    overlay: list = []

    def render_with_legend():
        frame = render()
        if frame is None:
            return None
        if not overlay:
            # The viewer ignores a texture until the mesh's material says otherwise (4th value). The mesh exists only
            # after the first frame, so draw that frame again.
            for name, item in viewer._viewer.objects.items():
                if name.endswith("ground_types"):
                    item.color, item.material = (1.0, 1.0, 1.0), (1.0, 0.0, 0.0, 1.0)
            frame = render()
            overlay.extend(legend(frame.shape[1], frame.shape[0]))
        color, opacity = overlay
        return (frame * (1 - opacity) + color * opacity).astype(np.uint8)

    viewer.render_rgb_array = render_with_legend
