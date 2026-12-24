# Copyright (c) 2026, The go1_offroad authors.
# SPDX-License-Identifier: BSD-3-Clause

"""Make light copies of the Go1 display meshes (assets_src/robots/go1/meshes -> meshes_light).

The meshes are only drawn in videos; collision uses boxes, cylinders and spheres from the URDF, so physics is not
affected. Needs trimesh, pycollada and fast-simplification (not part of the training image):

    uv run --with trimesh --with pycollada --with fast-simplification --with lxml --with networkx --with scipy \\
        python tools/decimate_go1_meshes.py
"""

from pathlib import Path

import numpy as np
import trimesh

MESHES = Path(__file__).resolve().parents[1] / "assets_src/robots/go1/meshes"
FACES = {"trunk": 20000, "hip": 4000, "thigh": 3000, "thigh_mirror": 3000, "calf": 3000}
"""Triangles kept per mesh. The originals have 16k to 734k triangles."""


def main() -> None:
    out = MESHES.parent / "meshes_light"
    out.mkdir(exist_ok=True)
    for name, faces in FACES.items():
        scene = trimesh.load(MESHES / f"{name}.dae", force="scene")
        parts = []
        for geometry in scene.dump():  # applies the transforms stored in the file
            visual = geometry.visual  # vertex colours, or a material (thigh)
            color = np.asarray(visual.material.main_color if hasattr(visual, "material") else visual.main_color)
            # The files store every triangle with its own corners; without merging them the simplifier has no
            # connected surface and leaves scattered specks.
            geometry.merge_vertices(merge_tex=True, merge_norm=True)
            light = geometry.simplify_quadric_decimation(face_count=min(faces, len(geometry.faces)))
            if light.area < 0.85 * geometry.area:  # small loose parts of the trunk vanish (about 10 %)
                raise SystemExit(f"{name}: simplified surface is {light.area / geometry.area:.0%} of the original")
            light.visual = trimesh.visual.ColorVisuals(light, face_colors=np.tile(color, (len(light.faces), 1)))
            parts.append(light)
        mesh = trimesh.util.concatenate(parts)
        (out / f"{name}.dae").write_bytes(trimesh.exchange.dae.export_collada(mesh))
        print(f"{name}: {sum(len(p.faces) for p in scene.dump())} -> {len(mesh.faces)} triangles, "
              f"surface {mesh.area / sum(p.area for p in scene.dump()):.1%}, "
              f"{(MESHES / f'{name}.dae').stat().st_size // 1024} -> {(out / f'{name}.dae').stat().st_size // 1024} kB")


if __name__ == "__main__":
    main()
