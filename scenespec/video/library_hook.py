"""The object library for the video (looks only): VIDEO_LIBRARY=scenespec.video.library_hook:shape.

Returns the library shape for an object name, fitted to its box, as one part per colour group, or None so the video
falls back to the earlier meshes and then the box. Shapes come from the Modal volume (library/meshes, NVIDIA
USDCraft-10K, Apache 2.0); nothing from the set is kept on a machine without that folder.
"""
import os

import numpy as np

from scenespec.library import shapes


def shape(name, box_size):
    row = shapes.lookup(name, box_size)
    if row and os.environ.get("VIDEO_LIBRARY_STRICT") and row.get("match_level", 0) < 4:          # only the same kind of object: the category is the name or has its head noun
        return None
    mesh = shapes.fitted(row, box_size) if row else None
    if mesh is None:
        return None
    v, f, g, rgb = mesh
    parts = []
    for k in range(len(rgb)):
        faces = f[g == k]
        if len(faces) < 4:
            continue
        used, local = np.unique(faces, return_inverse=True)
        parts.append((v[used], local.reshape(-1, 3), tuple(float(x) for x in rgb[k])))
    return dict(parts=parts, source=f"library: {row['category']}") if parts else None
