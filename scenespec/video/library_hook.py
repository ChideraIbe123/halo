"""The object library for the video (looks only): VIDEO_LIBRARY=scenespec.video.library_hook:shape.

Returns the library shape for an object name, fitted to its box, as one part per colour group, or None so the video
falls back to the earlier meshes and then the box. Shapes come from the Modal volume (library/meshes, NVIDIA
USDCraft-10K, Apache 2.0); nothing from the set is kept on a machine without that folder.
"""
import os

import numpy as np

from scenespec.library import shapes


pinned = {}          # phrase -> library row, or None for the plain box: one variant for an object across both sides of a shot


def natural_row(name, box_size):
    """The library row for a phrase whose shape fits this box in its resting pose (no turn onto a side or an end), within
    the stretch limit; None when there is none (the plain box is drawn)."""
    row = shapes.lookup(name, box_size, upright_only=True)
    if not row or (os.environ.get("VIDEO_LIBRARY_STRICT") and row.get("match_level", 0) < 4):
        return None
    return row


def pin(name, entry_box, other_boxes):
    """Fix one variant for a phrase from the entry's box; the plain box on every side when any side cannot show it in
    its resting pose. Returns the row or None."""
    row = natural_row(name, entry_box)
    if row is not None and not all(fits_naturally(row, b) for b in other_boxes):
        row = None
    pinned[name] = row
    return row


def fits_naturally(row, box_size):
    return shapes.stretch(row["size_m"], box_size, upright_only=True)[0] <= shapes.MAX_STRETCH


def shape(name, box_size):
    natural = bool(os.environ.get("VIDEO_NATURAL"))
    if name in pinned:
        row = pinned[name]
        if row is not None and not fits_naturally(row, box_size):
            row = None
    elif natural:
        row = natural_row(name, box_size)
    else:
        row = shapes.lookup(name, box_size)
    if row and os.environ.get("VIDEO_LIBRARY_STRICT") and row.get("match_level", 0) < 4:          # only the same kind of object: the category is the name or has its head noun
        return None
    mesh = shapes.fitted(row, box_size, upright_only=natural or name in pinned) if row else None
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
