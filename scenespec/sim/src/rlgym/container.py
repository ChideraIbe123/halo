"""General container model (base architecture, mechanism 2): the destination container's size is bounded by the
demonstration instead of being a fixed 14 x 14 x 6 cm box.

What the demo says about a container the object was placed INSIDE (all from the robot's own TCP path, numpy only):
  wall height    the carried object crossed the rim, so the rim is no higher than the object's bottom at the frames
                 where the object was over the WALL (not inside the container, where it is lowered below the rim):
                 wall_max = min over those frames of (tcp_z - grasp_height_above_table) - table_top
  footprint      the object fits inside and was released at `release_xy` inside it, so the inner half-width is at
                 least the object's half extent plus a clearance; the category gives the shape (round for bowl / pot /
                 cup / mug / jar, square for box / bin / basket / bag / container)
  floor          the container rests on the table; its floor is one wall thickness up
These are BOUNDS, not values. `hypotheses()` turns them into container variants with priors (wall height at the
bound, at 2/3 and at 1/3 of it; footprint at the minimum and at 1.5x), and the demo replay keeps the ones under
which the demonstration still succeeds (rlgym.hypotheses / rlgym.posterior). The scene keys are
`dest_half`, `dest_height`, `dest_round`; a scene without them keeps the legacy box (0.07, 0.06, square).
"""
import math

ROUND = {"bowl", "pot", "cup", "mug", "jar", "pan", "bucket"}
SQUARE = {"box", "bin", "basket", "bag", "container", "tray", "crate", "drawer"}
LEGACY = dict(dest_half=0.07, dest_height=0.06, dest_round=False)
WALL = 0.006
CLEARANCE = 0.01   # the object does not graze the walls at release


FOOTPRINT_FACTORS = (1.0, 1.5)   # footprint hypotheses: the minimum that holds the object, and 1.5x


def bounds_from_demo(tcp, grasp_frame, release_frame, table_top, release_xy, object_half_extent, dest_noun):
    """tcp: (T, 3) end-effector path; the object hangs at a constant height below / at the TCP while carried, so
    object_bottom(t) = tcp_z(t) - (tcp_z(grasp) - table_top).

    The rim constraint holds only WHERE THE OBJECT IS OVER THE WALL: a container of inner half-width R has its wall
    under the object while the object's centre is between R - e and R + e + wall from the container centre (e = the
    object's half extent). Frames nearer the centre than R - e are inside the container, where the object is
    legitimately BELOW the rim (it was lowered in). Using every frame near the release point -- as this did until
    2026-11-10 -- made the bound the object's resting height, i.e. a ~1 cm tray for every real placement. The path is
    interpolated between frames so a 5 Hz log still samples the crossing; if the carry never crosses the wall ring
    (the grasp was already over the container), the highest point of the carry is the only bound the demo gives."""
    import numpy as np
    tcp = np.asarray(tcp, float)
    grasp_height = float(tcp[grasp_frame, 2] - table_top)
    seg = tcp[grasp_frame: release_frame + 1]
    if len(seg) > 1:  # 10 samples per frame interval
        u = np.linspace(0, len(seg) - 1, (len(seg) - 1) * 10 + 1)
        seg = np.stack([np.interp(u, np.arange(len(seg)), seg[:, k]) for k in range(3)], axis=1)
    dist = np.linalg.norm(seg[:, :2] - np.asarray(release_xy, float), axis=1)
    bottom = seg[:, 2] - grasp_height - table_top  # height of the object's bottom above the table
    e = float(object_half_extent)
    half_min = float(e + CLEARANCE)
    by_footprint, frames_over = {}, 0
    for ff in FOOTPRINT_FACTORS:
        R = half_min * ff
        ring = (dist > R - e) & (dist < R + e + WALL)
        frames_over = max(frames_over, int(ring.sum()))
        h = float(bottom[ring].min()) if ring.any() else float(bottom.max())
        by_footprint[f"{ff:g}"] = round(max(WALL + 0.005, h), 4)
    noun = (dest_noun or "").split()[-1] if dest_noun else ""
    return dict(wall_height_max=by_footprint["1"], wall_height_max_by_footprint=by_footprint, footprint_half_min=round(half_min, 4),
                object_half_extent=round(e, 4), shape=("round" if noun in ROUND else "square" if noun in SQUARE else "unknown"),
                frames_over=frames_over)


def hypotheses(bounds):
    """Container variants within the bounds: (name, prior weight, scene overrides). The bound itself is the most
    probable wall height (the demo lifted the object only as far as it had to); shorter walls are plausible too. Each
    footprint has its own wall bound (a wider container's wall is crossed at a different point of the path); bounds
    written before 2026-11-10 carry one value for both."""
    hs = []
    shape_opts = [("round", True)] if bounds["shape"] == "round" else [("square", False)] if bounds["shape"] == "square" else [("square", False), ("round", True)]
    per = bounds.get("wall_height_max_by_footprint") or {}
    for sname, is_round in shape_opts:
        for hf, hw in ((1.0, 0.5), (0.67, 0.3), (0.33, 0.2)):
            for ff, fw in zip(FOOTPRINT_FACTORS, (0.6, 0.4)):
                h = max(WALL + 0.005, per.get(f"{ff:g}", bounds["wall_height_max"]) * hf)
                half = bounds["footprint_half_min"] * ff
                hs.append((f"container {sname} h{hf:g} f{ff:g}", hw * fw / len(shape_opts),
                           dict(dest_half=round(half, 4), dest_height=round(h, 4), dest_round=is_round)))
    z = sum(w for _, w, _ in hs)
    return [(n, w / z, o) for n, w, o in hs]


def params(scene):
    """Container parameters of a scene dict (legacy box when absent)."""
    return dict(dest_half=float(scene.get("dest_half") or LEGACY["dest_half"]), dest_height=float(scene.get("dest_height") or LEGACY["dest_height"]),
                dest_round=bool(scene.get("dest_round", LEGACY["dest_round"])))


def geoms(p, wall=WALL, n_sides=12):
    """Primitive geoms (type, size, pos) for a container with parameters `p`: floor + walls (square: 4 boxes; round:
    n thin boxes around the circle). Positions relative to the container body at the table top."""
    half, height = p["dest_half"], p["dest_height"]
    out = [("box", [half, half, wall], [0, 0, wall])] if not p["dest_round"] else [("cylinder", [half, wall], [0, 0, wall])]
    if not p["dest_round"]:
        for dx, dy, sx, sy in ((half, 0, wall, half), (-half, 0, wall, half), (0, half, half, wall), (0, -half, half, wall)):
            out.append(("box", [sx, sy, height / 2], [dx, dy, height / 2]))
    else:
        seg = half * math.tan(math.pi / n_sides) + wall
        for i in range(n_sides):
            a = 2 * math.pi * i / n_sides
            out.append(("box", [wall, seg, height / 2], [half * math.cos(a), half * math.sin(a), height / 2], a))
    return out
