"""USD to a drawable mesh, for pictures only. Runs on Modal (needs usd-core); nothing here is used on the Mac.

One object becomes one compressed .npz: vertices (metres, Z up, rest pose), triangles, a colour group per triangle
and up to MAX_GROUPS colours. A jointed object is one fixed shape in its rest pose. Collision shapes are left out.
"""
import numpy as np

FACE_BUDGET = 30000          # triangles kept per object; only heavier meshes are reduced
MAX_GROUPS = 6               # colour groups kept per object; smaller ones join the group nearest in colour
MIN_GROUP_SHARE = 0.01       # a colour group under this share of the surface joins another group
DEFAULT_RGB = (0.62, 0.62, 0.64)


def _colour(prim, subset=None):
    """Diffuse colour of the bound material (a constant value), else the mesh's displayColor, else None."""
    from pxr import UsdGeom, UsdShade      # noqa: PLC0415

    material = UsdShade.MaterialBindingAPI(subset or prim).ComputeBoundMaterial()[0]
    if material:
        shader = material.ComputeSurfaceSource()
        shader = shader[0] if isinstance(shader, tuple) else shader
        if shader:
            for name in ("diffuseColor", "diffuse_color_constant", "base_color", "diffuse_tint"):
                value = shader.GetInput(name)
                if value and value.Get() is not None and not value.HasConnectedSource():
                    return tuple(float(v) for v in value.Get())[:3]
    primvar = UsdGeom.PrimvarsAPI(prim).GetPrimvar("displayColor")
    if primvar and primvar.Get() is not None and len(primvar.Get()) >= 1:
        return tuple(float(v) for v in np.asarray(primvar.Get()).reshape(-1, 3).mean(0))
    return None


def read_usd(path):
    """(vertices, faces, face colours, stats) of the visual meshes of a USD stage in world coordinates at the rest pose."""
    from pxr import Usd, UsdGeom, UsdPhysics      # noqa: PLC0415

    stage = Usd.Stage.Open(str(path))
    scale = float(UsdGeom.GetStageMetersPerUnit(stage) or 1.0)
    up = UsdGeom.GetStageUpAxis(stage)
    cache = UsdGeom.XformCache(Usd.TimeCode.Default())
    vertices, faces, colours, offset, stats = [], [], [], 0, dict(meshes=0, skipped_collision=0, skipped_hidden=0, no_colour=0)
    for prim in Usd.PrimRange(stage.GetPseudoRoot(), Usd.TraverseInstanceProxies()):
        if not prim.IsA(UsdGeom.Mesh):
            continue
        image = UsdGeom.Imageable(prim)
        path_text = str(prim.GetPath()).lower()
        if image.ComputePurpose() in ("guide", "proxy") or "collision" in path_text or "collider" in path_text:
            stats["skipped_collision"] += 1
            continue
        if image.ComputeVisibility() == "invisible":
            stats["skipped_hidden"] += 1
            continue
        mesh = UsdGeom.Mesh(prim)
        points, counts, index = mesh.GetPointsAttr().Get(), mesh.GetFaceVertexCountsAttr().Get(), mesh.GetFaceVertexIndicesAttr().Get()
        if points is None or counts is None or index is None or len(points) < 3:
            continue
        if prim.HasAPI(UsdPhysics.CollisionAPI) and not UsdGeom.PrimvarsAPI(prim).GetPrimvar("displayColor") and not _colour(prim):
            stats["skipped_collision"] += 1          # a bare collider: no look of its own
            continue
        matrix = np.array(cache.GetLocalToWorldTransform(prim))
        world = (np.c_[np.asarray(points, float), np.ones(len(points))] @ matrix)[:, :3] * scale
        counts, index = np.asarray(counts), np.asarray(index)
        base = _colour(prim)
        per_face = [base] * len(counts)
        for subset in UsdGeom.Subset.GetAllGeomSubsets(mesh):
            rgb = _colour(prim, subset.GetPrim())
            if rgb is not None:
                for i in subset.GetIndicesAttr().Get() or []:
                    per_face[int(i)] = rgb
        start = 0
        for count, rgb in zip(counts, per_face):
            for k in range(1, count - 1):          # fan triangulation
                faces.append((offset + index[start], offset + index[start + k], offset + index[start + k + 1]))
                colours.append(rgb if rgb is not None else DEFAULT_RGB)
            stats["no_colour"] += rgb is None
            start += count
        vertices.append(world)
        offset += len(world)
        stats["meshes"] += 1
    if not faces:
        raise ValueError("no visual mesh found")
    vertices = np.concatenate(vertices)
    if up == "Y":          # to Z up
        vertices = vertices[:, [0, 2, 1]] * np.array([1.0, -1.0, 1.0])
    return vertices, np.asarray(faces, np.int64), np.asarray(colours, float), stats


def group_colours(colours, areas):
    """(group index per face, group colours): faces of one rounded colour share a group; small groups join the nearest."""
    keys = np.round(colours * 20).astype(int)
    unique, inverse = np.unique(keys, axis=0, return_inverse=True)
    inverse = inverse.reshape(-1)
    share = np.array([areas[inverse == g].sum() for g in range(len(unique))]) / max(areas.sum(), 1e-12)
    rgb = np.array([np.average(colours[inverse == g], axis=0, weights=np.maximum(areas[inverse == g], 1e-12)) for g in range(len(unique))])
    keep = [g for g in np.argsort(-share) if share[g] >= MIN_GROUP_SHARE][:MAX_GROUPS] or [int(np.argmax(share))]
    remap = {g: (keep.index(g) if g in keep else int(np.argmin([np.linalg.norm(rgb[g] - rgb[k]) for k in keep]))) for g in range(len(unique))}
    return np.array([remap[g] for g in inverse], np.uint8), rgb[keep]


def reduce(vertices, faces, groups):
    """The mesh under FACE_BUDGET triangles: each colour group is reduced on its own, so colours keep their borders."""
    import fast_simplification      # noqa: PLC0415

    out_v, out_f, out_g, offset = [], [], [], 0
    ratio = min(1.0, FACE_BUDGET / len(faces))
    for g in np.unique(groups):
        f = faces[groups == g]
        used, local = np.unique(f, return_inverse=True)
        v, f = vertices[used], local.reshape(-1, 3)
        if ratio < 1.0 and len(f) > 2000:          # small groups (thin parts, studs, wires) are left as they are
            try:
                v, f = fast_simplification.simplify(v.astype(np.float32), f.astype(np.int64), target_reduction=float(1.0 - ratio), agg=3)
            except Exception:      # noqa: BLE001 - a group that will not reduce is kept as it is
                pass
        out_v.append(np.asarray(v, np.float32))
        out_f.append(np.asarray(f, np.int64) + offset)
        out_g.append(np.full(len(f), g, np.uint8))
        offset += len(v)
    return np.concatenate(out_v), np.concatenate(out_f).astype(np.int32), np.concatenate(out_g)


def convert(usd_path, out_path):
    """Write the .npz of one object; returns its stats."""
    vertices, faces, colours, stats = read_usd(usd_path)
    a, b, c = vertices[faces[:, 0]], vertices[faces[:, 1]], vertices[faces[:, 2]]
    areas = 0.5 * np.linalg.norm(np.cross(b - a, c - a), axis=1)
    keep = areas > 1e-12
    faces, colours, areas = faces[keep], colours[keep], areas[keep]
    groups, rgb = group_colours(np.clip(colours, 0, 1), areas)
    before = len(faces)
    vertices, faces, groups = reduce(vertices, faces, groups)
    low, high = vertices.min(0), vertices.max(0)
    np.savez_compressed(out_path, v=vertices.astype(np.float32), f=faces.astype(np.int32), g=groups, rgb=rgb.astype(np.float32))
    return dict(stats, faces_before=int(before), faces=int(len(faces)), vertices=int(len(vertices)), groups=int(len(rgb)), extents_m=[round(float(x), 4) for x in high - low], colours=[[round(float(x), 3) for x in c] for c in rgb])
