"""Pictures for the scenes-at-scale dataset: 200 verified scenes, with a real shape where the mesh table has one
(cosmetic: the physics and every check use the box), and one montage. Runs on the Mac; no score is touched.

    SCENESPEC_MENAGERIE=<menagerie> python -m scenespec.analysis.scale_pictures --scenes <folder>/scenes.jsonl --tasks <tasks.jsonl> --out <folder>
"""
import argparse
import hashlib
import json
import os
from pathlib import Path

from PIL import Image

from scenespec.analysis import look, meshes
from scenespec.spec import parse_spec

PICTURES, PER_MESH_NAME, MONTAGE = 200, 4, (6, 4)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scenes", required=True)
    ap.add_argument("--tasks", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--menagerie", default=os.environ.get("SCENESPEC_MENAGERIE"))
    args = ap.parse_args()
    tasks = {t["id"]: t for t in (json.loads(line) for line in Path(args.tasks).read_text().splitlines() if line.strip())}
    rows = [r for r in (json.loads(line) for line in Path(args.scenes).read_text().splitlines()) if r["verified"]]
    rows.sort(key=lambda r: hashlib.sha256(f"scale_pictures_v0:{r['id']}".encode()).hexdigest())
    with_mesh, chosen, per_name, names = set(meshes.table()["names"]), [], {}, set()
    for r in rows:          # first: up to PER_MESH_NAME scenes of every name that has a mesh
        if r["object_name"] in with_mesh and per_name.get(r["object_name"], 0) < PER_MESH_NAME:
            per_name[r["object_name"]] = per_name.get(r["object_name"], 0) + 1
            chosen.append(r)
    for r in rows:          # then: one scene per other object name, new objects first
        if len(chosen) < PICTURES and r["object_name"] not in with_mesh and r["object_name"] not in names and not r["name_in_training_list"]:
            names.add(r["object_name"])
            chosen.append(r)
    out, report = Path(args.out), []
    (out / "pictures").mkdir(parents=True, exist_ok=True)
    for r in chosen[:PICTURES]:
        scene = look.Scene(parse_spec(r["spec"]), tasks[r["id"]], Path(args.menagerie), mesh="looks")
        Image.fromarray(scene.still()).save(out / "pictures" / f"{r['id']}.jpg", quality=88)
        report.append(dict(id=r["id"], task=r["task"], object_name=r["object_name"], mesh=scene.has_mesh, picture=f"pictures/{r['id']}.jpg"))
        scene.close()
    cols, lines = MONTAGE
    cell = (look.WIDTH // 2, look.HEIGHT // 2)
    page = Image.new("RGB", (cols * cell[0], lines * cell[1]), (250, 250, 248))
    pick = [r for r in report if r["mesh"]][: cols * lines // 2] + [r for r in report if not r["mesh"]][: cols * lines // 2]
    for k, r in enumerate(pick[: cols * lines]):
        page.paste(Image.open(out / r["picture"]).resize(cell, Image.LANCZOS), ((k % cols) * cell[0], (k // cols) * cell[1]))
    page.save(out / "montage.jpg", quality=90)
    (out / "pictures.json").write_text(json.dumps(dict(note="Cosmetic pictures of verified scenes. A real shape is drawn where the mesh table has one; the physics and every check use the box.",
                                                        pictures=len(report), with_mesh=sum(r["mesh"] for r in report), mesh_sources="scenespec/data/mesh_table_v1.json (YCB, Google Scanned Objects, Objaverse; licences and authors per mesh)", scenes=report), indent=1) + "\n")
    print(json.dumps(dict(pictures=len(report), with_mesh=sum(r["mesh"] for r in report), montage=str(out / "montage.jpg"))))


if __name__ == "__main__":
    main()
