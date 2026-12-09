"""Put the demo page in a static Hugging Face Space (free). The page calls the Modal endpoint directly; there is no
token anywhere (the endpoint's daily and total caps bound the cost). Refuses to continue unless the Space is private
(it goes public on submission day).

    HF_TOKEN=... python -m scenespec.demo.publish_space --space <user>/<name> --endpoint <URL> --story <folder of stored_v2 renders>
"""
import argparse
import json
import os
import shutil
import tempfile
from pathlib import Path

from huggingface_hub import HfApi

from scenespec.demo.pipeline import rejudge

HERE = Path(__file__).parent
REPO = HERE.parents[1]
README = "---\ntitle: Task sentence to checked robot scene\nemoji: 📦\ncolorFrom: blue\ncolorTo: gray\nsdk: static\npinned: false\n---\n\nTask sentence to checked robot scene.\n"
LABELS = {"the opening example of video v11": "fork into the red bowl", "fit failure, video v11": "base: object doesn't fit", "already in the goal, video v11": "base: object already in the goal",
          "broken output, video v11": "base: not a valid output", "both pass: the first 2 such dev tasks in task id order": "both pass"}


def build(story, folder, endpoint):
    """The Space's files in `folder` from the stored_v2 renders in `story` (rows.json, story.json and the pictures)."""
    rows, drawn = json.loads((story / "rows.json").read_text()), json.loads((story / "story.json").read_text())
    static = folder
    for name in ("examples", "gallery", "pairs"):
        (static / name).mkdir(parents=True)
    (static / "index.html").write_text((HERE / "space" / "index.html").read_text().replace("__ENDPOINT__", endpoint.rstrip("/")))
    (folder / "README.md").write_text(README)

    def media(side, into):
        out = rejudge(side)
        for field in ("picture", "clip"):
            if side.get(field):
                shutil.copy(story / side[field], static / into / side[field])
                out[f"{field}_url"] = f"{into}/{side[field]}"
                out.pop(field)
        return out

    index, gallery, pairs = [], [], []
    for r in rows:
        got = drawn[r["id"]]
        if r["kind"] == "example":
            assert "after" in got and "before" in got, r["id"]
            answer = dict(sentence=r["task"]["text"], label=LABELS[r["why"]], why=r["why"], task_id=r["task"]["id"], live=False, base_source=r["base_source"], entry_source=r["entry_source"],
                          before=media(got["before"], "examples"), after=media(got["after"], "examples"))
            (static / "examples" / f'{r["id"]}.json').write_text(json.dumps(answer))
            index.append(dict(sentence=answer["sentence"], label=answer["label"], file=f'examples/{r["id"]}.json'))
        elif r["kind"] == "gallery":
            shutil.copy(story / got["after"]["picture"], static / "gallery" / got["after"]["picture"])
            gallery.append(dict(task=r["task"]["text"], picture=f'gallery/{got["after"]["picture"]}', shape=got["after"].get("shape_source")))
        else:
            real = Path(r["real"]).name
            shutil.copy(REPO / "scenespec" / "video" / r["real"], static / "pairs" / real)
            shutil.copy(story / got["after"]["picture"], static / "pairs" / got["after"]["picture"])
            pairs.append(dict(sentence=r["sentence"], real=f"pairs/{real}", sim=f'pairs/{got["after"]["picture"]}'))
    (static / "examples" / "index.json").write_text(json.dumps(index))
    (static / "gallery" / "index.json").write_text(json.dumps(gallery))
    (static / "pairs.json").write_text(json.dumps(pairs))
    return dict(examples=len(index), gallery=len(gallery), pairs=len(pairs))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--space", required=True)
    ap.add_argument("--endpoint", required=True)
    ap.add_argument("--story", required=True)
    ap.add_argument("--dry_run", default="", help="write the Space's files to this folder and stop")
    args = ap.parse_args()
    folder = Path(args.dry_run or tempfile.mkdtemp(prefix="space_"))
    counts = build(Path(args.story), folder, args.endpoint)
    if args.dry_run:
        print(json.dumps(dict(folder=str(folder), **counts)))
        return
    api = HfApi(token=os.environ["HF_TOKEN"])
    api.create_repo(args.space, repo_type="space", space_sdk="static", private=True, exist_ok=True)
    assert api.space_info(args.space).private, "the Space is not private"
    for name in ("DEMO_TOKEN", "DEMO_ENDPOINT"):          # secrets of the Docker attempt: nothing secret remains
        try:
            api.delete_space_secret(args.space, name)
        except Exception:      # noqa: BLE001 - not there
            pass
    api.upload_folder(repo_id=args.space, repo_type="space", folder_path=str(folder), commit_message="Demo v2", delete_patterns=["*"])
    info = api.space_info(args.space)
    print(json.dumps(dict(space=f"https://huggingface.co/spaces/{args.space}", private=info.private, sdk=info.sdk, **counts)))


if __name__ == "__main__":
    main()
