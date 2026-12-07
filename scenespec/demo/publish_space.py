"""Put the demo page in a PRIVATE static Hugging Face Space (free hardware). The page holds no token: the visitor
types the access token, which stays in the browser. Refuses to continue if the Space is not private.

    HF_TOKEN=... python -m scenespec.demo.publish_space --space <user>/<name> --endpoint <URL> --pictures <folder with pictures/ and pictures.json> --pairs <folder with pairs.json and pairs/>
"""
import argparse
import json
import os
import shutil
import tempfile
from pathlib import Path

from huggingface_hub import HfApi

PAGE = Path(__file__).parent / "space" / "index.html"
GALLERY = 36
README = "---\ntitle: Demo\nemoji: 📦\ncolorFrom: blue\ncolorTo: gray\nsdk: static\npinned: false\n---\n\nPrivate demo page.\n"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--space", required=True)
    ap.add_argument("--endpoint", default="")
    ap.add_argument("--pictures", required=True)
    ap.add_argument("--pairs", default="")
    args = ap.parse_args()
    api = HfApi(token=os.environ["HF_TOKEN"])
    api.create_repo(args.space, repo_type="space", space_sdk="static", private=True, exist_ok=True)
    assert api.space_info(args.space).private, "the Space is not private"
    folder = Path(tempfile.mkdtemp(prefix="space_"))
    (folder / "index.html").write_text(PAGE.read_text().replace("__ENDPOINT__", args.endpoint))
    (folder / "README.md").write_text(README)
    (folder / "gallery").mkdir()
    scenes = json.loads((Path(args.pictures) / "pictures.json").read_text())["scenes"]
    chosen = [s for s in scenes if s["mesh"]][: GALLERY // 2] + [s for s in scenes if not s["mesh"]][: GALLERY // 2]
    for s in chosen:
        shutil.copy(Path(args.pictures) / s["picture"], folder / "gallery" / Path(s["picture"]).name)
    (folder / "gallery" / "index.json").write_text(json.dumps([dict(task=s["task"], picture="gallery/" + Path(s["picture"]).name) for s in chosen]))
    if args.pairs:
        shutil.copytree(Path(args.pairs) / "pairs", folder / "pairs")
        shutil.copy(Path(args.pairs) / "pairs.json", folder / "pairs.json")
    else:
        (folder / "pairs.json").write_text("[]")
    api.upload_folder(repo_id=args.space, repo_type="space", folder_path=str(folder), commit_message="Demo page")
    info = api.space_info(args.space)
    print(json.dumps(dict(space=f"https://huggingface.co/spaces/{args.space}", private=info.private, sdk=info.sdk, files=len(list(folder.rglob("*"))))))


if __name__ == "__main__":
    main()
