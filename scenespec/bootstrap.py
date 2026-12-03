"""Make stage 3 runnable where nothing may be installed: fetch pinned MuJoCo wheels and the Menagerie robot
models into a temporary folder and put the wheels on sys.path. Standard library only.

Nothing is installed into the interpreter and no dependency file changes. Every file is pinned by SHA-256 in
scenespec/sim/bootstrap_manifest.json, so it does not matter which source served it.
"""
import hashlib
import importlib
import json
import os
import sys
import time
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

MANIFEST = Path(__file__).parent / "sim" / "bootstrap_manifest.json"
# Base URLs tried before the original sources, each holding wheels/<file> and mujoco_menagerie/<path>. The mirror is
# a HuggingFace dataset repo: private while we work (it then needs HF_TOKEN), public by the final submission.
MIRRORS = ("https://huggingface.co/datasets/Chidera123/sim-bootstrap-files/resolve/main/bootstrap",)
DOWNLOAD_TIMEOUT_S = 60


def _fetch_verified(urls, sha256):
    """The bytes of the first URL that answers with the pinned digest. Raises RuntimeError naming every failure."""
    failures = []
    for url in urls:
        try:
            token = os.environ.get("HF_TOKEN") if url.startswith("https://huggingface.co/") else None
            request = urllib.request.Request(url, headers={"Authorization": f"Bearer {token}"} if token else {})
            with urllib.request.urlopen(request, timeout=DOWNLOAD_TIMEOUT_S) as response:
                data = response.read()
        except OSError as error:
            failures.append(f"{url}: {error}")
            continue
        if hashlib.sha256(data).hexdigest() == sha256:
            return data
        failures.append(f"{url}: digest mismatch")
    raise RuntimeError("; ".join(failures))


def _is_importable(name):
    try:
        importlib.import_module(name)
    except ImportError:
        return False
    return True


def bootstrap_mujoco(folder, mirror_only=False):
    """Put MuJoCo and its missing dependencies on sys.path from `folder`. Returns what was fetched and how long it took.
    Raises on an unsupported Python, a download or digest failure, or a failed import. `mirror_only` skips the
    original sources, to test the mirror."""
    start = time.time()
    manifest = json.loads(MANIFEST.read_text())
    tag = f"cp{sys.version_info.major}{sys.version_info.minor}"
    if tag != manifest["python"] or not sys.platform.startswith("linux"):
        raise RuntimeError(f"the pinned wheels are for {manifest['python']} on Linux x86_64, this is {tag} on {sys.platform}")
    site = Path(folder) / "wheels"
    site.mkdir(parents=True, exist_ok=True)
    fetched = []
    for wheel in manifest["wheels"]:
        if _is_importable(wheel["import_name"]):
            continue
        data = _fetch_verified([f"{base}/wheels/{wheel['file']}" for base in MIRRORS] + ([] if mirror_only else [wheel["url"]]), wheel["sha256"])
        archive = Path(folder) / wheel["file"]
        archive.write_bytes(data)
        with zipfile.ZipFile(archive) as z:
            z.extractall(site)
        if str(site) not in sys.path:
            sys.path.insert(0, str(site))
        importlib.invalidate_caches()
        fetched.append(wheel["file"])
    mujoco = importlib.import_module("mujoco")
    return dict(mujoco=mujoco.__version__, fetched=fetched, seconds=round(time.time() - start, 1))


def bootstrap_menagerie(folder, mirror_only=False):
    """Download the Menagerie files the scene builder loads, at the pinned commit. Returns the root path and timing."""
    start = time.time()
    menagerie = json.loads(MANIFEST.read_text())["menagerie"]
    origin = f"https://raw.githubusercontent.com/{menagerie['repo']}/{menagerie['commit']}"
    root = Path(folder) / "mujoco_menagerie"

    def get(file):
        target = root / file["path"]
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(_fetch_verified([f"{base}/mujoco_menagerie/{file['path']}" for base in MIRRORS] + ([] if mirror_only else [f"{origin}/{file['path']}"]), file["sha256"]))
        return file["bytes"]

    with ThreadPoolExecutor(8) as pool:
        total = sum(pool.map(get, menagerie["files"]))
    return dict(root=str(root), files=len(menagerie["files"]), bytes=total, commit=menagerie["commit"], seconds=round(time.time() - start, 1))
