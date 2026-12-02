"""Make stage 3 runnable where nothing may be installed: fetch pinned MuJoCo wheels and the Menagerie robot
models into a temporary folder and put the wheels on sys.path. Standard library only.

Nothing is installed into the interpreter and no dependency file changes. A wheel is unpacked only after its
SHA-256 matches the digest PyPI publishes for that file.
"""
import hashlib
import importlib
import json
import sys
import sysconfig
import time
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

# (import name, PyPI project, version). Only what is missing from the interpreter is fetched.
WHEELS = (("absl", "absl-py", "2.5.1"), ("etils", "etils", "1.15.0"), ("glfw", "glfw", "2.11.0"), ("OpenGL", "PyOpenGL", "3.1.10"),
          ("websockets", "websockets", "17.4"), ("mujoco", "mujoco", "3.17.0"))
MENAGERIE_COMMIT = "370c43965323c0944b433b202aac5058b5f907a9"
MENAGERIE_URL = f"https://raw.githubusercontent.com/google-deepmind/mujoco_menagerie/{MENAGERIE_COMMIT}/"
MENAGERIE_FILES = Path(__file__).parent / "sim" / "menagerie_files.txt"


def _fetch(url):
    with urllib.request.urlopen(url, timeout=120) as response:
        return response.read()


def _is_importable(name):
    try:
        importlib.import_module(name)
    except ImportError:
        return False
    return True


def _pick_wheel(files):
    """The wheel of a release this interpreter can load: a pure one, or the Linux x86_64 build for this Python."""
    tag = f"cp{sys.version_info.major}{sys.version_info.minor}"
    for wanted in (lambda n: n.endswith("-none-any.whl"), lambda n: f"-{tag}-{tag}-" in n and "manylinux" in n and "x86_64" in n,
                   lambda n: "-abi3-" in n and "manylinux" in n and "x86_64" in n, lambda n: "manylinux" in n and "x86_64" in n and "-py" in n):
        for file in files:
            if file["packagetype"] == "bdist_wheel" and wanted(file["filename"]):
                return file
    raise RuntimeError(f"no wheel for {tag} on {sysconfig.get_platform()} among {[f['filename'] for f in files]}")


def bootstrap_mujoco(folder):
    """Put MuJoCo and its missing dependencies on sys.path from `folder`. Returns what was fetched and how long it took.
    Raises on a download, digest or import failure."""
    start = time.time()
    site = Path(folder) / "wheels"
    site.mkdir(parents=True, exist_ok=True)
    fetched = []
    for name, project, version in WHEELS:
        if _is_importable(name):
            continue
        release = json.loads(_fetch(f"https://pypi.org/pypi/{project}/{version}/json"))
        wheel = _pick_wheel(release["urls"])
        data = _fetch(wheel["url"])
        if hashlib.sha256(data).hexdigest() != wheel["digests"]["sha256"]:
            raise RuntimeError(f"digest mismatch for {wheel['filename']}")
        archive = Path(folder) / wheel["filename"]
        archive.write_bytes(data)
        with zipfile.ZipFile(archive) as z:
            z.extractall(site)
        if str(site) not in sys.path:
            sys.path.insert(0, str(site))
        importlib.invalidate_caches()
        fetched.append(dict(file=wheel["filename"], bytes=len(data), sha256=wheel["digests"]["sha256"]))
    mujoco = importlib.import_module("mujoco")
    return dict(mujoco=mujoco.__version__, fetched=fetched, seconds=round(time.time() - start, 1))


def bootstrap_menagerie(folder):
    """Download the Menagerie files the scene builder loads, at the pinned commit. Returns the root path and timing."""
    start = time.time()
    root = Path(folder) / "mujoco_menagerie"
    names = MENAGERIE_FILES.read_text().split()

    def get(name):
        target = root / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(_fetch(MENAGERIE_URL + name))
        return target.stat().st_size

    with ThreadPoolExecutor(8) as pool:
        sizes = list(pool.map(get, names))
    return dict(root=str(root), files=len(names), bytes=sum(sizes), commit=MENAGERIE_COMMIT, seconds=round(time.time() - start, 1))
