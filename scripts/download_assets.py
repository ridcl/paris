"""Download the MuJoCo assets this project needs into `assets/` (which is gitignored).

    uv run python scripts/download_assets.py            # fetch what is missing
    uv run python scripts/download_assets.py --force    # re-fetch everything

Currently one asset set: the SO-101 MJCF + meshes from TheRobotStudio/SO-ARM100. The
files land in `assets/so101/`, which `paris.sim` loads.
"""

from __future__ import annotations

import argparse
import json
import os
import urllib.error
import urllib.request

REPO = "TheRobotStudio/SO-ARM100"
REF = "main"  # no tags upstream; pin a commit sha here if you need reproducibility
SO101_DIR = "Simulation/SO101"
SO101_FILES = (
    "README.md",
    "joints_properties.xml",
    "scene.xml",
    "so101_new_calib.xml",
    "so101_old_calib.xml",
    "so101_new_calib.urdf",
    "so101_old_calib.urdf",
)
DEST = "assets/so101"


def _get(url: str) -> bytes:
    with urllib.request.urlopen(url) as response:
        return response.read()


def _raw(path: str) -> str:
    return f"https://raw.githubusercontent.com/{REPO}/{REF}/{path}"


def _list_dir(path: str) -> list[str]:
    """Names of the files in a GitHub directory (so mesh lists are not hardcoded)."""
    url = f"https://api.github.com/repos/{REPO}/contents/{path}?ref={REF}"
    return [entry["name"] for entry in json.loads(_get(url)) if entry["type"] == "file"]


def fetch(path: str, dest: str, force: bool) -> tuple[bool, int]:
    """Download `path` from the repo to `dest`. Returns (downloaded, bytes)."""
    if os.path.exists(dest) and not force:
        return False, os.path.getsize(dest)
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    try:
        blob = _get(_raw(path))
    except urllib.error.HTTPError as error:
        raise SystemExit(f"failed to download {path}: {error}") from error
    with open(dest, "wb") as handle:
        handle.write(blob)
    return True, len(blob)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--force", action="store_true", help="re-download existing files"
    )
    args = parser.parse_args()

    meshes = [
        name for name in _list_dir(f"{SO101_DIR}/assets") if name.endswith(".stl")
    ]
    wanted = [(f"{SO101_DIR}/{name}", f"{DEST}/{name}") for name in SO101_FILES]
    wanted += [
        (f"{SO101_DIR}/assets/{name}", f"{DEST}/assets/{name}") for name in meshes
    ]

    fetched = total = 0
    for path, dest in wanted:
        downloaded, size = fetch(path, dest, args.force)
        fetched += downloaded
        total += size
        print(
            f"  {'fetched ' if downloaded else 'have    '} {dest}  ({size / 1024:.0f} KiB)"
        )

    print(
        f"\n{len(wanted)} files in {DEST} ({total / 1e6:.1f} MB), {fetched} downloaded"
        f" from {REPO}@{REF}"
    )


if __name__ == "__main__":
    main()
