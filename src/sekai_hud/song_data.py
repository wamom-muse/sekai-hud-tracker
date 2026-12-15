"""Download song/jacket data and build the local hash database.

Jacket artwork and master data are NOT bundled with this tool.  Each
user downloads them once (settings page button, or
``python -m sekai_hud.song_data``), the jackets are hashed in memory
and only ``data/songs.json`` (titles, levels, perceptual hashes) is
kept on disk.  Re-run after game updates to pick up new songs.

Sources (community mirrors of the JP master data / assets):
- https://sekai-world.github.io/sekai-master-db-diff/musics.json
- https://sekai-world.github.io/sekai-master-db-diff/musicDifficulties.json
- https://storage.sekai.best/sekai-jp-assets/music/jacket/<bundle>/<bundle>.png
"""

from __future__ import annotations

import concurrent.futures
import json
import urllib.request
from pathlib import Path

import cv2
import numpy as np

from .song import phash

MASTER_BASE = "https://sekai-world.github.io/sekai-master-db-diff"
JACKET_URL = "https://storage.sekai.best/sekai-jp-assets/music/jacket/{b}/{b}.png"
_HEADERS = {"User-Agent": "Mozilla/5.0"}


def _fetch_json(url: str):
    req = urllib.request.Request(url, headers=_HEADERS)
    with urllib.request.urlopen(req, timeout=60) as res:
        return json.loads(res.read().decode("utf-8"))


def _fetch_jacket_hash(bundle: str) -> tuple[str, str | None]:
    url = JACKET_URL.format(b=bundle)
    try:
        req = urllib.request.Request(url, headers=_HEADERS)
        with urllib.request.urlopen(req, timeout=60) as res:
            data = res.read()
        img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
        if img is None:
            return bundle, None
        return bundle, format(phash(img), "016x")
    except Exception:
        return bundle, None


_TITLE_BUNDLES: dict[str, str] | None = None


def title_bundle_map() -> dict[str, str]:
    """Title -> asset bundle, fetched once (for jacket display)."""
    global _TITLE_BUNDLES
    if _TITLE_BUNDLES is None:
        musics = _fetch_json(f"{MASTER_BASE}/musics.json")
        _TITLE_BUNDLES = {m["title"]: m.get("assetbundleName", "")
                          for m in musics}
    return _TITLE_BUNDLES


def fetch_jacket_image(bundle: str) -> bytes | None:
    try:
        req = urllib.request.Request(JACKET_URL.format(b=bundle),
                                     headers=_HEADERS)
        with urllib.request.urlopen(req, timeout=30) as res:
            return res.read()
    except Exception:
        return None


def download_and_build(dest: Path, progress=None) -> dict:
    """Download master data + jackets, write hash DB to ``dest``.

    ``progress(done, total)`` is called as jackets complete.
    Returns {"songs": n, "missing": [titles]}.
    """
    musics = _fetch_json(f"{MASTER_BASE}/musics.json")
    difficulties = _fetch_json(f"{MASTER_BASE}/musicDifficulties.json")
    levels: dict[int, dict[str, int]] = {}
    for d in difficulties:
        levels.setdefault(d["musicId"], {})[d["musicDifficulty"]] = d["playLevel"]

    bundles = sorted({m["assetbundleName"] for m in musics
                      if m.get("assetbundleName")})
    hashes: dict[str, str] = {}
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as ex:
        futures = [ex.submit(_fetch_jacket_hash, b) for b in bundles]
        for i, fut in enumerate(concurrent.futures.as_completed(futures), 1):
            bundle, value = fut.result()
            if value is not None:
                hashes[bundle] = value
            if progress:
                progress(i, len(bundles))

    songs, missing = [], []
    for m in musics:
        value = hashes.get(m.get("assetbundleName", ""))
        if value is None:
            missing.append(m["title"])
            continue
        songs.append({
            "title": m["title"],
            "phash": value,
            "levels": levels.get(m["id"], {}),
            "bundle": m.get("assetbundleName", ""),
        })

    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(songs, ensure_ascii=False), encoding="utf-8")
    return {"songs": len(songs), "missing": missing}


def main() -> int:
    dest = Path("data/songs.json")

    def progress(done: int, total: int) -> None:
        print(f"\r{done}/{total}", end="", flush=True)

    result = download_and_build(dest, progress)
    print(f"\n{result['songs']} songs -> {dest}, "
          f"missing jackets: {result['missing']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
