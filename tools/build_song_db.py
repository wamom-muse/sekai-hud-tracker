"""Build data/songs.json from local master data + jacket images.

Usage:
    python tools/build_song_db.py --jackets /path/to/jackets \
        --musics musics.json --difficulties musicDifficulties.json

Only perceptual hashes and metadata are written out, not artwork.
"""
import argparse, json, sys
from pathlib import Path

import cv2
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))
from sekai_hud.song import phash

parser = argparse.ArgumentParser()
parser.add_argument("--jackets", required=True)
parser.add_argument("--musics", required=True)
parser.add_argument("--difficulties", required=True)
args = parser.parse_args()

musics = json.load(open(args.musics, encoding="utf-8"))
diffs = json.load(open(args.difficulties, encoding="utf-8"))
levels: dict[int, dict[str, int]] = {}
for d in diffs:
    levels.setdefault(d["musicId"], {})[d["musicDifficulty"]] = d["playLevel"]

songs, missing = [], []
for m in musics:
    jacket = Path(args.jackets) / f"{m['assetbundleName']}.png"
    img = cv2.imread(str(jacket))
    if img is None:
        missing.append(m["title"])
        continue
    songs.append({
        "title": m["title"],
        "phash": format(phash(img), "016x"),
        "levels": levels.get(m["id"], {}),
    })

out = Path("data/songs.json")
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps(songs, ensure_ascii=False), encoding="utf-8")
print(f"{len(songs)} songs -> {out} ({out.stat().st_size // 1024} KiB), "
      f"missing jackets: {missing}")
