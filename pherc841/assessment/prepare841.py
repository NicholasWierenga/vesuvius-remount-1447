"""Verify, or explicitly obtain, small public PHerc. 841 geometry records only.

No voxel chunks, no source meshes, no candidate model, no correspondence outcomes
from this team's sealed evaluation or reserve. The two public holdout files are
used to clear old support in the geometric design and for a later diagnostic.
"""
from __future__ import annotations

import argparse
import os

from hashlib import sha256
from pathlib import Path
from urllib.request import urlopen


CACHE = Path(os.environ.get("PHERC841_CACHE", Path.cwd() / "cache" / "pherc841")).expanduser().resolve()
S3 = ("https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0841/transforms/"
      "20260319124803-to-20250821151531-r2/")
GIT = "https://raw.githubusercontent.com/"
ATLAS = (GIT + "ericnyt/vesuvius-volreg-130-atlas/1cfe2501d32bed079cd22d89124fcf0f7d58a73d/"
         "transforms/PHerc0841/20260319124803-to-20250821151531-r2/")
FILES = {
    "map_transform.json": (S3 + "fit/transform.json",
                          "61f199e32bb71b71d916aeb11e4281e347e9ea2a96e29bf8d89dd97ed0f1a323"),
    "map_holdout.json": (S3 + "holdout.json",
                        "9e2ace2524f76be214dec135537b7231c2698cd4c32a1ca8ee548e7ba92491b6"),
    "ericnyt_transform.json": (ATLAS + "fit/transform.json",
                             "eddfc555c4e82721d8a82dcf7bf5595dfa245cb76a252c99d3f03d984d58b27b"),
    "ericnyt_holdout.json": (ATLAS + "holdout.json",
                           "abd84b9207ed894668a282b0c800578bb74796f49387f9532a2a427797bba232"),
    "yuichi916_pherc0841_2p403_to_9p366.json": (
        GIT + "yuichi916/vesuvius-9um-vs-2p4um/8cea1b57ab014e7add46fbbc7784cecab59fcfda/"
        "transforms/pherc0841_2p403_to_9p366.json",
        "6f05f985148ac3a36274bcd6a87220255f94e42946dd26805512dc7fd05bce16"),
    "hagh04_PHerc0841_20260319124803-to-20250821151531.volume_transforms.json": (
        GIT + "hagh04/vesuvius-volume-align/bf97380ab6bc77fed0927e3366cf658eac7c8b2b/"
        "results/validation/PHerc0841_20260319124803-to-20250821151531.volume_transforms.json",
        "9cb9b425eb71112cd2eab4267160910f79641822969d0b6d4db665792f8ea200"),
}


def verify(folder, fetch):
    total = 0
    for name, (url, known) in FILES.items():
        path = folder / name
        if path.is_file():
            data = path.read_bytes()
        elif fetch and os.environ.get("PHERC841_OFFLINE") != "1":
            with urlopen(url, timeout=45) as request:
                data = request.read(1_000_001)
        else:
            raise FileNotFoundError(f"Public record missing: {path}. Supply --fetch to obtain it.")
        if sha256(data).hexdigest() != known:
            raise ValueError(f"Public record changed: {url}")
        if not path.is_file():
            path.parent.mkdir(exist_ok=True, parents=True)
            with path.open("xb") as stream:
                stream.write(data)
        total += len(data)
    print(f"Verified {len(FILES)} published records ({total:,} bytes).")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fetch", action="store_true")
    parser.add_argument("--out", type=Path, default=CACHE / "records")
    a = parser.parse_args()
    verify(a.out, a.fetch)
