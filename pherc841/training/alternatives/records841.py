"""Prepare or verify just the four frozen PHerc.841 public registration records."""
from __future__ import annotations

import argparse
from hashlib import sha256
from contextvars import ContextVar
import os
from pathlib import Path
from urllib.request import urlopen

ACTIVE = ContextVar("per_run_record_dir", default=None)
PAIR = "20260319124803-to-20250821151531"
OFFICIAL = f"https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0841/transforms/{PAIR}-r2"
GH = "https://raw.githubusercontent.com/"
FILES = {
    "r2": ("map_transform.json", OFFICIAL+"/fit/transform.json",
           "61f199e32bb71b71d916aeb11e4281e347e9ea2a96e29bf8d89dd97ed0f1a323"),
    "atlas": ("ericnyt_transform.json",
              GH+"ericnyt/vesuvius-volreg-130-atlas/1cfe2501d32bed079cd22d89124fcf0f7d58a73d/"
              f"transforms/PHerc0841/{PAIR}-r2/fit/transform.json",
              "eddfc555c4e82721d8a82dcf7bf5595dfa245cb76a252c99d3f03d984d58b27b"),
    "yuichi": ("yuichi916_pherc0841_2p403_to_9p366.json",
               GH+"yuichi916/vesuvius-9um-vs-2p4um/8cea1b57ab014e7add46fbbc7784cecab59fcfda/"
               "transforms/pherc0841_2p403_to_9p366.json",
               "6f05f985148ac3a36274bcd6a87220255f94e42946dd26805512dc7fd05bce16"),
    "hagh": (f"hagh04_PHerc0841_{PAIR}.volume_transforms.json",
             GH+"hagh04/vesuvius-volume-align/bf97380ab6bc77fed0927e3366cf658eac7c8b2b/"
             f"results/validation/PHerc0841_{PAIR}.volume_transforms.json",
             "9cb9b425eb71112cd2eab4267160910f79641822969d0b6d4db665792f8ea200"),
}


def records_dir(path=None):
    if path is not None:
        return Path(path)
    if ACTIVE.get() is not None:
        return ACTIVE.get()
    if "PHERC841_CACHE" in os.environ:
        return Path(os.environ["PHERC841_CACHE"]) / "records"
    return Path.cwd() / "cache" / "pherc841" / "records"


def checked(key, path=None):
    name, _, digest = FILES[key]
    source = Path(path) if path is not None else records_dir()/name
    data = source.read_bytes()
    if sha256(data).hexdigest() != digest:
        raise ValueError(f"Wrong SHA-256 for {name}")
    return data


def prepare(folder, fetch=False):
    """No network unless requested. Reuse the four files shared with assessment."""
    folder = records_dir(folder)
    for key, (name, url, digest) in FILES.items():
        path = folder / name
        if fetch and not path.exists():
            with urlopen(url, timeout=45) as response:
                data = response.read(1_000_001)
            if sha256(data).hexdigest() != digest:
                raise ValueError(f"Changed upstream record: {name}")
            folder.mkdir(parents=True, exist_ok=True)
            with path.open("xb") as stream:
                stream.write(data)
        checked(key, path)
    return folder


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--records", type=Path)
    parser.add_argument("--fetch", action="store_true",
                        help="Download only absent, hash-pinned transform metadata")
    args = parser.parse_args()
    prepare(args.records, args.fetch)
    print("Verified the four public registration records.")
