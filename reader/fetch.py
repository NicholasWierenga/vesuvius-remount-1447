"""Fetch only public inputs needed for the PHerc1447 evaluation."""

import argparse
import hashlib
import json
from pathlib import Path

from volumes import put, request

HF = "https://huggingface.co/"
HF_DATA = "datasets/YoussefMoNader/ink-8um-pherc1447-surfaces/resolve/7e4d918712a8d8642a6fdeee45b80217c1e98317/"
HF_V3 = "domenicor046/reader-v3/resolve/aee1d64bced4eb35546348f3d276b9e2a0b99c46/"
TRANSFORM = (
    "https://raw.githubusercontent.com/milosontheGIT/scroll-relink/"
    "8f84ca91150cd7cf9eed69a6edddf4a14f742add/transforms/PHerc1447-{}-to-20250521151220/transform.json"
)


def fetch(path, url, digest):
    if path.exists():
        data = path.read_bytes()
    else:
        data = request(url)
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f"Digest mismatch for {path}")
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        put(path, data)
    print(path, len(data), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    args = p.parse_args()
    base = args.directory
    for name, digest in json.loads(
        Path(__file__).with_name("inputs.json").read_text()
    ).items():
        if name.startswith("w"):
            url = HF + HF_DATA + name
        elif name == "reader-v3.pth":
            url = HF + HF_V3 + name
        elif name == "harm1447.json":
            url = "https://raw.githubusercontent.com/AndreasHad04/vctomo-align/a257f104a8124a20679e09ee5203cf07704103d5/transforms/PHerc1447/20261223155235-to-20250521151220/transform.json"
        else:
            url = TRANSFORM.format(Path(name).stem)
        fetch(base / name, url, digest)


if __name__ == "__main__":
    main()
