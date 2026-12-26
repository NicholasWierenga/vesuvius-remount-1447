"""Save a private, byte-exact copy of the published Vesuvius Challenge PHerc.841 R2 registration.

Source and credit: https://scrollprize.org/data_browser/PHerc0841
Citation guidance: https://scrollprize.org/data#how-to-cite
"""
import argparse
import hashlib
from http.client import HTTPException
import os
from pathlib import Path
import tempfile
from urllib.request import urlopen

URL = ("https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/"
       "PHerc0841/transforms/20260319124803-to-20250821151531-r2/fit/transform.json")
SHA256 = "61f199e32bb71b71d916aeb11e4281e347e9ea2a96e29bf8d89dd97ed0f1a323"
SIZE = 164709


def save_prior(out, source=None):
    """Verify before installation. A local source never falls back to the network."""
    out = Path(out)
    if out.exists() or out.is_symlink():
        raise FileExistsError(f"Choose a new private path: {out}")
    with (Path(source).open("rb") if source is not None else urlopen(URL, timeout=45)) as stream:
        data = stream.read(SIZE + 1)
    if len(data) != SIZE or hashlib.sha256(data).hexdigest() != SHA256:
        raise ValueError("Unexpected PHerc.841 R2 bytes. No output written.")
    out.parent.mkdir(parents=True, exist_ok=True)
    stage = None
    try:
        with tempfile.NamedTemporaryFile(dir=out.parent, delete=False) as f:
            stage = Path(f.name)
            f.write(data)
        if os.name == "nt":
            stage.rename(out)  # Windows refuses an existing destination.
        else:
            os.link(stage, out)
    finally:
        if stage is not None:
            stage.unlink(missing_ok=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__, epilog=f"Official registration: {URL}")
    cli.add_argument("--out", required=True, type=Path, help="New private file outside the checkout")
    cli.add_argument("--source", type=Path, help="Copy this local original offline instead of downloading")
    args = cli.parse_args()
    try:
        save_prior(args.out, args.source)
    except (HTTPException, OSError, ValueError) as exc:
        cli.error(str(exc))
    print(f"Verified PHerc.841 R2 registration at {args.out} (SHA-256 {SHA256})")
