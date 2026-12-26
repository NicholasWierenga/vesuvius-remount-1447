"""Verify selection order without CT or run the original training acquisition."""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path
from unittest.mock import patch

import numpy as np

PLAN_SHA = "c56861f7d5cbd47ee98fb0c4be5c4ede2a27725cec2d2148b3349c64fcea5227"
ORDER = {
    "train": (2268, "2dff4a52fc901d730a9d856ce888ce064e0a79356bd80f729979dbf8a4126c58"),
    "dev": (306, "a9adbb274b814454d7ff8ba6028077ad686b5a649cfe728b5710abcc1057e08e"),
}


def deny_network(event, args):
    if event in ("socket.connect", "socket.getaddrinfo", "socket.sendto"):
        raise PermissionError(
            "Network disabled. Populate PHERC841_CACHE or opt in with --fetch"
        )


def setup():
    here = Path(__file__).resolve().parent
    root = here.parent
    paths = (here, root / "assessment", root)
    sys.path[:0] = [str(p) for p in paths]
    for expected in (
        here / "acquire841.py",
        root / "assessment" / "pair841.py",
        here / "reader" / "reader841.py",
    ):
        if not expected.is_file():
            raise FileNotFoundError(expected)
    import acquire841
    import pair841

    from reader import reader841

    for module, expected in (
        (acquire841, here / "acquire841.py"),
        (pair841, root / "assessment" / "pair841.py"),
        (reader841, here / "reader" / "reader841.py"),
    ):
        if Path(module.__file__).resolve() != expected:
            raise RuntimeError(f"Unexpected import source for {module.__name__}")
    return acquire841, pair841


def check_order(acquisition, helper):
    """Use the original selector, with block reads explicitly fenced off."""
    path = Path(helper.__file__).with_name("PLAN.md")
    if hashlib.sha256(path.read_bytes()).hexdigest() != PLAN_SHA:
        raise ValueError("Wrong PLAN.md bytes. Check commit and line endings")
    report = {}
    with patch.object(
        helper, "read", side_effect=RuntimeError("No CT during order check")
    ):
        for role, (count, expected) in ORDER.items():
            pairs = acquisition.select(role)
            if pairs.shape != (count, 2, 3) or pairs.dtype.kind not in "iu":
                raise ValueError(f"Unexpected {role} selection dimensions")
            actual = hashlib.sha256(
                np.asarray(pairs, dtype="<i8").tobytes(order="C")
            ).hexdigest()
            if actual != expected:
                raise ValueError(f"Ordered {role} population differs")
            report[role] = {"pairs": count, "sha256": actual}
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    commands.add_parser("check", help="geometry and ordered population hashes only")
    acquire = commands.add_parser("acquire", help="use a new private output directory")
    acquire.add_argument("role", choices=("train", "dev"))
    acquire.add_argument("start", type=int)
    acquire.add_argument("stop", type=int)
    acquire.add_argument("out", type=Path)
    acquire.add_argument("--workers", type=int, choices=(1, 2, 3), default=1)
    acquire.add_argument(
        "--fetch", action="store_true", help="allow public ranges on cache misses"
    )
    args = parser.parse_args()
    if not getattr(args, "fetch", False):
        sys.addaudithook(deny_network)
    driver, api = setup()
    report = check_order(driver, api)
    print(json.dumps(report, sort_keys=True), flush=True)
    if args.action == "acquire":
        driver.acquire(args.out, args.role, args.start, args.stop, workers=args.workers)


if __name__ == "__main__":
    main()
