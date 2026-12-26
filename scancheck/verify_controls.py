"""Check the fixed control run against the seven-route run, without new sampling."""

import argparse
import csv
import hashlib
from pathlib import Path

import numpy as np


def require(ok, msg):
    if not ok:
        raise ValueError(msg)


def read_rows(folder):
    with (folder / "comparison.csv").open(encoding="utf-8", newline="") as source:
        return list(csv.DictReader(source))


def verify(controls, full):
    left, right = read_rows(controls), read_rows(full)
    require(len(left) == len(right) == 528, "Expected both full attempt rosters")
    require(len({int(r["site_index"]) for r in right}) == 528, "Duplicate global site")
    n = 0
    for a, b in zip(left, right, strict=True):
        require(
            "fft_scrollread" not in a and "fft_scrollread" in b,
            "Expected the six- and seven-route outputs, in order",
        )
        for key, value in a.items():
            require(value == b[key], f"Control changed at {a['site_index']}: {key}")
            n += 1
    with (
        np.load(controls / "queries.npz", allow_pickle=False) as first,
        np.load(full / "queries.npz", allow_pickle=False) as last,
    ):
        require(
            len(first.files) == 11
            and set(last.files) == set(first.files) | {"fft_flags", "grid_flags"},
            "Changed query schema",
        )
        for key in first.files:
            a, b = first[key], last[key]
            require(
                a.shape == b.shape
                and a.dtype == b.dtype
                and a.tobytes() == b.tobytes(),
                f"Changed query array {key}",
            )
        sites = np.array([int(r["site_index"]) for r in right])
        count = np.array([int(r["n_source"]) for r in right])
        np.testing.assert_array_equal(last["fft_site_index"], sites)
        np.testing.assert_array_equal(last["grid_site_index"], np.repeat(sites, count))
        require(last["grid_xyz"].shape == (384597, 3), "Unexpected source lattice")
        for k in ("fft_flags", "grid_flags"):
            require(not np.any(last[k]), f"Study flag incidence changed in {k}")
    return {
        "identical_prior_fields": n,
        "identical_prior_arrays": 11,
        "seven_route_csv_sha256": hashlib.sha256(
            (full / "comparison.csv").read_bytes()
        ).hexdigest(),
    }


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("controls", type=Path)
    p.add_argument("full", type=Path)
    args = p.parse_args()
    print(verify(args.controls, args.full))
