"""Manifest-only exclusion tests for a shared native-XYZ surface sample.

No images, model outputs or fitted displacements enter these decisions.
"""

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

MANIFESTS = {
    "sites.json": "ab4baaf2f4511ef0ecb99a5ffa8745847d6f8840e408f366837adffa6333be8b",
    "extra.json": "7dbc682937915adffb188bdea8ae76ba0d331a9337ae06237c321b1ad2aefae3",
}
SPLITS = {"train": 960, "dev": 192, "eval": 336, "reserve": 192}
MAIN = 64.0
STRICT = 114.0


def _manifest(root, name):
    raw = (Path(root) / name).read_bytes().replace(b"\r\n", b"\n")
    if hashlib.sha256(raw).hexdigest() != MANIFESTS[name]:
        raise ValueError(f"Unexpected registration manifest {name}")
    return json.loads(raw)


def nominal(blocks):
    """XYZ midpoint of sampled voxel indices 64*k .. 64*k+63."""
    ids = np.asarray(blocks)
    if (
        ids.ndim != 2
        or ids.shape[1] != 3
        or ids.dtype.kind not in "iu"
        or np.any(ids < 0)
    ):
        raise ValueError("Expected nonnegative 64-cube XYZ indices")
    return ids.astype(np.float64) * 64.0 + 31.5


def _points(value, ndim):
    a = np.asarray(value)
    if a.ndim != ndim or a.shape[-1] != 3 or a.dtype.kind not in "fiu":
        raise ValueError("Expected numeric XYZ arrays A,B (N,3) and C (N,m,3)")
    return a


def _dist(tree, p):
    xyz = np.asarray(p, dtype=np.float64).reshape(-1, 3)
    valid = np.isfinite(xyz).all(1)
    d = np.full(len(xyz), np.nan)
    if valid.any():
        d[valid] = tree.query(xyz[valid], k=1, p=np.inf, eps=0, workers=1)[0]
    return d.reshape(p.shape[:-1])


class Screen:
    """One KD tree per native frame. The C tree applies to every route."""

    def __init__(self, a_centers, b_centers, c_centers):
        centers = [_points(x, 2) for x in (a_centers, b_centers, c_centers)]
        if any(len(t) == 0 for t in centers):
            raise ValueError("Exclusions needed for all three frames")
        self.trees = tuple(cKDTree(v, copy_data=True) for v in centers)

    def apply(self, A, B, C, *, chunk=8192):
        """Return shared keep masks, individual tests and minimum distances.

        main and strict include the parity and A margin tests. far_* is true
        for distance >64, strict_far_* for >114. A row fails if any route
        is nonfinite. d_c_routes contains every route, in original order.
        """
        a, b, c = _points(A, 2), _points(B, 2), _points(C, 3)
        n, m = c.shape[:2]
        if len(a) != n or len(b) != n or m == 0:
            raise ValueError("Inconsistent rows or no C routes")
        if not isinstance(chunk, int) or chunk < 1:
            raise ValueError("Chunk size must be a positive integer")
        out = {
            "even": np.zeros(n, bool),
            "margin": np.zeros(n, bool),
            "d_a": np.empty(n),
            "d_b": np.empty(n),
            "d_c_routes": np.empty((n, m)),
        }
        for start in range(0, n, chunk):
            sl = slice(start, start + chunk)
            x = np.asarray(a[sl], dtype=np.float64)
            good = np.isfinite(x).all(axis=1)
            y = x[good]
            out["even"][sl][good] = (np.floor(y / 256).sum(axis=1) % 2) == 0
            u = np.remainder(y, 256)
            out["margin"][sl][good] = np.minimum(u, 256 - u).min(axis=1) >= 16
            out["d_a"][sl] = _dist(self.trees[0], x)
            out["d_b"][sl] = _dist(self.trees[1], b[sl])
            out["d_c_routes"][sl] = _dist(self.trees[2], c[sl])
        # np.min deliberately propagates a missing competing route.
        out["d_c"] = out["d_c_routes"].min(axis=1)
        out["finite"] = (
            np.isfinite(out["d_a"]) & np.isfinite(out["d_b"]) & np.isfinite(out["d_c"])
        )
        common = out["finite"] & out["even"] & out["margin"]
        for name, prefix, cutoff in (("main", "", MAIN), ("strict", "strict_", STRICT)):
            keep = common.copy()
            for k in "abc":
                far = out["d_" + k] > cutoff
                out[prefix + "far_" + k] = far
                keep &= far
            out[name] = keep
        return out


def load_screen(registration_repo_path):
    """Load frozen nominal blocks, including all failed or unused attempts."""
    base = _manifest(registration_repo_path, "sites.json")
    extra = _manifest(registration_repo_path, "extra.json")
    if Counter(r["split"] for r in base) != SPLITS or len(extra) != 3718:
        raise ValueError("Unexpected manifest populations")
    return Screen(
        nominal([r["old"] for r in base]),
        nominal([r["sharp"] for r in base + extra]),
        nominal([r["dec"] for r in base + extra]),
    )


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("registration_repo", type=Path)
    for key in ("A", "B", "C"):
        cli.add_argument(key, type=Path, help="Private native XYZ NPY")
    cli.add_argument("output", type=Path, help="New private flags/distances NPZ")
    cli.add_argument("--chunk", type=int, default=8192)
    args = cli.parse_args()
    screen = load_screen(args.registration_repo)
    xyz = [
        np.load(p, allow_pickle=False, mmap_mode="r") for p in (args.A, args.B, args.C)
    ]
    out = screen.apply(*xyz, chunk=args.chunk)
    with args.output.open("xb") as f:
        np.savez(f, **out)
    print(
        json.dumps(
            {
                "rows": len(xyz[0]),
                "routes": xyz[-1].shape[1],
                **{k: int(v.sum()) for k, v in out.items() if v.dtype == bool},
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
