"""Post hoc paired PHerc1447 profile audit. Uses existing residuals only.

Lower absolute normal residual is favorable. Positive signed effects favor
Remount. The two comparisons and two block sizes are descriptive. The original
protocol selected at most one site per 256-cube. Resampling is an added check.
"""

import os

for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[key] = "1"

import argparse
import csv
import hashlib
import json
from collections import Counter
from pathlib import Path

import numpy as np

SITES = "7dddd319b228cd96dcb20c2a022ea58e7b6327fdf3c912c58fc969e3bc2e1cd5"
ACCEPTED = "95020c55202d8a23715006cf22d6678b5e554e5d51ab03db6ae0364c2f0e9bc5"
ROUTES = ("refit", "A5hybrid", "A5route")
DRAWS = 10000
SEED = 1447


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def load(sites, surface):
    raw = sites.read_bytes().replace(b"\r\n", b"\n")
    require(
        hashlib.sha256(raw).hexdigest() == SITES,
        "Different PHerc1447 normal-profile roster",
    )
    roster = json.loads(raw)["rows"]
    require(
        len(roster) == 527 and all(r["id"] == i for i, r in enumerate(roster)),
        "Invalid manifest",
    )
    with surface.open(encoding="utf-8-sig", newline="") as f:
        rows = sorted(csv.DictReader(f), key=lambda r: int(r["id"]))
    ids = np.array([int(r["id"]) for r in rows], dtype="<i8")
    require(
        len(ids) == 513 and hashlib.sha256(ids.tobytes()).hexdigest() == ACCEPTED,
        "Usable roster must match the 513 accepted PHerc1447 profiles",
    )
    require(
        all(roster[i]["segment"] == r["mesh"] for i, r in zip(ids, rows)),
        "Wrong segment assignment",
    )
    xyz = np.array([r["source"] for r in roster], float)
    cube = (xyz // 256).astype(np.int64)
    require(
        len(np.unique(cube, axis=0)) == 527 and (cube.sum(1) % 2 == 1).all(),
        "Invalid source-cell coverage",
    )
    require(
        np.min(np.minimum(xyz % 256, 256 - xyz % 256)) >= 16, "Insufficient clearance"
    )
    values = np.array([[float(r[k]) for k in ROUTES] for r in rows])
    require(
        np.isfinite(values).all() and values.min() >= 0,
        "Each method needs a nonnegative finite residual",
    )
    meshes = np.array([r["mesh"] for r in rows])
    return xyz[ids], values, meshes, Counter(r["segment"] for r in roster)


def compare(a, b):
    gain = a - b
    old = a > 0.5
    new = b > 0.5
    adverse = gain[gain < 0]
    return {
        "median_gain": float(np.median(gain)),
        "mean_gain": float(gain.mean()),
        "better": int((gain > 0).sum()),
        "ties": int((gain == 0).sum()),
        "worse": len(adverse),
        "worst_gain": float(gain.min()),
        "median_loss_among_worse": float(-np.median(adverse)) if len(adverse) else None,
        "recovered": int((old & ~new).sum()),
        "introduced": int((~old & new).sum()),
        "both_above": int((old & new).sum()),
        "both_at_most": int((~old & ~new).sum()),
        "above_half_fraction_reduction": float(old.mean() - new.mean()),
    }


def describe(values, total):
    return {
        "attempted": int(total),
        "usable": len(values),
        "failed": int(total - len(values)),
        "methods": {
            key: {
                "median": float(np.median(x)),
                "p90": float(np.quantile(x, 0.9)),
                "maximum": float(x.max()),
                "above_half": int((x > 0.5).sum()),
            }
            for key, x in zip(ROUTES, values.T)
        },
        "refit_minus": {
            key: compare(values[:, 0], x) for key, x in zip(ROUTES[1:], values.T[1:])
        },
    }


def bootstrap(xyz, values, meshes, side):
    # One physical cube receives the same multiplicity in all comparisons and meshes.
    cube, idx = np.unique((xyz // side).astype(int), axis=0, return_inverse=True)
    idx = idx.ravel()
    n = len(cube)
    shared = np.zeros(n, int)
    for k in np.unique(meshes):
        shared += np.bincount(idx[meshes == k], minlength=n) > 0
    rng = np.random.default_rng(SEED)
    diff = values[:, 0, None] - values[:, 1:]
    high = (values > 0.5).astype(np.int32)
    cut = high[:, 0, None] - high[:, 1:]
    result = {}
    for j, name in enumerate(ROUTES[1:]):
        result[name] = np.empty((DRAWS, 2))
    orders = np.argsort(diff, axis=0)
    for t in range(0, DRAWS, 128):
        m = min(DRAWS - t, 128)
        draws = rng.integers(n, size=(m, n)) + np.arange(m)[:, None] * n
        mult = np.bincount(draws.ravel(), minlength=m * n).reshape(m, n)[:, idx]
        reduction = mult @ cut / mult.sum(axis=1, keepdims=True)
        for j, name in enumerate(ROUTES[1:]):
            order = orders[:, j]
            cumulative = mult[:, order].cumsum(axis=1)
            half = cumulative[:, -1, None] / 2
            left = (cumulative >= half).argmax(axis=1)
            right = (cumulative > half).argmax(axis=1)
            med = (diff[order[left], j] + diff[order[right], j]) / 2
            result[name][t : t + m] = np.column_stack((med, reduction[:, j]))
    return {
        "cells": n,
        "shared_across_meshes": int((shared > 1).sum()),
        "max_sites_per_cell": int(np.bincount(idx).max()),
        "intervals": {
            k: dict(
                zip(
                    ("median_gain", "above_half_fraction_reduction"),
                    np.percentile(a, [2.5, 97.5], axis=0, method="linear").T.tolist(),
                )
            )
            for k, a in result.items()
        },
    }


def run(sites, surface):
    xyz, v, m, counts = load(sites, surface)
    require(
        len(counts) == 6 and set(counts) == set(m), "Need all six original surfaces"
    )
    return {
        "study": "PHerc1447",
        "sites_sha256": SITES,
        "accepted_ids_sha256": ACCEPTED,
        "units": "99 keV target voxels, one-dimensional normal residual magnitude",
        "sign": "Direct scroll-relink refit minus the indicated Remount route. Positive favors Remount.",
        "threshold": "Strictly above 0.5 voxel. Recovered and introduced denote changes in that state.",
        "limits": "Retrospective within-scroll sensitivity. No adjustment for multiple comparisons. No control for sheet identity or tangential displacement.",
        "all": describe(v, sum(counts.values())),
        "per_mesh": {k: describe(v[m == k], counts[k]) for k in sorted(counts)},
        "resampling": {
            "seed": SEED,
            "draws": DRAWS,
            "estimator": "Pooled paired site median and net fraction reduction. Resample global source XYZ cubes, 95% marginal percentile intervals.",
            "grids": {str(side): bootstrap(xyz, v, m, side) for side in (256, 512)},
        },
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for arg in ("sites", "surface", "output"):
        parser.add_argument("--" + arg, type=Path, required=True)
    args = parser.parse_args()
    result = run(args.sites, args.surface)
    with args.output.open("x", encoding="utf8", newline="\n") as f:
        json.dump(result, f, indent=2, allow_nan=False)
        f.write("\n")
    print(result["all"])
    print(result["resampling"]["grids"])
