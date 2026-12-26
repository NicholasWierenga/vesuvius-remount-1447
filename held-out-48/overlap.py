"""Prespecified spatial reuse checks, using geometry only and no prediction errors."""

from __future__ import annotations

import json
from itertools import product
from pathlib import Path

import numpy as np


def boxes(cells, side):
    """The voxel centered at i occupies [i-0.5, i+0.5)."""
    left = np.asarray(cells, dtype=float) * side - 0.5
    return left, left + side


def box_gap(test, manifest):
    """Minimum box-to-box Chebyshev gap. Negative means positive-volume overlap."""
    lower, upper = manifest
    return np.asarray(
        [
            np.maximum(a - upper, lower - b).max(axis=1).min()
            for a, b in zip(*test, strict=True)
        ]
    )


def source_proxy(test, relsharp, prior):
    """Conservative axis-aligned bounds on the affine image of each A box in B."""
    low, high = test
    vertices = np.array(list(product([False, True], repeat=3)))
    corners = np.where(vertices, high[:, None, :], low[:, None, :])
    points = prior.apply_map(relsharp, corners.reshape(-1, 3), inverse=True)
    b = points.reshape(-1, 8, 3)
    return b.min(1), b.max(1)


def ids(mask):
    return (1 + np.flatnonzero(mask)).tolist()


def screening(repo: Path, data, prior):
    sites = json.loads((repo / "sites.json").read_bytes())
    dense = json.loads((repo / "extra.json").read_bytes())
    train = [r for r in sites if r["split"] == "train"]
    if (len(sites), len(train), len(dense)) != (1680, 960, 3718):
        raise ValueError("Frozen training and evaluation plan changed")
    from scrollphase.fit import validate_training

    validate_training(
        repo / "calibration/train.jsonl", repo / "calibration/dense.jsonl"
    )
    # Upstream keys are (scan, pyramid level, Z, Y, X). A5 uses native XYZ cells.
    test = {}
    for i, frame in enumerate(("old", "dec")):
        test[frame] = boxes([pair[i][2:][::-1] for pair in data["plan"]["test"]], 128)
    test["sharp"] = source_proxy(test["old"], data["relsharp"], prior)
    checks, detail = {}, {}
    for group, plan in (("calibration", train + dense), ("all_planned", sites + dense)):
        for frame in ("old", "sharp", "dec"):
            key = group + "_" + frame
            cells = [r[frame] for r in plan if frame in r]
            g = box_gap(test[frame], boxes(cells, 64))
            checks[key] = g
            detail[key] = {
                "blocks": len(cells),
                "overlap_ids": ids(g < 0),
                "gap_below_64_including_overlap_ids": ids(g < 64),
            }
    for frame, ck, rl in [
        ("old", "moving_landmarks", "fixed_landmarks"),
        ("dec", "fixed_landmarks", "moving_landmarks"),
    ]:
        center = np.mean(test[frame], axis=0)
        for method, key in (("ck", ck), ("relink", rl)):
            marks = np.asarray(data[method][key], float)
            dist = np.max(np.abs(center[:, None, :] - marks), axis=2).min(1)
            label = method + "_" + frame + "_landmarks"
            detail[label] = {"count": len(marks), "within_352_ids": ids(dist <= 352)}
            checks[label] = dist
    disjoint = (checks["calibration_old"] >= 0) & (checks["calibration_dec"] >= 0)
    buffered = np.all(
        [v >= 64 for k, v in checks.items() if k.startswith("calibration_")], axis=0
    )
    strict = np.all(
        [v >= 64 for k, v in checks.items() if k.startswith("all_planned_")], axis=0
    )
    strict &= np.all(
        [v > 352 for k, v in checks.items() if k.endswith("_landmarks")], axis=0
    )
    if np.any(strict & ~buffered) or np.any(buffered & ~disjoint):
        raise ValueError("Spatial subsets are not nested")
    groups = {
        "all": np.ones(len(disjoint), dtype=bool),
        "disjoint": disjoint,
        "buffered": buffered,
        "strict": strict,
    }
    return groups, detail
