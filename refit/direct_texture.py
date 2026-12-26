"""Post-hoc direct B-to-C texture replay. Numeric summaries only. No fitting or downloads."""

import argparse
import hashlib
import json
import os
import sys
import time
from pathlib import Path

for key in (
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "OMP_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ[key] = "1"
import numpy as np

LOCK = "7d96f3c5fe7b3beb0825606f1cd1cc354fd8e63eaf70e9f3f11726388d0e5595"
FIT = "33ecd16b82f2f6486a77d72b8db7afe2f46cbb3e21e16e0f02ac20e9f76e781f"
PAIRS = (("hybrid", "direct"), ("phase", "direct"), ("direct", "average"))
METRICS = ("V", "T", "raw")


def read_npz(path):
    with np.load(path, allow_pickle=False) as handle:
        return {k: handle[k] for k in handle.files}


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def verified_map(folder):
    transform = json.loads((folder / "frozen.json").read_bytes())
    normalized = json.dumps(
        transform, sort_keys=True, separators=(",", ":"), allow_nan=False
    ).encode("ascii")
    require(
        hashlib.sha256(normalized).hexdigest() == FIT,
        "Direct refit content differs from the reviewed reference",
    )
    require(
        transform["fixed_volume"].startswith("20261223155235-")
        and len(transform["fixed_landmarks"]) == 216
        and "inverse" in transform["deformation"],
        "Need the full two-way public remount spline",
    )
    return transform


def check_cohort(src, sc):
    ids = src["id"]
    require(
        hashlib.sha256(ids.astype("<i8").tobytes()).hexdigest() == LOCK,
        "Changed texture sample",
    )
    require(
        np.array_equal(ids, sc["id"]) and sc["valid"].all(),
        "Misaligned or unsupported sites",
    )
    require(
        np.array_equal(np.bincount(src["segment_idx"]), np.full(6, 256))
        and src["strict"].sum() == 1208,
        "Changed mesh counts",
    )
    require(np.isfinite(src["xyz"]).all(), "Nonfinite centers")


def populations(src, mask):
    p = {"all": np.ones(len(src["id"]), bool), "strict": src["strict"].astype(bool)}
    if mask:
        data = read_npz(mask)
        require(np.array_equal(data["strict"], p["strict"]), "Different strict cohort")
        if "id" in data:
            require(np.array_equal(data["id"], src["id"]), "Mask order changed")
        for key in ("eligible_disjoint", "strict_disjoint"):
            m = data[key]
            require(
                m.dtype == np.bool_ and m.shape == p["all"].shape,
                "Invalid disjoint mask",
            )
            p[key] = m
        require(
            np.array_equal(p["strict_disjoint"], p["eligible_disjoint"] & p["strict"]),
            "Inconsistent masks",
        )
    return p


def tabulate(src, sc, scores, masks, names, summarize):
    result = {}
    for key, measure in scores.items():
        base = sc["A_" + key]
        require(
            np.isfinite(base).all() and np.isfinite(measure).all(),
            "Incomplete correlations",
        )
        result[key] = {}
        for label, m in masks.items():
            mesh = src["segment_idx"][m]
            if len(np.unique(mesh)) != 6:
                result[key][label] = {
                    "kept": len(mesh),
                    "unavailable": "Not all six surfaces are represented",
                }
                continue
            methods = {method: base[m, j] for j, method in enumerate(names)}
            methods["direct"] = measure[m]
            summary = summarize(src["xyz"][m], mesh, methods, PAIRS, draws=2000, seed=4)
            for left, right in PAIRS:
                t = summary["comparisons"][left + " minus " + right]
                delta = methods[left] - methods[right]
                t.update(
                    wins=int((delta > 0).sum()),
                    losses=int((delta < 0).sum()),
                    ties=int((delta == 0).sum()),
                    worst=float(delta.min()),
                    best=float(delta.max()),
                )
            result[key][label] = summary
    return result


def run(args):
    root = args.a5.resolve()
    folder = root / "texture-study"
    sys.path[:0] = [str(root), str(folder), str(folder / "io")]
    from coordinates import BATCH, frame
    from scrollphase.prior import apply_map
    from selection import NAMES, Maps
    from sparse_ct import Volume
    from stats.paired_blocks import summarize
    from texture.patch_ncc import patch_scores

    require(
        BATCH == 12 and tuple(NAMES) == ("relink", "ck", "average", "phase", "hybrid"),
        "Unexpected public texture implementation",
    )
    job = args.texture / "evaluation"
    cfg = verified_map(args.fit)
    src = read_npz(job / "centers.npz")
    old = read_npz(job / "scores.npz")
    check_cohort(src, old)
    masks = populations(src, args.masks)
    summary = json.loads((folder / "summary.json").read_bytes())
    for source in ("A", "B"):
        for key in METRICS:
            label = source + "_" + key
            for cohort, row in (("all", "main"), ("strict", "strict")):
                m = masks[cohort]
                for j, n in enumerate(NAMES):
                    v = np.mean(
                        [
                            old[label][m & (src["segment_idx"] == i), j].mean()
                            for i in range(6)
                        ]
                    )
                    np.testing.assert_allclose(
                        v,
                        summary["endpoints"][label][row]["means"][n],
                        atol=1e-8,
                        rtol=0,
                    )
    roots = {
        "cache": args.cache or args.texture / "ct",
        "parent_data": args.parent_data or args.texture / "unused",
        "ink_chunks": args.ink_chunks or args.texture / "unused",
    }
    a, c = (Volume(k, **roots) for k in ("A", "C"))
    maps = Maps(args.texture / "data")
    n = len(src["id"])
    scores = {key: np.full(n, np.nan) for key in METRICS}
    radius = 0.0
    worst = 0.0
    order = 0
    for start in range(0, n, BATCH):
        records = read_npz(job / "queries" / f"q{start:05}.npz")
        ix = records["rows"]
        require(
            np.array_equal(ix, np.arange(start, start + BATCH)),
            "Unexpected patch order",
        )
        points = frame(src, ix)
        np.testing.assert_array_equal(points, records["A"])
        b = maps.h.to_new(points.reshape(-1, 3), "point", None)
        np.testing.assert_allclose(b, records["B"].reshape(-1, 3), atol=1e-7, rtol=0)
        # Both fields receive precisely the same B coordinates in native XYZ.
        b = records["B"].reshape(-1, 3)
        hybrid = maps.sharp.old_to_new(b).reshape(points.shape)
        np.testing.assert_allclose(hybrid, records["hybrid"], atol=1e-7, rtol=0)
        refit = apply_map(cfg, b, inverse=True).reshape(points.shape)
        radius = max(radius, float(np.abs(refit - refit[:, 4:5, 8:9, 8:9, :]).max()))
        require(
            np.isfinite(refit).all() and radius <= 30,
            "Direct patch exceeds geometric support",
        )
        # Default strict interpolation rejects missing corners or out-of-grid queries.
        x = a.sample(points)
        checks = patch_scores(x, c.sample(hybrid))
        candidate = patch_scores(x, c.sample(refit))
        for key in METRICS:
            prior = old["A_" + key][ix, 4]
            np.testing.assert_allclose(checks[key], prior, atol=1e-7, rtol=0)
            worst = max(worst, float(np.abs(checks[key] - prior).max()))
            scores[key][ix] = candidate[key]
        order += len(ix)
        if start % 240 == 0:
            print("Rechecked", order, "of", n, flush=True)
    result = {
        "sample_ids_sha256": LOCK,
        "canonical_frozen_json": FIT,
        "locations": n,
        "points_per_route": n * 9 * 17 * 17,
        "max_abs_replayed_hybrid_error": worst,
        "max_direct_component_radius": radius,
        "metrics": tabulate(src, old, scores, masks, NAMES, summarize),
    }
    args.out.mkdir(exist_ok=True, parents=True)
    (args.out / "texture_summary.json").write_text(
        json.dumps(result, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    np.savez(args.out / "private_scores.npz", id=src["id"], **scores)
    print("Equal-mesh means", result["metrics"]["V"]["all"]["means"])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--a5", type=Path, default=Path(__file__).resolve().parents[1])
    p.add_argument("--fit", type=Path, required=True)
    p.add_argument(
        "--texture",
        type=Path,
        required=True,
        help="Private work directory of texture-study/run_image.py",
    )
    p.add_argument("--out", type=Path, required=True)
    p.add_argument(
        "--masks", type=Path, help="Optional texture_masks.npz from overlap.py"
    )
    for name in ("cache", "parent-data", "ink-chunks"):
        p.add_argument("--" + name, type=Path)
    start = time.perf_counter()
    run(p.parse_args())
    print("Texture replay seconds", round(time.perf_counter() - start, 3))
