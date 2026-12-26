"""Recalculate stored measurements and paired intervals without using either prediction routine."""

from __future__ import annotations

import argparse
import csv
import json
import os
import statistics
from pathlib import Path

for key in (
    "OPENBLAS_NUM_THREADS",
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "BLIS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ[key] = "2"

import numpy as np
from fit_bend import environment, groups, require, write_json
from scipy.interpolate import RBFInterpolator
from scipy.spatial.distance import cdist


def read(path):
    with path.open("r", encoding="utf8", newline="") as f:
        return list(csv.DictReader(f))


def close(a, b, tol=1e-9):
    if abs(float(a) - float(b)) > tol or not np.isfinite([float(a), float(b)]).all():
        raise ValueError(f"Expected {b}, obtained {a}")


def exact_interval(difference, bands):
    # Independent weighted order statistics. The primary uses literal repetition.
    random = np.random.default_rng(1447)
    draws = random.integers(24, size=(10000, 24))
    weights = np.zeros((len(draws), 24), dtype=np.int16)
    np.add.at(weights, (np.arange(len(draws))[:, None], draws), 1)
    order = np.argsort(difference)
    cumulative = weights[:, bands[order]].cumsum(axis=1, dtype=np.int16)
    n = cumulative[:, -1:]
    require((n > 0).all(), "Empty bootstrap replicate")
    a = (cumulative <= (n - 1) // 2).sum(1)
    b = (cumulative <= n // 2).sum(1)
    med = (difference[order[a]] + difference[order[b]]) / 2
    stats = statistics.quantiles(med, n=40, method="inclusive")
    return stats[0], stats[-1]


def independent_masks(repo, direct):
    sites = json.loads((repo / "sites.json").read_bytes())
    active = {i: r for i, r in enumerate(sites) if r["split"] in ("eval", "reserve")}
    excluded = {}
    if direct:
        footprints = json.loads((direct / "footprints.json").read_bytes())
        for label, scales in (("exclude_native", (1,)), ("exclude_1_2_8", (1, 2, 8))):
            bad = set()
            for frame, scale, lower, upper in footprints:
                if scale not in scales:
                    continue
                key = {"b": "sharp", "c": "dec"}[frame]
                lo = [a * scale for a in lower[::-1]]
                hi = [a * scale for a in upper[::-1]]
                for ix, r in active.items():
                    if all(
                        max(64 * p, a) < min(64 * (p + 1), b)
                        for p, a, b in zip(r[key], lo, hi, strict=True)
                    ):
                        bad.add(ix)
            excluded[label] = bad
    return active, excluded


def test(args):
    _, fit = environment(args.repo, args.source)
    all_sites, excluded = independent_masks(args.repo, args.direct)
    refs = {}
    for split in ("eval", "reserve"):
        path = args.repo / "results" / (split + ".jsonl")
        for record in map(json.loads, path.read_bytes().splitlines()):
            if record["source"] == "sharp":
                i = record["site_index"]
                require(i in all_sites and i not in refs, "Bad global site ID")
                require(
                    record["source_block_xyz"] == all_sites[i]["sharp"]
                    and record["target_block_xyz"] == all_sites[i]["dec"],
                    "Invalid block identity",
                )
                refs[i] = record
    eligibility = read(args.scores / "attempts.csv")
    require(
        len(eligibility) == len(refs) == len(all_sites) == 528,
        "Incorrect attempt count",
    )
    masks = {}
    for row in eligibility:
        i = int(row["site"])
        require(
            row["status"] == refs[i]["status"]
            and row["split"] == all_sites[i]["split"],
            "Changed attempts",
        )
        for name, bad in excluded.items():
            require(int(row[name]) == int(i not in bad), "Bad exclusion decision")
        if row["status"] != "ok":
            continue
        for name in ("all", *excluded.keys()):
            if int(row[name]):
                masks.setdefault((row["split"], name), []).append(i)
    if args.direct:
        for name, a, b in (("exclude_native", 314, 174), ("exclude_1_2_8", 240, 139)):
            require(
                (len(masks["eval", name]), len(masks["reserve", name])) == (a, b),
                "Inconsistent retained sites",
            )
    accepted = sorted(i for i, r in refs.items() if r["status"] == "ok")
    require(len(accepted) == 494, "Wrong FFT count")
    x, y = [
        np.array([refs[i][col] for i in accepted])
        for col in ("source_xyz", "target_xyz")
    ]
    raw = read(args.scores / "private_distances.csv")
    details = {(r["group"], int(r["site"])): r for r in raw}
    require(len(raw) == len(details), "Duplicated score rows")
    settings = {r["group"]: r for r in read(args.scores / "fit_settings.csv")}
    require(len(settings) * len(accepted) == len(raw), "Omitted score rows")
    max_err, calculations = {}, 0
    for group in groups(args.repo, args.direct, fit):
        record = settings[group.name]
        require(group.digest() == record["input_sha256"], "Inconsistent inputs")
        with np.load(args.fits / (group.name + ".npz"), allow_pickle=False) as arrays:
            keep = arrays["keep"]
            close(float(arrays["stiffness"]), record["stiffness"])
        require(
            len(keep) == int(record["supplied"])
            and int(keep.sum()) == int(record["retained"]),
            "Bad retained count",
        )
        b, c = group.b[keep], group.c[keep]
        # In the presence of a degree-one polynomial, a global affine trend is reproduced
        # exactly. This lets us fit raw C values with SciPy and verify both residual solvers.
        center = b.mean(axis=0)
        radius = np.linalg.norm(b - center, axis=1).max()
        s = float(record["stiffness"])
        bend = RBFInterpolator(
            (b - center) / radius, c, kernel="linear", smoothing=s, degree=1
        )
        pred = {"bend": bend((x - center) / radius)}
        spacing = np.array([0.001, 0.001, 0.002])

        def uniform(signal, labels, smooth, spacing=spacing):
            return RBFInterpolator(
                signal * spacing,
                labels,
                kernel="thin_plate_spline",
                smoothing=smooth,
                degree=1,
            )(x * spacing)

        pred["uniform"] = uniform(b, c, 0.15)
        c0 = c.mean(axis=0)
        pred["affine"] = (
            c0 + (x - center) @ np.linalg.lstsq(b - center, c - c0, rcond=None)[0]
        )
        if group.name == "dense4429":
            pred["weighted"] = uniform(
                group.b, group.c, 0.15 * np.clip((0.9 / group.cc) ** 4, 0.8, 4.0)
            )
        if not keep.all() and not group.name.startswith("draw"):
            pred["uniform_all"] = uniform(group.b, group.c, 0.15)
        checks = {k: np.sqrt(np.sum((v - y) ** 2, axis=1)) for k, v in pred.items()}
        checks["nearest_B"] = np.min(cdist(x, b), axis=1)
        for col, v in checks.items():
            expected = np.array([float(details[group.name, i][col]) for i in accepted])
            error = float(abs(expected - v).max())
            max_err[col] = max(error, max_err.get(col, 0.0))
            require(
                error <= 1.0e-7,
                f"Independent check failed for {group.name}, {col}: {error}",
            )
            calculations += len(v)
    for row in read(args.scores / "performance.csv"):
        chosen = masks[row["split"], row["population"]]
        vals = [float(details[row["group"], i][row["method"]]) for i in chosen]
        close(row["n"], len(vals))
        close(row["median"], statistics.median(vals))
        close(row["p90"], statistics.quantiles(vals, n=10, method="inclusive")[8])
        close(row["maximum"], max(vals))
        close(row["gt1"], sum(v > 1 for v in vals))
        close(row["gt2"], sum(v > 2 for v in vals))
        close(row["worst_site"], chosen[vals.index(max(vals))])
    paired = read(args.scores / "paired.csv")
    count = 0
    for rec in paired:
        indices = masks[rec["split"], rec["population"]]

        def scores(method, rec=rec, indices=indices):
            if rec["group"].startswith("change_"):
                g, k = method, rec["group"][len("change_") :]
            else:
                g, k = rec["group"], method
            return np.array([float(details[g, i][k]) for i in indices])

        delta = scores(rec["baseline"]) - scores(rec["comparison"])
        labels = np.array([all_sites[i]["band"] for i in indices])
        close(rec["median_gain"], statistics.median(delta))
        close(rec["wins"], sum(v > 1.0e-8 for v in delta))
        close(rec["losses"], sum(v < -1.0e-8 for v in delta))
        close(rec["ties"], sum(abs(v) <= 1.0e-8 for v in delta))
        close(
            rec["positive_bands"],
            sum(statistics.median(delta[labels == i]) > 1.0e-8 for i in set(labels)),
        )
        close(rec["max_worsening"], max(0.0, -min(delta)))
        if rec["low"]:
            low, high = exact_interval(delta, labels)
            close(rec["low"], low)
            close(rec["high"], high)
            count += 1
    checks = {
        "fit_groups": len(settings),
        "eligible": len(accepted),
        "attempted": len(all_sites),
        "pairs": len(paired),
        "intervals": count,
        "scalar_recomputations": calculations,
        "max_independent_delta": max_err,
        "excluded": {k: len(v) for k, v in excluded.items()},
    }
    print(json.dumps(checks, indent=2))
    if args.out:
        write_json(args.out, checks)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--repo", type=Path, default=Path.cwd())
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--direct", type=Path)
    p.add_argument("--fits", type=Path, required=True)
    p.add_argument("--scores", type=Path, required=True)
    p.add_argument("--out", type=Path)
    test(p.parse_args())
