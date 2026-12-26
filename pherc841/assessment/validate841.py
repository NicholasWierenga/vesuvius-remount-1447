"""Independent numerical checks on the frozen scorer and its published summary tables."""
from __future__ import annotations

import os
for k in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[k] = "1"

import argparse
from pathlib import Path
from collections import Counter
import csv
import json
import statistics
import numpy as np
from scipy.ndimage import gaussian_filter, map_coordinates

from hashlib import sha256
from fft841 import measure


def require(ok, message):
    if not ok:
        raise ValueError(message)


def digest(path):
    return sha256(path.read_bytes()).hexdigest()


HERE = Path(__file__).resolve().parent


def orientation_fixture():
    """True affine on an independently sampled synthetic texture, no real test images."""
    rng = np.random.default_rng(841123)
    image = gaussian_filter(rng.standard_normal((160, 160, 160)), .8)
    image = 125 + 32 * image / image.std()
    grid = np.indices((64, 64, 64))[::-1].reshape(3, -1).T

    def sample(p):
        values = map_coordinates(image, p[:, ::-1].T, order=3)
        return np.rint(values).clip(1, 254).astype("u1").reshape((64, 64, 64))

    target = sample(grid + 48)
    # Orientation and pitch of the original fixture, inverse R2 linear part divided by four.
    linear = np.array([
        [0.9748417429697606, -0.00254113496492439, -0.00036636715206880393],
        [0.00234230989001126, 0.9747848890976758, 0.0005631529980879833],
        [-0.0009440572782077277, -0.0006796338880973198, 0.9744139738943451]])
    origin_d = np.array([1600., 2496., 13696.])
    origin_f = np.array([1664., 2560., 704.])
    records = []
    for lag in ([0, 0, 0], [14.8, -13.2, 9.15], [-21.3, 11.6, -24.3], [31.6, -9.3, 5.9]):
        source = sample((grid - 31.5) @ linear.T + 79.5 + lag)
        test = measure(source, target, origin_d, origin_f, linear)
        require(test["status"] == "ok", "Known synthetic correspondence rejected")
        actual = 4 * np.asarray(test["target_xyz"]) + 1.5
        offset = np.asarray(test["source_xyz"]) - origin_d - 31.5
        expected = 4 * (origin_f + 31.5 + lag + linear @ offset) + 1.5
        err = float(np.linalg.norm(actual - expected))
        require(err < .5, "Coordinate orientation or conversion failed")
        records.append(dict(planted_F2_xyz=lag, estimated_F2_xyz=test["lag_xyz"], discrepancy_F0=err))
    return records


def brute_intervals(gains, bands):
    """Literal repetition of paired site rows in each random draw of 12 bands."""
    draws = np.random.default_rng(841).integers(0, 12, size=(10000, 12))
    groups = [np.flatnonzero(bands == b) for b in range(12)]
    sizes = np.array([len(g) for g in groups])[draws].sum(axis=1)
    medians = np.full((len(draws), gains.shape[1]), np.nan)
    for n in np.unique(sizes):
        if not n:
            continue
        indices = np.flatnonzero(sizes == n)
        for start in range(0, len(indices), 512):
            batch = indices[start:start + 512]
            chosen = np.stack([np.concatenate([groups[b] for b in draws[i]]) for i in batch])
            medians[batch] = np.median(gains[chosen], axis=1)
    return int((sizes == 0).sum()), np.nanquantile(medians, [.025, .975], axis=0)


def table(path):
    with path.open(encoding="utf8", newline="") as f:
        return list(csv.DictReader(f))


def close(row, key, v):
    require(abs(float(row[key]) - float(v)) < 1e-9, f"Mismatch for {row['method']} {key}")


def keep(row, population, distance):
    matched, grid = row["status"] == "ok", row["grid_status"] == "ok"
    good = row.get("reference_complete") == "True"
    grid_good = row.get("grid_complete") == "True"
    confirm = row.get("confirmed") == "True"
    if population == "primary":
        return matched if distance else grid
    if population == "common_primary":
        return matched and grid
    if population == "full_support":
        return good if distance else grid_good
    if population == "common_full_support":
        return good and grid_good
    if population == "confirmed_reference":
        return confirm
    if population == "confirmed_and_complete_grid":
        return confirm and grid_good
    if population == "atlas_clearance":
        return row["atlas_far"] == "True" and (matched if distance else grid)
    raise ValueError(population)


def verify(folder):
    checksum = folder / "checksums.json"
    if checksum.exists():
        for filename, expected in json.loads(checksum.read_bytes()).items():
            require(digest(folder / filename) == expected, "Output changed")
    results = table(folder / "results.csv")
    coverage = json.loads((folder / "coverage.json").read_bytes())
    intervals, groups = 0, 0
    for split in coverage:
        rows = table(folder / f"{split}_scores.csv")
        require(len(rows) == {"eval": 144, "reserve": 96, "dev": 24}[split], "Wrong attempt count")
        for k in ("status", "grid_status"):
            require(dict(Counter(r[k] for r in rows)) == coverage[split]["reasons"][k], "Exclusion counts differ")
        subsets = {(r["population"], r["endpoint"]) for r in results if r["split"] == split}
        for population, endpoint in sorted(subsets):
            distance = endpoint == "distance"
            suffix = "_F0" if distance else "_r"
            tol = 1e-8 if distance else 1e-12
            subset = [r for r in rows if keep(r, population, distance)]
            stats = [r for r in results if (r["population"], r["split"], r["endpoint"]) ==
                     (population, split, endpoint)]
            groups += 1
            require(all(int(row["n"]) == len(subset) for row in stats), "Subset count changed")
            if not subset:
                continue
            candidate = np.array([float(r["candidate" + suffix]) for r in subset])
            comparisons, values = [], []
            for row in stats:
                x = [float(r[row["method"] + suffix]) for r in subset]
                close(row, "median", statistics.median(x))
                quantile = (statistics.quantiles(x, n=10, method="inclusive")[8 if distance else 0]
                            if len(x) > 1 else x[0])
                close(row, "p90" if distance else "p10", quantile)
                close(row, "maximum" if distance else "minimum", max(x) if distance else min(x))
                if distance:
                    close(row, "median_um", statistics.median(x) * 2.403)
                    for k in (1, 2, 4):
                        close(row, f"gt{k}", sum(v > k for v in x))
                if row["method"] != "candidate":
                    gain = (np.array(x) - candidate) * (1 if distance else -1)
                    close(row, "candidate_wins", sum(gain > tol))
                    close(row, "candidate_losses", sum(gain < -tol))
                    close(row, "ties", sum(abs(gain) <= tol))
                    close(row, "paired_gain", statistics.median(gain))
                    comparisons.append(row)
                    values.append(gain)
            bands = np.asarray([int(r["band"]) for r in subset])
            if len(subset) >= 10 and len(set(bands)) >= 4:
                empty, endpoints = brute_intervals(np.stack(values, axis=1), bands)
                for row, (a, b) in zip(comparisons, endpoints.T, strict=True):
                    close(row, "empty_draws", empty)
                    close(row, "gain_lo", a)
                    close(row, "gain_hi", b)
                    intervals += 1
    return dict(rows=len(results), split_endpoint_groups=groups, independent_interval_checks=intervals)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path)
    ap.add_argument("--scores", type=Path, default=HERE / "evidence")
    args = ap.parse_args()
    report = dict(orientation=orientation_fixture(), summary=verify(args.scores))
    if args.out:
        with args.out.open("x", encoding="utf8", newline="\n") as f:
            f.write(json.dumps(report, allow_nan=False, indent=2) + "\n")
    print(json.dumps(report, indent=2))
