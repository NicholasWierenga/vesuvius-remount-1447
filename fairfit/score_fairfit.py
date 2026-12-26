"""Score the fixed-landmark comparison against existing PHerc. 1447 FFT records.

Run fit_bend.py first. Use a new private output directory. This is retrospective.
"""

from __future__ import annotations

import os

for name in (
    "OMP_NUM_THREADS",
    "OPENBLAS_NUM_THREADS",
    "MKL_NUM_THREADS",
    "BLIS_NUM_THREADS",
    "NUMEXPR_NUM_THREADS",
):
    os.environ[name] = "2"

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np
from fit_bend import environment, groups, load_fit, require, verify, write_json
from scipy.spatial import cKDTree

EVIDENCE = {
    "scrollphase/pherc1447.npz": "a365cd8d197cea88b0f6e28e57b6d4ee916dcb63b812972df32a11f5f98513e1",
    "results/eval.jsonl": "a2b1f95a6c73626112c12afd2d0f370c106b9d4c12b51504342ee584e7aec92a",
    "results/reserve.jsonl": "cc6274fd01193dd72906404801f690ea88e4b508bcef6e0d9ae81f838c3136d8",
    "results/eval_errors.csv": "0c4cda95395cb80f9497e5e2cee5ab890154b691368ed5cc008c7240ab138312",
    "results/reserve_errors.csv": "e7c7c01eda84e64f12ec71bb817eb9b5372ed96817c895c975a449dc54b8fab6",
}
SPLITS = {"eval": (336, 319), "reserve": (192, 175)}
TOL = 1.0e-8


def write_table(path, records):
    headers = list(dict.fromkeys(k for row in records for k in row))
    with path.open("x", encoding="utf8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=headers, lineterminator="\n")
        writer.writeheader()
        writer.writerows(records)


def read_table(path):
    with path.open(encoding="utf8", newline="") as f:
        return list(csv.DictReader(f))


def exposure(rows, direct):
    masks = {"all": np.ones(len(rows), bool)}
    if not direct:
        return masks
    reads = json.loads((direct / "footprints.json").read_bytes())
    hit = {}
    for scale in (1, 2, 8, 32):
        overlaps = np.zeros(len(rows), dtype=bool)
        for letter, name in (("b", "source_block_xyz"), ("c", "target_block_xyz")):
            a = 64 * np.array([r[name] for r in rows])[:, None, :]
            boxes = (
                np.array(
                    [
                        [lo[::-1], hi[::-1]]
                        for frame, k, lo, hi in reads
                        if frame == letter and k == scale
                    ]
                )
                * scale
            )
            overlaps |= (
                ((a < boxes[:, 1]) & (boxes[:, 0] < a + 64)).all(axis=2).any(axis=1)
            )
        hit[scale] = overlaps
    require(hit[32].all(), "Unexpected preview trace")
    masks["exclude_native"] = ~hit[1]
    masks["exclude_1_2_8"] = ~(hit[1] | hit[2] | hit[8])
    return masks


def evidence(repo, direct):
    verify(repo, EVIDENCE)
    rows, archived = [], []
    for split, (n, accepted) in SPLITS.items():
        path = repo / "results" / (split + ".jsonl")
        refs = [
            r
            for r in map(json.loads, path.read_bytes().splitlines())
            if r["source"] == "sharp"
        ]
        require(
            len(refs) == n and len({r["site_index"] for r in refs}) == n,
            "Unplanned test-site count",
        )
        require(
            sum(r["status"] == "ok" for r in refs) == accepted,
            "Unexpected FFT acceptance count",
        )
        require(
            all(r["split"] == split and r["target"] == "dec" for r in refs),
            "Incorrect frame",
        )
        require(
            Counter(r["band"] for r in refs) == {k: n // 24 for k in range(24)},
            "Unexpected bands",
        )
        scores = {
            int(r["site_index"]): r
            for r in read_table(repo / "results" / (split + "_errors.csv"))
            if r["source"] == "sharp"
        }
        for r in refs:
            original = scores[r["site_index"]]
            require(r["status"] == original["status"], "Archived acceptance mismatch")
            if r["status"] == "ok":
                archived.append(float(original["scrollphase"]))
        rows.extend(refs)
    masks = exposure(rows, direct)
    ok = np.array([r["status"] == "ok" for r in rows])
    accepted = [r for r in rows if r["status"] == "ok"]
    x, y = [
        np.asarray([r[key] for r in accepted], float)
        for key in ("source_xyz", "target_xyz")
    ]
    from scrollphase.model import load_model

    pred = load_model("PHerc1447-sharp").old_to_new(x)
    np.testing.assert_allclose(
        np.linalg.norm(pred - y, axis=1), archived, rtol=0, atol=1e-8
    )
    eligibility = []
    for i, r in enumerate(rows):
        eligibility.append(
            dict(
                split=r["split"],
                site=r["site_index"],
                band=r["band"],
                status=r["status"],
                **{name: int(a[i]) for name, a in masks.items()},
            )
        )
    return eligibility, ok, x, y, pred


def continuous(fit, b, c, cc, x):
    a, displacement = fit.fit_smooth(b, c, cc, legacy=False)
    return x @ a[:3] + a[3] + displacement(x)


def evaluate(data, trained, keep, fit, x, y, released, direct):
    pred = {"bend": trained.backward(x[:, ::-1])[:, ::-1]}
    b, c = data.b[keep], data.c[keep]
    if data.name == "direct216":
        from scrollphase.prior import apply_map

        archived = json.loads((direct / "frozen.json").read_bytes())
        external = apply_map(archived, x, inverse=True)
        np.testing.assert_allclose(pred["bend"], external, atol=1e-7, rtol=0)
    pred["uniform"] = continuous(fit, b, c, np.full(len(b), 0.9), x)
    coef = np.linalg.lstsq(np.c_[b, np.ones(len(b))], c, rcond=None)[0]
    pred["affine"] = x @ coef[:3] + coef[3]
    if data.name == "dense4429":
        pred["weighted"] = continuous(fit, data.b, data.c, data.cc, x)
        pred["lattice"] = released
    if not keep.all() and not data.name.startswith("draw"):
        pred["uniform_all"] = continuous(
            fit, data.b, data.c, np.full(len(data.b), 0.9), x
        )
    for k, p in pred.items():
        require(p.shape == y.shape and np.isfinite(p).all(), f"Bad prediction for {k}")
    errors = {k: np.linalg.norm(p - y, axis=1) for k, p in pred.items()}
    distances = cKDTree(b).query(x, workers=1)[0]
    return errors, distances, pred


def interval(delta, bands):
    # Batch literal resampling of entire bands. Identical seed for every contrast.
    groups = [np.flatnonzero(bands == k) for k in range(24)]
    draws = np.random.default_rng(1447).integers(0, 24, size=(10_000, 24))
    lengths = np.asarray([len(arr) for arr in groups])[draws].sum(1)
    require((lengths > 0).all(), "Empty band draw")
    observed = np.empty(len(draws))
    for size in np.unique(lengths):
        ix = np.flatnonzero(lengths == size)
        selected = np.array([np.concatenate([groups[k] for k in draws[i]]) for i in ix])
        observed[ix] = np.median(delta[selected], axis=1)
    return [float(v) for v in np.quantile(observed, [0.025, 0.975])]


def distribution(base, values, ids):
    worst = int(values.argmax())
    return dict(
        **base,
        median=float(np.median(values)),
        p90=float(np.quantile(values, 0.90)),
        gt1=int(sum(values > 1)),
        gt2=int(sum(values > 2)),
        maximum=float(values[worst]),
        worst_site=int(ids[worst]),
    )


def contrast(base, first, second, values, bands, ids, bootstrap=True):
    # Positive paired reduction means that the second method has a smaller distance.
    delta = values[first] - values[second]
    per_band = [float(np.median(delta[bands == k])) for k in np.unique(bands)]
    j = int(delta.argmin())
    record = dict(
        **base,
        baseline=first,
        comparison=second,
        median_gain=float(np.median(delta)),
        wins=int(sum(delta > TOL)),
        ties=int(sum(abs(delta) <= TOL)),
        losses=int(sum(delta < -TOL)),
        occupied_bands=len(per_band),
        positive_bands=sum(d > TOL for d in per_band),
        max_worsening=max(0.0, float(-delta[j])),
        worst_site=int(ids[j]) if delta[j] < 0 else None,
    )
    if bootstrap:
        record["low"], record["high"] = interval(delta, bands)
    return record


def stratum(eligibility, ok):
    for split in SPLITS:
        which = np.array([r["split"] == split for r in eligibility])
        for mask in ("all", "exclude_native", "exclude_1_2_8"):
            if mask not in eligibility[0]:
                continue
            use = which & np.array([bool(r[mask]) for r in eligibility])
            base = {
                "split": split,
                "population": mask,
                "attempts": int(use.sum()),
                "n": int((use & ok).sum()),
            }
            yield base, use[ok]


def run(args):
    bend, fit = environment(args.repo, args.source)
    data = list(groups(args.repo, args.direct, fit))
    receipts = json.loads((args.fits / "fits.json").read_bytes())
    require(
        len(data) == len(receipts), "Use the same input sets during fitting and scoring"
    )
    eligibility, ok, x, y, released = evidence(args.repo, args.direct)
    ids, bands = [np.array([r[k] for r in eligibility])[ok] for k in ("site", "band")]
    splits = np.array([r["split"] for r in eligibility])[ok]
    args.out.mkdir(parents=True, exist_ok=False)
    write_table(args.out / "attempts.csv", eligibility)
    performance, paired, diagnostics, details, history = [], [], [], [], []
    retained = {}
    for group, rec in zip(data, receipts, strict=True):
        name = group.name
        fitted, keep = load_fit(bend, group, args.fits, rec)
        errors, closest, pred = evaluate(
            group, fitted, keep, fit, x, y, released, args.direct
        )
        draw = name.startswith("draw")
        if not draw:
            retained[name] = errors
        history.append(
            {
                k: rec[k]
                for k in ("group", "supplied", "retained", "stiffness", "input_sha256")
            }
        )
        for i in range(len(x)):
            details.append(
                dict(
                    group=name,
                    split=splits[i],
                    site=int(ids[i]),
                    band=int(bands[i]),
                    nearest_B=float(closest[i]),
                    **{k: float(v[i]) for k, v in errors.items()},
                )
            )
        for p, use in stratum(eligibility, ok):
            if draw and p["population"] != "all":
                continue
            base = dict(group=name, **p)
            sub = {k: v[use] for k, v in errors.items()}
            for key, vals in sub.items():
                performance.append(
                    distribution({**base, "method": key}, vals, ids[use])
                )
            compare = [("bend", "uniform")]
            if name == "dense4429":
                compare += [
                    ("bend", "weighted"),
                    ("bend", "lattice"),
                    ("uniform", "weighted"),
                    ("weighted", "lattice"),
                ]
            if "uniform_all" in sub:
                compare.append(("bend", "uniform_all"))
            for left, right in compare:
                paired.append(
                    contrast(base, left, right, sub, bands[use], ids[use], not draw)
                )
            geom = dict(
                **base,
                median_B=float(np.median(closest[use])),
                p90_B=float(np.quantile(closest[use], 0.90)),
            )
            if name == "dense4429":
                diff = np.linalg.norm(
                    pred["weighted"][use] - pred["lattice"][use], axis=1
                )
                geom.update(
                    lattice_delta_median_C=float(np.median(diff)),
                    lattice_delta_max_C=float(diff.max()),
                )
            diagnostics.append(geom)
        print("Scored", name, flush=True)
    if args.direct:
        for p, use in stratum(eligibility, ok):
            for method in ("bend", "uniform"):
                paired.append(
                    contrast(
                        dict(group="change_" + method, **p),
                        "direct216",
                        "dense4429",
                        {k: v[method][use] for k, v in retained.items()},
                        bands[use],
                        ids[use],
                    )
                )
    spread = []
    for split in SPLITS:
        for method in ("bend", "uniform", "affine", "nearest_B", "paired_gain"):
            if method == "nearest_B":
                z = [
                    r["median_B"]
                    for r in diagnostics
                    if r["group"].startswith("draw") and r["split"] == split
                ]
            elif method == "paired_gain":
                z = [
                    r["median_gain"]
                    for r in paired
                    if r["group"].startswith("draw") and r["split"] == split
                ]
            else:
                z = [
                    r["median"]
                    for r in performance
                    if r["group"].startswith("draw")
                    and r["split"] == split
                    and r["method"] == method
                ]
            require(len(z) == 24, "Draw summary incomplete")
            spread.append(
                {
                    "split": split,
                    "quantity": method,
                    "draws": len(z),
                    "minimum": float(min(z)),
                    "q25": float(np.quantile(z, 0.25)),
                    "median": float(np.median(z)),
                    "q75": float(np.quantile(z, 0.75)),
                    "maximum": float(max(z)),
                }
            )
    write_table(args.out / "fit_settings.csv", history)
    write_table(args.out / "performance.csv", performance)
    write_table(args.out / "paired.csv", paired)
    write_table(args.out / "geometry.csv", diagnostics)
    write_table(args.out / "draw_summary.csv", spread)
    write_table(args.out / "private_distances.csv", details)
    write_json(
        args.out / "accounting.json",
        {
            "direct_inputs": bool(args.direct),
            "available_exclusions": bool(args.direct),
            "reasons": {
                s: dict(Counter(r["status"] for r in eligibility if r["split"] == s))
                for s in SPLITS
            },
            "attempted": len(ok),
            "accepted": int(ok.sum()),
            "splits": SPLITS,
            "groups": len(data),
        },
    )
    print("Completed retrospective comparison, no CT access.")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--repo", type=Path, default=Path.cwd())
    cli.add_argument("--source", type=Path, required=True)
    cli.add_argument(
        "--direct", type=Path, help="Optional private direct-fit directory"
    )
    cli.add_argument("--fits", type=Path, required=True, help="Output from fit_bend.py")
    cli.add_argument(
        "--out", type=Path, required=True, help="A new, private scoring directory"
    )
    run(cli.parse_args())
