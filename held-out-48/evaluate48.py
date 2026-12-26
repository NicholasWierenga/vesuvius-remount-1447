"""External PHerc. 1447 local-correspondence replay, one CPU thread and no CT.

The inputs subcommand only acquires pinned reference files. Both reproduction
and scoring are offline. See README.md and the fixed PROTOCOL.md.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import os
import sys
from pathlib import Path

for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[name] = "1"

import numpy as np

HERE = Path(__file__).resolve().parent
PROTOCOL = "a42173c384819c8fef90716b7e8dd5f834510cc293618701f7b30b4ad5c6f303"
CK = "https://raw.githubusercontent.com/ckchmod/pherc1447-rescan/41f68c30369d59a1ebe22be5f2edf26c4bb0a126/"
REF = {
    "test.csv": (
        CK + "results/test.csv",
        "6aecfd5b21201ca65e745d5280f5dfb1ce35234593e4e589563d0737ace499fc",
    ),
    "metrics.json": (
        CK + "results/metrics.json",
        "1ceb4472683cf596e67aaf7440930db909edfa89f3f1b447761cbbaf1a0be674",
    ),
    "plan.json": (
        CK + "plan.json",
        "76b58e7d67f25bfa774a19ebbd03e4efd1053a205f4bacf17f949804bbe645de",
    ),
}
EXT = {
    "ck.json": "6f2be695c0bb6040f78a21cc8375caaf8f03fde798e24f059a5f96cf36b5b3b1",
    "relink.json": "61508ec3c0fcfc0e8135ed880f6bfd79240de1cce47598251270d8fe87f8c7e4",
    "relsharp.json": "0c1e5cfb413e819a5002851e073715855adb2bbb974a5bf007be1e885d78f893",
    "harmalign.py": "48972b17aeedac803744a433245c0e727c7f237ed5904912e283b671e79dd81a",
    "harm1447.json": "b95155b115e8734f158dc632a8ae637c946c3c74211edc85487aeed587b72e38",
}
LOCAL = {
    "sites.json": "ab4baaf2f4511ef0ecb99a5ffa8745847d6f8840e408f366837adffa6333be8b",
    "extra.json": "7dbc682937915adffb188bdea8ae76ba0d331a9337ae06237c321b1ad2aefae3",
    "scrollphase/pherc1447.npz": "a365cd8d197cea88b0f6e28e57b6d4ee916dcb63b812972df32a11f5f98513e1",
}
MODEL_SHA = "0f582a83128e2303ece3b4c8ea7f6a2b049d32ec7055920ea9acf5f9152067ae"
A, B, C = "20250521151220", "20261223155235", "20261223111419"
PITCH = 8.139
DRAWS, SEED = 20_000, 144748


def check(condition, message):
    if not condition:
        raise ValueError(message)


def verified(path, expected, *, normalize=False):
    data = path.read_bytes()
    if normalize:
        data = data.replace(b"\r\n", b"\n")
    check(
        hashlib.sha256(data).hexdigest() == expected,
        f"Checksum mismatch for {path.name}",
    )
    return data


def api(repo):
    verified(HERE / "PROTOCOL.md", PROTOCOL, normalize=True)
    verified(repo / "scrollphase/model.py", MODEL_SHA, normalize=True)
    for name, digest in LOCAL.items():
        verified(repo / name, digest)
    sys.path.insert(0, str(repo))
    from scrollphase import compare, model, prior

    for mod in (prior, compare, model):
        check(
            Path(mod.__file__).resolve().parent == repo / "scrollphase",
            "Unexpected module path",
        )
    for name, digest in EXT.items():
        check(compare.EXTERNAL[name][1] == digest, "Reference revisions differ")
    return prior, compare, model


def sources(compare):
    return {**REF, **{name: compare.EXTERNAL[name] for name in EXT}}


def inputs(cache, compare):
    import requests

    cache.mkdir(parents=True, exist_ok=True)
    for name, (url, expected) in sources(compare).items():
        path = cache / name
        if not path.exists():
            response = requests.get(url, timeout=(10, 45))
            response.raise_for_status()
            data = response.content
            check(
                hashlib.sha256(data).hexdigest() == expected,
                f"Unexpected content for {name}",
            )
            with path.open("xb") as f:
                f.write(data)
        verified(path, expected)
        print("Checked", name, expected)


def read_data(cache, compare):
    data = {
        name: verified(cache / name, digest)
        for name, (_, digest) in sources(compare).items()
    }
    rows = list(csv.DictReader(io.StringIO(data.pop("test.csv").decode("utf-8-sig"))))
    result = {
        name[:-5]: json.loads(raw)
        for name, raw in data.items()
        if name.endswith(".json")
    }
    plan = result["plan"]
    check(
        len(rows) == 48 and len(plan["test"]) == 48 and len(plan["train"]) == 76,
        "Unexpected external test design",
    )
    check(
        result["metrics"]["sites_scored"] == 48
        and result["metrics"]["fit_count"] == 76,
        "Unexpected published counts",
    )
    check(
        result["metrics"]["moving"].startswith(A + "-")
        and result["metrics"]["fixed"].startswith(C + "-"),
        "Published volume directions differ",
    )
    for key, target in [("ck", C), ("relink", A), ("relsharp", A), ("harm1447", A)]:
        check(
            result[key]["fixed_volume"].startswith(target + "-"),
            f"Wrong frame for {key}",
        )
    check(
        not result["relsharp"].get("deformation"), "A to B overlap proxy must be affine"
    )
    for i, (r, pair) in enumerate(zip(rows, plan["test"], strict=True)):
        check(int(r["site"]) == i + 1, "Wrong published stratum order")
        for frame, prefix in enumerate(("old", "new")):
            key = list(map(int, r[prefix + "_level_cell_zyx"].split("/")))
            check(
                [frame, *key] == pair[frame] and key[0] == 1, "CSV does not match plan"
            )
    for frame in (0, 1):
        training = {tuple(pair[frame][2:]) for pair in plan["train"]}
        testing = {tuple(v // 4 for v in pair[frame][2:]) for pair in plan["test"]}
        check(
            not training & testing, "External test and training share a level-3 parent"
        )
    p, q = [
        np.asarray([[float(r[name + "_" + a]) for a in "xyz"] for r in rows])
        for name in ("old", "new")
    ]
    ok = np.array([int(r["usable"]) == 1 for r in rows])
    check(np.isfinite(p).all() and np.isfinite(q).all(), "Non-finite correspondence")
    return result, rows, p, q, ok


def describe(d):
    quant = np.percentile(d, [50, 90, 100])
    return {
        "n": len(d),
        "median": float(quant[0]),
        "p90": float(quant[1]),
        "max": float(quant[2]),
        "mean": float(np.mean(d)),
        "rms": float(np.sqrt(np.mean(d * d))),
        "over_one": int((d > 1).sum()),
        "over_two": int((d > 2).sum()),
        "over_five": int((d > 5).sum()),
    }


def reproduce(prior, data, rows, x, y):
    """Check the external author's own A→C predictions before loading our weights."""
    published = data["metrics"]["distance_in_fixed_voxels"]
    summary = {}
    predicted = {}
    for key in ("affine", "spline"):
        q = (
            prior.affine(x, data["ck"]["transformation_matrix"])
            if key == "affine"
            else prior.apply_map(data["ck"], x)
        )
        d = np.linalg.norm(q - y, axis=1)
        filed = np.array([float(r[key + "_error"]) for r in rows])
        diff = float(np.max(np.abs(d - filed)))
        check(diff <= 0.00025, f"Published {key} row errors did not reproduce")
        actual = describe(d)
        expected = published[key]
        for metric in ("median", "p90", "max", "rms"):
            check(
                abs(actual[metric] - expected[metric]) <= 0.00025,
                f"Published {key} {metric} disagrees beyond coordinate rounding",
            )
        check(
            actual["over_five"] == expected["over_five"],
            f"Published {key} count differs",
        )
        summary[key] = {
            "published": expected,
            "replayed": actual,
            "max_abs_row_discrepancy": diff,
        }
        predicted[key] = q
    return summary, predicted["spline"]


def sampled_indices(strata, draws=DRAWS):
    """Resample whole occupied strata. Short groups have -1 padding, never a vote."""
    levels = np.unique(strata)
    blocks = [np.flatnonzero(strata == level) for level in levels]
    ids = np.full((len(blocks), max(map(len, blocks))), -1, dtype=np.int16)
    for i, block in enumerate(blocks):
        ids[i, : len(block)] = block
    selected = np.random.default_rng(SEED).integers(
        len(blocks), size=(draws, len(blocks))
    )
    return ids[selected].reshape(draws, -1)


def draw_quantiles(values, indices):
    """Linear median and p90 with heterogeneous site counts after spatial screening."""
    x = np.sort(np.append(values, np.nan)[indices], axis=1)
    n = np.sum(indices >= 0, axis=1)
    pos = (n[:, None] - 1) * np.array([0.5, 0.9])
    lo, hi = pos.astype(int), np.ceil(pos).astype(int)
    a, b = np.take_along_axis(x, lo, axis=1), np.take_along_axis(x, hi, axis=1)
    return a + (pos - lo) * (b - a)


def compare_subset(errors, keep):
    from overlap import ids

    # Upstream design.py appends four consecutive test cases per source depth stratum.
    strata = np.flatnonzero(keep) // 4
    n_strata = len(np.unique(strata))
    result = {
        "n": int(keep.sum()),
        "occupied_strata": n_strata,
        "excluded_ids": ids(~keep),
    }
    if not keep.any():
        return result
    e = {k: v[keep] for k, v in errors.items()}
    result["errors"] = {k: describe(v) for k, v in e.items()}
    intervals = n_strata >= 4
    if intervals:
        idx = sampled_indices(strata)
        draws = {k: draw_quantiles(v, idx) for k, v in e.items()}
    if n_strata >= 2:
        deletions = {
            k: np.stack(
                [np.percentile(v[strata != g], [50, 90]) for g in np.unique(strata)]
            )
            for k, v in e.items()
        }
    main = "scrollphase"
    result["paired"] = {}
    for name, base in e.items():
        if name == main:
            continue
        diff = e[main] - base
        row = {
            "delta_median": float(np.median(e[main]) - np.median(base)),
            "delta_p90": float(np.percentile(e[main], 90) - np.percentile(base, 90)),
            "median_paired_site_delta": float(np.median(diff)),
            "wins": int((diff < 0).sum()),
            "ties": int((diff == 0).sum()),
            "losses": int((diff > 0).sum()),
            "within_rounding_band": int((np.abs(diff) <= 0.0005).sum()),
        }
        if intervals:
            delta = draws[main] - draws[name]
            lo, hi = np.percentile(delta, [2.5, 97.5], axis=0)
            row["median_ci95"] = [float(lo[0]), float(hi[0])]
            row["p90_ci95"] = [float(lo[1]), float(hi[1])]
        if n_strata >= 2:
            delta = deletions[main] - deletions[name]
            row["median_leave_one_range"] = [
                float(delta[:, 0].min()),
                float(delta[:, 0].max()),
            ]
            row["p90_leave_one_range"] = [
                float(delta[:, 1].min()),
                float(delta[:, 1].max()),
            ]
        result["paired"][name] = row
    return result


def score(repo, cache, prior, compare, model, data, p, q, ok, ckhat):
    from overlap import ids, screening

    groups, overlap = screening(repo, data, prior)
    full = model.load_model("PHerc1447")
    sharp = model.load_model("PHerc1447-sharp")
    check(
        (full.old_id, sharp.old_id, full.new_id, sharp.new_id) == (A, B, C, C),
        "Unexpected registration frames",
    )
    check(data["harm1447"]["fit"]["fine"]["version"] == 2, "HARMOS v2 is required")
    # Only the pinned, pre-reviewed HARMOS point transform is imported.
    external = compare.import_pinned("_external_48_harmos", cache / "harmalign.py")
    h = external.Transform(cache / "harm1447.json")
    relhat = prior.apply_map(data["relink"], p, inverse=True)
    pred = {
        "scrollphase": full.old_to_new(p),
        "ckchmod": ckhat,
        "scroll_relink": relhat,
        "coordinate_mean": (ckhat + relhat) * 0.5,
        "harmos_then_scrollphase": sharp.old_to_new(h(p, back=False, normal=None)),
    }
    exclusions = {"reference_flagged": ids(~ok)}
    valid = ok.copy()
    for key, coords in {"reference": q, **pred}.items():
        check(coords.shape == q.shape, f"Wrong prediction dimensions for {key}")
        good = np.all(
            np.isfinite(coords)
            & (coords >= 0)
            & (coords <= (np.asarray(full.new_shape[::-1]) - 1)),
            axis=1,
        )
        exclusions[key + "_invalid"] = ids(~good)
        valid &= good
    errors = {name: np.linalg.norm(v - q, axis=1) for name, v in pred.items()}
    return {
        "protocol_sha256": PROTOCOL,
        "model_sha256_lf": MODEL_SHA,
        "local_sha256": LOCAL,
        "external_sha256": {k: v[1] for k, v in sources(compare).items()},
        "source": A,
        "via": B,
        "target": C,
        "target_micrometers_per_voxel": PITCH,
        "units": "native C voxels, Euclidean distance to automated CT match",
        "paired_sign": "ScrollPhase minus comparator. Negative means smaller discrepancy.",
        "bootstrap": {
            "draws": DRAWS,
            "seed": SEED,
            "unit": "whole occupied depth stratum",
            "design": "four consecutive rows per stratum, twelve strata before screening",
        },
        "all_rows": len(ok),
        "dropped": ids(~valid),
        "exclusions": exclusions,
        "overlap": overlap,
        "subsets": {
            group: compare_subset(errors, keep & valid)
            for group, keep in groups.items()
        },
    }


def compare_report(actual, expected, path="root"):
    """Require the same site IDs, counts and methods, allowing small float drift."""
    if isinstance(expected, dict):
        check(
            isinstance(actual, dict) and set(actual) == set(expected),
            f"Keys differ at {path}",
        )
        for k, v in expected.items():
            compare_report(actual[k], v, path + "." + k)
    elif isinstance(expected, list):
        check(
            isinstance(actual, list) and len(actual) == len(expected),
            f"Length differs at {path}",
        )
        for i, (a, b) in enumerate(zip(actual, expected, strict=True)):
            compare_report(a, b, f"{path}[{i}]")
    elif isinstance(expected, float):
        check(
            isinstance(actual, (float, int)) and abs(actual - expected) <= 1e-7,
            f"Numeric mismatch at {path}",
        )
    else:
        check(actual == expected, f"Value differs at {path}")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("action", choices=["inputs", "reproduce", "score"])
    cli.add_argument(
        "--repo", type=Path, default=HERE.parent, help="Trusted ScrollPhase checkout"
    )
    cli.add_argument(
        "--cache", type=Path, required=True, help="Separate local reference directory"
    )
    cli.add_argument(
        "--out", type=Path, help="New JSON file, otherwise print to stdout"
    )
    cli.add_argument(
        "--verify",
        action="store_true",
        help="Compare all results to the checked-in report",
    )
    args = cli.parse_args()
    if args.verify and args.action != "score":
        cli.error("--verify requires score")
    repo, cache = args.repo.resolve(), args.cache.resolve()
    prior, compare, model = api(repo)
    if args.action == "inputs":
        check(
            not cache.is_relative_to(repo) and not cache.is_relative_to(HERE),
            "Keep third-party inputs outside the source directories",
        )
        inputs(cache, compare)
        return
    data, rows, p, q, ok = read_data(cache, compare)
    baseline, ckhat = reproduce(prior, data, rows, p, q)
    result = {"reproduction": baseline}
    if args.action == "score":
        result.update(score(repo, cache, prior, compare, model, data, p, q, ok, ckhat))
    if args.verify:
        compare_report(result, json.loads((HERE / "results.json").read_bytes()))
        print(
            "Verified all screening, baseline, paired and sensitivity results.",
            file=sys.stderr,
        )
    text = json.dumps(result, indent=2, allow_nan=False) + "\n"
    if args.out:
        with args.out.open("x", encoding="utf8", newline="\n") as f:
            f.write(text)
    else:
        print(text, end="")


if __name__ == "__main__":
    main()
