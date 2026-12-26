"""Evaluate the locked PHerc. 841 fit on fixed point cohorts without model selection."""
from __future__ import annotations

import os
for name in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[name] = "1"

import argparse
import csv
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
import importlib
import json
from pathlib import Path
import sys


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, default=Path(__file__).resolve().parent.parent)
    parser.add_argument("--parameters", type=Path, help="Default is model.json in --model-dir")
    parser.add_argument("--out", type=Path, required=True, help="A new replay output directory")
    parser.add_argument("--full", action="store_true", help="Also remeasure the 240 native block pairs")
    parser.add_argument("--fetch", action="store_true", help="Allow native block downloads during --full")
    return parser.parse_args()


if __name__ == "__main__":
    # Make help available before any external data or scientific modules are required.
    options = arguments()

import numpy as np
from scipy.spatial import cKDTree

import pair841 as q
from access841 import digest, require, access_audit, observed, sealed_sites, SEALED
from controls841 import ATLAS, predictions
from reference841 import score, write_csv
from support841 import sensitivity, confirm_reference
from summary841 import save, F0_TOL


@lru_cache(maxsize=1)
def atlas_trees():
    review = q.DATA / "ericnyt_holdout.json"
    require(digest(review) == "abd84b9207ed894668a282b0c800578bb74796f49387f9532a2a427797bba232",
            "Unexpected atlas public controls")
    records = json.loads(review.read_bytes())["patches"]
    a = np.asarray([r["centre_zyx"][::-1] for r in records])
    b = np.asarray([r["fine_zyx"][::-1] for r in records])
    return cKDTree(np.vstack([a, ATLAS["fixed_landmarks"]])), cKDTree(q.f2(np.vstack([b, ATLAS["moving_landmarks"]])))


def one(site, model, reader):
    loaded = {}

    def get(frame, ix, role):
        a = reader(frame, ix, role)
        loaded[frame] = a
        return a

    metrics, ref = score(site, get, model)
    for frame in ("D", "F"):
        address = np.asarray(site[frame][::-1], int)
        name = "_".join(map(str, address)) + ".bin"
        directory = q.CACHE / site["role"] / frame
        block = directory / "blocks" / name
        idx = directory / "index" / ("_".join(map(str, address // q.SHARDS[frame])) + ".bin")
        state = "missing"
        if block.is_file():
            size = block.stat().st_size
            metrics[frame + "_compressed_bytes"] = int(size)
            state = "stored" if size else ("sparse_shard" if idx.is_file() and not idx.stat().st_size else "sparse_slot")
            if size and frame in loaded and not loaded[frame].any():
                state = "stored_blank"
        metrics[frame + "_storage"] = state
    atlas_gaps = [tree.query(np.asarray(site[k]) * 64 + 31.5, p=np.inf)[0]
                  for k, tree in zip(("D", "F"), atlas_trees())]
    metrics["atlas_far"] = bool(min(atlas_gaps) > 160.)
    metrics["atlas_distance_D"] = float(atlas_gaps[0])
    metrics["atlas_distance_F2"] = float(atlas_gaps[1])
    if metrics["status"] == "ok":
        p = np.asarray(ref["D0_xyz"])[None, :]
        y = np.asarray(ref["F0_xyz"])
        a, b = q.prior(p)[0], predictions(p)["atlas"][0]
        metrics["public_mean_F0"] = float(np.linalg.norm(.5 * (a+b) - y))
    if len(loaded) == 2:
        d, f = loaded["D"], loaded["F"]
        metrics.update(sensitivity(site, metrics, d, f, model))
        metrics.update(confirm_reference(site, ref, d, f))
    return metrics, ref


def read_private(frame, ix, role):
    if role not in ("eval", "reserve"):
        raise ValueError("Private reader takes evaluation and reserve only")
    return q._read(frame, ix, role, q.CACHE)


def write_json(path, record):
    blob = json.dumps(record, sort_keys=True, allow_nan=False, indent=2) + "\n"
    path.write_text(blob, encoding="utf8", newline="\n")


def public_diagnostic(model, out):
    holdout = q.DATA / "map_holdout.json"
    require(digest(holdout) == "9e2ace2524f76be214dec135537b7231c2698cd4c32a1ca8ee548e7ba92491b6", "Wrong R2 public units")
    rows = [r for r in json.loads(holdout.read_bytes())["patches"] if r["answer"]["answer"] == "lines-up"]
    require(len(rows) == 43, "Wrong public cohort")
    x, y = (np.array([r[k][::-1] for r in rows]) for k in ("centre_zyx", "fine_zyx"))
    methods = predictions(x, model)
    methods["public_mean"] = (methods["official"] + methods["atlas"]) * .5
    errors = {k: np.linalg.norm(v - y, axis=1) for k, v in methods.items()}
    np.testing.assert_allclose(np.quantile(errors["official"], [.5, .9]), [1.2670294743926775, 2.9104063176878494],
                               atol=1e-8, rtol=0)
    np.testing.assert_allclose(np.quantile(errors["atlas"], [.5, .9]), [1.42187632, 2.33756201], atol=1e-7, rtol=0)
    nearby = np.zeros(len(x), bool)
    for frame, p in (("D", x), ("F", q.f2(y))):
        seen = observed("train", frame)
        nearby |= cKDTree(seen * 64 + 31.5).query(p, p=np.inf)[0] <= 160
    results = []
    for name, values in errors.items():
        paired = values - errors["candidate"]
        record = dict(method=name, n=len(rows), near_any_train_block=int(nearby.sum()),
                      median=float(np.median(values)), p90=float(np.quantile(values,.90)), maximum=float(max(values)),
                      gt4=int(np.sum(values > 4)), worst_unit=rows[int(np.argmax(values))]["id"])
        if name != "candidate":
            record.update(median_reduction=float(np.median(paired)), candidate_wins=int(np.sum(paired > F0_TOL)),
                          ties=int(np.sum(abs(paired) <= F0_TOL)), candidate_losses=int(np.sum(paired < -F0_TOL)))
        results.append(record)
    write_csv(out / "public43.csv", results)


def score_cohort(role, model, out):
    rows, reader = sealed_sites(role), read_private
    require(all(row["role"] == role for row in rows), "Role mismatch")
    atlas_trees()
    with ThreadPoolExecutor(max_workers=2) as pool:
        all_values = list(pool.map(lambda r: one(r, model, reader), rows))
    metrics, refs = zip(*all_values, strict=True)
    data = "".join(json.dumps(r, sort_keys=True, allow_nan=False) + "\n" for r in refs)
    (out / f"{role}_matches.jsonl").write_text(data, encoding="utf8", newline="\n")
    return list(metrics)


def table(path):
    with path.open(encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def jsonlines(path):
    return [json.loads(line) for line in path.read_bytes().splitlines()]


def check_equal(now, then, context):
    """Compare numeric values using an absolute tolerance, with exact discrete fields."""
    if isinstance(then, list):
        require(len(now) == len(then), f"Length mismatch at {context}")
        for i, (a, b) in enumerate(zip(now, then, strict=True)):
            check_equal(a, b, f"{context}[{i}]")
    elif isinstance(then, dict):
        require(set(then) == set(now), f"Different fields at {context}")
        for key, val in then.items():
            check_equal(now[key], val, f"{context}.{key}")
    elif now != then:
        if isinstance(then, bool) or isinstance(then, int):
            raise ValueError(f"Discrete difference at {context}: {now} vs {then}")
        try:
            delta = abs(float(now) - float(then))
        except (TypeError, ValueError):
            raise ValueError(f"Value differs at {context}: {now!r} vs {then!r}") from None
        if not delta <= 1e-5:
            raise ValueError(f"Difference at {context}: {now} vs {then}")


def verify_matches(role):
    matches = jsonlines(SEALED / f"{role}_matches.jsonl")
    scores = table(SEALED / f"{role}_scores.csv")
    for site, ref, row in zip(sealed_sites(role), matches, scores, strict=True):
        require(all(ref[k] == val for k, val in site.items()), "Inconsistent reference address")
        require((row["role"], int(row["site"]), row["status"]) == (role, site["site"], ref["status"]),
                "Reference and scores disagree")
        if ref["status"] == "ok":
            np.testing.assert_allclose(ref["F0_xyz"], q.f0(ref["F2_xyz"]), atol=1e-10, rtol=0)
    return matches, scores


def point_replay(role, model, out):
    matches, scores = verify_matches(role)
    kept = [(ref, row) for ref, row in zip(matches, scores, strict=True) if ref["status"] == "ok"]
    x = np.array([ref["D0_xyz"] for ref, _ in kept])
    y = np.array([ref["F0_xyz"] for ref, _ in kept])
    methods = predictions(x, model)
    methods["public_mean"] = (methods["official"] + methods["atlas"]) / 2
    err = {k: np.linalg.norm(p - y, axis=1) for k, p in methods.items()}
    for k, measured in err.items():
        expected = np.array([float(row[k + "_F0"]) for _, row in kept])
        np.testing.assert_allclose(measured, expected, atol=1e-7, rtol=0, err_msg=f"{role} {k}")
    records = [dict(role=role, site=ref["site"], band=ref["band"],
                    **{k + "_F0": float(v[i]) for k, v in err.items()})
               for i, (ref, _) in enumerate(kept)]
    write_csv(out / f"{role}_distances.csv", records)
    print(f"{role}: verified {len(kept)}/{len(matches)} accepted matches against {len(methods)} maps.",
          flush=True)


def run(args):
    if args.fetch and not args.full:
        raise ValueError("Use --fetch only together with --full")
    if args.fetch and os.environ.get("PHERC841_OFFLINE") == "1":
        raise ValueError("Unset PHERC841_OFFLINE for network access")
    if not args.fetch:
        os.environ["PHERC841_OFFLINE"] = "1"
    os.environ.setdefault("PHERC841_CACHE", str(q.CACHE))
    from prepare841 import verify
    verify(q.DATA, False)
    for name, expected in json.loads((SEALED / "checksums.json").read_bytes()).items():
        require(digest(SEALED / name) == expected, f"Frozen record differs for {name}")
    access_audit()
    root = args.model_dir.resolve()
    params = (args.parameters or root / "model.json").resolve()
    sys.path.insert(0, str(root))
    loader = importlib.import_module("model841")
    require(Path(loader.__file__).resolve() == root / "model841.py", "Unexpected model implementation")
    model = loader.load_model(params)
    args.out.mkdir(parents=True, exist_ok=False)
    write_json(args.out / "replay.json", dict(full=args.full, loader_sha256=digest(root / "model841.py"),
                                              model_index_sha256=digest(params), using_verified_controls=True))
    for role in ("eval", "reserve"):
        point_replay(role, model, args.out)
    public_diagnostic(model, args.out)
    check_equal(table(args.out / "public43.csv"), table(SEALED / "public43.csv"), "public43.csv")
    print("Verified the 43 public units. These are diagnostic only.", flush=True)
    if args.full:
        scored = {}
        for role in ("eval", "reserve"):
            scored[role] = score_cohort(role, model, args.out)
            name = f"{role}_matches.jsonl"
            check_equal(jsonlines(args.out / name), jsonlines(SEALED / name), name)
            print(f"{role}: remeasured all {len(scored[role])} pairs, including failures and sparse data.",
                  flush=True)
        report = save(args.out, scored)
        check_equal(report, json.loads((SEALED / "coverage.json").read_bytes()), "coverage.json")
        for name in ("eval_scores.csv", "reserve_scores.csv", "results.csv", "height_bands.csv"):
            check_equal(table(args.out / name), table(SEALED / name), name)
        print("All native hashes, reference statuses, raw-grid checks and paired summaries reproduced.")
    write_json(args.out / "checksums.json", {f.name: digest(f) for f in args.out.iterdir() if f.is_file()})


if __name__ == "__main__":
    run(options)
