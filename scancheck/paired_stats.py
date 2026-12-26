"""Paired PHerc1447 A-to-C statistics from named, fixed all-attempt records.

No fitting, CT access, network traffic or method selection. See PAIRED_PLAN.md.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from collections import Counter
from importlib.util import module_from_spec, spec_from_file_location
from itertools import pairwise
from pathlib import Path

import numpy as np

ARMS = (
    "scrollphase",
    "harmos_remount",
    "harmos_refit",
    "average",
    "relink",
    "ck",
    "scrollread",
)
PAIRS = ARMS[:4]
PUBLIC = ("scrollphase", "average", "relink", "ck")
ROSTER = {"eval": 336, "reserve": 192}
BASE = "scrollread"
HEIGHT_SHA = "b81e850245b5ed9ce61749793f0828b7fd4b8c15d2ce27923967d217568a87e0"
PINS = {
    "sites.json": "ab4baaf2f4511ef0ecb99a5ffa8745847d6f8840e408f366837adffa6333be8b",
    "results/eval.jsonl": "a2b1f95a6c73626112c12afd2d0f370c106b9d4c12b51504342ee584e7aec92a",
    "results/eval_errors.csv": "0c4cda95395cb80f9497e5e2cee5ab890154b691368ed5cc008c7240ab138312",
    "results/eval_grid.csv": "fd04970d003cbacaf0fbb399f66369156eb1d35e021e68008446857127ed49e3",
    "results/reserve.jsonl": "cc6274fd01193dd72906404801f690ea88e4b508bcef6e0d9ae81f838c3136d8",
    "results/reserve_errors.csv": "e7c7c01eda84e64f12ec71bb817eb9b5372ed96817c895c975a449dc54b8fab6",
    "results/reserve_grid.csv": "f12e4f1fb2e6ed844f1714f1781677d8d4c2e93b3118fa664838c509f6a10c5f",
}


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def checked(path, sha):
    text = Path(path).read_bytes().replace(b"\r\n", b"\n")
    require(
        hashlib.sha256(text).hexdigest() == sha,
        f"Unexpected revision: {Path(path).name}",
    )
    return text.decode("utf-8-sig")


def height_module(path=None):
    """Reuse only the reviewed statistics module of the direct-refit audit."""
    file = Path(path) if path else Path(__file__).with_name("height_stats.py")
    checked(file, HEIGHT_SHA)
    spec = spec_from_file_location("_p1447_paired_height", file)
    module = module_from_spec(spec)
    spec.loader.exec_module(module)
    require(
        (module.DRAWS, module.SEED, module.N_BANDS) == (10000, 1447, 24),
        "Unrecognized resampling policy",
    )
    return module


def keyed(rows):
    index = {}
    for r in rows:
        i = int(r["site_index"])
        require(i not in index, "Duplicate site index")
        index[i] = r
    return index


def originals(a5):
    """Load only the public A-source controls and audit their fixed identities."""

    def lines(name):
        return checked(Path(a5) / name, PINS[name]).splitlines()

    sites = json.loads("\n".join(lines("sites.json")))
    output = []
    for split, n in ROSTER.items():
        ids = [i for i, t in enumerate(sites) if t["split"] == split]
        require(
            len(ids) == n
            and Counter(sites[i]["band"] for i in ids)
            == {j: n // 24 for j in range(24)},
            "Incomplete A roster",
        )
        ref, fft, grid = [
            keyed(r for r in source if r["source"] == "old")
            for source in (
                map(json.loads, lines(f"results/{split}.jsonl")),
                csv.DictReader(lines(f"results/{split}_errors.csv")),
                csv.DictReader(lines(f"results/{split}_grid.csv")),
            )
        ]
        require(set(ids) == set(ref) == set(fft) == set(grid), "Public attempts differ")
        for i in ids:
            t, r, e, g = sites[i], ref[i], fft[i], grid[i]
            require(
                all(
                    int(row["band"]) == t["band"] and row["split"] == split
                    for row in (r, e, g)
                ),
                "Reference metadata mismatch",
            )
            require(
                r["source_block_xyz"] == t["old"] and r["target_block_xyz"] == t["dec"],
                "Wrong acquisition blocks",
            )
            require(r["status"] == e["status"], "Reference match changed")
            item = {
                "site_index": i,
                "split": split,
                "band": t["band"],
                "fft_status": e["status"],
                "old_grid_status": g["status"],
                "n_source": int(g["n_source"]),
                "old_shared": int(g["n_shared"]),
            }
            for k in PUBLIC:
                item["fft_" + k] = e[k]
                item["old_grid_" + k] = g[k]
            output.append(item)
    return output


def score_fields(row, stem, status, methods):
    for method in methods:
        v = row[stem + method]
        if status != "ok":
            require(v in ("", None), "Failed endpoint has a score")
            continue
        v = float(v)
        require(
            np.isfinite(v) and (v >= 0 if stem == "fft_" else abs(v) <= 1.000001),
            "Invalid score",
        )


def load_rows(a5, comparison):
    """Check the seven-route contract and return canonical eval then reserve order."""
    with Path(comparison).open(encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        require(
            len(reader.fieldnames) == len(set(reader.fieldnames)), "Duplicate column"
        )
        rows = keyed(reader)
    original = originals(a5)
    require(set(rows) == {r["site_index"] for r in original}, "Attempt roster changed")
    output = []
    for ref in original:
        r = rows[ref["site_index"]]
        for k, v in ref.items():
            if k.startswith(("fft_", "old_grid_")) and not k.endswith("status"):
                if v == "":
                    require(r[k] == "", "Public failure replaced")
                else:
                    require(
                        abs(float(r[k]) - float(v)) <= 1e-7,
                        "Public control score changed",
                    )
            else:
                require(str(r[k]) == str(v), "Public site or outcome changed")
        sizes = [int(r[k]) for k in ("n_source", "old_shared", "six_shared", "shared")]
        require(all(a >= b >= 0 for a, b in pairwise(sizes)), "Grid support grew")
        score_fields(r, "fft_", r["fft_status"], ARMS)
        for prefix, size, methods in zip(
            ("old_", "six_", ""), sizes[1:], (PUBLIC, ARMS[:-1], ARMS)
        ):
            state = r[prefix + "grid_status"]
            require(
                state in (("too_few",) if size < 100 else ("ok", "low_contrast")),
                "Grid status mismatch",
            )
            score_fields(r, prefix + "grid_", state, methods)
        output.append(r)
    return output


def endpoint(rows, kind, methods, module, public=False):
    status = ("old_grid" if public and kind == "grid" else kind) + "_status"
    eligible = [r for r in rows if r[status] == "ok"]
    out = {
        "attempted": len(rows),
        "usable": len(eligible),
        "unusable": len(rows) - len(eligible),
        "statuses": dict(sorted(Counter(r[status] for r in rows).items())),
        "methods": {},
        "comparisons": {},
    }
    if not eligible:
        return out
    prefix = status.removesuffix("status")
    values = {k: np.array([float(r[prefix + k]) for r in eligible]) for k in methods}
    band = np.array([int(r["band"]) for r in eligible])
    out["usable_per_band"] = np.bincount(band, minlength=24).tolist()
    out["methods"] = {k: module.scalar_summary(v, kind) for k, v in values.items()}
    if public:
        return out
    for k in PAIRS:
        v = values[k]
        base = values[BASE]
        change = (base - v) if kind == "fft" else (v - base)
        result = out["comparisons"][k] = module.paired(change, band)
        if kind == "fft":
            for t in (1, 2):
                result[f"above_{t}"] = {
                    "recovered": int(np.sum((v <= t) & (base > t))),
                    "introduced": int(np.sum((v > t) & (base <= t))),
                    "both_above": int(np.sum((v > t) & (base > t))),
                }
    return out


def split_summary(rows, module, public):
    methods = PUBLIC if public else ARMS
    out = {
        "attempted": len(rows),
        "fft": endpoint(rows, "fft", methods, module, public),
        "grid": endpoint(rows, "grid", methods, module, public),
    }
    support = out["support"] = {"source_samples": sum(int(r["n_source"]) for r in rows)}
    for label, field, prefix in (
        ("original_four", "old_shared", "old_"),
        ("six_controls", "six_shared", "six_"),
        ("all_seven", "shared", ""),
    ):
        if public and prefix != "old_":
            continue
        key = prefix + "grid_status"
        accepted = [r for r in rows if r[key] == "ok"]
        support[label] = {
            "all_coordinates": sum(int(r[field]) for r in rows),
            "scored_coordinates": sum(int(r[field]) for r in accepted),
            "grid_statuses": dict(sorted(Counter(r[key] for r in rows).items())),
            "scored_without_fft_match": sum(r["fft_status"] != "ok" for r in accepted),
        }
    if not public:
        support["sites_changed_old_to_six"] = sum(
            int(r["old_shared"]) != int(r["six_shared"]) for r in rows
        )
        support["sites_changed_six_to_seven"] = sum(
            int(r["six_shared"]) != int(r["shared"]) for r in rows
        )
    return out


def summarize(rows, masks=None, *, height_stats=None, public=False):
    """Use load_rows first. Sensitivity masks must cover every attempted site, True to keep."""
    module = height_module(height_stats)
    require(len(rows) == sum(ROSTER.values()), "Expected all 528 site records")
    for split, n in ROSTER.items():
        sub = [r for r in rows if r["split"] == split]
        require(
            len(sub) == n
            and Counter(int(r["band"]) for r in sub) == {i: n // 24 for i in range(24)},
            "Incomplete split",
        )
    ids = [int(r["site_index"]) for r in rows]
    require(
        len(set(ids)) == len(ids)
        and ids == sorted(ids[:336]) + sorted(ids[336:])
        and [r["split"] for r in rows] == ["eval"] * 336 + ["reserve"] * 192,
        "Invalid ordering for masks",
    )

    def group(records):
        return {
            k: split_summary([r for r in records if r["split"] == k], module, public)
            for k in ROSTER
        }

    out = {
        "study": "PHerc1447 A to C",
        "roster_sha256": PINS["sites.json"],
        "height_stats_sha256_lf": HEIGHT_SHA,
        "public_controls_only": public,
        "splits": group(rows),
        "sensitivity": {},
    }
    if not public:
        out.update(
            comparator=BASE,
            primary=PAIRS[0],
            draws=module.DRAWS,
            seed=module.SEED,
            fft_change="scrollread distance minus named method distance in C voxels",
            grid_change="named method correlation minus scrollread correlation",
            interval="Marginal paired median percentiles. ci24 resamples full height bands. ci12 uses pairs of adjacent bands.",
        )
    for label, value in (masks or {}).items():
        keep = np.asarray(value)
        require(
            keep.shape == (len(rows),) and keep.dtype == bool,
            "Masks must be Boolean arrays over the full roster",
        )
        out["sensitivity"][label] = group([r for r, flag in zip(rows, keep) if flag])
    return out


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--a5", type=Path, required=True)
    source = cli.add_mutually_exclusive_group(required=True)
    source.add_argument("--comparison", type=Path)
    source.add_argument("--controls-only", action="store_true")
    cli.add_argument(
        "--height-stats",
        type=Path,
        help="Reviewed height_stats.py from the direct-refit audit",
    )
    cli.add_argument(
        "--masks",
        type=Path,
        help="Optional Boolean NPZ arrays in eval/reserve site order, True to keep",
    )
    cli.add_argument("--output", type=Path, required=True)
    args = cli.parse_args()
    rows = (
        originals(args.a5)
        if args.controls_only
        else load_rows(args.a5, args.comparison)
    )
    masks = {}
    if args.masks:
        with np.load(args.masks, allow_pickle=False) as data:
            masks = {k: data[k] for k in data.files}
    result = summarize(
        rows, masks, height_stats=args.height_stats, public=args.controls_only
    )
    with args.output.open("x", encoding="utf8", newline="\n") as f:
        json.dump(result, f, indent=2, allow_nan=False)
        f.write("\n")
