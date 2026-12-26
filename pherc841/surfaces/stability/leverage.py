"""Leave one shared source cube out of the paired PHerc. 841 comparison."""

import argparse
from collections import Counter
import json
import math
from pathlib import Path
from statistics import fmean


CONTROLS = ("official", "atlas")
METHODS = CONTROLS + ("candidate",)


def _usable(row, strict):
    for name in METHODS:
        method = row["methods"][name]
        if method["texture"]["status"] != "ok":
            return False
        if strict and not (row["d_texture_positive"] and method["positive_texture"]):
            return False
    return True


def _contrasts(row, metric):
    values = {m: row["methods"][m]["texture"][metric] for m in METHODS}
    if any(type(v) not in (int, float) or not math.isfinite(v) or abs(v) > 1
           for v in values.values()):
        raise ValueError("Expected finite signed correlations at each usable site")
    return {m: values["candidate"] - values[m] for m in CONTROLS}


def leverage(document, *, strict=False, raw=False):
    """Recompute grid-balanced differences, omitting each occupied 256³ cube.

    Pair all three maps on the primary texture support before any omission.
    If raw is true, keep that support fixed and use raw correlations. The
    output contains aggregate summaries only, without coordinates or IDs.
    """
    rows = document["rows"]
    if len({r["id"] for r in rows}) != len(rows):
        raise ValueError("Duplicate site ID")
    grids = sorted({r["segment"] for r in rows})
    if len(grids) != 3:
        raise ValueError("Expected all three survey grids")

    common = [r for r in rows if _usable(r, strict)]
    metric = "raw" if raw else "r"
    samples = []
    for row in common:
        cube = tuple(row["cube"])
        if len(cube) != 3 or not all(type(x) is int for x in cube):
            raise ValueError("Expected integer cube triplets")
        samples.append((cube, row["segment"], _contrasts(row, metric)))
    counts = Counter(cube for cube, _, _ in samples)

    def estimate(omit=None):
        by_grid = {g: [] for g in grids}
        for cube, g, delta in samples:
            if cube != omit:
                by_grid[g].append(delta)
        if not all(by_grid.values()):
            return None
        return {m: fmean(fmean(d[m] for d in group) for group in by_grid.values())
                for m in CONTROLS}

    full = estimate()
    if full is None:
        raise ValueError("No shared usable sites on at least one survey grid")
    deletions = [estimate(cube) for cube in sorted(counts)]
    valid = [value for value in deletions if value is not None]
    out = dict(metric=metric, strict=strict, attempted=len(rows), paired=len(samples),
               occupied_cubes=len(counts), largest_cube_sites=max(counts.values()),
               complete_omissions=len(valid), incomplete_omissions=len(deletions)-len(valid),
               candidate_minus={})
    for name in CONTROLS:
        changes = [item[name] for item in valid]
        reference = full[name]
        out["candidate_minus"][name] = dict(
            full=reference,
            minimum_after_omission=min(changes, default=None),
            maximum_after_omission=max(changes, default=None),
            largest_absolute_change=max((abs(v-reference) for v in changes), default=None),
            negative_after_omission=sum(v < -1e-10 for v in changes),
            positive_after_omission=sum(v > 1e-10 for v in changes),
            tied_after_omission=sum(abs(v) <= 1e-10 for v in changes))
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("rows", type=Path, help="Scorer output rows.json with all three maps")
    p.add_argument("--strict", action="store_true", help="Require positive interpolation taps")
    p.add_argument("--raw", action="store_true", help="Use raw correlation on texture support")
    args = p.parse_args()
    document = json.loads(args.rows.read_bytes())
    print(json.dumps(leverage(document, strict=args.strict, raw=args.raw),
                     indent=2, allow_nan=False))


if __name__ == "__main__":
    main()

