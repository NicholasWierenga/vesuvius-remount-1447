"""Replay the 18 frozen PHerc.841 development controls. No CT or pilot access."""
from __future__ import annotations

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np

RBF = ((2, .15), (1, .03), (1, .15))
DEV = ((0, 72), (72, 192))
METHODS = ("r2", "atlas", "yuichi", "hagh", "translation", "affine", "kernel",
           "spline640", "spline448", "spline320", "spline224", "rbf2_0.15", "rbf1_0.03",
           "rbf1_0.15", "iso", "long", "r2_linear", "blend")


def runtime():
    """This is a stand-alone script. Prefer training/model841.py over the release predictor."""
    training = Path(__file__).resolve().parent.parent
    sys.path[:0] = [str(training), str(training.parent)]
    import model841
    if Path(model841.__file__).resolve() != training / "model841.py":
        raise ImportError("Run compare841.py in a fresh Python process with training/model841.py")
    import develop841
    import fit841
    from alternatives import records841
    from field.rbf841 import fit as rbf
    return develop841, fit841, records841, rbf


def checked_rows(paths, role, intervals, accepted):
    if len(paths) != len(intervals):
        raise ValueError(f"Wrong group count for {role}")
    groups = []
    rows = []
    for directory, (start, stop) in zip(paths, intervals, strict=True):
        raw = (directory / "matches.jsonl").read_bytes()
        lines = raw.splitlines()
        if len(lines) != stop-start:
            raise ValueError(f"Wrong number of {role} attempts in group {start}:{stop}")
        rejected = Counter()
        for index, line in enumerate(lines, start):
            row = json.loads(line)
            if (row.get("role") != role or type(row.get("id")) is not int or row["id"] != index
                    or type(row.get("accepted")) is not bool or not row.get("reason")
                    or row["accepted"] != (row["reason"] == "ok")):
                raise ValueError(f"Wrong role, attempt order or status at {role} {index}")
            if row["accepted"]:
                for k in ("xyz", "shift_xyz"):
                    x = np.asarray(row[k], "f8")
                    if x.shape != (3,) or not np.isfinite(x).all():
                        raise ValueError("Expected finite XYZ triplets")
                cc = row["score"]
                if not np.isfinite(cc) or not 0 < cc <= 1.00001:
                    raise ValueError("Invalid NCC")
                rows.append(row)
            else:
                rejected[row["reason"]] += 1
        groups.append(dict(first=start, stop=stop, sha256=sha256(raw).hexdigest(),
                           accepted=len(lines)-sum(rejected.values()), excluded=dict(rejected)))
    if len(rows) != accepted:
        raise ValueError(f"The frozen {role} comparison requires {accepted} accepted records")
    return rows, groups


def panel(runtime_modules, folder, rows, arrays):
    dev, fit, records, rbf = runtime_modules
    # develop841.panel looks up its R2 path and three no-argument comparator loaders.
    # Redirect those lookups for this call, restoring the original bindings afterward.
    previous = dev.PARAMETERS
    token = records.ACTIVE.set(folder)
    try:
        dev.PARAMETERS = folder / records.FILES["r2"][0]
        models = dev.panel(rows)
    finally:
        dev.PARAMETERS = previous
        records.ACTIVE.reset(token)
    x, shift, cc = arrays
    for z, smoothing in RBF:
        correction = rbf(x, shift, cc=cc, zscale=z, smoothing=smoothing,
                         radius=1500., max_shift=3.)
        models[f"rbf{z}_{smoothing}"] = dev.Registered(models["r2"], correction)
    for name in ("iso", "long"):
        field = fit.discretize(x, shift, cc, **fit.GRID, **fit.CANDIDATES[name])
        models[name] = dev.Registered(models["r2"], field)
    return models


def replay(args):
    modules = runtime()
    dev, fit, records, _ = modules
    folder = records.prepare(args.records)
    train, tg = checked_rows(args.train, "train", fit.EXPECTED, 1513)
    development, dg = checked_rows(args.dev, "dev", DEV, 135)
    arrays = fit.training(args.train)
    if not all(np.array_equal(a, b) for a, b in zip(arrays, dev.arrays(train), strict=True)):
        raise ValueError("Training arrays differ between the two frozen recipes")
    models = panel(modules, folder, train, arrays)
    x, shift, _ = dev.arrays(development)
    target = models["r2"].forward(x+shift)
    # The original scorer constructs bare R2 and the equal positional blend in both directions.
    scores = dev.score(models, x, target)
    for direction in ("forward", "reverse"):
        if set(scores[direction]) != set(METHODS):
            raise RuntimeError("Unexpected comparison panel")
        if any(v["n"] != len(x) for v in scores[direction].values()):
            raise RuntimeError("Incomplete comparison")
    return dict(ntrain=len(train), ndev=len(development), dev=scores,
                attempts=dict(train=tg, dev=dg),
                parameters={k:v[2] for k,v in records.FILES.items()},
                units=dict(forward="F0 voxels", reverse="D0 voxels"),
                scope="Development matches only, including model selection. No withheld scores.")


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--records", type=Path, help="Defaults to PHERC841_CACHE/records")
    cli.add_argument("--train", type=Path, nargs=5, required=True, metavar="DIR")
    cli.add_argument("--dev", type=Path, nargs=2, required=True, metavar="DIR")
    cli.add_argument("--out", type=Path, required=True, help="New aggregate JSON file")
    args = cli.parse_args()
    if args.out.exists() or args.out.is_symlink():
        cli.error("Choose a new output file")
    report = replay(args)
    data = json.dumps(report, indent=2, allow_nan=False)
    with args.out.open("x", encoding="utf8") as stream:
        stream.write(data + "\n")


if __name__ == "__main__":
    main()
