"""Stage cubes needed for the predeclared centers without sampling the CT."""

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent / "io"))
from sparse_ct import Volume


def plans(centers):
    c = np.stack(
        [centers[k] for k in ("relink", "ck", "average", "phase", "hybrid")], 1
    )
    return {"A": centers["A"], "B": centers["B"], "C": c}


def fetch(job, allow=False, workers=6, scans="ABC", roots=None):
    summary = {}
    with np.load(job / "centers.npz", allow_pickle=False) as f:
        for k, positions in plans(f).items():
            if k not in scans:
                continue
            v = Volume(k, **(roots or {}))
            p = v.plan(positions, radius=18)
            info = v.summary(p)
            print(k, info, flush=True)
            if allow:
                t = time.time()
                info = v.prefetch(p, allow_network=True, workers=workers)
                print(k, info, round(time.time() - t, 1), flush=True)
                (job / ("prefetch_" + k + ".json")).write_text(
                    json.dumps(info, indent=2) + "\n"
                )
            summary[k] = info
    return summary


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("job", type=Path)
    cli.add_argument("--fetch", action="store_true")
    cli.add_argument("--scans", default="ABC")
    cli.add_argument("--workers", type=int, default=6)
    opts = cli.parse_args()
    fetch(opts.job, opts.fetch, opts.workers, opts.scans)
