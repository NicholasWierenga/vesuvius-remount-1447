"""Compute and cache all mapped native XYZ requests before measuring image effects."""

import argparse
import time
from pathlib import Path

import numpy as np

from grids.source_grids import SEGMENTS
from selection import NAMES, Maps

SHAPES = {"A": (8343, 8343, 24297), "B": (8343, 8343, 24298), "C": (8732, 8732, 23878)}
BATCH = 12
METHODS = ("A", "B", *NAMES)


def frame(records, rows, section=False):
    if section:
        n, u = np.mgrid[-16:17, -32:33] * 0.4
        v = np.zeros_like(n)
    else:
        n, v, u = np.mgrid[-4:5, -8:9, -8:9]
    basis = np.stack((u, v, n), -1).reshape((-1, 3))
    axes = np.stack([records[k][rows] for k in ("u", "v", "n")], axis=1)
    points = basis @ axes + records["xyz"][rows, None, :]
    return points.reshape((len(rows), *n.shape, 3))


def map_batch(records, rows, transform, section=False):
    x = frame(records, rows, section)
    mapped = transform(x.reshape(-1, 3))
    data = {}
    for name, arr in mapped.items():
        out = arr.reshape(x.shape)
        # Center must match the previously screened individual position.
        center = out.reshape(len(rows), -1, 3)[:, int(np.prod(x.shape[1:-1])) // 2]
        np.testing.assert_allclose(center, records[name][rows], atol=5e-8, rtol=0)
        data[name] = out
    return data


def write(path, rows, d):
    tmp = path.with_suffix(".tmp.npz")
    np.savez(tmp, rows=rows, **d)
    tmp.replace(path)


def generate(prior, job, start=0, step=1):
    with np.load(job / "centers.npz", allow_pickle=False) as a:
        records = {k: a[k] for k in a.files}
    transform = Maps(prior)
    cache = job / "queries"
    cache.mkdir(exist_ok=True)
    t = time.time()
    if start == 0:
        rows = np.array(
            [
                np.flatnonzero(records["segment_idx"] == k)[0]
                for k in range(len(SEGMENTS))
            ]
        )
        d = map_batch(records, rows, transform, section=True)
        write(cache / "section.npz", rows, d)
    for i in range(start * BATCH, len(records["id"]), step * BATCH):
        dst = cache / f"q{i:05}.npz"
        rows = np.arange(i, min(i + BATCH, len(records["id"])))
        d = map_batch(records, rows, transform)
        write(dst, rows, d)
        if (i // BATCH - start) % (step * 5) == 0:
            print(i, round(time.time() - t, 2), flush=True)
    print("done", start, time.time() - t, flush=True)


if __name__ == "__main__":
    arg = argparse.ArgumentParser(description=__doc__)
    arg.add_argument("prior", type=Path)
    arg.add_argument("job", type=Path)
    arg.add_argument("--start", type=int, default=0)
    arg.add_argument("--step", type=int, default=1)
    a = arg.parse_args()
    generate(a.prior, a.job, a.start, a.step)
