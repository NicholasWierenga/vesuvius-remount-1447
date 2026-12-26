"""Fixed-position CT comparison. All geometry is supplied before images are read."""

import argparse
import json
import time
from pathlib import Path

import numpy as np

from acquire import Volume
from coordinates import BATCH, METHODS, SHAPES
from grids.source_grids import SEGMENTS
from selection import NAMES, PAIRS
from stats.paired_blocks import summarize
from texture.patch_ncc import patch_scores

ENDPOINTS = ("V", "T", "raw")
SOURCES = ("A", "B")


def read_npz(p):
    with np.load(p, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def volume_id(name):
    return name if name in SOURCES else "C"


def section_arrays(job, src, volumes):
    d = read_npz(job / "queries" / "section.npz")
    ids = d["rows"]
    if len(ids) != 6 or not np.array_equal(
        ids, [np.flatnonzero(src["segment_idx"] == k)[0] for k in range(6)]
    ):
        raise ValueError("Expected first selected site from each mesh")
    images = {}
    for k in ("A", "average", "phase"):
        v = volumes[volume_id(k)]
        images["source" if k == "A" else k] = np.stack(
            [v.sample(p) for p in d[k]]
        ).astype(np.float32)
    np.savez(
        job / "sections.npz",
        mesh_ids=np.asarray(SEGMENTS),
        ids=src["id"][ids],
        **images,
    )


def geometry_check(job, src):
    count = len(src["id"])
    valid = np.ones(count, bool)
    radii = {}
    for first in range(0, count, BATCH):
        d = read_npz(job / "queries" / f"q{first:05}.npz")
        rows = np.arange(first, min(first + BATCH, count))
        if not np.array_equal(rows, d["rows"]):
            raise ValueError("Query batch does not match the sampling manifest")
        for name in METHODS:
            xyz = d[name]
            if xyz.shape != (len(rows), 9, 17, 17, 3):
                raise ValueError("Unexpected patch layout")
            delta = np.abs(xyz - src[name][rows, None, None, None, :]).max(
                axis=(1, 2, 3, 4)
            )
            radii[name] = max(radii.get(name, 0), float(delta.max()))
            valid[rows] &= (delta <= 30) & np.isfinite(xyz).all(axis=(1, 2, 3, 4))
            valid[rows] &= (
                (xyz >= 0) & (xyz <= np.subtract(SHAPES[volume_id(name)], 1))
            ).all(axis=(1, 2, 3, 4))
            np.testing.assert_allclose(
                xyz[:, 4, 8, 8], src[name][rows], rtol=0, atol=5e-8
            )
    return valid, radii


def sample_all(job, roots=None):
    src = read_npz(job / "centers.npz")
    valid, radii = geometry_check(job, src)
    print("Geometry", int(valid.sum()), "of", len(valid), "radii", radii, flush=True)
    volumes = {s: Volume(s, **(roots or {})) for s in ("A", "B", "C")}
    count = len(src["id"])
    scores = {
        s + "_" + metric: np.full((count, len(NAMES)), np.nan)
        for s in SOURCES
        for metric in ENDPOINTS
    }
    start = time.time()
    for first in range(0, count, BATCH):
        d = read_npz(job / "queries" / f"q{first:05}.npz")
        slot = valid[d["rows"]]
        rows = d["rows"][slot]
        if not len(rows):
            continue
        arr = {name: np.empty((len(rows), 9, 17, 17), np.float64) for name in METHODS}
        for j, i in enumerate(np.flatnonzero(slot)):
            for name in METHODS:
                # Strict mode turns missing cubes into errors, never silent zeros.
                arr[name][j] = volumes[volume_id(name)].sample(d[name][i])
        for s in SOURCES:
            for j, name in enumerate(NAMES):
                for metric, vec in patch_scores(arr[s], arr[name]).items():
                    scores[s + "_" + metric][rows, j] = vec
        if first % 120 == 0:
            print(first, round(time.time() - start, 1), flush=True)
    section_arrays(job, src, volumes)
    tmp = job / "scores.tmp.npz"
    np.savez(tmp, id=src["id"], valid=valid, **scores)
    tmp.replace(job / "scores.npz")
    meta = {
        "total": count,
        "geometry_passed": int(valid.sum()),
        "maximum_native_component_extent": radii,
    }
    (job / "support.json").write_text(json.dumps(meta, indent=2) + "\n")


def analyze(job):
    src = read_npz(job / "centers.npz")
    scores = read_npz(job / "scores.npz")
    if not np.array_equal(src["id"], scores["id"]):
        raise ValueError("Site IDs changed")
    report = {
        "design": json.loads((job / "design.json").read_text()),
        "support": json.loads((job / "support.json").read_text()),
        "endpoints": {},
    }
    for metric in ENDPOINTS:
        use = scores["valid"].copy()
        for s in SOURCES:
            use &= np.isfinite(scores[s + "_" + metric]).all(1)
        for s in SOURCES:
            data = scores[s + "_" + metric]
            entry = report["endpoints"][s + "_" + metric] = {
                "shared_n": int(use.sum()),
                "dropped_nonfinite_by_route": {
                    k: int((~np.isfinite(data[:, j])).sum())
                    for j, k in enumerate(NAMES)
                },
            }
            for key, keep in (("main", use), ("strict", use & src["strict"])):
                if len(np.unique(src["segment_idx"][keep])) != 6:
                    entry[key] = {"unavailable": "Fewer than six represented surfaces"}
                    continue
                methods = {k: data[keep, j] for j, k in enumerate(NAMES)}
                entry[key] = summarize(
                    src["xyz"][keep], src["segment_idx"][keep], methods, PAIRS
                )
            print(s, metric, entry["shared_n"], entry["main"].get("means"), flush=True)
    (job / "summary.json").write_text(
        json.dumps(report, allow_nan=False, indent=2) + "\n"
    )
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("job", type=Path)
    parser.add_argument("--summary-only", action="store_true")
    args = parser.parse_args()
    if not args.summary_only:
        sample_all(args.job)
    analyze(args.job)
