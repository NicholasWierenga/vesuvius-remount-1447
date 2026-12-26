"""Select the even-cell structural image comparison cohort without reading any CT."""

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np

from exclusions.screen import load_screen
from grids.source_grids import select_all
from lib.harmos import Transform

NAMES = ("relink", "ck", "average", "phase", "hybrid")
PAIRS = [("phase", k) for k in ("relink", "ck", "average", "hybrid")]
POINTS = 256
HARMOS = "b95155b115e8734f158dc632a8ae637c946c3c74211edc85487aeed587b72e38"
PARAM = "a365cd8d197cea88b0f6e28e57b6d4ee916dcb63b812972df32a11f5f98513e1"


def sha(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


class Maps:
    def __init__(self, prior):
        from scrollphase.model import PARAMETERS, load_model
        from scrollphase.prior import apply_map, get_prior

        self.apply_map = apply_map
        if sha(PARAMETERS) != PARAM or sha(prior / "harm1447.json") != HARMOS:
            raise ValueError("Unexpected calibration")
        if not all((prior / (name + ".json")).is_file() for name in ("ck", "relink")):
            raise ValueError("Prepare pinned reference files before evaluation")
        self.rl = get_prior("relink", prior)
        self.ck = get_prior("ck", prior)
        self.h = Transform(prior / "harm1447.json")
        self.phase = load_model("PHerc1447")
        self.sharp = load_model("PHerc1447-sharp")

    def __call__(self, points):
        out = {k: np.empty_like(points, dtype=np.float64) for k in ("A", "B", *NAMES)}
        for i in range(0, len(points), 32768):
            sl = slice(i, i + 32768)
            a = points[sl]
            b = self.h.to_new(a, "point", None)
            rl = self.apply_map(self.rl, a, inverse=True)
            ck = self.apply_map(self.ck, a)
            for name, values in (
                ("A", a),
                ("B", b),
                ("relink", rl),
                ("ck", ck),
                ("average", (rl + ck) * 0.5),
                ("phase", self.phase.old_to_new(a)),
                ("hybrid", self.sharp.old_to_new(b)),
            ):
                out[name][sl] = values
        return out


def choose(indices, blocks, mesh_id, quota=POINTS):
    order = np.random.default_rng(144700 + mesh_id).permutation(indices)
    seen = {}
    rounds = []
    for i in order:
        key = tuple(blocks[i])
        k = seen.get(key, 0)
        seen[key] = k + 1
        if k == len(rounds):
            rounds.append([])
        rounds[k].append(i)
    return np.array([i for bucket in rounds for i in bucket][:quota], dtype=int)


def prepare(mirror, registration, prior, output):
    records, inventory = select_all(mirror)
    transform = Maps(prior)
    projected = transform(records["xyz"])
    out_b = transform.phase.recon.forward(records["xyz"])
    c = np.stack([projected[k] for k in NAMES], axis=1)
    screen = load_screen(registration)
    one = screen.apply(records["xyz"], projected["B"], c)
    two = screen.apply(records["xyz"], out_b, c)
    main = one["main"] & two["main"]
    strict = one["strict"] & two["strict"]
    if not one["even"].all() or not one["margin"].all():
        raise ValueError("Source mask disagreement")
    ids = []
    for k, entry in enumerate(inventory):
        scope = records["segment_idx"] == k
        idx = choose(np.flatnonzero(scope & main), records["block_xyz"], k)
        if not len(idx):
            raise RuntimeError("Empty mesh cohort")
        entry.update(
            main_screen=int((scope & main).sum()),
            strict_screen=int((scope & strict).sum()),
            selected=len(idx),
            strict_selected=int(strict[idx].sum()),
            selected_cells=len(np.unique(records["block_xyz"][idx], axis=0)),
        )
        for key in ("far_a", "far_b", "far_c"):
            entry["excluded_" + key[4:]] = int(np.sum(scope & ~(one[key] & two[key])))
        ids.append(idx)
        print(
            k,
            entry["main_screen"],
            entry["selected"],
            entry["strict_selected"],
            entry["selected_cells"],
            flush=True,
        )
    ids = np.concatenate(ids)
    selected = {k: a[ids] for k, a in records.items()}
    selected.update({k: a[ids] for k, a in projected.items()})
    selected.update(strict=strict[ids], id=ids)
    block = selected["block_xyz"]
    meta = {
        "candidates": len(main),
        "screened": int(main.sum()),
        "strict_eligible": int(strict.sum()),
        "n": len(ids),
        "strict_sampled": int(strict[ids].sum()),
        "cells": len(np.unique(block, axis=0)),
        "ids_sha256": hashlib.sha256(ids.astype("<i8").tobytes()).hexdigest(),
        "per_mesh": inventory,
    }
    output.mkdir(parents=True, exist_ok=True)
    np.savez(output / "centers.npz", **selected)
    (output / "design.json").write_text(json.dumps(meta, indent=2) + "\n")
    print({k: v for k, v in meta.items() if k != "per_mesh"})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for name in ("mirror", "registration", "prior", "output"):
        p.add_argument(name, type=Path)
    opt = p.parse_args()
    prepare(opt.mirror, opt.registration, opt.prior, opt.output)
