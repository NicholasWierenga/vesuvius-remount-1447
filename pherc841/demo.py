"""Check a fitted PHerc.841 label pull using only generated integer addresses."""
import argparse
from collections import Counter
import json
import os
from pathlib import Path
from time import perf_counter

for key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np
from nonlinear_labels import pull_labels, iter_label_tiles

F_SHAPE = np.array((15121, 30469, 30469))
FRACTIONS = ((.15, .125, .875), (.5, .5, .5), (.85, .875, .125))


class Addresses:
    """D0 voxel IDs, computed only for each requested slice."""
    shape = (19400, 7703, 7703)
    dtype = np.dtype("int64")

    def __init__(self):
        self.stats = Counter()

    def __getitem__(self, box):
        z, y, x = [np.arange(s.start, s.stop, dtype="i8") for s in box]
        ids = ((z[:, None, None] * self.shape[1] + y[None, :, None]) * self.shape[2]
               + x[None, None, :])
        self.stats.update(reads=1, source_voxels=ids.size)
        self.stats["max_read_bytes"] = max(self.stats["max_read_bytes"], ids.nbytes)
        return ids


def direct(model, start, shape, level):
    ijk = np.indices(shape).reshape(3, -1).T + start
    step = 2 ** level
    xyz = ijk[:, ::-1] * step + (step - 1) / 2
    d = model.inverse(xyz)
    if not np.isfinite(d).all():
        raise ValueError("Nonfinite fitted coordinates")
    voxel = np.floor(d[:, ::-1] + .5).astype("i8")
    valid = ((voxel >= 0) & (voxel < Addresses.shape)).all(1)
    ids = np.zeros(len(d), dtype=Addresses.dtype)
    ids[valid] = np.ravel_multi_index(voxel[valid].T, Addresses.shape)
    support = np.full(len(d), np.nan)
    if valid.any():
        support[valid] = model.support(d[valid])
    return tuple(a.reshape(shape) for a in (ids, valid, support))


def run(model, side=32, fast=False):
    if not 32 <= side <= 64:
        raise ValueError("Choose a side of 32 through 64")
    if fast:
        from fast_labels import pull_fitted
    shape = (side,) * 3
    summary = []
    for level in (0, 2):
        totals = Counter()
        modes = {m:Counter() for m in ["ordinary", "grouped", "cut"] + (["fast"] if fast else [])}
        wall = Counter()
        for frac in FRACTIONS:
            start = np.floor(F_SHAPE * frac / 2**level).astype("i8") - side // 2
            kw = dict(image_shape0_zyx=F_SHAPE, level=level)
            begin = perf_counter()
            ids, valid, weights = direct(model, start, shape, level)
            wall["direct"] += perf_counter() - begin
            keep = valid & (weights >= .5)
            totals.update(sites=ids.size, in_bounds=int(valid.sum()), support_ge_half=int(keep.sum()),
                          support_zero=int((weights == 0).sum()), support_one=int((weights == 1).sum()))
            for mode, stats in modes.items():
                labels = Addresses()
                args = labels, model, start, shape
                seen = np.zeros(shape, dtype="u1")
                begin = perf_counter()
                if mode == "grouped":
                    pieces = iter_label_tiles(*args, tile_zyx=(16,16,16), read_limit=4096, **kw)
                else:
                    if mode == "fast":
                        patch, details = pull_fitted(*args, **kw)
                        stats.update(nodes=details.get("nodes", 0),
                                     direct_fallback=details.get("direct_fallback", details["points"]))
                    else:
                        patch = pull_labels(*args, min_support=.5 if mode == "cut" else None, **kw)
                    pieces = [(np.s_[:,:,:], patch, None)]
                for sl, patch, _ in pieces:
                    wall[mode] += perf_counter() - begin
                    seen[sl] += 1
                    want = keep[sl] if mode == "cut" else valid[sl]
                    if (not np.array_equal(patch.valid, want) or
                            not np.array_equal(patch.labels, np.where(want, ids[sl], 0))):
                        raise RuntimeError(f"Label or validity mismatch in {mode}, level {level}")
                    if mode != "fast" and not np.allclose(patch.field_support, weights[sl],
                                                          rtol=0, atol=1e-12, equal_nan=True):
                        raise RuntimeError(f"Support mismatch in {mode}, level {level}")
                    stats.update(checked=patch.valid.size, admitted=int(patch.valid.sum()))
                    stats["max_patch_payload_bytes"] = max(stats["max_patch_payload_bytes"],
                        patch.labels.nbytes + patch.valid.nbytes +
                        (0 if patch.field_support is None else patch.field_support.nbytes))
                    begin = perf_counter()
                if not (seen == 1).all():
                    raise ValueError("Tiling overlapped or omitted sites")
                stats.update(reads=labels.stats["reads"], source_voxels=labels.stats["source_voxels"])
                stats["max_read_bytes"] = max(stats["max_read_bytes"], labels.stats["max_read_bytes"])
        if not totals["in_bounds"]:
            raise ValueError("No valid addresses were exercised")
        summary.append(dict(level=level, patches=len(FRACTIONS), **totals,
                            exact_label_or_validity_differences=0, methods=modes,
                            wall_ms={k:round(t*1000,2) for k,t in wall.items()}))
    return dict(side=side, source_bytes_if_dense=int(np.prod(Addresses.shape))*8,
                ordinary_patch_payload_bytes=side**3*17, levels=summary)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--model", type=Path, default=Path("model.json"))
    cli.add_argument("--prior", type=Path, help="Explicit local official R2 record")
    cli.add_argument("--side", type=int, default=32, choices=range(32,65), metavar="32..64")
    cli.add_argument("--fast", action="store_true", help="Verify accelerated addresses and validity too")
    args = cli.parse_args()
    from model841 import load_model
    model = load_model(args.model) if args.prior is None else load_model(args.model, args.prior)
    print(json.dumps(run(model, args.side, args.fast), indent=2, allow_nan=False))
