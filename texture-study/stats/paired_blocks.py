"""Paired image-metric summaries on fixed A-space sampling sites.

No CT, ink or mesh loader. Each call handles one metric on aligned sample vectors.
The caller supplies scores in the declared comparison order and the mesh-index key.
"""

import numpy as np

MESHES = (
    "20250702235910-auto_grown_20250702235910292",
    "20250703025628-auto_grown_20250703025628283",
    "20250703034159-auto_grown_20250703034159599",
    "20260928183143-w058",
    "20260928183144-w060",
    "20260928183145-w062",
)
K = len(MESHES)


def check_centers(xyz):
    """Check source coordinates, checkerboard parity and distance to cell faces."""
    p = np.asarray(xyz, dtype=np.float64)
    if (
        p.ndim != 2
        or p.shape[1] != 3
        or not len(p)
        or not np.isfinite(p).all()
        or (p < 0).any()
    ):
        raise ValueError("Use finite nonnegative source XYZ with shape (N,3)")
    cell = np.floor(p / 256).astype(np.int64)
    if (cell.sum(axis=1) % 2).any():
        raise ValueError("Odd-parity source cell")
    residual = p - 256 * cell
    if np.any(np.minimum(residual, 256 - residual) < 16):
        raise ValueError("Source center closer than 16 voxels to a cell face")
    return cell


def frequencies(rng, n, draws):
    """Draw joint ordinary block-bootstrap multiplicities in bounded chunks."""
    chunk = min(64, max(1, 400000 // n))
    for start in range(0, draws, chunk):
        nb = min(chunk, draws - start)
        ids = rng.integers(n, size=(nb, n))
        ids += n * np.arange(nb)[:, None]
        yield np.bincount(ids.ravel(), minlength=nb * n).reshape(nb, n).astype(float)


def named(names, values):
    return {k: float(v) for k, v in zip(names, values)}


def cells_from_sites(cell, mesh, values):
    # A cell has one global identity even when represented on several mesh copies.
    unique, index = np.unique(cell, axis=0, return_inverse=True)
    count = len(unique)
    pos = index.ravel() * K + mesh
    cols = [np.bincount(pos, minlength=K * count)]
    cols.extend(
        np.bincount(pos, weights=x, minlength=K * count) for x in values.values()
    )
    return np.stack(cols, axis=1).reshape(count, K, -1)


def estimates(totals):
    """Vectorized equal-mesh mean, always recomputed after weighting."""
    return (totals[..., 1:] / totals[..., :1]).mean(axis=-2)


def grid(tables, methods, left, right, contrasts, draws, seed):
    n = tables.shape[0]
    occupied = tables[:, :, 0] > 0
    by_mesh = occupied.sum(axis=0)
    rep = occupied.sum(axis=1)
    # Distinct-density check: give every represented mesh equal weight within a
    # physical cell, then each cell equal weight over the covered physical extent.
    cell_mean = (tables[:, :, 1:] / np.maximum(1, tables[:, :, :1])).sum(axis=1) / rep[
        :, None
    ]
    equal_cell = cell_mean.mean(axis=0)
    raw = estimates(tables.sum(axis=0))
    observed = raw[left] - raw[right]
    out = {
        "unique_cells": n,
        "cells_by_mesh": dict(zip(MESHES, by_mesh.tolist())),
        "cells_shared_between_meshes": int((rep > 1).sum()),
        "max_patches_in_cell": int(tables[:, :, 0].sum(axis=1).max()),
        "equal_cell_means": named(methods, equal_cell),
        "equal_cell_deltas": named(contrasts, equal_cell[left] - equal_cell[right]),
        "draws": draws,
        "seed": seed,
    }
    rng = np.random.default_rng(seed)
    chunks = []
    for weights in frequencies(rng, n, draws):
        s = (weights @ tables.reshape(n, -1)).reshape(-1, K, tables.shape[-1])
        ok = (s[:, :, 0] > 0).all(axis=1)
        means = estimates(s[ok])
        chunks.append(means[:, left] - means[:, right])
    paired = np.concatenate(chunks, axis=0)
    out.update(
        usable=len(paired), omitted=draws - len(paired), paired={}, critical_95=None
    )
    if len(paired) < max(2, (draws + 1) // 2) or np.min(by_mesh) < 2:
        out["reason"] = "Too few occupied cells or usable draws for uncertainty"
        return out
    lo, hi = np.quantile(paired, [0.025, 0.975], axis=0)
    sd = paired.std(axis=0, ddof=1)
    varying = np.ptp(paired, axis=0) > 64 * np.finfo(float).eps * np.maximum(
        1, np.abs(observed)
    )
    if np.any(varying):
        z = np.abs(paired[:, varying] - observed[varying]) / sd[varying]
        out["critical_95"] = float(np.quantile(z.max(axis=1), 0.95))
    out["constant_contrasts"] = [c for c, v in zip(contrasts, varying) if not v]
    for i, key in enumerate(contrasts):
        band = None
        if varying[i]:
            half = out["critical_95"] * sd[i]
            band = [float(observed[i] - half), float(observed[i] + half)]
        out["paired"][key] = {
            "delta": float(observed[i]),
            "sd": float(sd[i]),
            "percentile_95": [float(lo[i]), float(hi[i])],
            "simultaneous_95": band,
        }
    return out


def summarize(xyz, mesh, scores, pairs, *, draws=2000, seed=4):
    """Summarize one prespecified endpoint, with paired A-space cluster draws.

    xyz has shape (N,3) in native source voxels. mesh is an integer array in
    MESHES order. scores maps method names to numeric vectors, length N. Any
    nonfinite score removes that site from every method for this endpoint.
    pairs contains ordered (candidate, comparator) tuples, with positive
    differences favoring the candidate for larger-is-better metrics.
    """
    cell = check_centers(xyz)
    m = np.asarray(mesh)
    if (
        m.shape != (len(cell),)
        or m.dtype.kind not in "iu"
        or np.any((m < 0) | (m >= K))
    ):
        raise ValueError("Expected one integer mesh ID per center, indexed 0 through 5")
    m = m.astype(np.int64, copy=False)
    if not isinstance(draws, int) or draws < 2:
        raise ValueError("At least two draws required")
    methods = list(scores)
    if not methods or not pairs or not all(isinstance(k, str) and k for k in methods):
        raise ValueError("Supply named methods and at least one ordered pair")
    validity = np.ones(len(m), bool)
    invalid = {}
    for name in methods:
        arr = np.asarray(scores[name])
        if arr.shape != m.shape or arr.dtype.kind not in "iuf":
            raise ValueError(f"Invalid per-site scores for {name}")
        valid = np.isfinite(arr)
        invalid[name] = int((~valid).sum())
        validity &= valid
    names = [a + " minus " + b for a, b in pairs]
    if len(set(names)) != len(names) or any(a == b for a, b in pairs):
        raise ValueError("Duplicate or self comparison")
    left = [methods.index(a) for a, b in pairs]
    right = [methods.index(b) for a, b in pairs]
    total = np.bincount(m, minlength=K)
    m = m[validity]
    kept = np.bincount(m, minlength=K)
    if not kept.all():
        raise ValueError("The common-valid cohort must cover all six meshes")
    cell = cell[validity]
    values = {k: np.asarray(scores[k])[validity] for k in methods}
    by_mesh = (
        np.column_stack(
            [np.bincount(m, weights=x, minlength=K) for x in values.values()]
        )
        / kept[:, None]
    )
    delta = by_mesh[:, left] - by_mesh[:, right]
    record = {
        "proposed": int(total.sum()),
        "kept": len(m),
        "invalid_by_method": invalid,
        "per_mesh": {},
        "means": named(methods, by_mesh.mean(axis=0)),
        "comparisons": {},
        "grids": {},
    }
    for i, mesh_name in enumerate(MESHES):
        record["per_mesh"][mesh_name] = {
            "proposed": int(total[i]),
            "kept": int(kept[i]),
            "means": named(methods, by_mesh[i]),
            "deltas": named(names, delta[i]),
        }
    for i, name in enumerate(names):
        v = delta[:, i]
        loo = (v.sum() - v) / (K - 1)
        record["comparisons"][name] = {
            "delta": float(v.mean()),
            "positive_meshes": int(np.count_nonzero(v > 0)),
            "omit_one_mesh": named(MESHES, loo),
            "omit_one_mesh_range": [float(loo.min()), float(loo.max())],
        }
    for size in (256, 512):
        t = cells_from_sites(cell // (size // 256), m, values)
        record["grids"][str(size)] = grid(t, methods, left, right, names, draws, seed)
        del t
    return record
