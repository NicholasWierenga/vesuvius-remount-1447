"""Geometry-only audit and deterministic private site allocation for PHerc. 841."""
from __future__ import annotations

import os
for k in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[k] = "2"

from hashlib import sha256
import json
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree

import pair841 as q


def file_hash(path):
    return sha256(path.read_bytes()).hexdigest()


def checks():
    if file_hash(q.HERE / "PLAN.md") != "c56861f7d5cbd47ee98fb0c4be5c4ede2a27725cec2d2148b3349c64fcea5227":
        raise ValueError("Plan changed")
    holdout = q.DATA / "map_holdout.json"
    if file_hash(holdout) != "9e2ace2524f76be214dec135537b7231c2698cd4c32a1ca8ee548e7ba92491b6":
        raise ValueError("Unexpected official holdout")
    rows = json.loads(holdout.read_bytes())["patches"]
    old_d = np.asarray([r["centre_zyx"][::-1] for r in rows])
    old_f = q.f2(np.asarray([r["fine_zyx"][::-1] for r in rows]))
    return cKDTree(np.vstack((q.FIT_D, old_d))), cKDTree(np.vstack((q.f2(q.FIT_F), old_f)))


def select(role, quota, seed, used):
    pairs = q._pool(role)
    public_d, public_f = checks()
    if role == "dev":
        near = cKDTree(q.FIT_D).query(64 * pairs[:, 0] + 31.5, p=np.inf)[0] <= 320
        pairs = pairs[near]
    else:
        pairs = pairs[q.neighborhood("F", pairs[:, 1], role)]
        for k, tree in enumerate((public_d, public_f)):
            pairs = pairs[tree.query(64 * pairs[:, k, :] + 31.5, p=np.inf)[0] > 160]
    d, f = pairs[:, 0], pairs[:, 1]
    ordered = np.lexsort((d[:, 2], d[:, 1], d[:, 0]))
    if not np.array_equal(ordered, np.arange(len(pairs))):
        raise ValueError("Noncanonical draw order")
    rng = np.random.default_rng(seed)
    bands = (64 * d[:, 2] - 12800) // 320
    counts = [0] * 12
    selected = []
    d_cube = q.cubes("D", d)
    f_cube = q.cubes("F", f)
    for i in rng.permutation(len(d)):
        band = int(bands[i])
        if counts[band] >= quota:
            continue
        keys = [tuple(d_cube[i]), tuple(f_cube[i]), tuple(f[i] // 4)]
        if any(k in group for k, group in zip(keys, used)):
            continue
        for k, group in zip(keys, used):
            group.add(k)
        counts[band] += 1
        selected.append(dict(role=role, site=len(selected), band=band, D=d[i].tolist(), F=f[i].tolist()))
    if role != "dev":
        for frame in ("D", "F"):
            ix = np.array([r[frame] for r in selected])
            if not q.neighborhood(frame, ix, role).all() or len(np.unique(ix, axis=0)) != len(ix):
                raise ValueError("Neighborhood guard violation")
    return selected, counts


def main():
    allocation = json.loads((q.HERE / "ALLOCATION.json").read_bytes())
    used = [set() for _ in range(3)]
    for role, quota, seed in (("eval", 12, 84126), ("reserve", 8, 84127), ("dev", 2, 84125)):
        groups = used if role != "dev" else [set() for _ in range(3)]
        records, counts = select(role, quota, seed, groups)
        blob = json.dumps(records, separators=(",", ":")).encode()
        root = q.HERE if role == "dev" else q.HERE / "evidence"
        original = (root / f"{role}_sites.json").read_bytes()
        detail = dict(n=len(records), by_band=counts, sha256=sha256(blob).hexdigest())
        if blob != original or detail != allocation[role]:
            raise ValueError(f"{role} draw differs from frozen allocation")
        print(role, len(records), counts, detail["sha256"], flush=True)


if __name__ == "__main__":
    main()
