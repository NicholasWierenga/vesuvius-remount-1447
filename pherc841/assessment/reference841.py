"""PHerc. 841 development and sealed point evaluation. No model fitting."""
from __future__ import annotations

import os
for var in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[var] = "1"

import csv
from hashlib import sha256
import numpy as np
from scipy.ndimage import map_coordinates

import pair841 as q
from controls841 import predictions
from fft841 import measure


def write_csv(path, rows):
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with path.open("w", newline="", encoding="utf8") as f:
        writer = csv.DictWriter(f, fieldnames=keys, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def grid(d, f, d0, f2, model=None):
    center = d0 + 31.5
    implied = q.f2(q.prior(center))
    mid = np.rint(center + .5 * np.linalg.solve(q.LINEAR_D_TO_F2, f2 + 31.5 - implied))
    grid = np.arange(-12, 13, 3)
    points = mid + np.stack(np.meshgrid(grid, grid, grid, indexing="ij"), axis=-1).reshape(-1, 3)
    local = points - d0
    keep = np.all((local >= 0) & (local <= 63), axis=1)
    vals = d[tuple(local[keep, ::-1].astype(int).T)]
    points, vals = points[keep][vals > 0], vals[vals > 0].astype(float)
    out = dict(grid_status="too_few", n_source=len(points), n_shared=0)
    if not len(points):
        return out
    coords = {k: q.f2(v) - f2 for k, v in predictions(points, model).items()}
    in_bounds = np.logical_and.reduce([np.all((v >= 0) & (v <= 63), axis=1) for v in coords.values()])
    out["n_shared"] = int(in_bounds.sum())
    if in_bounds.sum() < 100:
        return out
    signal = {k: map_coordinates(f, v[in_bounds, ::-1].T, order=1, prefilter=False, output=np.float64)
              for k, v in coords.items()}
    if vals[in_bounds].std() < 2 or any(v.std() < 2 for v in signal.values()):
        out["grid_status"] = "low_contrast"
        return out
    out["grid_status"] = "ok"
    out.update({k + "_r": float(np.corrcoef(vals[in_bounds], y)[0, 1]) for k, y in signal.items()})
    return out


def score(row, reader, model=None):
    role = row["role"]
    record = dict(role=role, site=row["site"], band=row["band"],
                  D=" ".join(map(str, row["D"])), F=" ".join(map(str, row["F"])))
    d0, f2 = (np.asarray(row[k], int) * 64 for k in ("D", "F"))
    try:
        d, f = (reader(k, row[k], role) for k in ("D", "F"))
    except (OSError, FileNotFoundError) as exc:
        return dict(record, status="missing_block", grid_status="missing_block"), dict(row, status="missing_block",
                                                                                       failure=type(exc).__name__)
    record.update(grid(d, f, d0, f2, model))
    ref = measure(d, f, d0, f2, q.LINEAR_D_TO_F2)
    ref.update(row)
    ref["D_decoded_sha256"], ref["F2_decoded_sha256"] = sha256(d).hexdigest(), sha256(f).hexdigest()
    for key in ("status", "peak", "refined_ncc", "overlap", "gap", "eigen_ratio", "octant_q75"):
        if key in ref:
            record[key] = ref[key]
    if "target_xyz" in ref:
        ref["D0_xyz"] = ref.pop("source_xyz")
        ref["F2_xyz"] = ref.pop("target_xyz")
        ref["F0_xyz"] = q.f0(ref["F2_xyz"]).tolist()
    if record["status"] == "ok":
        p = np.asarray(ref["D0_xyz"])[None, :]
        target = np.asarray(ref["F0_xyz"])
        for name, xyz in predictions(p, model).items():
            record[name + "_F0"] = float(np.linalg.norm(xyz[0] - target))
    return record, ref
