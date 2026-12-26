"""PHerc. 841 geometric displacement and sample-center coverage.

This is a coordinate comparison. Neither agreement with R2 nor an increase
in the number of in-field nodes establishes registration quality.
"""
from __future__ import annotations

import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path
import sys

import numpy as np

if __package__:
    from . import grid841 as grid
else:
    import grid841 as grid

R2_SHA = "61f199e32bb71b71d916aeb11e4281e347e9ea2a96e29bf8d89dd97ed0f1a323"
METHODS = ("official", "atlas", "official_affine", "yuichi_affine", "hagh_affine")
UNIT = grid.F_UM
THRESHOLD_F0 = 4.0


def _modules(prior_dir):
    if prior_dir is not None:
        sys.path.insert(0, str(Path(prior_dir).resolve()))
    try:
        import pair841
        import controls841
    finally:
        if prior_dir is not None:
            sys.path.pop(0)
    if pair841.MAP_SHA != R2_SHA or pair841.D != grid.D_ID or pair841.F != grid.F_ID:
        raise ValueError("Unexpected reference map or volume IDs")
    if prior_dir is not None:
        for mod in (pair841, controls841):
            if Path(mod.__file__).resolve().parent != Path(prior_dir).resolve():
                raise ValueError("A different reference module was already loaded")
    return pair841, controls841


def _mapped(pair, reference, controls, model, batch):
    """Push only existing vertices through each transform, restoring UV order."""
    valid = pair.d_valid
    if not np.array_equal(valid, pair.f_valid) or not np.array_equal(valid, pair.d_in_bounds):
        raise ValueError("Expected the paired masks and in-field D0 survey nodes")
    points = pair.d0[valid].astype(np.float64)
    names = METHODS if model is None else (*METHODS, "candidate")
    ordered = {k: np.empty_like(points) for k in names}
    for i in range(0, len(points), batch):
        pos = slice(i, i+batch)
        xyz = points[pos]
        values = controls.predictions(xyz.copy())
        if set(values) != set(METHODS):
            raise ValueError("Unexpected control set")
        official = reference.prior(xyz)
        if not np.allclose(official, values["official"], rtol=0, atol=1e-9):
            raise ValueError("The official control differs from the full nonlinear prior")
        values["official"] = official
        if model is not None:
            values["candidate"] = model.forward(xyz.copy())
        for key, y in values.items():
            arr = np.asarray(y)
            if arr.shape != xyz.shape or arr.dtype.kind not in "fiu" or not grid.valid_xyz(arr).all():
                raise ValueError(f"Expected complete finite mapped XYZ for {key}")
            ordered[key][pos] = arr
    maps = {}
    for k, flat in ordered.items():
        a = np.full(pair.d0.shape, -1., dtype=np.float64)
        a[valid] = flat
        maps[k] = a
    if not np.array_equal(maps["official"].astype(np.float32), pair.f0):
        raise ValueError("Official XYZ no longer reproduce the published -t2 grid")
    return maps


def central_normals(official, valid):
    """Central differences with increasing u (column) crossed with v (row)."""
    center = np.asarray(valid, bool)
    stencil = np.zeros_like(center)
    stencil[1:-1, 1:-1] = (center[1:-1, 1:-1] & center[:-2, 1:-1]
                            & center[2:, 1:-1] & center[1:-1, :-2] & center[1:-1, 2:])
    r, c = np.nonzero(stencil)
    u = official[r, c+1] - official[r, c-1]
    v = official[r+1, c] - official[r-1, c]
    normal = np.cross(u, v)
    scale = np.linalg.norm(normal, axis=1)
    ok = np.isfinite(scale) & (scale > 0)
    supported = stencil.copy()
    supported[r[~ok], c[~ok]] = False
    return supported, normal[ok]/scale[ok,None], int((~ok).sum())


def transitions(before, after):
    if before.shape != after.shape or before.dtype != bool or after.dtype != bool:
        raise ValueError("Expected matched binary center-support lists")
    return dict(in_to_in=int((before & after).sum()), in_to_out=int((before & ~after).sum()),
                out_to_in=int((~before & after).sum()), out_to_out=int((~before & ~after).sum()))


def components(official, mapped, valid, selected, normal):
    """Return scalar changes in full fine voxel units, with XYZ isotropic."""
    delta = mapped - official
    delta_local = delta[selected]
    signed = np.einsum("ij,ij->i", delta_local, normal)
    tangential = delta_local - normal*signed[:,None]
    return {
        "euclidean": np.linalg.norm(delta[valid], axis=1),
        "normal_signed": signed,
        "normal_absolute": np.abs(signed),
        "transverse_magnitude": np.linalg.norm(tangential, axis=1),
    }


def summarize(data):
    if not len(data):
        raise ValueError("No eligible vertices")
    percentiles = np.percentile(data*UNIT, (0, 10, 50, 90, 100), method="linear")
    return dict(n=len(data), min_um=float(percentiles[0]), p10_um=float(percentiles[1]),
                median_um=float(percentiles[2]), p90_um=float(percentiles[3]),
                max_um=float(percentiles[4]),
                abs_ge_one_f2=int((np.abs(data)>=THRESHOLD_F0).sum()))


def mapping_report(model=None, *, prior_dir=None, cache=grid.DEFAULT_CACHE, batch=2048,
                   candidate_id="candidate"):
    """Use a caller-supplied frozen model.forward(N x 3 D0 XYZ) if provided.

    No model paths or signal arrays are read. The model must map all existing
    survey vertices to full-resolution F0 XYZ. Tables include per-segment rows
    and a combined row per method computed from all individual vertices.
    """
    if type(batch) is not int or not 1 <= batch <= 65536:
        raise ValueError("Invalid batch size")
    if model is not None and not callable(getattr(model,"forward",None)):
        raise TypeError("Expected a model with .forward(xyz)")
    if model is not None and (not isinstance(candidate_id,str) or not candidate_id.strip()):
        raise ValueError("Supply a nonempty candidate identifier")
    reference, controls = _modules(prior_dir)
    meta = dict(scope="geometric displacement only", reference="official full nonlinear R2 in F0 XYZ",
                reference_sha256=reference.MAP_SHA, control_sha256=controls.FILES,
                mesh_manifest_sha256=grid.MANIFEST_SHA256, fine_um=UNIT,
                one_f2_um=grid.F2_UM, candidate_id=candidate_id if model is not None else None,
                orientation="increasing column crossed with increasing row; no anatomical sign",
                support="published -t2 float32 sample centers to unrounded mapped centers",
                denominator="all defined nodes; normal and transverse use valid five-point stencils",
                pooled="all vertices concatenated, no averaging of segment quantiles")
    coverage, support, displacement = [], [], []
    pooled, pooled_counts = {}, {}
    for segment in grid.SEGMENTS:
        pair = grid.load_pair(segment,cache)
        valid = pair.d_valid
        maps = _mapped(pair,reference,controls,model,batch)
        ref = maps["official"]
        central, normal, degenerate = central_normals(ref,valid)
        coverage.append(dict(segment=segment, rows=valid.shape[0], columns=valid.shape[1],
                             holes=int((~valid).sum()), vertices=int(valid.sum()),
                             stencil_centers=int(central.sum()), degenerate=degenerate,
                             stencil_outside_published_f2=int((central & ~pair.f2_in_bounds).sum())))
        for key, mapped in maps.items():
            points = mapped[valid]
            attrs = dict(segment=segment, method=key)
            for frame, before, after in (
                ("F0",pair.f_in_bounds[valid],grid.in_bounds(points,grid.F0_SHAPE_ZYX)),
                ("F2",pair.f2_in_bounds[valid],grid.in_bounds(grid.fine_level2(points),grid.F2_SHAPE_ZYX)),
            ):
                values = transitions(before,after)
                support.append(dict(**attrs,frame=frame,vertices=len(before),**values))
                total = pooled_counts.setdefault((key,frame),dict.fromkeys(values,0))
                for k,n in values.items():
                    total[k] += n
            for metric,data in components(ref,mapped,valid,central,normal).items():
                displacement.append(dict(**attrs,metric=metric,**summarize(data)))
                pooled.setdefault((key,metric),[]).append(data)
    for (key,frame),values in pooled_counts.items():
        support.append(dict(segment="all",method=key,frame=frame,vertices=sum(values.values()),**values))
    for (key,metric),blocks in pooled.items():
        displacement.append(dict(segment="all",method=key,metric=metric,**summarize(np.concatenate(blocks))))
    return dict(metadata=meta,coverage=coverage,support=support,displacement=displacement)


def write_report(report, out):
    out=Path(out)
    out.mkdir(parents=True,exist_ok=False)
    for k in ("coverage","support","displacement"):
        rows=report[k]
        with (out/(k+".csv")).open("w",encoding="utf-8",newline="") as f:
            writer=csv.DictWriter(f,fieldnames=rows[0],lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
    summary=report["metadata"].copy()
    summary["table_sha256"]={f.name:sha256(f.read_bytes()).hexdigest() for f in sorted(out.glob("*.csv"))}
    (out/"metadata.json").write_bytes(json.dumps(summary,indent=2,allow_nan=False).encode("utf-8"))
    return summary


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out",type=Path)
    parser.add_argument("--helper-dir", "--prior-dir", dest="prior_dir", type=Path, required=True)
    parser.add_argument("--cache",type=Path,default=grid.DEFAULT_CACHE)
    args=parser.parse_args()
    result=mapping_report(prior_dir=args.prior_dir, cache=args.cache)
    print(json.dumps(write_report(result,args.out),indent=2))

