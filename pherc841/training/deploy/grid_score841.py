"""Development-only PHerc.841 score for a pair of already approved 64-cubes.

No file access, CT retrieval, selection by FFT quality, fitting, or global state.
Coordinate arguments are 64-cube indices in XYZ. Both supplied arrays use ZYX.
All model inputs/outputs are absolute level-zero XYZ. Supply the full R2 map
and its D0-to-F2 linear part, not a local derivative of a candidate map.
"""
from __future__ import annotations

from collections import Counter
from collections.abc import Mapping
import numpy as np


_SIDE = 64
_GRID = np.stack(np.meshgrid(*([np.arange(-12, 13, 3)] * 3), indexing="ij"), -1).reshape(-1, 3)
_MEASURES = ("primary", "positive_corners")


def _origin(index):
    address = np.asarray(index)
    if (address.shape != (3,) or address.dtype.kind not in "iu"
            or np.any(address < 0) or np.any(address > 1_000_000)):
        raise ValueError("Expected one nonnegative integer XYZ block index")
    return address.astype("i8") * _SIDE


def _volume(x):
    a = np.asarray(x)
    if a.shape != (_SIDE,) * 3 or a.dtype.kind not in "uif":
        raise ValueError("Expected a 64-cube of unnormalized numeric intensities in ZYX order")
    if a.dtype != np.uint8 and (not np.isfinite(a).all() or a.min() < 0 or a.max() > 255):
        raise ValueError("Expected finite raw 0..255 values")
    return a


def _inputs(models, linear_d_to_f2):
    if not isinstance(models, Mapping) or "r2" not in models:
        raise ValueError("Supply a mapping containing the complete official 'r2' model")
    models = dict(models)
    if isinstance(models["r2"], tuple):
        if len(models["r2"]) != 2 or linear_d_to_f2 is not None:
            raise ValueError("Supply the R2 D0-to-F2 linear part exactly once")
        models["r2"], linear_d_to_f2 = models["r2"]
    if linear_d_to_f2 is None:
        linear_d_to_f2 = getattr(models["r2"], "linear_d_to_f2", None)
    linear = np.asarray(linear_d_to_f2, dtype="f8")
    if linear.shape != (3,3) or not np.isfinite(linear).all() or np.linalg.matrix_rank(linear) < 3:
        raise ValueError("Need a nonsingular 3 by 3 linear_d_to_f2 matrix")
    for k, model in models.items():
        fn = getattr(model, "forward", model)
        if not isinstance(k, str) or not k or not callable(fn):
            raise ValueError("Need nonempty model names and forward functions")
        models[k] = fn
    return models, linear


def _to_f2(fn, xyz):
    pts = np.array(xyz, dtype="f8", order="C", copy=True)
    out = np.asarray(fn(pts))
    if out.shape != pts.shape or out.dtype.kind not in "uif":
        raise ValueError("Each model must return N × 3 numeric XYZ in F0")
    return (out.astype("f8", copy=False) + .5) / 4 - .5


def _trilinear(a, xyz):
    """Already in bounds. Integral coordinates at 63 do not require index 64."""
    lo = np.floor(xyz).astype(np.intp)
    hi = np.ceil(xyz).astype(np.intp)
    f = xyz - lo
    values = np.zeros(len(xyz), dtype="f8")
    positive = np.ones(len(xyz), dtype=bool)
    for bits in range(8):
        choose = np.array([bits & 1, bits & 2, bits & 4], dtype=bool)
        x, y, z = np.where(choose, hi, lo).T
        v = a[z, y, x].astype("f8", copy=False)
        weight = np.where(choose, f, 1 - f).prod(1)
        values += weight * v
        positive &= (v > 0) | (weight == 0)
    return values, positive


def _branch(n, reasons, sd=None, sf=None, r=None):
    return dict(ok=not reasons, n=int(n), reasons=reasons, std_d=sd, std_f=sf or {},
                r=r or {}, delta_vs_r2=({k: value - r["r2"] for k, value in r.items()} if r else {}))


def _measure(x, y):
    """The common coordinates must pass all eligibility checks for all methods."""
    n = len(x)
    if not n:
        return _branch(0, ["below_100"])
    sd = float(np.std(x))
    sf = {k:float(np.std(v)) for k,v in y.items()}
    reasons = (["below_100"] if n < 100 else []) + (["low_std_D"] if sd < 2 else [])
    reasons += ["low_std_F:" + k for k in sorted(y) if sf[k] < 2]
    if reasons:
        return _branch(n, reasons, sd, sf)
    a = (x - x.mean()) / sd
    r = {k:float(np.clip(np.mean(a*((v-v.mean()) / sf[k])), -1, 1)) for k,v in y.items()}
    return _branch(n, [], sd, sf, r)


def score_pair(d_xyz_index, f_xyz_index, d_array, f_array, models, *, linear_d_to_f2=None):
    """Return paired raw Pearson correlations and coverage for one development pair.

    Example models: {"r2": (pair841.prior, pair841.LINEAR_D_TO_F2), "fit": fitted}.
    A model can be a function or an object with .forward. If supplying plain
    models["r2"], give the common linear part as keyword linear_d_to_f2.
    None denotes a missing array. Bad shapes or model contracts raise. No
    point coordinates, CT, or registration records are returned.
    """
    funcs, linear = _inputs(models, linear_d_to_f2)
    d_origin, f_origin = _origin(d_xyz_index), _origin(f_xyz_index)
    info = dict(models=sorted(funcs), grid=len(_GRID), d_in_bounds=0, d_positive=0,
                f_in_bounds={}, f_nonfinite={}, f_zero_stencils={}, status=None)

    def fail(*reasons):
        info["status"] = reasons[0]
        for tag in _MEASURES:
            info[tag] = _branch(0, list(reasons))
        return info

    missing = [name for name,v in (("missing_D",d_array),("missing_F",f_array)) if v is None]
    if missing:
        return fail(*missing)
    d, fine = _volume(d_array), _volume(f_array)
    dc, fc = d_origin + 31.5, f_origin + 31.5
    f_at_dc = _to_f2(funcs["r2"], dc[None, :])[0]
    if not np.isfinite(f_at_dc).all():
        return fail("nonfinite_R2_center")
    # Transport the offset between block centers back to survey axes before halving it.
    center = np.rint(dc + .5 * np.linalg.solve(linear, fc - f_at_dc))
    if not np.isfinite(center).all():
        return fail("nonfinite_overlap")
    points = center + _GRID
    di = points - d_origin
    inside = ((di >= 0) & (di < 64)).all(1)
    info["d_in_bounds"] = int(inside.sum())
    if not inside.any():
        return fail("no_D_overlap")
    x, y, z = di[inside].astype(np.intp).T
    signal = d[z,y,x].astype("f8")
    positive = signal > 0
    info["d_positive"] = int(positive.sum())
    if not positive.any():
        return fail("no_positive_D")
    points = points[inside][positive]
    signal = signal[positive]
    common = np.ones(len(signal), bool)
    coords = {}
    for name, fn in funcs.items():
        xyz = _to_f2(fn, points) - f_origin
        finite = np.isfinite(xyz).all(1)
        use = finite & ((xyz >= 0) & (xyz <= 63)).all(1)
        info["f_in_bounds"][name] = int(use.sum())
        info["f_nonfinite"][name] = int((~finite).sum())
        coords[name] = xyz
        common &= use
    if not common.any():
        return fail("no_common_F")
    x = signal[common]
    responses = {}
    all_positive = np.ones(len(x), bool)
    for name, xyz in coords.items():
        response, positive = _trilinear(fine, xyz[common])
        responses[name] = response
        info["f_zero_stencils"][name] = int((~positive).sum())
        all_positive &= positive
    info["primary"] = _measure(x, responses)
    info["positive_corners"] = _measure(x[all_positive], {k:q[all_positive] for k,q in responses.items()})
    info["status"] = "ok" if info["primary"]["ok"] else info["primary"]["reasons"][0]
    return info


def summarize_pairs(records):
    """Summarize by pair, without pooling voxels or silently changing the model set."""
    rows = list(records)
    if not rows:
        return dict(attempted=0)
    names = rows[0]["models"]
    if any(q["models"] != names for q in rows):
        raise ValueError("All pairs must have the same comparison methods")
    report = dict(attempted=len(rows), models=names)
    for tag in _MEASURES:
        good = [r[tag] for r in rows if r[tag]["ok"]]
        misses = [r[tag]["reasons"] for r in rows if not r[tag]["ok"]]
        scores = {}
        for name in names:
            if not good:
                break
            current = np.array([r["r"][name] for r in good])
            delta = np.array([r["delta_vs_r2"][name] for r in good])
            scores[name] = dict(median_r=float(np.median(current)),
                                median_delta_vs_r2=float(np.median(delta)),
                                wins=int(np.count_nonzero(delta>0)), losses=int(np.count_nonzero(delta<0)),
                                ties=int(np.count_nonzero(delta==0)))
        report[tag] = dict(eligible=len(good), rejected=len(misses),
            first_reasons=dict(Counter(r[0] for r in misses)),
            all_reasons=dict(Counter(name for r in misses for name in r)),
            eligible_sites=sum(r["n"] for r in good), scores=scores)
    return report
