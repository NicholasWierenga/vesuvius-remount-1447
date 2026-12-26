"""Prespecified complete-support sensitivities, independent of primary scoring."""
from __future__ import annotations

import numpy as np
from scipy.ndimage import map_coordinates

import pair841 as q
from controls841 import predictions


def block_reason(x):
    if x.shape != (64, 64, 64) or not np.all(np.isfinite(x)):
        return "invalid"
    if not np.any(x):
        return "empty"
    if np.any(x <= 0):
        return "masked"
    if float(np.std(x, dtype=float)) < 3.:
        return "low_contrast"
    return "ok"


def positive_corners(array, points):
    """Require each contributing raw voxel to be positive, ignoring zero-weight taps."""
    inside = np.all(np.isfinite(points) & (points >= 0) & (points <= 63), axis=1)
    positive = inside.copy()
    xyz = points[inside]
    lo, hi = np.floor(xyz).astype(int), np.ceil(xyz).astype(int)
    keep = np.ones(len(lo), dtype=bool)
    for xpick, ypick, zpick in np.ndindex(2, 2, 2):
        x, y, z = (lo, hi)[xpick][:, 0], (lo, hi)[ypick][:, 1], (lo, hi)[zpick][:, 2]
        keep &= array[z, y, x] > 0
    positive[inside] = keep
    return inside, positive


def grid_reason(array, points):
    inside, positive = positive_corners(array, points)
    if not inside.all():
        return "outside", int(positive.sum())
    if not positive.all():
        return "masked", int(positive.sum())
    sample = map_coordinates(array.astype(float), points[:, ::-1].T, order=1, prefilter=False)
    return ("ok" if np.std(sample) >= 3. else "low_contrast"), int(positive.sum())


def sensitivity(site, metrics, d, f, model=None):
    d0, f2 = (np.asarray(site[k], int) * 64 for k in ("D", "F"))
    ds, fs = block_reason(d), block_reason(f)
    result = dict(D_nonzero=int(np.count_nonzero(d)), F2_nonzero=int(np.count_nonzero(f)),
                  D_sd=float(np.std(d)), F2_sd=float(np.std(f)), D_support=ds, F2_support=fs,
                  reference_complete=bool(metrics["status"] == "ok" and ds == fs == "ok"))
    ctr = d0 + 31.5
    mid = np.rint(ctr + np.linalg.inv(q.LINEAR_D_TO_F2) @ (f2 + 31.5 - q.f2(q.prior(ctr))) / 2)
    xyz = mid + np.indices((9, 9, 9)).reshape(3, -1).T * 3 - 12
    source_status, k = grid_reason(d, xyz - d0)
    result["grid_D_all"], result["grid_D_positive"] = source_status, k
    eligible = source_status == "ok"
    for name, projected in predictions(xyz, model).items():
        why, n = grid_reason(f, q.f2(projected) - f2)
        result[name + "_all"] = why
        result[name + "_positive"] = n
        eligible &= why == "ok"
    if eligible:
        if metrics["grid_status"] != "ok" or metrics["n_source"] != 729 or metrics["n_shared"] != 729:
            raise ValueError("Complete grid conflicts with primary support")
    result["grid_complete"] = bool(eligible)
    result["both_primary"] = metrics["grid_status"] == "ok" and metrics["status"] == "ok"
    result["both_complete"] = result["reference_complete"] and result["grid_complete"]
    return result


def confirm_reference(site, ref, d, f):
    if ref["status"] != "ok":
        return dict(confirmed=False, confirmation_status="no_reference")
    origin_d = 64 * np.asarray(site["D"])
    origin_f = 64 * np.asarray(site["F"])
    center = np.asarray(ref["D0_xyz"])
    target = np.asarray(ref["F2_xyz"])
    xyz = np.rint(center) + np.indices((9, 9, 9)).reshape(3, -1).T * 3 - 12
    source = xyz - origin_d
    fine = target + (xyz - center) @ q.LINEAR_D_TO_F2.T - origin_f
    shifts = np.vstack((np.zeros(3), np.eye(3), -np.eye(3)))
    why = []
    d_status, nd = grid_reason(d, source)
    if d_status != "ok":
        why.append("D_" + d_status)
    probes = [grid_reason(f, fine + dx) for dx in shifts]
    for label, (reason, n) in zip(("center", "xp", "yp", "zp", "xm", "ym", "zm"), probes):
        if reason != "ok":
            why.append("F_" + label + "_" + reason)
    record = dict(confirmed=False, confirmation_D_n=nd, confirmation_min_F_n=min(v for _, v in probes))
    if not why:
        source_vector = d[tuple(source.astype(int)[:, ::-1].T)].astype(float)
        values = [map_coordinates(f, (fine + dx)[:, ::-1].T, order=1, prefilter=False,
                                  output=np.float64) for dx in shifts]
        scores = np.corrcoef(np.vstack((source_vector, values)))[0, 1:]
        record.update(confirmation_r=float(scores[0]), confirmation_best_shift_r=float(max(scores[1:])))
        if scores[0] < .6:
            why.append("weak")
        if max(scores[1:]) > scores[0]:
            why.append("displaced_better")
    record.update(confirmed=not why, confirmation_status="|".join(why) if why else "ok")
    return record
