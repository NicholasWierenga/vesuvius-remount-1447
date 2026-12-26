"""R2-relative positive-ridge switch warning, with no data access or model fit."""
import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks

STEP = .5
F2_PITCH_UM = 9.612
QUORUM = 7


def project(r2_f0, candidate_f0, target_normal):
    """Project candidate minus full R2 in F2 voxel units, on a fixed XYZ normal.

    XYZ inputs can be center vectors or pointwise [..., 3] coordinates. Use
    [33,9,3] for the complete profile rays. Unavailable coordinates propagate.
    """
    ref, trial = (np.asarray(x, dtype=float) for x in (r2_f0, candidate_f0))
    n = np.asarray(target_normal, dtype=float)
    if ref.shape != trial.shape or ref.shape[-1:] != (3,):
        raise ValueError("Expected matched XYZ coordinates")
    if n.shape != (3,) or not np.isclose(np.linalg.norm(n), 1., rtol=1e-5):
        raise ValueError("Expected one finite unit XYZ target normal")
    n = n / np.linalg.norm(n)
    # Subtracting two F2=(F0+0.5)/4-0.5 positions cancels the constant.
    delta = (trial - ref) / 4.
    normal = delta @ n
    transverse = np.linalg.norm(delta - normal[..., None] * n, axis=-1)
    return normal, transverse


def _crests(trace, mode):
    if mode == "mask":
        active = trace >= .5
        jumps = np.diff(np.r_[0, active, 0].astype(np.int8))
        a, b = np.flatnonzero(jumps == 1), np.flatnonzero(jumps == -1) - 1
        keep = ((b - a + 1) * STEP <= 6) & (a >= 2) & (b <= len(trace)-3)
        return (a[keep] + b[keep]) / 2
    smooth = gaussian_filter1d(trace, 1.)
    peaks, _ = find_peaks(smooth, prominence=max(4., .2*np.ptp(smooth)),
                          width=(.5 / STEP, 6. / STEP))
    return peaks[(peaks >= 2) & (peaks <= len(trace)-3)]


def _anchor(trace, mode):
    """Return peak sample index, signed offset, left and right competitor offsets."""
    idx = _crests(trace, mode)
    if not len(idx):
        return None
    offsets = (idx - len(trace)//2) * STEP
    order = np.argsort(np.abs(offsets), kind="stable")
    j = order[0]
    a = offsets[j]
    if abs(a) > 2:
        return None
    if len(order) > 1:
        if abs(offsets[order[1]]) - abs(a) < 1 or np.min(abs(offsets[order[1:]]-a)) < 3:
            return None
    return (int(idx[j]), a,
            offsets[j-1] if j > 0 else np.nan,
            offsets[j+1] if j+1 < len(idx) else np.nan)


def _at_depth(value, depth):
    v = np.asarray(value, float)
    if v.ndim == 0:
        return np.full(9, float(v))
    if v.shape != (33, 9):
        raise ValueError("Supply scalar or [33,9] displacements in F2 voxels")
    return v[depth, np.arange(9)]


def score(d_values, f_values, shift_f2=0., transverse_f2=0., *, mode="ct"):
    """Evaluate one fixed R2 profile bundle against a proposed transfer.

    D depths span [-8,8] D0 by .5. F lags span [-12,12] F2 by .5 along
    the mapped +normal. F samples use the *same* 33 full-R2 warped depths.
    Missing or unavailable samples must be NaN. Valid CT zeros are retained.
    The calling study must precheck role, field of view, interpolation support
    and common trial coverage. All outputs refer to observed crests, not anatomy.
    """
    d, f = (np.asarray(x, float) for x in (d_values, f_values))
    if d.shape != (33, 9) or f.shape != (49, 33, 9):
        raise ValueError("Expected D[33,9] and F[49,33,9] profile arrays")
    if mode not in ("ct", "mask"):
        raise ValueError("Expected mode='ct' or normalized mode='mask'")
    out = dict(reference_supported=False, supported=False, mode=mode,
               source_rays=0, target_rays=0, coherent_rays=0, left_rays=0,
               right_rays=0, paired_rays=0, bracketed_rays=0, side=0,
               reference_distance_f2=None, trial_distance_f2=None, delta_distance_f2=None,
               reference_margin_f2=None, trial_margin_f2=None, delta_margin_f2=None,
               stable_votes=0, crossing_votes=0, switch_votes=0)
    def finish(status):
        return dict(out, status=status)

    if not (np.isfinite(d).all() and np.isfinite(f).all()):
        return finish("missing_support")
    if mode == "mask" and (min(d.min(), f.min()) < 0 or max(d.max(), f.max()) > 1):
        raise ValueError("Mask samples must be normalized to [0,1]")
    depth = np.zeros(9, dtype=int)
    source = np.full(9, np.nan)
    anchor = np.full(9, np.nan)
    rivals = np.full((2, 9), np.nan)
    for j in range(9):
        first = _anchor(d[:, j], mode)
        if first is None:
            continue
        depth[j], source[j] = first[:2]
        second = _anchor(f[:, depth[j], j], mode)
        if second is not None:
            anchor[j] = second[1]
            rivals[:, j] = second[2:]

    out["source_rays"] = int(np.isfinite(source).sum())
    out["target_rays"] = int(np.isfinite(anchor).sum())
    if out["source_rays"] < QUORUM:
        return finish("weak_source")
    if out["target_rays"] < QUORUM:
        return finish("weak_target")
    coherent = ((abs(source - np.nanmedian(source)) <= 1)
                & (abs(anchor - np.nanmedian(anchor)) <= 1))
    out["coherent_rays"] = int(coherent.sum())
    if out["coherent_rays"] < QUORUM:
        return finish("incoherent_anchors")
    for j, field in enumerate(("left_rays", "right_rays")):
        valid = coherent & np.isfinite(rivals[j])
        if valid.any():
            valid &= abs(rivals[j] - np.median(rivals[j, valid])) <= 1
        out[field] = int(valid.sum())
        if out[field] < QUORUM:
            rivals[j, :] = np.nan
        else:
            rivals[j, ~valid] = np.nan
    live = np.isfinite(rivals).any(axis=0)
    out["paired_rays"] = int(live.sum())
    out["bracketed_rays"] = int(np.isfinite(rivals).all(axis=0).sum())
    if out["paired_rays"] < QUORUM:
        return finish("no_coherent_rival")

    out["reference_supported"] = True
    a, b = anchor[live], rivals[:, live]
    def distances(t):
        da = np.abs(a - t)
        db = np.abs(b - t)
        db[~np.isfinite(b)] = np.inf
        return da, db, db.min(axis=0) - da

    d0, _, m0 = distances(0.)
    out["reference_distance_f2"] = float(np.median(d0))
    out["reference_margin_f2"] = float(np.median(m0))
    lag = _at_depth(shift_f2, depth)[live]
    lateral = _at_depth(transverse_f2, depth)[live]
    if not (np.isfinite(lag).all() and np.isfinite(lateral).all()):
        return finish("projection_missing")
    if (lateral < 0).any():
        raise ValueError("Transverse distances must be nonnegative")
    if np.max(lateral) > 1:
        return finish("projection_off_axis")
    if np.max(abs(lag)) > 10:
        return finish("projection_outside")

    out["supported"] = True
    da, db, margin = distances(lag)
    out["trial_distance_f2"] = float(np.median(da))
    out["trial_margin_f2"] = float(np.median(margin))
    out["delta_distance_f2"] = float(np.median(da-d0))
    out["delta_margin_f2"] = float(np.median(margin-m0))
    crossed = da - db >= 1
    clear = crossed & (db <= 2)
    out["stable_votes"] = int(np.count_nonzero((da <= 2) & (margin >= 1)))
    out["crossing_votes"] = int(crossed.sum(axis=1).max())
    out["switch_votes"] = int(clear.sum(axis=1).max())
    if out["switch_votes"] >= QUORUM:
        out["side"] = int(2*clear.sum(axis=1).argmax()-1)
        return finish("switch")
    if out["crossing_votes"] >= QUORUM:
        out["side"] = int(2*crossed.sum(axis=1).argmax()-1)
        return finish("crossed")
    if out["stable_votes"] >= QUORUM:
        return finish("stable")
    return finish("ambiguous")

