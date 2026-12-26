"""Signed CT profile diagnostic on fixed coordinate grids. No I/O or fitting.

Positions use XYZ voxel centers. Images use ZYX. See PLAN.md for the fixed
scope, eligibility and interpretation. Pass the full nonlinear R2 inverse
map for d_to_f0. Never invert the sign of a CT intensity.
"""
import numpy as np
from scipy.ndimage import map_coordinates

D_UM = 9.366
F2_UM = 9.612
DEPTHS = np.arange(-16, 17) * 0.5
LAGS = np.arange(-24, 25) * 0.5
RAYS = np.array([(u, v) for v in (-2., 0., 2.) for u in (-2., 0., 2.)])
CENTER = 24
MIN_RMS = 3.0


def d_grid(d_xyz, u, v, normal):
    """Return XYZ positions in D0, depth first and V-major, U-minor rays."""
    p = np.asarray(d_xyz, dtype=np.float64)
    frame = np.asarray([u, v, normal], dtype=np.float64)
    if (p.shape != (3,) or not np.isfinite(p).all() or frame.shape != (3, 3)
            or not np.allclose(frame @ frame.T, np.eye(3), rtol=0, atol=1e-5)):
        raise ValueError("Supply a finite XYZ center and orthonormal u, v, normal")
    return p + (RAYS @ frame[:2])[None, :, :] + DEPTHS[:, None, None] * frame[2]


def f_grid(mapped_f0):
    """Return F2 lag-grid XYZ and its signed unit normal from 297 mapped F0 sites."""
    p = np.asarray(mapped_f0, dtype=np.float64)
    if p.shape != (33, 9, 3) or not np.isfinite(p).all():
        raise ValueError("Expected finite mapped F0 positions [33,9,3]")
    target = (p + .5) / 4 - .5
    # At zero source depth, center differences span four D0 units.
    axis = np.cross(target[16, 5] - target[16, 3], target[16, 7] - target[16, 1])
    length = np.linalg.norm(axis)
    along = target[18, 4] - target[14, 4]
    if length < 1e-10 or abs(axis @ along) <= 1e-10 * length:
        raise ValueError("Degenerate mapped frame")
    axis *= np.sign(axis @ along) / length
    return target[None, ...] + LAGS[:, None, None, None] * axis, axis


def grids(d_xyz, u, v, normal, d_to_f0):
    """Return D0 XYZ [33,9,3], F2 XYZ [49,33,9,3], unit F normal [3]."""
    src = d_grid(d_xyz, u, v, normal)
    mapped = np.asarray(d_to_f0(src.reshape(-1, 3)), dtype=np.float64)
    if mapped.shape != (297, 3):
        raise ValueError("D0 to F0 callback must map all 297 samples, in XYZ order")
    target, axis = f_grid(mapped.reshape(src.shape))
    return src, target, axis


def support_bounds(xyz):
    """Inclusive lower and upper XYZ indices needed for trilinear interpolation."""
    p = np.asarray(xyz, dtype=np.float64)
    if p.shape[-1:] != (3,) or not p.size or not np.isfinite(p).all():
        raise ValueError("Invalid sample coordinates")
    p = p.reshape(-1, 3)
    return np.floor(p.min(0)).astype(np.int64), np.ceil(p.max(0)).astype(np.int64)


def sample(volume_zyx, xyz, origin_xyz=(0, 0, 0), valid=None):
    """Trilinear sampling of one in-memory crop. Unavailable support returns NaN.

    valid is an optional Boolean mask in volume order. Nonfinite intensities
    count as missing. A genuine zero stays zero. Precheck the roles of all
    supporting voxels separately before loading anything from a real scan.
    """
    volume = np.asarray(volume_zyx)
    coords = np.asarray(xyz, dtype=np.float64)
    origin = np.asarray(origin_xyz, dtype=np.float64)
    if (volume.ndim != 3 or not volume.size or coords.shape[-1:] != (3,)
            or origin.shape != (3,) or not np.isfinite(origin).all()):
        raise ValueError("Expected a nonempty ZYX array with XYZ queries and origin")
    local = coords.reshape(-1, 3) - origin
    inside = ((local >= 0) & (local <= np.asarray(volume.shape[::-1]) - 1)).all(1)
    result = np.full(len(local), np.nan)
    good = np.isfinite(volume)
    if valid is not None:
        valid = np.asarray(valid)
        if valid.shape != volume.shape or valid.dtype != bool:
            raise ValueError("Validity must be a matching Boolean ZYX array")
        good &= valid

    def interp(values):
        return map_coordinates(values, local[inside, ::-1].T, output=np.float64,
                               order=1, prefilter=False, mode="constant", cval=np.nan)

    if good.all():
        result[inside] = interp(volume)
    else:
        value = interp(np.where(good, volume, 0))
        missing = interp(~good)
        result[inside] = np.where(missing == 0, value, np.nan)
    return result.reshape(coords.shape[:-1])


def _arrays(d_values, f_values):
    d = np.asarray(d_values, dtype=float)
    f = np.asarray(f_values, dtype=float)
    if d.shape != (33, 9) or f.ndim != 3 or f.shape[1:] != d.shape:
        raise ValueError("Expected D [33,9] and F [lags,33,9]")
    return d, f


def _correlations(d, f):
    # Center each ray independently in depth, pool the centered sample pairs.
    x = d - d.mean(0, keepdims=True)
    y = f - f.mean(1, keepdims=True)
    sd = np.sqrt(np.mean(x*x))
    sf = np.sqrt(np.mean(y*y, axis=(1, 2)))
    good = (sd >= MIN_RMS) & (sf >= MIN_RMS)
    r = np.divide(np.mean(y*x, axis=(1, 2)), sd*sf,
                  out=np.full(len(f), np.nan), where=good)
    return np.clip(r, -1, 1), sd, sf, x, y


def center_score(d_values, f_center):
    """Static score on corresponding sampled arrays. No lag eligibility filter."""
    d, f = _arrays(d_values, np.asarray(f_center)[None])
    if not np.isfinite(d).all() or not np.isfinite(f).all():
        return dict(center_status="missing_center", center_r=None)
    r, sd, sf, _, _ = _correlations(d, f)
    status = "source_contrast" if sd < MIN_RMS else (
        "target_contrast" if sf[0] < MIN_RMS else "ok")
    return dict(center_status=status, center_r=float(r[0]) if status=="ok" else None)


def _ray_agreement(x, y, peak_index):
    sd = np.sqrt(np.mean(x*x, axis=0))
    sf = np.sqrt(np.mean(y*y, axis=1))
    usable = (sd >= MIN_RMS) & (sf >= MIN_RMS)
    r = np.divide(np.mean(y*x, axis=1), sd*sf,
                  out=np.full_like(sf, -np.inf), where=usable)
    own_lag = LAGS[r.argmax(0)]
    return int(np.sum((np.abs(own_lag - LAGS[peak_index]) <= 1)
                      & (r[peak_index] >= .5)))


def score(d_values, f_values):
    """Diagnostic for a single fixed map. D [33,9], F [49,33,9].

    lag_f2 and lag_um are None on refusal. Positive means sample farther in
    the target along mapped +normal. A high peak is not a fixed-map score.
    """
    d, f = _arrays(d_values, f_values)
    if len(f) != len(LAGS):
        raise ValueError("Expected all 49 target lag samples")
    data = dict(**center_score(d, f[CENTER]), peak_r=None, peak_grid_f2=None,
                gap=None, agreeing_rays=None, lag_f2=None, lag_um=None)

    def finish(status):
        return dict(status=status, **data)

    if data["center_status"] != "ok":
        return finish(data["center_status"])
    if not np.isfinite(f).all():
        return finish("missing_search")
    r, _, _, x, y = _correlations(d, f)
    i = int(np.nanargmax(r))
    data.update(peak_r=float(r[i]), peak_grid_f2=float(LAGS[i]),
                agreeing_rays=_ray_agreement(x, y, i))
    distant = (np.abs(LAGS - LAGS[i]) >= 3) & np.isfinite(r)
    if distant.any():
        data["gap"] = float(r[i] - r[distant].max())
    if data["center_r"] <= 0:
        return finish("nonpositive_center")
    if r[i] < .65:
        return finish("weak")
    if i in (0, len(r)-1):
        return finish("boundary")
    if data["gap"] is None:
        return finish("missing_competitor")
    if data["gap"] < .08:
        return finish("ambiguous")
    left, mid, right = r[i-1:i+2]
    curvature = 2*mid - left - right
    if not np.isfinite(curvature) or curvature <= 0:
        return finish("unstable_peak")
    delta = float(LAGS[i] + .5 * (LAGS[1] - LAGS[0]) * (right - left) / curvature)
    if abs(delta) > 2:
        return finish("outside_local")
    if data["agreeing_rays"] < 7:
        return finish("ray_disagreement")
    data.update(lag_f2=delta, lag_um=delta * F2_UM)
    return finish("ok")
