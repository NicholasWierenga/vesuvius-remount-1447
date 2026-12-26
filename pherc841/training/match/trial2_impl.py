"""Local residual translation in co-gridded 3-D patches, without implicit padding.

Pass fixed and moving arrays in ZYX order. A returned (dx,dy,dz) means that a
fixed point (x,y,z) corresponds to (x+dx,y+dy,z+dz) in the moving array.
The coordinates are common grid indices, not physical units or source levels.
"""
from __future__ import annotations

from dataclasses import dataclass
from operator import index

import numpy as np
from scipy import fft, ndimage


@dataclass(frozen=True)
class Match:
    shift_xyz: tuple[float, float, float] | None
    accepted: bool
    reason: str
    score: float = 0.
    margin: float = 0.
    support: float = 0.
    cycle_error: float | None = None
    texture: float = 0.
    valid_count: int = 0


@dataclass
class _Peak:
    why: str = ""
    shift: np.ndarray | None = None
    score: float = 0.
    margin: float = 0.
    support: float = 0.
    texture: float = 0.
    count: int = 0


def _prepare(a, given):
    if given is None:
        valid = np.isfinite(a) & (a != 0)
    else:
        mask = np.asarray(given)
        if mask.shape != a.shape or mask.dtype != bool:
            raise ValueError("Expected a Boolean mask matching the input shape")
        valid = mask & np.isfinite(a)
    if valid.sum() < 128:
        return None, "support"
    x = np.where(valid, a, 0).astype("f4")
    known = x[valid]
    sd = known.std(dtype="f8")
    if not np.isfinite(sd) or sd < 1e-7:
        return None, "flat"
    x = np.clip((x - np.float32(known.mean(dtype="f8"))) / np.float32(sd), -5, 5)
    x[~valid] = 0
    weight = valid.astype("f4")
    fields = []
    for sigma in (.70, 2.30):
        # A normalized filter over real samples, never over zero-filled air.
        y = ndimage.gaussian_filter(x, sigma, mode="nearest", truncate=3)
        if not valid.all():
            mass = ndimage.gaussian_filter(weight, sigma, mode="nearest", truncate=3)
            y /= np.maximum(mass, .01)
        fields.append(y)
    fine, broad = fields[0] - fields[1], fields[1]
    if fine[valid].std() < 1e-5:
        return None, "flat"
    return (weight, fine, broad), ""


def _corr_fields(a, b, radius, core):
    """Overlap-normalized correlation, fixed core against sliding moving patch.

    FFT indexing is circular only outside the kept lags. For a template length
    n - 2r, the last retained tap is (n - 2r - 1) + 2r = n - 1 on each axis.
    """
    shape = b[0].shape
    extent = (slice(0, 2*radius + 1),) * 3

    def left(x):
        return fft.rfftn(x, s=shape, workers=1).conj()

    def right(x):
        return fft.rfftn(x, workers=1)

    def cross(u, v):
        return fft.irfftn(u*v, s=shape, workers=1, overwrite_x=True)[extent].astype("f8")

    va, vb = a[0][core], b[0]
    av, bv = left(va), right(vb)
    count = np.rint(cross(av, bv)).clip(min=0)
    inv = 1. / np.maximum(count, 1)
    scores = []
    for aa, bb in zip(a[1:], b[1:]):
        f, m = aa[core]*va, bb*vb
        af, bm = left(f), right(m)
        sx, sy = cross(af, bv), cross(av, bm)
        xx = cross(left(f*f), bv) - sx*sx*inv
        yy = cross(av, right(m*m)) - sy*sy*inv
        xy = cross(af, bm) - sx*sy*inv
        valid = (xx > 1e-6*count) & (yy > 1e-6*count) & (count > 0)
        denom = np.sqrt(np.maximum(xx, 0) * np.maximum(yy, 0))
        scores.append(np.divide(xy, denom, out=np.zeros_like(xy), where=valid).clip(-1, 1))
    return count, scores[0], scores[1]


def _quadratic(cube):
    # Derivatives at the integer maximum, including the cross-axis terms.
    axes = np.eye(3, dtype=int)
    def val(offset):
        return cube[tuple(1 + offset)]
    g = np.array([(val(e) - val(-e)) / 2 for e in axes])
    k = np.diag([2*cube[1,1,1] - val(e) - val(-e) for e in axes])
    for i in range(3):
        for j in range(i):
            e, f = axes[i], axes[j]
            k[i,j] = k[j,i] = (val(e-f) + val(f-e) - val(e+f) - val(-e-f)) / 4
    eig = np.linalg.eigvalsh(k)
    strength = float(eig[0] / max(eig[-1], 1e-9))
    if eig[0] < .002 or strength < .006:
        return None, strength
    return np.linalg.solve(k, g), strength


def _direction(a, b, radius, core, min_support):
    size = a[0][core].size
    available = int(a[0][core].sum())
    floor = max(128, int(np.ceil(size*.02)))
    if available < floor:
        return _Peak("support")
    count, fine, broad = _corr_fields(a, b, radius, core)
    minimum = max(floor, min_support*available)
    eligible = count >= minimum
    if not eligible.any():
        return _Peak("support", support=float(count.max()/available), count=int(count.max()))
    score = .8*fine + .2*broad
    masked = np.where(eligible, score, -np.inf)
    pos = np.unravel_index(masked.argmax(), score.shape)
    hit = _Peak(score=float(score[pos]), support=float(count[pos]/available), count=int(count[pos]))
    delta = np.asarray(pos) - radius
    grid = np.ogrid[tuple(slice(0, n) for n in score.shape)]
    rivals = sum((x - k)**2 for x, k in zip(grid, pos)) >= 7
    comparison = masked[rivals].max(initial=-np.inf)
    hit.margin = float(score[pos] - comparison) if np.isfinite(comparison) else 0.
    if hit.score < .30 or fine[pos] < .22:
        hit.why = "score"
    elif np.max(np.abs(delta)) == radius:
        hit.why = "boundary"
    elif hit.margin < .010:
        hit.why = "ambiguous"
    else:
        win = tuple(slice(i-1, i+2) for i in pos)
        if count[win].min() < .23*minimum:
            hit.why = "support"
            return hit
        sub, hit.texture = _quadratic(score[win])
        if sub is None:
            hit.why = "texture"
        else:
            hit.shift = delta + np.clip(sub,-.7,.7)
    return hit


def _downsample(fields):
    # The same 2x2x2 cell centers are used on both sides. A zero sample has
    # zero weight only if its supplied support is false.
    def mean(x):
        z, y, w = (k//2 for k in x.shape)
        return x[:2*z,:2*y,:2*w].reshape(z,2,y,2,w,2).mean((1,3,5))
    weight = mean(fields[0])
    return ((weight >= .5).astype("f4"),
            *(mean(v*fields[0])/np.maximum(weight,.125) for v in fields[1:]))


def _refine(a, b, initial, r):
    """Inverse-compositional fine-scale fit, normalized for gain and offset."""
    mask, feature, _ = a
    inside = (slice(r,-r),)*3
    available = np.flatnonzero(mask[inside])
    if len(available) > 4096:
        # Reproducible spatial subsampling without a regular lattice.
        rng = np.random.default_rng(0)
        available = np.sort(rng.choice(available, 4096, replace=False))
    loc = np.asarray(np.unravel_index(available, mask[inside].shape)) + r
    x = tuple(loc)
    target = feature[x].astype("f8")
    grad = np.stack([(feature[tuple(loc+v[:,None])] - feature[tuple(loc-v[:,None])])*.5
                     for v in np.eye(3,dtype=int)], axis=1).astype("f8")
    fixed = b[0] * b[1]
    u = initial.copy()
    for _ in range(6):
        q = loc + u[:,None]
        weight = ndimage.map_coordinates(b[0], q, order=1, prefilter=False)
        ok = weight >= .65
        if ok.sum() < max(64, .23*len(available)):
            return None
        moving = ndimage.map_coordinates(fixed, q, order=1, prefilter=False)
        ff = target[ok]
        mm = moving[ok].astype("f8") / weight[ok]
        ff -= ff.mean()
        mm -= mm.mean()
        nf, nm = ff @ ff, mm @ mm
        if min(nf, nm) < 1e-6:
            return None
        residual = ff - mm*np.sqrt(nf/nm)
        jac = grad[ok]
        jac -= jac.mean(0)
        jac -= ff[:,None]*((ff @ jac)/nf)
        gram = jac.T @ jac
        if np.linalg.eigvalsh(gram)[0] < .001*gram.trace():
            return None
        step = np.linalg.solve(gram, jac.T @ residual)
        if np.max(abs(step)) > 1.2:
            return None
        u += .85*step
        if np.max(abs(u)) >= r or np.linalg.norm(u-initial)>2.:
            return None
        if np.linalg.norm(step) < .01:
            break
    if np.linalg.norm(step) > .15:
        return None
    return u


def match_translation(fixed, moving, valid_fixed=None, valid_moving=None, *,
                      radius=8, min_support=.50):
    """Find a positive-contrast translation. Return no shift for a rejected match.

    Use equal ZYX arrays in the same sampling frame. Without an explicit mask,
    finite nonzero values are eligible. A supplied boolean mask permits measured
    zero values. NaNs are always invalid. The support statistic is the smaller
    of the two directional fractions of eligible core samples with a valid mate.
    Radius is in voxels per axis. The two central-core searches are independent.
    """
    a, b = np.asarray(fixed), np.asarray(moving)
    r = index(radius)
    if (a.ndim != 3 or a.shape != b.shape or min(a.shape) < 2*r + 8 or r < 2
            or not 0 < min_support <= 1 or a.dtype.kind not in "iuf" or b.dtype.kind not in "iuf"):
        raise ValueError("Use equal real ZYX arrays, radius >= 2, core >= 8, and 0 < min_support <= 1")
    aa, why = _prepare(a, valid_fixed)
    if why:
        return Match(None, False, why)
    bb, why = _prepare(b, valid_moving)
    if why:
        return Match(None, False, why)
    step = 2 if min(a.shape) >= 48 and r >= 4 else 1
    search_r = (r+1)//2 + 1 if step == 2 else r
    small_a, small_b = (_downsample(aa), _downsample(bb)) if step == 2 else (aa, bb)
    core = (slice(search_r, -search_r),) * 3
    forward = _direction(small_a, small_b, search_r, core, min_support)
    reverse = _direction(small_b, small_a, search_r, core, min_support)
    pair = (forward, reverse)
    cycle = None
    failure = forward.why or reverse.why
    if not failure:
        forward.shift = _refine(aa, bb, step*forward.shift, r)
        reverse.shift = _refine(bb, aa, step*reverse.shift, r)
        if forward.shift is None or reverse.shift is None:
            failure = "refinement"
    if not failure:
        cycle = float(np.linalg.norm(forward.shift + reverse.shift))
        if cycle > .75:
            failure = "cycle"
    shift = None if failure else tuple(float(x) for x in ((forward.shift - reverse.shift)/2)[::-1])
    return Match(shift, not failure, failure or "ok", min(h.score for h in pair),
                 min(h.margin for h in pair), min(h.support for h in pair),
                 cycle, min(h.texture for h in pair), min(h.count for h in pair))
