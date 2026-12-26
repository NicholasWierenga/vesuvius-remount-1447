"""Bounded trilinear interpolation of the official PHerc.841 coordinate map.

No image access. Arrays are indexed [z,y,x] with native XYZ in the last axis.
The tolerance is Euclidean distance in survey (D0) voxel equivalents, using
the ratio of voxel pitches for F0 outputs. Bounds refer to real arithmetic.
"""
from __future__ import annotations

import numpy as np

from .r2 import D_UM, F_UM, f0_to_f2, f2_to_f0


def _bound(transform, distance, half_diagonal):
    # For corner weights a_i and node offsets h_i at the interpolation point:
    # sum a_i h_i=0. Jensen and RMS-AM sandwich the interpolated radial norm
    # between r and sqrt(r*r + sum a_i |h_i|^2). The gap decreases with r,
    # and the weighted squared offset is <= the cell half diagonal squared.
    if half_diagonal == 0:
        return 0.0
    r = float(half_diagonal)
    gaps = r*r / (np.hypot(distance, r) + distance)
    return float(transform.interval_norm(gaps))


def _plan(transform, origin, size, step, tolerance):
    lengths = (size - 1) * step
    # Closest possible distance of each control to this axis-aligned patch.
    gap = np.maximum(np.maximum(origin - transform.control,
                                transform.control - (origin + lengths)), 0)
    distance = np.linalg.norm(gap, axis=1)

    def estimate(n):
        # An axis fully sampled at its requested centers adds no interpolation error.
        span = np.where(n < size - 1, lengths / n, 0.)
        return _bound(transform, distance, np.linalg.norm(span) / 2)

    lo, hi = 0, max(1, int(size.max() - 1))
    while hi - lo > 1:
        m = (lo + hi) // 2
        if estimate(m) <= tolerance:
            hi = m
        else:
            lo = m
    return np.minimum(hi + 1, size), estimate(hi)


def _expand(array, axis, size):
    old = array.shape[axis]
    if old == size:
        return array
    t = np.linspace(0., old-1, size)
    lower = np.minimum(t.astype(np.intp), old - 2)
    shape = [1]*array.ndim
    shape[axis] = size
    alpha = (t - lower).reshape(shape)
    left = array.take(lower, axis=axis)
    right = array.take(lower+1, axis=axis)
    return left + alpha * (right - left)


def grid(model, origin_xyz, shape_zyx=(64, 64, 64), *, inverse=False,
         step_xyz=1., tol_d=1e-3):
    """Return (mapped_xyz, stats) on a regular native voxel-center lattice.

    Default maps D0 to F0. inverse=True maps F0 to D0. Origin is the first
    input center in native XYZ. Set tol_d=0 for a fully evaluated grid.
    All output coordinates stay float64, unclipped, and unrounded.
    """
    origin = np.asarray(origin_xyz, float)
    size = np.asarray(shape_zyx)
    step = np.broadcast_to(np.asarray(step_xyz, float), (3,))
    if (origin.shape != (3,) or not np.isfinite(origin).all()
            or size.shape != (3,) or size.dtype.kind not in "iu" or (size < 1).any()
            or (step <= 0).any() or not np.isfinite(step).all()
            or not np.isfinite(tol_d) or tol_d < 0):
        raise ValueError("Need finite XYZ origin, positive XYZ steps, integer ZYX shape and nonnegative tolerance")
    size = size[::-1].astype(np.int64)
    distance_factor = 1.0 if inverse else F_UM / D_UM
    transform = model._f_to_d if inverse else model._d_to_f
    nodes, error = _plan(transform, origin, size, step, tol_d / distance_factor)
    axes = [np.linspace(start, start + (s-1)*dx, int(k))
            for start, s, dx, k in zip(origin, size, step, nodes)]
    # Input grid in [z,y,x,XYZ] order. Broadcast assignment avoids dense mesh temporaries.
    coords = np.empty((*nodes[::-1], 3), dtype=np.float64)
    coords[..., 0] = axes[0]
    coords[..., 1] = axes[1][:, None]
    coords[..., 2] = axes[2][:, None, None]
    mapped = transform(coords)
    for axis, length in enumerate(size[::-1]):
        mapped = _expand(mapped, axis, int(length))
    stats = dict(nodes_zyx=nodes[::-1].tolist(), evaluations=int(np.prod(nodes)),
                 points=int(np.prod(size)), bound_d=error*distance_factor,
                 native_output_bound=error, native_output_frame="D0" if inverse else "F0")
    return mapped, stats


def d0_to_f2_grid(model, origin_xyz, shape_zyx=(64, 64, 64), *, tol_d=1e-3):
    """First requested center in D0 XYZ. Return absolute F2 XYZ indexed by D0 ZYX."""
    xyz, info = grid(model, origin_xyz, shape_zyx, tol_d=tol_d)
    return f0_to_f2(xyz), dict(info, output_frame="F2", output_bound=info["native_output_bound"]/4)


def f2_to_d0_grid(model, origin_xyz, shape_zyx=(64, 64, 64), *, tol_d=1e-3):
    """First requested center in F2 XYZ. Return absolute D0 XYZ indexed by F2 ZYX."""
    return grid(model, f2_to_f0(origin_xyz), shape_zyx, inverse=True, step_xyz=4., tol_d=tol_d)
