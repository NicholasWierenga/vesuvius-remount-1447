"""Paired image-only correlations for small surface-aligned cuboids.

Inputs are native linear CT intensities, shape (batch, normal, row, col).
Check physical support outside this function. A missing sample may be NaN.
No offsets, fitting, intensity thresholding or data-dependent cropping.
"""
import numpy as np

PATCH = (9, 17, 17)
EPS = 1e-8


def _smooth(x):
    """Separable [1, 2, 1] / 4 in each tangent direction, valid support."""
    y = (x[..., :-2, :] + 2 * x[..., 1:-1, :] + x[..., 2:, :]) * 0.25
    return (y[..., :-2] + 2 * y[..., 1:-1] + y[..., 2:]) * 0.25


def _band(x):
    g = _smooth(x)
    return g[..., 2:-2, 2:-2] - _smooth(_smooth(g))


def _ncc(x, y, valid):
    """One correlation per batch entry, including all planes in one vector."""
    a = x.reshape(len(x), -1)
    b = y.reshape(len(y), -1)
    ac = a - a.mean(axis=1, keepdims=True)
    bc = b - b.mean(axis=1, keepdims=True)
    sa = np.sqrt(np.mean(ac * ac, axis=1))
    sb = np.sqrt(np.mean(bc * bc, axis=1))
    ok = valid & (sa > EPS) & (sb > EPS)
    out = np.full(len(x), np.nan)
    np.divide(np.mean(ac * bc, axis=1), sa * sb, out=out, where=ok)
    return np.clip(out, -1, 1)


def patch_scores(a, b):
    """Return V, T, raw float64 arrays of shape (batch,), NaN if unavailable.

    V is the in-plane bandpass NCC, T is the depth-averaged bandpass NCC,
    and raw is full cuboid NCC. Use common physical support and a separate
    common finite set per metric across all methods under comparison.
    """
    a = np.asarray(a, dtype=np.float64)
    b = np.asarray(b, dtype=np.float64)
    if a.shape != b.shape or a.ndim != 4 or a.shape[1:] != PATCH:
        raise ValueError("Both patches must have shape (n, 9, 17, 17)")
    if len(a) == 0:
        return {name: np.empty(0, dtype=float) for name in ("V", "T", "raw")}
    axes = (1, 2, 3)
    valid = np.isfinite(a).all(axis=axes) & np.isfinite(b).all(axis=axes)
    if not valid.all():
        a = np.where(valid[:, None, None, None], a, 0)
        b = np.where(valid[:, None, None, None], b, 0)
    return {
        "V": _ncc(_band(a), _band(b), valid),
        "T": _ncc(_band(a.mean(axis=1)), _band(b.mean(axis=1)), valid),
        "raw": _ncc(a, b, valid),
    }
