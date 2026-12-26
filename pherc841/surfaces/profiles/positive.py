"""Exact positive trilinear support for in-memory ZYX scans and XYZ queries.

No trimming, intensity interpolation, clipping or candidate-dependent masking.
A site passes only if every required corner has a finite value above zero.
"""
import numpy as np

POSITIVE = 0
OUTSIDE = 1
NONFINITE = 2
NONPOSITIVE = 3


def tap_status(volume_zyx, xyz, origin_xyz=(0, 0, 0)):
    """Return one uint8 status per position, preserving xyz.shape[:-1].

    OUTSIDE includes nonfinite coordinates. Among in-bounds points a
    nonfinite contributing tap takes precedence over zero or negative taps.
    Origin denotes the absolute XYZ coordinates of the crop's voxel [0,0,0].
    """
    volume = np.asarray(volume_zyx)
    coords = np.asarray(xyz, dtype=np.float64)
    origin = np.asarray(origin_xyz, dtype=np.float64)
    if volume.ndim != 3 or not volume.size or volume.dtype.kind not in "buif":
        raise ValueError("Expected a nonempty real ZYX volume")
    if coords.shape[-1:] != (3,) or origin.shape != (3,) or not np.isfinite(origin).all():
        raise ValueError("Expected XYZ positions and a finite XYZ origin")

    local = coords.reshape(-1, 3) - origin
    inside = ((local >= 0) & (local <= np.asarray(volume.shape[::-1]) - 1)).all(axis=1)
    status = np.full(len(local), OUTSIDE, dtype=np.uint8)
    p = local[inside]
    # Along each axis the positive-weight indices are precisely floor and
    # ceil. At an exact integer the two coincide, including on the last face.
    # Avoid multiplying tiny weights together, which could underflow to zero.
    lo = np.floor(p).astype(np.intp).T
    hi = np.ceil(p).astype(np.intp).T
    finite = np.ones(len(p), dtype=bool)
    positive = np.ones(len(p), dtype=bool)
    for z in (lo[2], hi[2]):
        for y in (lo[1], hi[1]):
            for x in (lo[0], hi[0]):
                taps = volume[z, y, x]
                finite &= np.isfinite(taps)
                positive &= taps > 0
    status[inside] = np.where(~finite, NONFINITE, np.where(positive, POSITIVE, NONPOSITIVE))
    return status.reshape(coords.shape[:-1])


def all_positive(volume_zyx, xyz, origin_xyz=(0, 0, 0)):
    """Return a Python bool. Empty grids and any unsupported point fail."""
    status = tap_status(volume_zyx, xyz, origin_xyz)
    return bool(status.size and (status == POSITIVE).all())
