"""Validate the unchanged acquisition driver's ordered D0/F2 block pairs."""

import numpy as np


def check_pairs(pair841, role, pairs, *, pool=None):
    """Return a fresh N × 2 × 3 int64 XYZ array in the requested order."""
    if role not in ("train", "dev"):
        raise PermissionError("Only train and dev selections are permitted")
    requested = np.asarray(pairs)
    if requested.shape == (2, 3):
        requested = requested[None]
    if (
        requested.ndim != 3
        or requested.shape[1:] != (2, 3)
        or not len(requested)
        or requested.dtype.kind not in "iu"
    ):
        raise ValueError("Expected nonempty integer XYZ block pairs")
    if (requested < 0).any() or (requested >= 2**31).any():
        raise IndexError("Invalid block index")
    result = np.array(requested, dtype=np.int64, copy=True, order="C")
    available = np.asarray(pair841.pool(role) if pool is None else pool)
    if (
        available.ndim != 3
        or available.shape[1:] != (2, 3)
        or available.dtype.kind not in "iu"
    ):
        raise ValueError("Invalid role pool")
    eligible = {
        row.tobytes() for row in np.ascontiguousarray(available, dtype=np.int64)
    }
    if any(row.tobytes() not in eligible for row in result):
        raise PermissionError("Proposed pair absent from the selected role pool")
    for i, frame in enumerate(("D", "F")):
        blocks = np.unique(result[:, i], axis=0)
        complete = np.asarray(pair841.full(frame, blocks))
        roles = np.asarray(pair841.block_roles(frame, blocks))
        if (
            complete.shape != (len(blocks),)
            or complete.dtype.kind != "b"
            or not complete.all()
        ):
            raise IndexError(f"Incomplete {frame} block")
        if roles.shape != (len(blocks),) or not (roles == role).all():
            raise PermissionError(f"Wrong role in {frame} footprint")
    return result
