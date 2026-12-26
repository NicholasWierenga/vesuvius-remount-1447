"""Coordinate-only proximity to published PHerc. 841 fit landmarks.

Sources (attribution and terms in SOURCES.md)
- Vesuvius Challenge, PHerc0841, 20260319124803-to-20250821151531-r2:
  https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/PHerc0841/transforms/20260319124803-to-20250821151531-r2/fit/transform.json
- ericnyt, PHerc0841, same named pair in the registration atlas:
  https://github.com/ericnyt/vesuvius-volreg-130-atlas/tree/1cfe2501d32bed079cd22d89124fcf0f7d58a73d

D0 and F2 are voxel-center frames, not the same physical unit. The minimum
compares numerical voxel distances under the stated sensitivity convention.
This is not an influence radius or proof of statistical independence.
"""
from functools import lru_cache

import numpy as np
from scipy.spatial import cKDTree


def _points(x, name):
    a = np.asarray(x, dtype=np.float64)
    if a.ndim != 2 or a.shape[1] != 3 or not np.isfinite(a).all():
        raise ValueError(f"Expected finite N x 3 {name} coordinates in XYZ order")
    return a


def _trees(record, n):
    survey = _points(record["fixed_landmarks"], "D0 landmark")
    fine = _points(record["moving_landmarks"], "F0 landmark")
    if len(survey) != n or len(fine) != n:
        raise ValueError(f"Expected {n} published landmark pairs")
    # F0 = 4 * F2 + 1.5. Only the landmarks need the F0 -> F2 conversion.
    return cKDTree(survey, copy_data=True), cKDTree((fine + 0.5) / 4.0 - 0.5)


@lru_cache(maxsize=1)
def _published():
    import controls841

    return {
        "official": _trees(controls841.pair.R2, 330),
        "atlas": _trees(controls841.ATLAS, 297),
    }


def _query(d_xyz, official_f2_xyz, trees):
    d = _points(d_xyz, "D0")
    f = _points(official_f2_xyz, "F2")
    if len(d) != len(f):
        raise ValueError("Survey and fine positions must describe the same N vertices")
    return {
        key: (td.query(d, p=np.inf, workers=1)[0],
              tf.query(f, p=np.inf, workers=1)[0])
        for key, (td, tf) in trees.items()
    }


def frame_gaps(d_xyz, official_f2_xyz):
    """Return {'official': (D0, F2), 'atlas': (D0, F2)} distance vectors.

    Use corresponding N x 3 survey and published revision-2 fine mesh centers.
    The caller handles missing vertices and field-of-view restrictions. There
    is no filtering, remapping by a fitted candidate or physical rescaling.
    """
    return _query(d_xyz, official_f2_xyz, _published())


def gaps_by_map(d_xyz, official_f2_xyz):
    """Per-map nearest Chebyshev distance in either frame, as two N-vectors."""
    return {name: np.minimum(d, f) for name, (d, f)
            in frame_gaps(d_xyz, official_f2_xyz).items()}


def gaps(d_xyz, official_f2_xyz):
    """Return float64 shape (N,). For an inclusive radius use gaps(...) <= 160."""
    by_map = gaps_by_map(d_xyz, official_f2_xyz)
    return np.minimum(by_map["official"], by_map["atlas"])


def _self_check():
    """Sparse hand-computed checks, requiring no map files."""
    # The two F0 landmarks decode to (0,0,0) and (1000,1000,1000) at F2.
    a = dict(fixed_landmarks=[[0, 0, 0]], moving_landmarks=[[1.5, 1.5, 1.5]])
    b = dict(fixed_landmarks=[[500, 500, 500]], moving_landmarks=[[4001.5]*3])
    trees = {"official": _trees(a, 1), "atlas": _trees(b, 1)}
    outside = np.nextafter(160., np.inf)
    d = [[160, -160, 12], [250, 0, 0], [500, 503, 498], [outside, 0, 0], [250]*3]
    f = [[500]*3, [840, 1005, 1001], [750]*3, [500]*3, [1, -2, 3]]
    result = _query(d, f, trees)
    expected = {"official": ([160, 250, 503, outside, 250], [500, 1005, 750, 500, 3]),
                "atlas": ([660, 500, 3, 500, 250], [500, 160, 250, 500, 1002])}
    for name in expected:
        np.testing.assert_array_equal(result[name], expected[name])
    values = np.minimum.reduce([x for pair in result.values() for x in pair])
    np.testing.assert_array_equal(values, [160, 160, 3, outside, 3])
    np.testing.assert_array_equal(values <= 160, [True, True, True, False, True])
    empty = np.empty((0, 3))
    if _query(empty, empty, trees)["official"][0].shape != (0,):
        raise AssertionError("Empty query shape")
    for invalid in (np.zeros((2, 3)), np.zeros((5, 2)), np.full((5, 3), np.nan)):
        with np.testing.assert_raises(ValueError):
            _query(d, invalid, trees)


if __name__ == "__main__":
    _self_check()
    print("Synthetic proximity checks passed.")
