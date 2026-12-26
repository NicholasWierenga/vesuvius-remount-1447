"""Offline small tests. No network access, annotations or checkpoint required."""

import numpy as np
import pytest
from infer import robust_lut
from metrics import bootstrap, histograms, measures, quantize
from render import lift, mapped, normals, relink, sample
from volumes import need_cubes


def test_rank_and_ap_with_ties_and_unknown():
    y = np.array([[0, 1, 0, 1, 1]], bool)
    m = np.array([[1, 1, 1, 1, 0]], bool)
    x = np.array([[0, 1, 1, 2, 0]], np.uint8)
    h = histograms(y, m, x)
    assert h.sum() == 4
    np.testing.assert_allclose(measures(h.sum(0)), [0.875, (1 + 2 / 3) / 2, 0.5])
    np.testing.assert_allclose(
        bootstrap(h, draws=4), np.tile(measures(h.sum(0)), (4, 1))
    )
    assert quantize(np.array([0.5])).item() == 127
    with pytest.raises(ValueError):
        quantize(np.array([np.nan]))


def test_mad_against_raw():
    x = np.random.default_rng(23).integers(0, 256, 40000, dtype=np.uint8)
    z = np.clip(x.astype(np.float64), *np.percentile(x, [1, 99]))
    z -= np.median(z)
    z /= 1.4826 * np.median(abs(z))
    lut = robust_lut(np.bincount(x, minlength=256))
    np.testing.assert_allclose(lut[x], z, atol=1e-6)
    const = np.zeros(256, int)
    const[90] = 1024
    assert robust_lut(const)[90] == 0


def test_original_grid_and_direction():
    r, c = np.indices((5, 5))
    grid = np.stack((c * 4 + 30, r * 4 + 40, np.full_like(r, 50)), -1).astype(float)
    q = lift(grid, (0, 0, 16, 16))
    np.testing.assert_allclose(q[5, 3], [33, 45, 50])
    np.testing.assert_allclose(normals(q)[5, 3], [0, 0, -1], atol=1e-8)
    grid[1, 1] = -1
    invalid = lift(grid, (0, 0, 16, 16))
    assert np.isnan(invalid[3, 3]).all()
    assert np.isfinite(invalid[10, 10]).all()


def test_alignment_preserves_invalid_and_inverse_direction():
    t = {
        "transformation_matrix": [[1, 0, 0, 2], [0, 1, 0, -1], [0, 0, 2, 10]],
        "deformation": {
            "inverse": {
                "centre": [1, 2, 3],
                "scale": 4,
                "control_points": [[1, 2, 3]],
                "weights": [[0, 0, 2]],
                "affine": [[1, 0, 1], [0, 0, 0], [0, 0, 0], [0, 0, 0]],
            }
        },
    }
    p = np.array([[[5.0, 2, 3], [np.nan, np.nan, np.nan]]])
    out = mapped(p, lambda x: relink(x, t))
    np.testing.assert_allclose(out[0, 0], [4, 3, -4.5])
    assert np.isnan(out[0, 1]).all()


def test_physical_trilinear_across_chunk_edges():
    class Array:
        edge = 16

        def read(self, key):
            iz, iy, ix = np.indices((16,) * 3)
            return np.uint8(iz + key[0] * 16 + iy + key[1] * 16 + ix + key[2] * 16)

    y, x = np.indices((8, 8))
    q = np.stack((x + 11.25, y + 12.125, 28 + x * 0.0), -1)
    n = np.zeros_like(q)
    n[..., 2] = 1
    q[0, 0] = np.nan
    ratio = 8.64 / 8.139
    a = Array()
    cells = set(need_cubes(q, n, ratio, a.edge))
    result = sample(a, q, n, ratio, cells)
    assert np.all(result[:, 0, 0] == 0)
    expected = np.rint(
        11.25 + x + 12.125 + y + 28 + (np.arange(28)[:, None, None] - 13.5) * ratio
    )
    expected[:, 0, 0] = 0
    np.testing.assert_array_equal(result, expected)


def test_schedule_and_route_counts():
    from infer import starts
    from render import PANELS, TARGETS

    assert list(PANELS) == ["w058a", "w058b", "w060a", "w060b"]
    assert TARGETS["hybrid"] == TARGETS["phase"] == "new99"
    assert TARGETS["harmos"] == "vctomo"
    counts = []
    for _, _, h, w in PANELS.values():
        counts.append(len(starts(h, 384)) * len(starts(w, 384)))
    assert counts == [72, 72, 63, 63]


def test_cache_rejects_unknown_checkout(tmp_path):
    from run import guard

    source = tmp_path / "checkout"
    pkg = source / "scrollphase"
    pkg.mkdir(parents=True)
    for name in ("__init__.py", "model.py", "pherc1447.npz"):
        (pkg / name).write_bytes(b"")
    with pytest.raises(ValueError, match="calibration"):
        guard(tmp_path / "work", source)
    with pytest.raises(ValueError, match="separate"):
        guard(source / "out", source)


def test_paired_identical_maps():
    rng = np.random.default_rng(31)
    h = rng.integers(1, 20, (6, 2, 256))
    a = bootstrap(h, seed=3)
    b = bootstrap(h.copy(), seed=3)
    np.testing.assert_array_equal(
        np.percentile(a - b, [2.5, 97.5], axis=0), np.zeros((2, 3))
    )
