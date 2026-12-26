"""CPU-only numerical tests. All data are generated locally from fixed seeds."""

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view
from patch_ncc import patch_scores


def _direct(x):
    # Form the full 7 by 7 2D kernel independently from Pascal coefficients.
    k1 = np.array([0, 0, 1, 2, 1, 0, 0], dtype=float) / 4
    k3 = np.array([1, 6, 15, 20, 15, 6, 1], dtype=float) / 64
    kernel = np.outer(k1, k1) - np.outer(k3, k3)
    blocks = sliding_window_view(x.astype(float), (7, 7), axis=(-2, -1))
    return np.einsum("...ij,ij->...", blocks, kernel)


def _oracle(a, b):
    av, bv = _direct(a), _direct(b)

    def coeff(x, y):
        return np.corrcoef(x.ravel(), y.ravel())[0, 1]

    return {"V": coeff(av, bv), "T": coeff(av.mean(0), bv.mean(0)), "raw": coeff(a, b)}


def test_reference():
    rng = np.random.default_rng(319)
    a = rng.integers(0, 256, (12, 9, 17, 17), dtype=np.uint8)
    b = rng.integers(0, 256, a.shape, dtype=np.uint8)
    values = patch_scores(a, b)
    expected = [_oracle(x, y) for x, y in zip(a, b)]
    for k, v in values.items():
        assert v.dtype == np.float64 and v.shape == (12,)
        error = max(abs(v - np.array([pair[k] for pair in expected])))
        print(k, "independent convolution error", error)
        assert error <= 5e-13
    for sign in (1, -1):
        for v in patch_scores(a, sign * 1.81 * a + 205.2).values():
            np.testing.assert_allclose(v, sign, atol=1e-12, rtol=0)
    assert all(v.shape == (0,) for v in patch_scores(a[:0], b[:0]).values())
    for x, y in ((a, b[:1]), (a[:, 1:], b[:, 1:]), (a[0], b[0])):
        try:
            patch_scores(x, y)
        except ValueError:
            continue
        raise AssertionError("Mismatched input should be rejected")


def test_missing_and_constant():
    rng = np.random.default_rng(107)
    a = rng.normal(80, 2, (7, 9, 17, 17))
    b = a.copy()
    b[0, 0, 0, 0] = np.nan
    b[1, -1, -1, -1] = np.inf
    b[2] = 0
    b[3] = 100 + 1e-11 * rng.standard_normal(b.shape[1:])
    z, y, x = np.ogrid[-4:5, -8:9, -8:9]
    b[4] = 100 + z + y - 2 * x
    b[5] = 100 + 0.25 * (y * y + x * x)
    a[6, :, :4, :4] = b[6, :, :4, :4] = 0
    for k, v in patch_scores(a, b).items():
        assert np.isnan(v[:4]).all()
        assert np.isclose(v[-1], 1)
        if k == "raw":
            assert np.isfinite(v[4:6]).all()
        else:
            assert np.isnan(v[4:6]).all()


if __name__ == "__main__":
    test_reference()
    test_missing_and_constant()
    print("Synthetic unit checks passed")
