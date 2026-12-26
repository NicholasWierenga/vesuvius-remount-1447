"""Synthetic checks for the fixed NVU texture endpoint. No image files needed."""
import json
import unittest

import numpy as np

if __package__:
    from .texture import measure
else:
    from texture import measure

SHAPE = (9, 17, 17)


def reference_band(a):
    """Evaluate two full 2-D kernels directly without iterative smoothing."""
    g = np.array([1., 2., 1.]) / 4
    g3 = np.array([1., 6., 15., 20., 15., 6., 1.]) / 64
    kernel = np.pad(np.outer(g, g), 2) - np.outer(g3, g3)
    windows = np.lib.stride_tricks.sliding_window_view(a, (7, 7), axis=(1, 2))
    return np.einsum("nvuxy,xy->nvu", windows, kernel)


def fixture():
    n, v, u = np.indices(SHAPE)
    return 80 + 4.0 * n + 7 * np.sin(0.9 * u + n) + 19 * np.cos(0.5 * v + u)


class TestTexture(unittest.TestCase):
    def test_identity_and_sign(self):
        d = fixture()
        before = d.copy()
        for f, sign in ((d, 1), (1.3*d + 9, 1), (250-d, -1)):
            m = measure(d, f)
            self.assertEqual(m["status"], "ok")
            self.assertAlmostEqual(m["raw"], sign, places=13)
            self.assertAlmostEqual(m["r"], sign, places=13)
            json.dumps(m, allow_nan=False)
        np.testing.assert_array_equal(d, before)

    def test_direct_kernel_global_pool(self):
        rng = np.random.default_rng(841)
        d = rng.uniform(25, 100, SHAPE)
        f = 40 + d.copy()
        f[:3] = 245 - 2*d[:3]
        d[4] += 42
        expected = [reference_band(x) for x in (d, f)]
        self.assertEqual(expected[0].shape, (9, 11, 11))
        m = measure(d, f)
        self.assertEqual(m["status"], "ok")
        self.assertAlmostEqual(m["d_band_sd"], np.std(expected[0]), places=12)
        self.assertAlmostEqual(m["f_band_sd"], np.std(expected[1]), places=12)
        self.assertAlmostEqual(m["r"], np.corrcoef(*[x.ravel() for x in expected])[0, 1], places=12)
        self.assertAlmostEqual(m["raw"], np.corrcoef(d.ravel(), f.ravel())[0, 1], places=12)

    def test_normal_axis_is_preserved(self):
        n, v, u = np.indices(SHAPE)
        a = 100 + (n-4)*np.cos(0.6*v + u)*8
        b = a[::-1]
        # Normal averaging first would erase the signal entirely.
        self.assertAlmostEqual(measure(a, b)["r"], -1.0, places=13)

    def test_positive_raw_contrast_boundary(self):
        d = np.full(SHAPE, 100.)
        for j, a in enumerate((72., 3., 3.)):
            d[4, 7+j, 7:9] += [-a, a]
        # Sum of squared deviations = 2(72² + 3² + 3²) = 4 × 2601.
        at = measure(d, d)
        self.assertEqual(at["d_sd"], 2.)
        self.assertEqual(at["status"], "ok")
        below = measure(d, 100 + (d-100)*(1-1e-13))
        self.assertEqual(below["status"], "low_contrast")
        self.assertIsNone(below["r"])
        self.assertIsNone(below["raw"])

    def test_low_band_and_near_threshold(self):
        n, v, u = np.indices(SHAPE)
        d = 60. + 5*n + 2*v + u
        no_band = measure(d, d)
        self.assertEqual(no_band["status"], "low_band")
        self.assertEqual(no_band["d_band_sd"], 0.)
        self.assertIsNone(no_band["r"])
        self.assertAlmostEqual(no_band["raw"], 1.)
        texture = fixture()
        scale = np.std(reference_band(texture))
        for amplitude, expected in ((.99e-8, "low_band"), (1.01e-8, "ok")):
            a = d + texture*(amplitude / scale)
            self.assertEqual(measure(a, a)["status"], expected)

    def test_mask_and_float_positivity(self):
        d = fixture()
        edge = np.full(SHAPE, 100.)
        edge[:, :, :6] = 0.
        self.assertEqual(measure(edge, edge)["status"], "nonpositive")
        for value in (0., -1.):
            f = d.copy()
            f[0, 0, 0] = value
            out = measure(d, f)
            self.assertEqual((out["d_status"], out["f_status"]), ("ok", "nonpositive"))
            self.assertIsNone(out["r"])
            self.assertIsNone(out["raw"])
        f[0, 0, 0] = 1e-14
        self.assertEqual(measure(d, f)["status"], "ok")
        self.assertEqual(measure(d, np.zeros_like(d))["status"], "all_zero")
        self.assertEqual(measure(np.ones_like(d), d)["status"], "low_contrast")

    def test_missing_and_shape(self):
        d = fixture()
        for value in (np.nan, np.inf, -np.inf):
            f = d.copy()
            f[-1, -1, -1] = value
            out = measure(d, f)
            self.assertEqual(out["status"], "out_of_volume")
            self.assertIsNone(out["f_sd"])
            self.assertIsNone(out["r"])
            self.assertIsNone(out["raw"])
            json.dumps(out, allow_nan=False)
        for shape in ((0,), (17, 17, 9), (9, 17, 16), (1, 9, 17, 17)):
            with self.assertRaises(ValueError):
                measure(d, np.zeros(shape))


if __name__ == "__main__":
    unittest.main()

