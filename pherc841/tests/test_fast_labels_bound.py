"""Synthetic geometry and categorical arrays only. No prior download or model file."""
import unittest

import numpy as np

from fast_labels import addresses, bounds, pull_fitted
from model841 import CompactField, Registered
from nonlinear_labels import pull_labels
from official.r2 import R2


def toy(translation=0., amplitude=0.):
    # One radial control in the X output. The true middle sample touches
    # a half-voxel boundary while the chord between the endpoints misses it.
    d = dict(centre=[0.,0.,0.], scale=1., control_points=[[2.,0.,0.]],
             weights=[[amplitude,0.,0.]], affine=np.zeros((4,3)))
    matrix = np.eye(3,4)
    matrix[0,3] = translation
    prior = R2(dict(transformation_matrix=matrix, deformation=dict(d, inverse=d)))
    f = CompactField.__new__(CompactField)
    f.origin = f.offset = np.array([-1,-1,-1])
    f.spacing, f.step, f.shrink, f.cap, f.max_gradient = 160., 32., 1., 3., .25
    f.coeff = np.zeros((4,4,4,3))
    f.support = np.ones((4,4,4))
    return Registered(prior, f)


class TestFastLabels(unittest.TestCase):
    def test_chord_would_misclassify_exact_half_voxels(self):
        for boundary, expected in [(-.5,0), (.5,1), (1.5,2), (4.5,5)]:
            m = toy(boundary-2, 5e-5)
            ends = m.inverse(np.array([[0.,0.,0.], [5.,0.,0.]]))[:,0]
            chord = .6*ends[0] + .4*ends[1]
            self.assertEqual(int(np.floor(chord+.5)), expected-1)
            found, info = addresses(m, [0,0,0], (1,1,6), 1)
            self.assertEqual(info["nodes"], 2)
            self.assertGreater(info["direct_fallback"], 0)
            self.assertEqual(found[0,0,2,0], expected)
            labels = np.arange(5, dtype="u2").reshape(1,1,5)
            out, _ = pull_fitted(labels, m, (0,0,0), (1,1,6),
                                 image_shape0_zyx=(1,1,6), read_limit=1)
            self.assertEqual(bool(out.valid[0,0,2]), expected < 5)
            if expected < 5:
                self.assertEqual(out.labels[0,0,2], expected)

    def test_taper_curvature_alone_crosses_half_voxel(self):
        def tapered(m):
            m.field.coeff[..., 0] = .2
            m.field.support[:] = 0
            m.field.support[1, :, :] = 1
            return m

        # The prior is affine here. Only the compact correction curves the map.
        target = .4995
        shift = tapered(toy()).field.forward([[target, 0, 0]])[0, 0] - 4
        m = tapered(toy(shift))
        line = m.inverse([[0, 0, 0], [4, 0, 0], [8, 0, 0]])[:, 0]
        chord = (line[0] + line[2]) / 2
        self.assertLess(line[1], .5)
        self.assertGreater(chord, .5)
        mapped, info = addresses(m, [0, 0, 0], (1, 1, 9), 1)
        self.assertEqual(info["prior_bound_d0"], 0)
        self.assertLessEqual(chord - line[1], info["address_bound_d0"])
        self.assertEqual(int(mapped[0, 0, 4, 0]), 0)

    def test_singletons_masks_ignore_and_fine_centres(self):
        m = toy()
        labels = np.arange(25*24*23, dtype="u2").reshape(25,24,23)
        labels = np.ma.array(labels, mask=labels % 7 == 0)
        for shape in [(1,1,1), (1,4,5), (4,1,5), (4,5,1)]:
            opts = dict(image_shape0_zyx=labels.shape, level=2, read_limit=7, ignore_value=labels.data[2,2,2])
            out, _ = pull_fitted(labels, m, (0,0,0), shape, **opts)
            direct = pull_labels(labels, m, (0,0,0), shape, **opts)
            np.testing.assert_array_equal(out.labels, direct.labels)
            np.testing.assert_array_equal(out.valid, direct.valid)
            self.assertFalse(out.valid[0,0,0])
            self.assertIsNone(out.field_support)

    def test_decline_padded_centres_and_uncertifiable_fields(self):
        labels = np.zeros((9,9,9),dtype="u1")
        m = toy()
        out, _ = pull_fitted(labels, m, (1,1,1), (2,2,2), image_shape0_zyx=labels.shape, level=2)
        self.assertEqual(int(out.valid.sum()), 1)
        self.assertTrue(out.valid[0,0,0])
        # No bound should be issued for an active saturating coefficient.
        bad = toy()
        bad.field.coeff[0,0,0,0] = bad.field.cap
        with self.assertRaises(ValueError):
            bounds(bad)


if __name__ == "__main__":
    unittest.main()
