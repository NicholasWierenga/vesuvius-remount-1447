"""Geometry-only paired-pull checks. The source reader must never run."""
import unittest
from unittest.mock import patch

import numpy as np

import paired_labels841 as paired
from model841 import Registered, CompactField
from official.r2 import R2


class Grid:
    shape = (1, 1, 5)
    dtype = np.dtype("u1")

    def __getitem__(self, region):
        raise AssertionError("This geometry test must stop before any source read")


def model_at(control, target_x):
    d = dict(centre=[0.,0.,0.], scale=1., control_points=[control],
             weights=[[2e-5,0.,0.]], affine=np.zeros((4,3)))
    m = np.eye(3,4)
    m[:,3] = [target_x,300,200] - np.asarray(control)
    prior = R2(dict(transformation_matrix=m, deformation=dict(d, inverse=d)))
    field = CompactField.__new__(CompactField)
    field.origin = field.offset = np.full(3, -1)
    field.step = field.spacing = 160.
    field.shrink, field.cap, field.max_gradient = 1., 3., .25
    field.coeff = np.zeros((8,8,8,3))
    field.coeff[...,0] = .2
    field.support = np.ones((8,8,8))
    return Registered(prior, field)


def trace(model, start, shape, level, direct=False):
    addresses = np.full((2, int(np.prod(shape)), 3), -1, dtype=np.int64)
    def save(_src, _out, valid, dest, local, _limit, _ignore):
        addresses.reshape(-1, 3)[dest] = local
        valid[dest] = True
        return 0, 0
    with patch.object(paired, "_gather", save):
        result = paired.pull_pair(Grid(), model, start, shape, source_origin_zyx=(200,300,400),
                                  level=level, direct=direct)
    return addresses, result.stats["mode"]


class PairedGeometry(unittest.TestCase):
    def test_half_tie_and_independent_crop_masks(self):
        for level in (0, 2):
            step = 1 << level
            start = (5, 9, 13)
            first = np.array(start[::-1]) * step + (step-1)/2
            center = first + [2*step,0,0]
            for tie, ids in [(399.5,(0,-1)),(400.5,(1,0)),(404.5,(-1,4))]:
                m = model_at(center,tie)
                edges = m.prior.inverse(np.stack((first,first+[5*step,0,0])))
                # The two-node chord rounds down. The actual tie must round up.
                chord = .6*edges[0,0]+.4*edges[1,0]
                self.assertLess(chord,tie)
                got,mode = trace(m,start,(1,1,6),level)
                exact,_ = trace(m,start,(1,1,6),level,direct=True)
                self.assertEqual(mode,"bounded")
                np.testing.assert_array_equal(got,exact)
                self.assertEqual(tuple(got[:,2,2]),ids)

    def test_partial_fov_delegates_and_retains_only_one_corner(self):
        for level in (0, 2):
            step = 1 << level
            last = np.array(paired.F0_SHAPE)//step - 1
            for start, index, corner in [(last,0,last), ([-1,-1,-1],7,[0,0,0])]:
                control = np.array(corner[::-1])*step+(step-1)/2
                found,mode = trace(model_at(control,402.),start,(2,2,2),level)
                self.assertEqual(mode,"direct")
                expected = np.full_like(found,-1)
                expected[:,index] = [0,0,2]
                np.testing.assert_array_equal(found,expected)


if __name__ == "__main__":
    unittest.main()
