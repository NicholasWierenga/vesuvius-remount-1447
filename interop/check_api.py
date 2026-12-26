"""Optional public API checks. Run with the pinned scroll-relink package available."""
import os
for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[name] = "2"

import unittest
import numpy as np
from scroll_relink import segments, bend
from scrollphase.model import Transfer
from relink import B, C, for_carry, carry_metadata


class Compatibility(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.bc = for_carry(B, C)
        cls.cb = for_carry(C, B)
        cls.b = np.array([[10018., 3627., 6236.], [13410., 3878., 1705.]])
        cls.c = np.array([[9566.139531244098, 5356.0203974617125, 2331.549422738517],
                          [13148.108034803241, 5028.612304307097, 7146.578228180153]])

    def test_crosscheck_known_pherc1447_points(self):
        self.assertIs(type(self.bc), bend.Bend)
        for tr, a, b in ((self.bc, self.b, self.c), (self.cb, self.c, self.b)):
            np.testing.assert_allclose(segments.carry(a, tr), b, atol=2e-5, rtol=0)
            np.testing.assert_allclose(tr.forward(b), a, atol=2e-5, rtol=0)
            np.testing.assert_allclose(tr.backward(a), b, atol=2e-5, rtol=0)
        direct = Transfer(B).old_to_new(self.b[:, ::-1])[:, ::-1]
        np.testing.assert_allclose(segments.carry(self.b, self.bc), direct, rtol=0, atol=1e-9)
        np.testing.assert_allclose(segments.carry(self.c, self.cb),
                                   Transfer(B).new_to_old(self.c[:, ::-1])[:, ::-1], atol=1e-9, rtol=0)

    def test_native_local_linearization(self):
        for tr, fixed, moving in ((self.bc, self.b, self.c), (self.cb, self.c, self.b)):
            matrix = tr.near(fixed[0], reach=1.)
            center = matrix[:3, :3] @ moving[0] + matrix[:3, 3]
            np.testing.assert_allclose(center, fixed[0], atol=1e-4, rtol=0)
            self.assertGreater(np.linalg.det(matrix[:3, :3]), 0)

    def test_noncontiguous_holes_and_empty(self):
        arr = np.vstack((self.b, [-1.] * 3, [np.nan] * 3)).reshape(2, 2, 3)
        before = arr.copy()
        result = segments.carry(arr.transpose(1, 0, 2), self.bc).transpose(1, 0, 2)
        np.testing.assert_allclose(result[0], self.c, atol=1e-9, rtol=0)
        self.assertTrue(np.isnan(result[1]).all())
        np.testing.assert_array_equal(before, arr)
        self.assertEqual(segments.carry(np.empty((0, 3)), self.bc).shape, (0, 3))

    def test_wrong_coordinate_or_id_fails(self):
        for x in ([1., 1., np.nan], [1., np.inf, 1.], [10000., 1000., -1.],
                  [10000., 0., 8343.], [0., 0., 0.]):
            with self.assertRaises(ValueError):
                segments.carry(np.array([x]), self.bc)
        for source, target in ((B, B), (C, C), ("20250521151220", C)):
            with self.assertRaises(ValueError):
                for_carry(source, target)

    def test_frame_metadata(self):
        original = dict(format="tifxyz", uuid="w058", scale=[.05, .05], relinked=dict(to_volume=B))
        updated = carry_metadata(original, self.bc)
        self.assertEqual(updated["volume_id"], C)
        self.assertEqual(updated["scale"], original["scale"])
        self.assertNotIn("relinked", updated)
        self.assertEqual(carry_metadata(updated, self.cb)["volume_id"], B)
        for wrong in (dict(original, volume_id=C), dict(original, relinked={}),
                      dict(original, coordinate_level=1), dict(original, uuid="20251105093211")):
            with self.assertRaises(ValueError):
                carry_metadata(wrong, self.bc)

    def test_incompatible_file_export_is_blocked(self):
        with self.assertRaisesRegex(TypeError, "cannot be serialized"):
            bend.to_json(self.bc)


if __name__ == "__main__":
    unittest.main()
