import unittest

import numpy as np

from nonlinear_labels import iter_label_tiles, patch_key, pull_labels


class Identity:
    @staticmethod
    def inverse(x):
        return x


class ShiftWithSupport:
    @staticmethod
    def inverse(x):
        return x + np.array([3.0, 2.0, 1.0])

    @staticmethod
    def support(x):
        return np.clip((x[:, 0] - 3.0) / 2.0, 0.0, 1.0)


class Tests(unittest.TestCase):
    def setUp(self):
        self.labels = np.arange(15 * 17 * 27, dtype=np.uint16).reshape(15, 17, 27)
        self.shape = self.labels.shape

    def patch(self, model=None, start=(0, 0, 0), shape=(3, 4, 5), **kw):
        return pull_labels(self.labels, model or Identity(), start, shape,
                           image_shape0_zyx=self.shape, **kw)

    def test_axis_order_dtype_and_valid_zero(self):
        result = self.patch()
        np.testing.assert_array_equal(result.labels, self.labels[:3, :4, :5])
        self.assertEqual(result.labels.dtype, np.uint16)
        self.assertTrue(result.valid.all())
        self.assertTrue(result.has_foreground([0]))
        self.assertFalse(result.has_foreground([5]))
        self.assertEqual((result.source_reads, result.source_voxels), (1, 60))

    def test_anisotropic_shift_support_and_abstention(self):
        result = self.patch(ShiftWithSupport(), min_support=0.5)
        self.assertTrue((result.field_support[0, 0] == [0, 0.5, 1, 1, 1]).all())
        self.assertFalse(result.valid[:, :, 0].any())
        self.assertFalse(result.has_foreground([0]))
        np.testing.assert_array_equal(result.labels[:, :, 1:], self.labels[1:4, 2:6, 4:8])
        self.assertTrue(self.patch(ShiftWithSupport()).valid.all())

    def test_level_two_centres_and_last_partial_cell(self):
        patch = self.patch(level=2, shape=(4, 5, 7))
        np.testing.assert_array_equal(patch.labels[:, :4, :],
                                      self.labels[2:15:4, 2:16:4, 2:27:4])
        self.assertFalse(patch.valid[:, 4].any())
        self.assertTrue(patch.valid[:, :4].all())

    def test_ignore_and_empty_source(self):
        patch = self.patch(start=(0, 0, -1), ignore_value=1)
        self.assertFalse(patch.valid[:, :, 0].any())
        self.assertTrue(patch.valid[0, 0, 1])
        self.assertFalse(patch.valid[0, 0, 2])
        patch = self.patch(start=(50, 0, 0))
        self.assertEqual(patch.source_reads, 0)
        self.assertFalse(patch.has_foreground([0]))

    def test_nonfinite_and_edge_nearest(self):
        class Edge:
            @staticmethod
            def inverse(x):
                x[:, 0] = [-0.5, -0.5001, 0.5, np.nan, np.inf, 26.4999, 26.5]
                return x
        patch = self.patch(Edge(), shape=(1, 1, 7))
        self.assertEqual(patch.valid.ravel().tolist(), [True, False, True, False, False, True, False])
        self.assertEqual(patch.labels.ravel().tolist(), [0, 0, 1, 0, 0, 26, 0])

    def test_curved_interior_extremum(self):
        class Bend:
            @staticmethod
            def inverse(x):
                x[:, 0] += 15 * (1 - ((x[:, 2] - 2) / 2) ** 2)
                return x
        self.labels.fill(0)
        self.labels[2, 2, 17] = 65535
        patch = self.patch(Bend(), shape=(5, 5, 5))
        self.assertTrue(patch.has_foreground([65535]))
        self.assertEqual(patch.labels[2, 2, 2], 65535)
        self.assertFalse(self.patch(shape=(5, 5, 5)).has_foreground())
        self.assertEqual(np.count_nonzero(patch.labels), 1)

    def test_batch_and_read_limits(self):
        patch = self.patch(ShiftWithSupport(), read_limit=5, batch=11)
        self.assertGreater(patch.source_reads, 11)
        np.testing.assert_array_equal(patch.labels, self.labels[1:4, 2:6, 3:8])
        self.assertTrue(patch.valid.all())

    def test_tiling_preserves_negative_edges_and_residual_mask(self):
        start, shape = (1, -1, 0), (11, 16, 25)
        expected = self.patch(ShiftWithSupport(), start, shape, min_support=0.5)
        values = np.empty(shape, np.uint16)
        valid = np.empty(shape, bool)
        support = np.empty(shape)
        hits = np.zeros(shape, np.int64)
        for sl, piece, info in iter_label_tiles(self.labels, ShiftWithSupport(), start, shape,
                                               min_support=0.5, tile_zyx=(4, 7, 9),
                                               image_shape0_zyx=self.shape):
            self.assertIsNone(info)
            values[sl], valid[sl], support[sl] = piece.labels, piece.valid, piece.field_support
            hits[sl] += 1
        np.testing.assert_array_equal(hits, 1)
        np.testing.assert_array_equal(valid, expected.valid)
        np.testing.assert_array_equal(values, expected.labels)
        np.testing.assert_array_equal(support, expected.field_support)

    def test_rejects_invalid_configurations(self):
        for kwargs in ({"level": -1}, {"batch": 0}, {"min_support": 0.5},
                       {"read_limit": 0}, {"shape": (1, 1, 1.5)}, {"shape": (0, 2, 3)}):
            with self.assertRaises(ValueError):
                self.patch(**kwargs)
        with self.assertRaises(TypeError):
            pull_labels(self.labels.astype("f4"), Identity(), (0,)*3, (1,)*3,
                        image_shape0_zyx=self.shape)

    def test_cache_distinguishes_bend_policy_and_level(self):
        aff = b"same-affine"
        keys = [patch_key("abc", [aff, bend], self.shape, level, cut, ignore)
                for bend in (b"bend1", b"bend2") for level in (0, 2)
                for cut in (None, .1) for ignore in (None, 255)]
        self.assertEqual(len(set(keys)), len(keys))

    def test_zarr_sliced_across_chunk_boundaries(self):
        import zarr
        store = zarr.storage.MemoryStore()
        src = zarr.create_array(store=store, data=self.labels, chunks=(4, 3, 5), compressors=None)
        patch = pull_labels(src, ShiftWithSupport(), (1, 2, 3), (7, 8, 9),
                            image_shape0_zyx=self.shape)
        np.testing.assert_array_equal(patch.labels, self.labels[2:9, 4:12, 6:15])
        self.assertTrue(patch.valid.all())


if __name__ == "__main__":
    unittest.main()
