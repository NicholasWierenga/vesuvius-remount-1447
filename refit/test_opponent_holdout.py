"""Small independent checks with synthetic arrays and no CT or source checkout."""

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import opponent_holdout as h


class Measures(unittest.TestCase):
    def test_masks_and_two_denominators(self):
        def sample(pre, post, residual):
            return h.outcome(
                {"before": pre, "match": post, "shift": np.asarray(residual)}
            )

        borderline = sample(0.1, 0.5, [0, 3, 4])
        better = sample(0.2, 0.51, [0, 0, 4])
        failed = sample(0.35, 0.49999999, [0, 0, 1])
        self.assertIsNone(h.outcome(None))
        result = h.summarize(
            [
                (borderline, better),
                (failed, better),
                (None, better),
                (borderline, None),
                (better, better),
            ]
        )
        self.assertEqual(result["attempted"], 5)
        self.assertEqual(
            result["relink"],
            {"no_measurement": 1, "below_gate": 1, "passed": 3, "pass_rate": 0.6},
        )
        self.assertEqual(result["remount"]["pass_rate"], 0.8)
        ncc, shift = result["pre_shift_ncc"], result["shift_B_voxels"]
        self.assertEqual(ncc["n"], 3)
        self.assertEqual(shift["n"], 2)
        self.assertEqual(shift["remount_closer_or_higher"], 1)
        self.assertEqual(shift["ties"], 1)
        self.assertEqual(ncc["remount_farther_or_lower"], 1)
        self.assertEqual(shift["median_remount_minus_relink"], -0.5)
        self.assertEqual(h.summarize([(failed, failed)])["shift_B_voxels"], {"n": 0})

    def test_strict_box_intersection_and_affine_direction(self):
        low = np.array([[0, 0, 0]])
        self.assertFalse(h.overlaps(low, np.array([64, 4, 4]), np.array([70, 8, 8])))
        self.assertTrue(h.overlaps(low, np.array([63, 4, 4]), np.array([70, 8, 8])))

        class Grid:
            @staticmethod
            def apply(matrix, corners):
                return (np.c_[corners, np.ones(len(corners))] @ matrix.T)[:, :3]

        matrix = np.eye(4)
        matrix[0, 3] = 256
        # B starts at 320. Inverting the C-to-B affine maps to C=64.
        # The first two voxels of padding reach the cube ending at 63.
        checks = h.exposure(Grid, np.array([320, 0, 0]), [np.eye(4), matrix], low, low)
        self.assertEqual(checks, [False, False, True])

    def test_reference_failures(self):
        o = np.zeros(3)
        value = {"fixed": o + 63.5, "match": 0.5, "shift": o}
        ref = {"ncc": 0.5, "shift_zyx": o}
        h.verify_reference(None, None, o)
        h.verify_reference(value, ref, o)
        for bad in (None, dict(ref, ncc=0.50001), dict(ref, shift_zyx=o + 2e-5)):
            with self.assertRaises(ValueError):
                h.verify_reference(value, bad, o)


if __name__ == "__main__":
    unittest.main()
