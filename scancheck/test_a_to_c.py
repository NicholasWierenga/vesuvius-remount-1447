"""Synthetic test cases for the original-source support and diagnostic flags."""

from __future__ import annotations

import unittest
from types import SimpleNamespace

import numpy as np
import replay_a_to_c as core


class Replay(unittest.TestCase):
    def test_exact_cube_bounds_and_nested_support(self):
        points = np.array(
            [[0, 0, 0], [63, 63, 63], [63, 31, 0], [-0.01, 5, 6], [10, 10, 10]], float
        )
        predictions = {k: points.copy() for k in (*core.ROUTES, "scrollread")}
        predictions["harmos_refit"][2, 0] = np.nextafter(63.0, 64.0)
        predictions["scrollread"][4, 2] = np.nextafter(0.0, -1.0)
        self.assertEqual(
            core.support(predictions, core.OLD, 5).tolist(),
            [True, True, True, False, True],
        )
        self.assertEqual(
            core.support(predictions, core.ROUTES, 5).tolist(),
            [True, True, False, False, True],
        )
        self.assertEqual(
            core.support(predictions, predictions, 5).tolist(),
            [True, True, False, False, False],
        )

    def test_sample_flags_are_diagnostic_only(self):
        points = np.arange(12, dtype=float).reshape(4, 3)
        flags = np.array([1, 2, 6, 8], np.uint8)
        controls = lambda x: {k: x for k in core.ROUTES}
        maps, bits = core.evaluate(controls, points, lambda x: x, lambda x: flags)
        np.testing.assert_array_equal(flags, bits)
        self.assertTrue(core.support(maps, maps, len(points)).all())
        with self.assertRaises(ValueError):
            core.evaluate(controls, points, lambda x: x * np.nan, None)
        with self.assertRaises(ValueError):
            core.evaluate(controls, points, lambda x: x, lambda x: flags[:2])

    def test_candidate_support_recomputed_for_every_route(self):
        points = np.broadcast_to([1.0, 1.0, 1.0], (101, 3)).copy()
        loc = {k: points.copy() for k in (*core.ROUTES, "scrollread")}
        loc["scrollread"][:2, 0] = 64

        def scorer(v, c, xyz):
            n = sum(bool(x) for x in core.support(xyz, xyz, len(v)))
            if n < 100:
                return n, "too_few", {}
            return n, "ok", {k: 1.0 for k in xyz}

        fake = SimpleNamespace(grid_score=scorer)
        v = np.arange(101, dtype=float)
        _, old, control = core.metrics(v, None, loc, core.ROUTES, fake)
        _, new, full = core.metrics(v, None, loc, loc, fake)
        self.assertEqual((old, new), ("ok", "too_few"))
        self.assertEqual(set(control), set(core.ROUTES))
        self.assertEqual(full, {})


if __name__ == "__main__":
    unittest.main()
