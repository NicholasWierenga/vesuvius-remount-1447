"""Synthetic geometry controls. Run with python -m unittest test_patch_geometry.py."""

import hashlib
import json
import unittest
from unittest.mock import patch

import numpy as np
import patch_geometry as geom


def frame():
    n, v, u = np.mgrid[-4:5, -8:9, -8:9]
    return np.stack([u, v, n], axis=-1).astype(float)[None]


def result(transform):
    x = frame() @ np.asarray(transform, dtype=float) * (geom.A_UM / geom.C_UM)
    return geom._summarize(geom.patch_metrics(x))


class TestGeometry(unittest.TestCase):
    def test_rotation_and_units(self):
        m = result([[0, 1, 0], [-1, 0, 0], [0, 0, 1]])
        self.assertAlmostEqual(m["median_site_median_signed_spacing_um"], geom.A_UM)
        self.assertAlmostEqual(m["median_site_median_angle_deg"], 0)
        self.assertEqual(m["sites_any_nonpositive_det"], 0)
        self.assertEqual(m["sites_any_outside10pct"], 0)

    def test_reflection_is_not_absorbed(self):
        m = result(np.diag([1, 1, -1]))
        self.assertAlmostEqual(m["median_site_median_signed_spacing_um"], -geom.A_UM)
        self.assertAlmostEqual(m["median_site_median_angle_deg"], 180)
        self.assertEqual(m["nonpositive_det_positions"], 7 * 15 * 15)
        self.assertEqual(m["sites_any_negative_det"], 1)
        self.assertEqual(m["sites_any_outside20pct"], 1)

    def test_obliquity_is_separate_from_spacing(self):
        m = result([[1, 0, 0], [0, 1, 0], [0.5, 0, 1]])
        self.assertAlmostEqual(m["median_site_median_signed_spacing_um"], geom.A_UM)
        self.assertAlmostEqual(
            m["median_site_median_angle_deg"], np.degrees(np.arctan(0.5))
        )
        self.assertEqual(m["sites_any_gt10deg"], 1)
        self.assertEqual(m["sites_any_outside10pct"], 0)

    def test_independent_spacing_cutoffs(self):
        m = result(np.diag([1, 1, 0.85]))
        self.assertEqual(m["sites_any_outside10pct"], 1)
        self.assertEqual(m["sites_any_outside20pct"], 0)
        self.assertEqual(m["sites_any_gt10deg"], 0)
        self.assertAlmostEqual(m["p95_site_max_abs_spacing_error_pct"], 15)
        self.assertEqual(result(np.diag([1, 1, 1.25]))["sites_any_outside20pct"], 1)

    def test_missing_tangent_or_depth(self):
        with np.errstate(divide="raise", invalid="raise"):
            m = result(np.diag([1, 0, 1]))
            self.assertEqual(m["sites_any_nonpositive_det"], 1)
            self.assertEqual(m["sites_any_undefined_axis"], 1)
            self.assertIsNone(m["median_site_median_signed_spacing_um"])
            self.assertIsNone(m["p95_site_max_angle_deg"])
            m = result(np.diag([1, 1, 0]))
            self.assertAlmostEqual(m["median_site_median_signed_spacing_um"], 0)
            self.assertIsNone(m["median_site_median_angle_deg"])
            json.dumps(m, allow_nan=False)

    def test_localized_orientation_reversal(self):
        p = frame()
        p[0, 4, 8, 8, 2] = 3
        m = geom._summarize(geom.patch_metrics(p))
        self.assertEqual(m["sites_any_negative_det"], 1)
        self.assertEqual(m["nonpositive_det_positions"], 1)
        self.assertAlmostEqual(m["p95_site_max_angle_deg"], 180)

    def test_input_contract(self):
        ids = np.arange(1536, dtype="<i8")
        src = {
            "id": ids,
            "segment_idx": np.repeat(np.arange(6), 256),
            "xyz": np.zeros((len(ids), 3)),
        }
        src.update(
            {
                k: np.tile(row, (len(ids), 1))
                for k, row in zip("uvn", np.eye(3), strict=True)
            }
        )
        with patch.object(geom, "LOCK", hashlib.sha256(ids.tobytes()).hexdigest()):
            audit = geom.GeometryAudit(src)
            with self.assertRaises(ValueError):
                audit.update([0], {"A": frame(), "B": frame()})
            with self.assertRaises(ValueError):
                audit.update([0], {"A": frame() + 1, "control": frame()})
            audit.update([0], {"A": frame(), "control": frame()})
            with self.assertRaises(ValueError):
                audit.update([0], {"A": frame(), "control": frame()})
            with self.assertRaises(ValueError):
                audit.summary()
            src["n"] *= -1
            with self.assertRaises(ValueError):
                geom.GeometryAudit(src)


if __name__ == "__main__":
    unittest.main()
