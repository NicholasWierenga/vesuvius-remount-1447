"""Offline synthetic and summary checks. No acquisition, model import or CT."""

import json
import unittest
from pathlib import Path

import evaluate48 as e
import numpy as np
import overlap

HERE = Path(__file__).resolve().parent


class ExternalTests(unittest.TestCase):
    def test_boxes_and_clearance(self):
        sites = overlap.boxes([[0, 0, 0]], 128)
        for cell, expected in [
            ([0, 0, 0], -64),
            ([1, 1, 1], -64),
            ([2, 0, 1], 0),
            ([0, 3, 1], 64),
            ([5, 3, 0], 192),
        ]:
            gap = overlap.box_gap(sites, overlap.boxes([cell], 64))
            self.assertEqual(float(gap[0]), expected)

    def test_affine_box_extrema(self):
        class TestPrior:
            @staticmethod
            def apply_map(m, p, inverse):
                if not inverse:
                    raise AssertionError("Wrong direction")
                return p @ m.T + [7, 11, 13]

        m = np.array([[0.8, -0.55, 0.01], [0.5, 0.9, 0], [0.1, 0, 1.0]])
        box = overlap.boxes([[0, 0, 0], [4, 5, 6]], 128)
        lo, hi = overlap.source_proxy(box, m, TestPrior)
        midpoint = TestPrior.apply_map(m, np.mean(box, 0), True)
        d = 64 * np.abs(m).sum(1)
        np.testing.assert_allclose(lo, midpoint - d)
        np.testing.assert_allclose(hi, midpoint + d)

    def test_unequal_strata_are_whole(self):
        groups = np.array([0, 0, 1, 3, 3, 3, 5, 5, 5, 5])
        idx = e.sampled_indices(groups, draws=100)
        values = np.array([0.3, 1.0, 4.5, 0.2, 0.1, 0.1, 0.8, 10, 5, 8.2])
        result = e.draw_quantiles(values, idx)
        for row, out in zip(idx, result, strict=True):
            kept = row[row >= 0]
            counts = np.bincount(kept, minlength=len(values))
            total = 0
            for g in np.unique(groups):
                a = counts[groups == g]
                self.assertTrue((a == a[0]).all())
                total += a[0]
            self.assertEqual(total, 4)
            np.testing.assert_allclose(out, np.percentile(values[kept], [50, 90]))

    def test_paired_sign_and_ties(self):
        d = {
            "scrollphase": np.array([0.2, 0.3, 0.8, 0.9]),
            "base": np.array([0.3, 0.3, 0.7, 0.9001]),
        }
        s = e.compare_subset(d, np.ones(4, bool))["paired"]["base"]
        self.assertEqual((s["wins"], s["losses"], s["ties"]), (2, 1, 1))
        self.assertEqual(s["within_rounding_band"], 2)
        self.assertAlmostEqual(s["delta_median"], 0.05)
        self.assertNotIn("median_ci95", s)

    def test_input_and_report_guards(self):
        e.verified(HERE / "PROTOCOL.md", e.PROTOCOL, normalize=True)
        with self.assertRaisesRegex(ValueError, "Checksum"):
            e.verified(HERE / "PROTOCOL.md", "0" * 64)
        e.compare_report({"mean": [0.10000001, 1]}, {"mean": [0.1, 1]})
        with self.assertRaisesRegex(ValueError, "mismatch"):
            e.compare_report({"mean": [0.11, 1]}, {"mean": [0.1, 1]})
        with self.assertRaisesRegex(ValueError, "differ"):
            e.compare_report({"a": 1}, {"b": 1})

    def test_summary_consistency(self):
        r = json.loads((HERE / "results.json").read_bytes())
        self.assertEqual(r["protocol_sha256"], e.PROTOCOL)
        self.assertEqual(r["dropped"], [])
        previous = set()
        for group, n in [
            ("all", 48),
            ("disjoint", 45),
            ("buffered", 23),
            ("strict", 15),
        ]:
            s = r["subsets"][group]
            excluded = set(s["excluded_ids"])
            self.assertTrue(previous <= excluded)
            self.assertEqual(len(excluded), 48 - n)
            self.assertEqual(s["n"], n)
            previous = excluded
            for name, comp in s["paired"].items():
                self.assertEqual(sum(comp[k] for k in ("wins", "ties", "losses")), n)
                for item in ("median", "p90"):
                    delta = s["errors"]["scrollphase"][item] - s["errors"][name][item]
                    self.assertAlmostEqual(comp["delta_" + item], delta, places=12)
                    lo, hi = comp[item + "_ci95"]
                    self.assertLessEqual(lo, hi)


if __name__ == "__main__":
    unittest.main()
