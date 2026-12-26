"""Offline checks use only synthetic fixtures and the published control totals."""

import json
import os
import unittest
from pathlib import Path

import numpy as np

if __package__:
    from . import paired_stats as ps
else:
    import paired_stats as ps

MODULE = Path(os.getenv("HEIGHT_STATS", Path(__file__).with_name("height_stats.py")))


def fixture():
    rows = []
    for split, n in ps.ROSTER.items():
        for i in range(n):
            match = "ambiguous" if i == 1 else "ok"
            g = "too_few" if i == 2 else "ok"
            r = {
                "site_index": len(rows),
                "split": split,
                "band": i % 24,
                "n_source": 240,
                "old_shared": 230,
                "six_shared": 220,
                "shared": 90 if i == 2 else 210,
                "fft_status": match,
                "old_grid_status": "ok",
                "six_grid_status": "ok",
                "grid_status": g,
            }
            for j, name in enumerate(ps.ARMS):
                r["fft_" + name] = (0.25 * j + 0.02 * (i % 2)) if match == "ok" else ""
                r["grid_" + name] = (0.7 - 0.05 * j) if g == "ok" else ""
            rows.append(r)
    return rows


class TestPaired(unittest.TestCase):
    def test_published_summary(self):
        d = json.loads(
            Path(__file__).with_name("public_control_totals.json").read_bytes()
        )
        self.assertTrue(d["public_controls_only"])
        for split, accepted in (("eval", 332), ("reserve", 186)):
            r = d["splits"][split]
            self.assertEqual(r["fft"]["usable"], accepted)
            self.assertEqual(r["grid"]["usable"], ps.ROSTER[split])
            for endpoint in ("fft", "grid"):
                q = r[endpoint]
                self.assertEqual(set(q["methods"]), set(ps.PUBLIC))
                self.assertEqual(sum(q["statuses"].values()), ps.ROSTER[split])
                self.assertEqual(sum(q["usable_per_band"]), q["usable"])
                self.assertFalse(q["comparisons"])

    def test_status(self):
        with self.assertRaises(ValueError):
            ps.score_fields({"a": 0.75}, "", "too_few", ["a"])
        for val in (float("nan"), 2.0, float("inf")):
            with self.assertRaises(ValueError):
                ps.score_fields({"grid_a": val}, "grid_", "ok", ["a"])
        with self.assertRaises(ValueError):
            ps.keyed([{"site_index": 7}, {"site_index": "7"}])

    def test_arms_and_masks(self):
        rows = fixture()
        masks = {
            "none": np.zeros(528, bool),
            "one_band_missing": np.array([r["band"] != 4 for r in rows]),
        }
        answer = ps.summarize(rows, masks, height_stats=MODULE)
        for split, n in ps.ROSTER.items():
            d = answer["splits"][split]
            self.assertEqual(d["attempted"], n)
            self.assertEqual(d["support"]["all_seven"]["scored_without_fft_match"], 1)
            for kind in ("fft", "grid"):
                q = d[kind]
                self.assertEqual(q["usable"], n - 1)
                self.assertEqual(len(q["methods"]), 7)
                self.assertEqual(set(q["comparisons"]), set(ps.PAIRS))
                missing = answer["sensitivity"]["one_band_missing"][split][kind]
                self.assertEqual(missing["attempted"], n - n // 24)
                result = missing["comparisons"]["scrollphase"]
                self.assertEqual(result["bands_present"], 23)
                self.assertIsNone(result["ci24"])
                self.assertIsNone(result["ci12"])
                self.assertEqual(
                    answer["sensitivity"]["none"][split][kind]["usable"], 0
                )
                for j, name in enumerate(ps.PAIRS):
                    v = q["comparisons"][name]
                    diff = (6 - j) * (0.25 if kind == "fft" else 0.05)
                    self.assertEqual(v["wins"], n - 1)
                    self.assertAlmostEqual(v["median"], diff)
                    np.testing.assert_allclose(v["ci24"], [diff, diff], atol=1e-12)
                    np.testing.assert_allclose(v["ci12"], [diff, diff], atol=1e-12)
            counts = d["fft"]["comparisons"]["scrollphase"]["above_1"]
            self.assertEqual(counts["recovered"], n - 1)
            self.assertEqual(counts["introduced"], 0)

    def test_invalid_roster(self):
        rows = fixture()
        for bad in (rows[1:], rows[::-1]):
            with self.assertRaises(ValueError):
                ps.summarize(bad, height_stats=MODULE)


if __name__ == "__main__":
    unittest.main()
