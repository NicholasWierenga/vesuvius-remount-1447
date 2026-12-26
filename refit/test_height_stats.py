"""Offline synthetic tests and arithmetic checks on the aggregate results."""

import json
import unittest
from pathlib import Path

import numpy as np

if __package__:
    from . import height_stats as hs
else:
    import height_stats as hs


class HeightTests(unittest.TestCase):
    def test_uneven_bands_and_ties(self):
        # Compare all draws with literal concatenation of the sampled site rows.
        rng = np.random.default_rng(73)
        labels = np.repeat(np.arange(24), rng.integers(1, 15, 24))
        rng.shuffle(labels)
        change = rng.integers(-7, 11, len(labels)) / 11.0
        for span in (1, 2):
            n = 24 // span
            groups = [change[labels // span == j] for j in range(n)]
            picks = np.random.default_rng(1447).integers(n, size=(10000, n))
            expected = np.array(
                [np.median(np.concatenate([groups[i] for i in row])) for row in picks]
            )
            np.testing.assert_array_equal(
                hs.sampled_medians(change, labels, span), expected
            )

    def test_sign_and_missing_rows(self):
        rows = []
        for k in range(24):
            rows.append(
                {
                    "band": k,
                    "fft": dict(zip(hs.FFT, (2, 0.25, 1, 0.5))),
                    "grid": dict(
                        zip(hs.GRID, [0.33, 0.66] + [0.4] * (len(hs.GRID) - 2))
                    ),
                    "shared": 150,
                }
            )
        rows.append({"band": 0})
        for kind, expected in (("fft", 1.75), ("grid", 0.33)):
            d = hs.endpoint(rows, kind)
            self.assertEqual((d["attempted"], d["usable"], d["unusable"]), (25, 24, 1))
            self.assertEqual(d["paired"]["wins"], 24)
            self.assertAlmostEqual(d["paired"]["median"], expected)
            np.testing.assert_allclose(d["paired"]["ci24"], [expected] * 2)

    def test_incomplete_roster(self):
        v = hs.paired([1.0, 0.0, -0.5], [0, 0, 2])
        self.assertEqual((v["wins"], v["ties"], v["losses"]), (1, 1, 1))
        self.assertIsNone(v["ci24"])
        self.assertIsNone(v["ci12"])
        with self.assertRaises(ValueError):
            hs.paired([0.1], [24])

    def test_half_open_read_boxes(self):
        s = [{"sharp": [1, 0, 0], "dec": [0, 0, 3]}]
        boxes = [["b", 1, [0, 0, 0], [1, 1, 64]], ["c", 2, [96, 0, 0], [97, 1, 1]]]
        self.assertFalse(hs.overlap_flags(s, boxes, (1,))[0])
        self.assertTrue(hs.overlap_flags(s, boxes, (1, 2, 8))[0])
        boxes[0][-1][-1] = 65
        self.assertTrue(hs.overlap_flags(s, boxes, (1,))[0])

    def test_report(self):
        summary = json.loads(
            Path(__file__).with_name("height_summary.json").read_bytes()
        )
        for split, n in (("eval", 336), ("reserve", 192)):
            d = summary["splits"][split]
            self.assertEqual(sum(d["fft_status"].values()), n)
            self.assertEqual(d["fft"]["usable"], d["fft_status"]["ok"])
            for name in ("fft", "grid"):
                z = d[name]
                e = z["paired"]
                self.assertEqual(z["attempted"], n)
                self.assertEqual(sum(z["usable_per_band"]), z["usable"])
                self.assertEqual(len(z["median_effect_per_band"]), 24)
                self.assertEqual(
                    sum(e[key] for key in ("wins", "ties", "losses")), z["usable"]
                )
                self.assertEqual(
                    sum(
                        e[key]
                        for key in ("bands_positive", "bands_tied", "bands_negative")
                    ),
                    24,
                )
                self.assertLessEqual(e["worst"], e["median"])
                self.assertLessEqual(e["median"], e["best"])
                for k in ("exclude_native", "exclude_local"):
                    if k in d:
                        self.assertEqual(d[k]["removed"] + d[k][name]["attempted"], n)
                for k in ("ci24", "ci12"):
                    self.assertLessEqual(e[k][0], e[k][1])
            for threshold, key in ((1, "above_one"), (2, "above_two")):
                t = d["fft"][f"above_{threshold}_transitions"]
                self.assertEqual(
                    d["fft"]["methods"]["relink_refit"][key],
                    t["both_above"] + t["recovered"],
                )
                self.assertEqual(
                    d["fft"]["methods"]["A5"][key], t["both_above"] + t["introduced"]
                )


if __name__ == "__main__":
    unittest.main()
