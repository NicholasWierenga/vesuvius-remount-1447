"""Synthetic and manifest-only cross-checks for the surface exclusions."""

import json
import os
import unittest
from pathlib import Path

import numpy as np

if __package__:
    from .screen import Screen, load_screen, nominal
else:
    from screen import Screen, load_screen, nominal

ROOT = Path(
    os.environ.get(
        "SURFACE_MANIFESTS",
        Path(__file__).resolve().parents[3] / "registration" / "repo",
    )
)


def direct(x, centers):
    """Naive reference L-infinity minimum independent of the KD tree."""
    points = x.reshape(-1, 3)
    v = np.abs(points[:, None, :] - np.asarray(centers)[None, :, :]).max(-1).min(-1)
    return v.reshape(x.shape[:-1])


class ScreenTests(unittest.TestCase):
    def test_xyz_convention(self):
        np.testing.assert_array_equal(nominal([[1, 3, 7]]), [[95.5, 223.5, 479.5]])
        with self.assertRaises(ValueError):
            nominal([[3.5, 1.0, 4.0]])

    def test_parity_and_closed_margin(self):
        q = np.array(
            [
                [16, 16, 16],
                [240, 240, 240],
                [256 + 16, 16, 16],
                [256 + 16, 256 + 16, 32],
                [512 + 15.999, 60, 60],
                [240.001, 32, 28],
                [256, 20, 20],
            ],
            float,
        )
        output = Screen(*([[[1200, 1200, 1200]]] * 3)).apply(
            q, q, q[:, None, :], chunk=2
        )
        np.testing.assert_array_equal(output["even"], [1, 1, 0, 1, 1, 1, 0])
        np.testing.assert_array_equal(output["margin"], [1, 1, 1, 1, 0, 0, 0])
        np.testing.assert_array_equal(output["main"], [1, 1, 0, 1, 0, 0, 0])
        np.testing.assert_array_equal(output["strict"], output["main"])

    def test_routes_inclusive_boundary(self):
        source = np.full((5, 3), 128.0)
        ref = np.full((5, 3), 1010.0)
        c = np.full((5, 2, 3), 4096.0)
        c[:, 1, :] = np.array([63, 64, 64.001, 114, 114.001])[:, None]
        s = Screen([[900, 900, 900]], [[25, 25, 25]], [[0, 0, 0]])
        r = s.apply(source, ref, c, chunk=1)
        np.testing.assert_array_equal(r["main"], [0, 0, 1, 1, 1])
        np.testing.assert_array_equal(r["strict"], [0, 0, 0, 0, 1])
        np.testing.assert_array_equal(r["d_c"], c[:, 1, 0])
        np.testing.assert_array_equal(
            r["main"], s.apply(source, ref, c[:, ::-1])["main"]
        )
        self.assertTrue(np.all(r["far_a"] & r["far_b"]))
        # The L2 distance of the [64,64,64] diagonal is larger than 64.
        self.assertFalse(r["far_c"][1])

    def test_abc_veto_and_invalid(self):
        x = np.full((7, 3), 160.0)
        a, b, c = x.copy(), x.copy(), np.stack([x, x], axis=1)
        a[0, :] = 64
        b[1, :] = 64
        c[2, 0, :] = 64
        a[3, 1] = np.nan
        b[4, 0] = np.inf
        c[5, 1, 2] = -np.inf
        r = Screen(*([[[0, 0, 0]]] * 3)).apply(a, b, c)
        np.testing.assert_array_equal(r["main"], [0, 0, 0, 0, 0, 0, 1])
        np.testing.assert_array_equal(r["finite"], [1, 1, 1, 0, 0, 0, 1])
        self.assertTrue(np.isnan(r["d_c"][5]))
        self.assertEqual(r["d_c_routes"][5, 0], 160)
        self.assertFalse(r["far_a"][0])
        self.assertFalse(r["far_b"][1])
        self.assertFalse(r["far_c"][2])

    def test_synthetic_bruteforce_and_order(self):
        rng = np.random.default_rng(242)
        centers = [rng.uniform(0, 500, size=(n, 3)) for n in (5, 8, 12)]
        a, b, c = [rng.uniform(0, 600, size=s) for s in ((51, 3), (51, 3), (51, 3, 3))]
        s = Screen(*centers)
        r = s.apply(a, b, c, chunk=7)
        loop = s.apply(a, b, c, chunk=100)
        for key in r:
            np.testing.assert_array_equal(r[key], loop[key])
        d = [direct(p, h) for p, h in zip([a, b, c], centers)]
        for key, v in zip(["d_a", "d_b", "d_c_routes"], d):
            np.testing.assert_allclose(r[key], v, atol=0, rtol=0)
        for i, xyz in enumerate(a):
            face = min(min(v % 256, 256 - v % 256) for v in xyz)
            allow = sum(int(v // 256) for v in xyz) % 2 == 0 and face >= 16
            for name, threshold in (("main", 64), ("strict", 114)):
                self.assertEqual(
                    r[name][i],
                    allow and min(d[0][i], d[1][i], min(d[2][i])) > threshold,
                )

    def test_shapes(self):
        s = Screen(*([[[0, 0, 0]]] * 3))
        x = np.zeros((2, 3))
        with self.assertRaises(ValueError):
            s.apply(x, x, x)
        with self.assertRaises(ValueError):
            s.apply(x, x[:1], x[:, None, :])
        with self.assertRaises(ValueError):
            s.apply(x, x, np.empty((2, 0, 3)))
        self.assertEqual(
            s.apply(x[:0], x[:0], np.empty((0, 2, 3)))["d_c_routes"].shape, (0, 2)
        )


@unittest.skipUnless(
    (ROOT / "sites.json").is_file(), "Pass SURFACE_MANIFESTS for the pinned manifests"
)
class ManifestTests(unittest.TestCase):
    def test_manifest_population_and_nearest(self):
        screen = load_screen(ROOT)
        self.assertEqual([t.n for t in screen.trees], [1680, 5398, 5398])
        base = json.loads((ROOT / "sites.json").read_text())
        extra = json.loads((ROOT / "extra.json").read_text())
        entries = [base, base + extra, base + extra]
        h = [
            np.array([r[k] for r in rows]) * 64 + 31.5
            for rows, k in zip(entries, ("old", "sharp", "dec"))
        ]
        # All centers are included, even those in splits never admitted to fitting.
        for tree, xyz in zip(screen.trees, h):
            self.assertEqual(len(np.unique(xyz, axis=0)), len(xyz))
            np.testing.assert_array_equal(tree.query(xyz, p=np.inf, workers=1)[0], 0)
        rng = np.random.default_rng(31)
        a, b, c = [
            rng.uniform([1300, 2100, 1800], [7200, 7200, 22600], size=shape)
            for shape in ((19, 3), (19, 3), (19, 4, 3))
        ]
        r = screen.apply(a, b, c)
        for name, xyz, centers in zip(("d_a", "d_b", "d_c_routes"), (a, b, c), h):
            np.testing.assert_array_equal(r[name], direct(xyz, centers))

    @unittest.skipUnless(
        (ROOT / "calibration" / "train.jsonl").is_file(),
        "Missing calibration row indexes",
    )
    def test_inventory_coverage(self):
        base = json.loads((ROOT / "sites.json").read_text())
        extra = json.loads((ROOT / "extra.json").read_text())
        for file, expected in (
            ("train.jsonl", [r for r in base if r["split"] == "train"]),
            ("dense.jsonl", extra),
        ):
            with (ROOT / "calibration" / file).open(encoding="utf8") as lines:
                self.assertEqual([json.loads(line)["row"] for line in lines], expected)


if __name__ == "__main__":
    unittest.main()
