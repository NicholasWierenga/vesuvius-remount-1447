"""Synthetic tests only, with no mesh, CT or model access."""

import json
import unittest

if __package__:
    from . import paired_blocks as pb
else:
    import paired_blocks as pb

np = pb.np
PAIRS = [("phase", m) for m in ("relink", "ck", "average", "hybrid")]


def fixture():
    i, m = np.repeat(np.arange(16), 6), np.tile(np.arange(6), 16)
    copies = 1 + (m + i) % 3
    i, m = np.repeat(i, copies), np.repeat(m, copies)
    xyz = np.column_stack((256 * i + 50 + m, 256 * (i % 2) + 60, 70 + m))
    vals = {
        "phase": np.cos(i / 10) * 0.5 + m / 25,
        "relink": (3 * i - m) / 110,
        "ck": 0.1 * np.sin(i / 3) + 0.2,
        "average": 0.07 * m - 0.02 * i,
        "hybrid": np.cos(i / 9) * 0.6,
    }
    return xyz, m, vals


class SpatialTests(unittest.TestCase):
    def test_faces(self):
        pb.check_centers([[16, 240, 64], [528, 64, 64]])
        for x in (-1, 0, 15.99, 240.01, 350, np.inf):
            with self.assertRaises(ValueError):
                pb.check_centers([[x, 32, 64]])

    def test_direct_drawing(self):
        xyz, m, s = fixture()
        out = pb.summarize(xyz, m, s, PAIRS)
        json.dumps(out, allow_nan=False)
        point = np.column_stack([s[a] - s[b] for a, b in PAIRS])
        mesh_delta = np.stack([point[m == m0].mean(axis=0) for m0 in range(6)])
        observed = mesh_delta.mean(axis=0)
        for j, (a, b) in enumerate(PAIRS):
            row = out["comparisons"][a + " minus " + b]
            self.assertAlmostEqual(row["delta"], observed[j])
            self.assertEqual(row["positive_meshes"], (mesh_delta[:, j] > 0).sum())
            for ix, name in enumerate(pb.MESHES):
                self.assertAlmostEqual(
                    row["omit_one_mesh"][name], np.delete(mesh_delta[:, j], ix).mean()
                )
        for size in (256, 512):
            g = out["grids"][str(size)]
            n = 4096 // size
            self.assertEqual(g["unique_cells"], n)
            self.assertEqual(g["cells_shared_between_meshes"], n)
            self.assertEqual(g["usable"], 2000)
            cell = xyz[:, 0] // size
            draws = np.random.default_rng(4).integers(n, size=(2000, n))
            # Directly repeat raw site rows for each sampled physical cell.
            direct = []
            for draw in draws:
                w = np.bincount(draw, minlength=n)[cell]
                den = np.bincount(m, weights=w)
                num = np.stack(
                    [np.bincount(m, weights=w * col) for col in point.T], axis=1
                )
                direct.append((num / den[:, None]).mean(axis=0))
            d = np.array(direct)
            spread = d.std(0, ddof=1)
            q = np.percentile((abs(d - observed) / spread).max(axis=1), 95)
            self.assertAlmostEqual(q, g["critical_95"])
            for j, (a, b) in enumerate(PAIRS):
                row = g["paired"][a + " minus " + b]
                np.testing.assert_allclose(
                    row["percentile_95"],
                    np.percentile(d[:, j], [2.5, 97.5]),
                    atol=1e-13,
                )
                np.testing.assert_allclose(
                    row["simultaneous_95"],
                    observed[j] + np.array([-1.0, 1.0]) * q * spread[j],
                    atol=1e-13,
                )

    def test_same_mesh_record_duplication(self):
        xyz, m, s = fixture()
        i = np.r_[np.arange(len(m)), np.flatnonzero(m == 2)]
        a = pb.summarize(xyz, m, s, PAIRS)
        b = pb.summarize(xyz[i], m[i], {k: v[i] for k, v in s.items()}, PAIRS)
        for size in ("256", "512"):
            for key, x in a["grids"][size]["paired"].items():
                for item in ("delta", "sd", "percentile_95", "simultaneous_95"):
                    np.testing.assert_allclose(
                        x[item], b["grids"][size]["paired"][key][item], atol=1e-13
                    )

    def test_common_cohort(self):
        xyz, m, s = fixture()
        s["ck"][0] = np.nan
        s["hybrid"][1] = np.inf
        a = pb.summarize(xyz, m, s, PAIRS)
        self.assertEqual(a["kept"], len(m) - 2)
        self.assertEqual(a["invalid_by_method"]["ck"], 1)
        self.assertEqual(a["invalid_by_method"]["hybrid"], 1)
        for k in s:
            expected = np.mean([s[k][2:][m[2:] == ix].mean() for ix in range(6)])
            self.assertAlmostEqual(a["means"][k], expected)
        s["ck"][m == 2] = np.nan
        with self.assertRaises(ValueError):
            pb.summarize(xyz, m, s, PAIRS)

    def test_empty_mesh_resamples(self):
        m = np.arange(6)
        xyz = np.column_stack((m * 512 + 20, m + 20, m + 30))
        scores = {"a": m / 10, "b": np.zeros_like(m)}
        out = pb.summarize(xyz, m, scores, [("a", "b")])
        draws = np.random.default_rng(4).integers(6, size=(2000, 6))
        complete = sum(len(set(row)) == 6 for row in draws)
        for g in out["grids"].values():
            self.assertEqual(g["usable"], complete)
            self.assertEqual(g["omitted"], 2000 - complete)
            self.assertFalse(g["paired"])

    def test_uneven_patch_density(self):
        m = np.repeat(np.arange(6), 10)
        index = (np.arange(len(m)) % 10 == 9).astype(int)
        xyz = np.column_stack((index * 512 + 48, m + 48, m + 48))
        s = {"a": index, "b": np.zeros(len(m)), "c": index.copy()}
        out = pb.summarize(xyz, m, s, [("a", "b"), ("a", "c")])
        self.assertAlmostEqual(out["means"]["a"], 0.1)
        for g in out["grids"].values():
            self.assertAlmostEqual(g["equal_cell_means"]["a"], 0.5)
            self.assertEqual(g["constant_contrasts"], ["a minus c"])
            self.assertIsNone(g["paired"]["a minus c"]["simultaneous_95"])


if __name__ == "__main__":
    unittest.main()
