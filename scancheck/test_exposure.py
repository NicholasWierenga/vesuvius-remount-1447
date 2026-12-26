"""Synthetic exposure and interpolation checks. No fit files or image data."""

import tempfile
import unittest
from pathlib import Path

import numpy as np

if __package__:
    from .exposure import Exposure, Lattice, _corners, _hits, _trace_windows, _window
else:
    from exposure import Exposure, Lattice, _corners, _hits, _trace_windows, _window


def toy():
    return Lattice(
        {
            "matrix": np.eye(3),
            "shift": np.zeros(3),
            "apart": 10,
            "places": np.array([[10.0, 10.0, 10.0], [10.0, 10.0, 210.0]]),
            "moves": np.zeros((2, 3)),
        }
    )


def trace():
    samples = []
    for k in ("A", "C"):
        samples.append(
            {
                "frame": k,
                "level": 5,
                "many": 1,
                "lo_zyx": [0, 0, 0],
                "hi_zyx": [800, 300, 300],
            }
        )
        samples.append(
            {
                "frame": k,
                "level": 3,
                "many": 8 if k == "A" else 1,
                "lo_zyx": [0, 0, 0],
                "hi_zyx": [32, 32, 32],
            }
        )
        local = samples[-1]
        broad = dict(
            local, level=4, many=1, lo_zyx=[100, 100, 100], hi_zyx=[132, 132, 132]
        )
        samples.extend([local.copy(), broad, broad.copy()])
    return samples


if __package__:
    from .exposure import _box_rows, _touch
else:
    from exposure import _box_rows, _touch


class StorageTrace(unittest.TestCase):
    def setUp(self):
        self.row = {
            "scroll": "PHerc1447",
            "source": "second",
            "volume": "20261223111419",
            "base_level": "0",
            "stored_level": "5",
            "cube_x": "4",
            "cube_y": "4",
            "cube_z": "11",
            "x0": "8192",
            "y0": "8192",
            "z0": "22528",
            "x1": "8732",
            "y1": "8732",
            "z1": "23878",
            "state": "missing_sparse_shard",
            "decoded_sha256": "1a" * 32,
            "requests": "2",
            "decodes": "1",
        }

    def test_clipped_xyz(self):
        key, bounds = _touch(self.row)
        self.assertEqual(key, ("C", 5, (4, 4, 11)))
        self.assertEqual(bounds, ((8192, 8192, 22528), (8732, 8732, 23878)))
        with self.assertRaises(ValueError):
            _touch({**self.row, "x1": "10240"})

    def test_source_and_level(self):
        for change in (
            {"source": "main"},
            {"base_level": "1"},
            {"stored_level": "0"},
            {"requests": "0"},
            {"state": "unknown"},
        ):
            with self.assertRaises(ValueError):
                _touch({**self.row, **change})

    def test_unpinned_csv(self):
        with tempfile.TemporaryDirectory() as tmp:
            f = Path(tmp) / "trace.csv"
            f.write_text("scroll,source\nPHerc1447,main\n", encoding="utf8")
            with self.assertRaises(ValueError):
                _trace_windows(f)

    def test_unpinned_boxes(self):
        with tempfile.TemporaryDirectory() as tmp:
            f = Path(tmp) / "windows.jsonl"
            f.write_text("{}\n", encoding="utf8")
            with self.assertRaises(ValueError):
                _box_rows(f, None)

    def test_requested_and_storage_are_separate(self):
        exposure = Exposure.__new__(Exposure)
        exposure.refit = True
        exposure.requests = {"status": "complete"}
        exposure.trace = {"status": "complete", "storage_known": True}
        exposure.lattice = Lattice(None)
        exposure._cohorts = {}
        exposure.table = {
            ("scrollread_local_stored_L3", "C"): np.array(
                [[[0, 0, 0], [512, 512, 512]]]
            ),
            ("request_local_L3", "C"): np.array([[[0, 0, 0], [256, 256, 256]]]),
            ("refit_native", "B"): np.array([[[600, 600, 600], [700, 700, 700]]]),
            ("refit_local_x2", "C"): np.array([[[800, 800, 800], [900, 900, 900]]]),
            ("scrollread_whole_L5", "A"): np.array([[[0, 0, 0], [8343, 8343, 24297]]]),
        }
        q = {
            key: np.full((5, 2601, 3), 1024.0)
            for key in (
                "A",
                "B",
                "ck",
                "relink",
                "average",
                "scrollphase",
                "harmos_remount",
                "harmos_refit",
                "scrollread",
            )
        }
        q["scrollread"][0, -1] = 255.5
        q["ck"][1, 800] = 400.0
        q["B"][2, 21] = 623.0
        q["average"][3, 24] = 816.0
        observed = exposure.texture(np.arange(5), q)
        for key in (
            "disjoint_known_native",
            "disjoint_native",
            "disjoint_requested_native",
        ):
            np.testing.assert_array_equal(observed[key], [1, 1, 0, 1, 1])
        np.testing.assert_array_equal(observed["disjoint_local"], [0, 0, 0, 0, 1])
        np.testing.assert_array_equal(
            observed["disjoint_requested_local"], [0, 1, 0, 0, 1]
        )
        self.assertEqual(
            exposure.summary()["cohorts"]["texture"]["any_documented_whole_preview"], 5
        )


class Boundaries(unittest.TestCase):
    def test_physical_stencil(self):
        p = np.array(
            [[0, 0, 0], [8342, 8342, 24296], [8342.1, 4, 1], [20.0, 3.0, np.nan]]
        )
        q = np.array(
            [[0, 0, 0], [8731, 8731, 23877], [4.0, 1.0, 3.0], [-0.00001, 1.0, 2.0]]
        )
        m = toy().diagnose(p, q)
        np.testing.assert_array_equal(m["source_in_bounds"], [1, 1, 0, 0])
        np.testing.assert_array_equal(m["target_in_bounds"], [1, 1, 1, 0])
        np.testing.assert_array_equal(m["valid"], [1, 1, 0, 0])

    def test_residual_support(self):
        # The first active knot is at x=10. At x=70 the strict radius is exhausted.
        p = np.array(
            [
                [0.0, 10, 10],
                [60.0, 10, 10],
                [60.1, 10, 10],
                [70.0, 10, 10],
                [230.0, 10, 10],
            ]
        )
        m = toy().diagnose(p, p)
        np.testing.assert_array_equal(m["zero_corner"], [0, 0, 1, 1, 0])
        np.testing.assert_array_equal(m["zero_all"], [0, 0, 0, 1, 0])
        np.testing.assert_array_equal(m["outside_lattice"], [0, 0, 0, 0, 1])
        self.assertTrue(m["valid"].all())

    def test_half_open_and_corner_union(self):
        box = np.array([[[2, 2, 2], [4, 4, 4]]])
        self.assertFalse(_hits(np.array([[0, 0, 0], [2, 2, 2]]), box))
        self.assertFalse(_hits(_corners([[1, 2, 3], [3, 2, 1]]), box))
        self.assertTrue(_hits(_corners([[1.001, 2, 3]]), box))
        self.assertFalse(_hits(_corners([[4, 2, 3]]), box))
        self.assertTrue(_hits(_corners([[3.999, 2, 3]]), box))

    def test_axis_and_fallback(self):
        np.testing.assert_array_equal(
            _window("A", [-2, 1, 2], [9, 6, 5], 8), [[16, 8, 0], [40, 48, 72]]
        )
        windows, info = _trace_windows(trace())
        self.assertEqual(info["status"], "complete")
        self.assertIn(("scrollread_stored_native", "A"), windows)
        self.assertNotIn(("scrollread_stored_native", "C"), windows)
        np.testing.assert_array_equal(
            windows["scrollread_stored_native", "A"], [[[0, 0, 0], [256, 256, 256]]] * 2
        )
        q = trace()
        q[1]["stored_level"] = 2
        with self.assertRaises(ValueError):
            _trace_windows(q)
        self.assertEqual(_trace_windows(None)[1]["status"], "unknown")
        self.assertEqual(_trace_windows(trace()[:-1])[1]["status"], "incomplete")
        self.assertFalse(
            _trace_windows(
                [{k: v for k, v in row.items() if k != "many"} for row in trace()]
            )[1]["storage_known"]
        )

    def test_shared_masks_and_missing_trace(self):
        e = Exposure.__new__(Exposure)
        e.lattice = toy()
        e.refit = True
        e._cohorts = {}
        e.table, e.trace = _trace_windows(trace())
        x = np.array([[10.0, 10.0, 10.0], [500, 500, 500], [500, 500, 500]])
        y = np.array([[500.0, 500.0, 500.0], [10, 10, 10], [500, 500, 500]])
        shapes = {
            "A": [_corners(p) for p in x],
            "B": [_corners(p) for p in x],
            "C": [_corners(p) for p in y],
        }
        a = e._capture("dummy", np.arange(3), shapes, {"A": x, "C": y})
        np.testing.assert_array_equal(a["disjoint_native"], [0, 1, 1])
        np.testing.assert_array_equal(a["disjoint_local"], [0, 0, 1])
        e.table, e.trace = _trace_windows(None)
        b = e._capture("unknown", np.arange(3), shapes, {"A": x, "C": y})
        self.assertEqual(set(b), {"disjoint_known_native"})


if __name__ == "__main__":
    unittest.main()
