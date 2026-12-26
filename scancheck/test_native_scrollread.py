"""Synthetic checks only. Run with --source PATH to exercise the pinned Move."""

import argparse
import hashlib
import itertools
import os
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import native_scrollread as ns

SOURCE = os.getenv("SCROLLREAD_GIT")


def synthetic():
    places = np.array(
        list(itertools.product((512.0, 4608.0), (512.0, 768.0), (512.0, 768.0)))
    )
    return {
        "matrix": np.array([[1.0, 0.02, 0], [0, 1.02, 0.03], [0.04, 0, 1.05]]),
        "shift": np.array([1.0, 2.0, 3.0]),
        "apart": 256,
        "places": places,
        "moves": np.tile([1.125, 0.0, -2.25], (len(places), 1)),
    }


class ArchiveTests(unittest.TestCase):
    def test_bad_digest_and_malformed_arrays(self):
        with tempfile.TemporaryDirectory() as root:
            file = Path(root) / "test.npz"
            np.savez_compressed(file, **synthetic())
            with self.assertRaises(ValueError):
                ns._arrays(file, "0" * 64)
            for change in (
                {"matrix": np.eye(4)},
                {"matrix": np.zeros((3, 3))},
                {"moves": np.zeros((2, 3))},
                {"shift": np.full(3, np.nan)},
                {"apart": 1},
                {"unexpected": np.asarray(3)},
                {"places": synthetic()["places"] * 10000},
                {"moves": np.zeros((8, 3), dtype=object)},
            ):
                with self.subTest(keys=list(change)):
                    np.savez_compressed(file, **(synthetic() | change))
                    digest = hashlib.sha256(file.read_bytes()).hexdigest()
                    with self.assertRaises(ValueError):
                        ns._arrays(file, digest)


class MoveTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        if SOURCE is None:
            raise unittest.SkipTest("Use --source to exercise the pinned class")
        cls.arrays = synthetic()
        with tempfile.TemporaryDirectory() as root:
            file = Path(root) / "test.npz"
            np.savez_compressed(file, **cls.arrays)
            digest = hashlib.sha256(file.read_bytes()).hexdigest()
            cls.model = ns.load_native(SOURCE, file, expected_sha256=digest)

    def test_native_direction_and_zeroed_weights(self):
        # z=1792 is a supported lattice node. Its neighbor z=2048 lies exactly
        # 6*256 from the nearest control, so only half the shift survives at 1920.
        q = np.array(
            [
                [1792.0, 512, 512],
                [1920.0, 512, 512],
                [2048.0, 512, 512],
                [512.0, 0, 512],
                [2048.0, 0, 512],
                [512.0, 1024, 512],
            ]
        )
        expected = q @ self.arrays["matrix"].T + self.arrays["shift"]
        expected += (
            np.array([1.0, 0.5, 0.0, 1.0, 0.0, 1.0])[:, None] * self.arrays["moves"][0]
        )
        flags = np.array([0, 2, 6, 1, 7, 0], np.uint8)
        np.testing.assert_allclose(self.model(q), expected, rtol=0, atol=1e-10)
        np.testing.assert_array_equal(self.model.flags(q), flags)
        xyz = q.reshape(2, 3, 3)[..., ::-1]
        np.testing.assert_allclose(
            self.model.forward_xyz(xyz),
            expected.reshape(2, 3, 3)[..., ::-1],
            rtol=0,
            atol=1e-10,
        )
        np.testing.assert_array_equal(self.model.flags_xyz(xyz), flags.reshape(2, 3))
        self.assertEqual(self.model(q[:0]).shape, (0, 3))

    def test_missing_data(self):
        points = np.array([[768.0, 768, 768], [-1.0, -1.0, -1.0], [0.0, np.nan, 1.0]])
        use = np.array([True, False, False])
        with self.assertRaises(ValueError):
            self.model(points)
        with self.assertRaises(ValueError):
            self.model(points, valid=use.astype("u1"))
        out = self.model.forward_xyz(points, valid=use)
        self.assertTrue(np.isnan(out[1:]).all())
        np.testing.assert_allclose(out[0], self.model.forward_xyz(points[0]))
        np.testing.assert_array_equal(self.model.flags(points), [0, 8, 8])
        np.testing.assert_array_equal(self.model.flags(points, valid=~use), [8, 8, 8])

    def test_genuine_zero_displacement_is_not_a_zeroed_node(self):
        data = synthetic()
        data["moves"][:] = 0
        native = ns.NativeMove(ns._move_class(SOURCE)(**data))
        np.testing.assert_array_equal(
            native.flags([[512, 512, 512], [2048, 512, 512]]), [0, 6]
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, required=True)
    arguments, rest = parser.parse_known_args()
    SOURCE = arguments.source
    unittest.main(argv=[sys.argv[0], *rest])
