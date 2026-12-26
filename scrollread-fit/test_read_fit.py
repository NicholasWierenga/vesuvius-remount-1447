"""Synthetic PHerc1447 reader tests. No real fit, scans or upstream checkout."""
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from read_fit import SOURCE, load


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


class TestReadFit(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        self.file = self.folder / "second.npz"

    def test_axes_and_digest(self):
        np.savez(self.file, matrix=[[1,2,0],[0,1,0],[0,0,1]], shift=[10,20,30], apart=256)
        expected = sha(self.file)
        model = load(self.file, expected_sha256=expected.upper())
        self.assertEqual(model.sha256, expected)
        np.testing.assert_array_equal(model.forward([1,2,3]), [31,22,17])
        np.testing.assert_array_equal(model.inverse([31,22,17]), [1,2,3])
        self.assertEqual(model.inverse(np.empty((0,3))).shape, (0,3))
        with self.assertRaises(ValueError):
            model.forward([1., 2., np.nan])
        with patch("numpy.load", side_effect=AssertionError("Decoded before digest verification")):
            with self.assertRaisesRegex(ValueError, "SHA-256"):
                load(self.file, expected_sha256="0"*64)

    def test_two_control_solution_and_reverse(self):
        # Opposite observations at distance L give weights +/-move/(L+5).
        # Along this axis the interpolant is linear between the controls.
        np.savez(self.file, matrix=np.eye(3), shift=np.zeros(3), apart=10,
                 places=[[0.,0.,0.],[0.,0.,20.]], moves=[[1.25,-2.5,3.75],[-1.25,2.5,-3.75]])
        model = load(self.file)
        x = np.arange(0.,21.,5.)
        points = np.column_stack((x, np.zeros_like(x), np.zeros_like(x)))
        expected = points + ((20 - 2*x)/25)[:,None]*[3.75,-2.5,1.25]
        np.testing.assert_allclose(model.forward(points), expected, atol=1e-12, rtol=0)
        back = model.inverse(expected)
        np.testing.assert_allclose(back, points, atol=2e-5, rtol=0)
        self.assertLessEqual(np.linalg.norm(model.forward(back)-expected,axis=1).max(), 1e-5)
        with self.assertRaisesRegex(ValueError,"tolerance"):
            model.inverse(expected, tol=1e-12, max_steps=1)

    def test_node_cutoff_and_border_repetition(self):
        np.savez(self.file, matrix=np.eye(3), shift=np.zeros(3), apart=10,
                 places=[[0.,0.,0.],[0.,0.,160.]], moves=[[0.,0.,2.],[0.,0.,2.]])
        model = load(self.file)
        x = np.array([50.,55.,60.,80.,180.])
        points = np.column_stack((x,np.zeros_like(x),np.zeros_like(x)))
        np.testing.assert_array_equal(model.forward(points)[:,0]-x, [2.,1.,0.,0.,2.])

    def synthetic_lock(self, reverse=False):
        np.savez(self.file, matrix=np.eye(3), shift=np.zeros(3), apart=256)
        def write(name, obj):
            path = self.folder/name
            path.write_text(json.dumps(obj),encoding="utf8")
            return path
        plan = write("preflight.json",dict(source=SOURCE))
        targets = [["20250521151220-main",0,8.64],["20261223111419-second",0,8.139]]
        write("input.json",dict(site="PHerc1447", source=SOURCE, plan_sha256=sha(plan),
                                targets=targets[::-1] if reverse else targets))
        write("receipt.json",dict(site="PHerc1447",sha256=sha(self.file)))
        files = {name:sha(self.folder/name) for name in ("input.json","receipt.json","second.npz")}
        lock = write("lock.json",dict(site="PHerc1447",source=SOURCE,settings=sha(plan),files=files))
        return dict(lock=lock,lock_sha256=sha(lock),preflight=plan)

    def test_synthetic_replay_lock(self):
        opts = self.synthetic_lock()
        self.assertEqual(load(**opts).sha256, sha(self.file))
        with self.assertRaises(ValueError):
            load(**opts, expected_sha256="1"*64)
        with self.assertRaisesRegex(ValueError,"order"):
            load(**self.synthetic_lock(reverse=True))

    def test_reject_changed_files_before_decoding(self):
        for name in ("second.npz","lock.json","input.json","receipt.json","preflight.json"):
            with self.subTest(file=name):
                opts = self.synthetic_lock()
                with (self.folder/name).open("ab") as stream:
                    stream.write(b" ")
                with patch("numpy.load", side_effect=AssertionError("Early decode")):
                    with self.assertRaises(ValueError):
                        load(**opts)

    def test_reject_partial_field(self):
        np.savez(self.file, matrix=np.eye(3), shift=np.zeros(3), apart=256, places=np.zeros((5,3)))
        with self.assertRaisesRegex(ValueError,"fields"):
            load(self.file)


if __name__ == "__main__":
    unittest.main()
