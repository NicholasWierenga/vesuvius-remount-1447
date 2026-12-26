"""Synthetic scoring example. No CT or published parameters."""
from pathlib import Path
import csv
import tempfile
import unittest

from score_points import score
import numpy as np
from read_fit import load


class TestScores(unittest.TestCase):
    def test_units_and_no_silent_filter(self):
        with tempfile.TemporaryDirectory() as folder:
            folder=Path(folder)
            archive=folder/"example.npz"
            np.savez(archive,matrix=np.eye(3),shift=[1.,2.,3.],apart=256)
            model=load(archive)
            src=folder/"pairs.csv"
            src.write_text("id,ax,ay,az,cx,cy,cz\na,1,2,3,4,4,4\nb,1,2,3,7,8,4\n")
            a=score(model,src)
            self.assertEqual(a["C0"]["median"],2.5)
            self.assertEqual(a["C0"]["maximum"],5.)
            self.assertAlmostEqual(a["um"]["median"],2.5*8.139)
            with src.open("a") as f:f.write("z,1,nan,3,4,4,4\n")
            with self.assertRaises(ValueError):score(model,src)
