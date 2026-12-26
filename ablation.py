"""Additional controls using the same calibration files and reference sites.

These tests were specified after development. No model is selected using them.
They require SciPy and the pinned comparison modules described in REPRODUCE.md.
"""

import argparse
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
from scipy.interpolate import RBFInterpolator
from scrollphase.model import load_model
from scrollphase.fit import read_pairs, validate_training, fit_smooth
from scrollphase.compare import Comparisons, records, save


def reference(data, source):
    rows = [r for r in data if r["source"] == source and r["status"] == "ok"]
    return np.array([r["source_xyz"] for r in rows]), np.array([r["target_xyz"] for r in rows])


def affine_local(x, y, test):
    """Affine least squares with 40 source neighbors, matching the local spline distance."""
    d = np.array([1.0, 1.0, 2.0])
    _, neighbors = cKDTree(x * d).query(test * d, k=40)
    points = []
    for q, ids in zip(test, neighbors):
        A = np.column_stack([x[ids] - q, np.ones(len(ids))])
        coeff = np.linalg.lstsq(A, y[ids], rcond=None)[0]
        points.append(coeff[-1])
    return np.array(points)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--cache", type=Path, default=Path("data"))
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    comp = Comparisons(args.cache)
    training = Path("calibration/train.jsonl")
    dense = Path("calibration/dense.jsonl")
    validate_training(training, dense)
    x, y, cc = read_pairs([training, dense], "sharp_dec")
    sparse = read_pairs([training], "sharp_dec")
    a, fn = fit_smooth(*sparse, legacy=False)
    scale = np.array([1.0, 1.0, 2.0]) / 1000
    interpolator = RBFInterpolator(
        x * scale, y, kernel="thin_plate_spline", degree=1, smoothing=0.15, neighbors=40
    )
    A = load_model("PHerc1447")
    B = load_model("PHerc1447-sharp")
    summary = []
    for split in ["eval", "reserve"]:
        data = records("results/" + split + ".jsonl")
        for source in ["sharp", "old"]:
            u, v = reference(data, source)
            if source == "sharp":
                candidates = {
                    "dense continuous field": B.old_to_new(u),
                    "778 pairs, continuous before lattice": u @ a[:3] + a[3] + fn(u),
                    "4429 pairs, 40-nearest affine": affine_local(x, y, u),
                    "4429 pairs, 40-nearest spline": interpolator(u * scale),
                }
            else:
                ab_aff = u @ A.recon.affine[:3] + A.recon.affine[3]
                candidates = {
                    "self-contained two-stage field": A.old_to_new(u),
                    "affine part of first stage then B to C": B.old_to_new(ab_aff),
                    "HARMOS then B to C": B.old_to_new(comp.harmos(u)),
                    "Carryover then B to C": B.old_to_new(comp.carry.inverse()(u)),
                }
            for label, pts in candidates.items():
                d = np.linalg.norm(pts - v, axis=1)
                summary.append(
                    dict(
                        split=split,
                        source=source,
                        method=label,
                        n=len(d),
                        median=np.median(d),
                        p90=np.quantile(d, 0.9),
                        over_one=int((d > 1).sum()),
                        over_two=int((d > 2).sum()),
                        worst=d.max(),
                    )
                )
    save(summary, args.out)


if __name__ == "__main__":
    main()
