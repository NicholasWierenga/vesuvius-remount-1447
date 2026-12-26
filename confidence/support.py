"""Offline PHerc. 1447 support descriptors for level-zero source points."""
from __future__ import annotations

import argparse
import csv
from hashlib import sha256
import io
import json
import os
from pathlib import Path

for var in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[var] = "2"

import numpy as np
from scipy.spatial import cKDTree

from scrollphase.model import ORIGINAL, RECON, REMOUNT, PARAMETERS, SHAPES, Transfer


HERE = Path(__file__).resolve().parent
SOURCE = ("sharp", "old")
VOLUME = {"sharp": RECON, "old": ORIGINAL}
STAGES = {"sharp": "sharp_dec", "old": "old_sharp"}
B_TO_C = 8.640 / 8.139
K = 24
CANDIDATES = ("axis_radius", "nearest", "density", "cv50", "cv75", "combined50", "combined75")
CANDIDATE_SHA = "a365cd8d197cea88b0f6e28e57b6d4ee916dcb63b812972df32a11f5f98513e1"
PIN = {
    "train.jsonl": "57a70e263b936cb2b91d2fb510266192ce4eb9aad5065e76e3cf313dab418bd2",
    "dense.jsonl": "2d815025178272dd73a26c6a6daef8040c5c88b9f8093bb62f6e3a5e4dc54d72",
    "dev-v1.jsonl": "5d7c70082b41182a9781b88ce36be3c5b1ec08956453cc87a59ba3226be88ae2",
    "dev_errors.csv": "29ae0c6e85e73789827b852282af30520a12d47a5137fb6d203bb75dcd9bc2f1",
}


def read_pinned(path):
    b = path.read_bytes().replace(b"\r\n", b"\n")
    if sha256(b).hexdigest() != PIN[path.name]:
        raise ValueError(f"Unexpected input bytes in {path.name}")
    return b


def read_csv(path, pinned=False):
    data = read_pinned(path) if pinned else path.read_bytes()
    return list(csv.DictReader(io.StringIO(data.decode("utf-8-sig"))))


def write_csv(path, rows):
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with path.open("w", newline="", encoding="utf8") as f:
        writer = csv.DictWriter(f, fieldnames=keys, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def radius(p):
    return np.linalg.norm(p[:, :2] - 4171., axis=1)


class Stage:
    def __init__(self, source, rows):
        self.source = source
        x = np.array([[float(r[k]) for k in "xyz"] for r in rows])
        self.error = np.array([float(r["heldout_distance"]) for r in rows])
        if len(x) != {"sharp": 4429, "old": 953}[source]:
            raise ValueError("Incomplete training neighborhood")
        self.weights = np.array([1., 1., 2. if source == "sharp" else 1.])
        self.tree = cKDTree(x * self.weights)
        self.physical = cKDTree(x)
        self.rmax = max(radius(x))
        self.mid = .5 * (x[:, 2].min() + x[:, 2].max())
        self.half = .5 * np.ptp(x[:, 2])
        self.zlo, self.zhi = (1750, 22700) if source == "sharp" else (1800, 22783)
        # The training normalization omits the queried anchor itself.
        d, _ = self.tree.query(x * self.weights, k=K + 1)
        self.reference_d = np.median(d[:, [1, K]], axis=0)

    def describe(self, p):
        d, ix = self.tree.query(p * self.weights, k=K)
        nearest, density = (d[:, [0, K - 1]] / self.reference_d).T
        half, upper = np.quantile(self.error[ix], [.5, .75], axis=1)
        r = radius(p)
        z = np.abs(p[:, 2] - self.mid) / self.half
        ok = (((p[:, :2] >= 256) & (p[:, :2] <= 7999)).all(axis=1)
              & (p[:, 2] >= self.zlo) & (p[:, 2] <= self.zhi) & (r <= self.rmax))
        return dict(axis_radius=np.maximum(z, r / self.rmax), nearest=nearest, density=density,
                    cv50=half, cv75=upper, combined50=half * np.sqrt(density),
                    combined75=upper * np.sqrt(density), envelope=ok, radius=r,
                    d1_voxels=self.physical.query(p, k=1)[0], d24_weighted=d[:, -1])


class Features:
    def __init__(self, folder=HERE):
        if sha256(PARAMETERS.read_bytes()).hexdigest() != CANDIDATE_SHA:
            raise ValueError("Scores are tied to the frozen ScrollPhase parameters")
        rows = read_csv(folder / "anchors.csv")
        self.stages = {s: Stage(s, [r for r in rows if r["source"] == s]) for s in SOURCE}
        self.model = Transfer(ORIGINAL)

    def describe(self, source, p):
        p = np.asarray(p, dtype=np.float64)
        if source not in SOURCE or p.ndim != 2 or p.shape[1] != 3 or not np.isfinite(p).all():
            raise ValueError("Use a known source and finite level-zero XYZ points")
        limit = np.array(SHAPES[VOLUME[source]][::-1]) - 1
        if np.any((p < 0) | (p > limit)):
            raise ValueError("Point outside the selected source array")
        b = self.model.recon.forward(p) if source == "old" else p
        c = self.model.remount.forward(b)
        desc = self.stages["sharp"].describe(b)
        desc["d1_B"] = desc["d1_voxels"]
        desc["d24_B"] = desc["d24_weighted"]
        desc["radius_B"] = desc["radius"]
        if source == "old":
            legacy = self.stages["old"].describe(p)
            desc["d1_A"] = legacy["d1_voxels"]
            desc["d24_A"] = legacy["d24_weighted"]
            desc["radius_A"] = legacy["radius"]
            for k in ("axis_radius", "nearest", "density"):
                desc[k] = np.maximum(desc[k], legacy[k])
            for k in ("cv50", "cv75", "combined50", "combined75"):
                desc[k] = np.hypot(desc[k], B_TO_C * legacy[k])
            desc["envelope"] &= legacy["envelope"]
        desc["destination_in_bounds"] = ((c >= 0) & (c <= np.array(SHAPES[REMOUNT][::-1]) - 1)).all(axis=1)
        desc["envelope"] &= desc["destination_in_bounds"]
        return desc


SELECTED = "combined50"
COMPARE = ("axis_radius", "nearest", "density", "cv50", SELECTED)


class Screen:
    """A frozen ranking aid. No coefficient of the registration is changed."""
    def __init__(self, folder=HERE):
        self.features = Features(folder)
        dev = read_csv(folder / "development.csv")
        self.limits, self.strata = {}, {}
        for source in SOURCE:
            rows = [r for r in dev if r["source"] == source]
            x = np.asarray([[float(r[k]) for k in "xyz"] for r in rows])
            y = np.array([float(r["discrepancy"] or "nan") for r in rows])
            f = self.features.describe(source, x)
            self.limits[source] = {
                "threshold": {k: float(np.quantile(f[k], .75)) for k in COMPARE},
                "maximum": {k: float(max(f[k])) for k in ("nearest", "density", SELECTED)},
            }
            group = self.assign(source, f, SELECTED)
            self.strata[source] = {}
            for label in ("ordinary", "review"):
                sel = (group == label) & np.isfinite(y)
                t = y[sel]
                self.strata[source][label] = dict(n=len(t), median=float(np.median(t)),
                    p90=float(np.quantile(t, .9)), rate_half=float(np.mean(t > .5)),
                    rate_one=float(np.mean(t > 1)))

    def assign(self, source, values, key=SELECTED):
        limits = self.limits[source]
        tier = np.where(values[key] >= limits["threshold"][key], "review", "ordinary")
        outside = ~values["envelope"]
        for name, maximum in limits["maximum"].items():
            outside = outside | (values[name] > maximum)
        return np.where(outside, "outside", tier)

    def describe(self, source, xyz):
        fields = self.features.describe(source, xyz)
        fields["tier"] = self.assign(source, fields)
        return fields
