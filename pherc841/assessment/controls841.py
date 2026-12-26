"""PHerc. 841 controls in full-resolution XYZ, survey D to fine F by default."""
from __future__ import annotations

from hashlib import sha256
import json
import numpy as np
from scipy.spatial.distance import cdist

import pair841 as pair

FILES = {
    "ericnyt_transform.json": "eddfc555c4e82721d8a82dcf7bf5595dfa245cb76a252c99d3f03d984d58b27b",
    "yuichi916_pherc0841_2p403_to_9p366.json": "6f05f985148ac3a36274bcd6a87220255f94e42946dd26805512dc7fd05bce16",
    "hagh04_PHerc0841_20260319124803-to-20250821151531.volume_transforms.json":
        "9cb9b425eb71112cd2eab4267160910f79641822969d0b6d4db665792f8ea200",
}


def load():
    records = []
    for filename, wanted in FILES.items():
        b = (pair.DATA / filename).read_bytes()
        if sha256(b).hexdigest() != wanted:
            raise ValueError(f"Wrong baseline data: {filename}")
        records.append(json.loads(b))
    atlas, yuichi, hagh = records
    if len(atlas["fixed_landmarks"]) != 297 or atlas["deformation"]["kernel"] != "-r":
        raise ValueError("Unexpected atlas deformation")
    matrix = next(link["matrix"] for r in hagh if r["from_volume_id"] == pair.F
                  for link in r["transforms"] if link["to_volume_id"] == pair.D)
    return atlas, yuichi, {"transformation_matrix": matrix}


ATLAS, YUICHI, HAGH = load()


def evaluate(t, points, inverse=False):
    a = np.asarray(points, dtype=np.float64)
    p = a.reshape(-1, 3)
    m = np.vstack((t["transformation_matrix"], [0., 0., 0., 1.]))
    if not inverse:
        m = np.linalg.inv(m)
    y = p @ m[:3, :3].T + m[:3, 3]
    if "deformation" in t:
        s = t["deformation"] if inverse else t["deformation"]["inverse"]
        cp = (np.asarray(s["control_points"]) - s["centre"]) / s["scale"]
        for k in range(0, len(p), 2048):
            u = (p[k:k + 2048] - s["centre"]) / s["scale"]
            y[k:k + len(u)] += (np.c_[np.ones(len(u)), u] @ np.asarray(s["affine"])
                                - cdist(u, cp) @ np.asarray(s["weights"]))
    return y.reshape(a.shape)


def predictions(points, model=None):
    out = {"official": pair.prior(points),
           "atlas": evaluate(ATLAS, points),
           "official_affine": pair.prior(points, affine=True),
           "yuichi_affine": evaluate(YUICHI, points),
           "hagh_affine": evaluate(HAGH, points)}
    if model is not None:
        out["candidate"] = np.asarray(model.forward(np.asarray(points, float).copy()), float)
    if any(x.shape != points.shape or not np.isfinite(x).all() for x in out.values()):
        raise ValueError("Incomplete or nonfinite map prediction")
    return out
