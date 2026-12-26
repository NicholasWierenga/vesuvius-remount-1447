"""Reference transformations. No stored correspondence is treated as a truth label."""

from __future__ import annotations
from pathlib import Path
import hashlib
import json
import numpy as np
from scipy.spatial.distance import cdist
import requests

RLC = "8f84ca91150cd7cf9eed69a6edddf4a14f742add"
CKC = "41f68c30369d59a1ebe22be5f2edf26c4bb0a126"
PRIOR = {
    "ck": f"https://raw.githubusercontent.com/ckchmod/pherc1447-rescan/{CKC}/results/20250521151220-to-20261223111419.json",
    "relink": f"https://raw.githubusercontent.com/milosontheGIT/scroll-relink/{RLC}/transforms/PHerc1447-20261223111419-to-20250521151220/transform.json",
    "relsharp": f"https://raw.githubusercontent.com/milosontheGIT/scroll-relink/{RLC}/transforms/PHerc1447-20261223155235-to-20250521151220/transform.json",
}
SHA = {
    "ck": "6f2be695c0bb6040f78a21cc8375caaf8f03fde798e24f059a5f96cf36b5b3b1",
    "relink": "61508ec3c0fcfc0e8135ed880f6bfd79240de1cce47598251270d8fe87f8c7e4",
    "relsharp": "0c1e5cfb413e819a5002851e073715855adb2bbb974a5bf007be1e885d78f893",
}


def get_prior(key, cache):
    f = Path(cache) / (key + ".json")
    if not f.is_file():
        r = requests.get(PRIOR[key], timeout=50)
        r.raise_for_status()
        if hashlib.sha256(r.content).hexdigest() != SHA[key]:
            raise ValueError(f"Unexpected upstream reference for {key}")
        f.parent.mkdir(exist_ok=True, parents=True)
        f.write_bytes(r.content)
    data = f.read_bytes()
    if hashlib.sha256(data).hexdigest() != SHA[key]:
        raise ValueError(f"Cached reference differs from the published snapshot: {key}")
    return json.loads(data)


def affine(x, m):
    x, m = np.asarray(x, float), np.asarray(m, float)
    return x @ m[:3, :3].T + m[:3, 3]


def matrix_inverse(m):
    return np.linalg.inv(np.vstack([np.asarray(m)[:3], [0, 0, 0, 1]]))[:3]


def apply_map(t, x, inverse=False):
    """Villa's absolute-coordinate 3D, -r TPS in XYZ coordinates, forward or inverse."""
    x = np.asarray(x, float).reshape(-1, 3)
    m = np.asarray(t["transformation_matrix"], float)
    y = affine(x, matrix_inverse(m) if inverse else m)
    spline = t.get("deformation")
    if spline is None:
        return y
    if spline["kernel"] != "-r":
        raise ValueError("Unsupported kernel")
    s = spline["inverse"] if inverse else spline
    c = np.array(s["centre"])
    scale = float(s["scale"])
    anchors = (np.array(s["control_points"]) - c) / scale
    weights = np.asarray(s["weights"])
    poly = np.asarray(s["affine"])
    for start in range(0, len(x), 4096):
        ix = slice(start, start + 4096)
        u = (x[ix] - c) / scale
        y[ix] += poly[0] + u @ poly[1:] - cdist(u, anchors) @ weights
    return y
