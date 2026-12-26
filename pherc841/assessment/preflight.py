"""No sealed CT access. Exercise sign, mask, support and baseline geometry on simulation and dev."""
from __future__ import annotations

import os
for k in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[k] = "1"

from hashlib import sha256
import json
import numpy as np
from scipy.ndimage import gaussian_filter, shift
from scipy.spatial import cKDTree

import pair841 as q
from controls841 import ATLAS, evaluate
from support841 import block_reason, positive_corners, grid_reason
from reference841 import measure


def simulation():
    rng = np.random.default_rng(841)
    constant = np.full((64,)*3, 124, dtype=np.uint8)
    masked = constant.copy()
    masked[:, :, :32] = 0
    loc = np.indices((9, 9, 9)).reshape(3, -1).T * 3 + 20
    texture = gaussian_filter(rng.standard_normal(size=constant.shape), sigma=.9)
    texture = np.clip(130. + 35 * texture / texture.std(), 1, 254).astype(np.uint8)
    if [block_reason(x) for x in (constant, masked, texture)] != ["low_contrast", "masked", "ok"]:
        raise ValueError("Synthetic block support failed")
    if [grid_reason(x, loc)[0] for x in (constant, masked, texture)] != ["low_contrast", "masked", "ok"]:
        raise ValueError("Synthetic grid support failed")
    taps = texture.copy()
    taps[24, 25, 26] = 0
    test = np.array([[25., 25., 24.], [25.01, 25., 24.], [63., 63., 63.],
                     [63.01, 63., 63.], [26., 25., 24.], [25.8, 24.8, 23.8]])
    bound, good = positive_corners(taps, test)
    np.testing.assert_array_equal(bound, [1, 1, 1, 0, 1, 1])
    np.testing.assert_array_equal(good, [1, 0, 1, 0, 0, 0])
    b = np.array([1.25, -2.35, .65])
    moved = shift(texture.astype(float), b[::-1], order=1, mode="nearest")
    rec = measure(texture, moved, np.zeros(3), np.zeros(3), np.eye(3))
    if rec["status"] != "ok" or np.linalg.norm(rec["lag_xyz"] - b) > .12:
        raise ValueError(f"Wrong lag convention in synthetic control: {rec}")
    np.testing.assert_allclose(q.f2(q.f0(test)), test, atol=1e-14, rtol=0)
    np.testing.assert_allclose(q.f0(test + b) - q.f0(test), np.tile(4*b, (len(test), 1)), atol=1e-12)
    raw = np.corrcoef(masked.ravel(), masked.ravel())[0, 1]
    return dict(known_F2_lag=b.tolist(), measured_F2_lag=rec["lag_xyz"],
                synthetic_lag_discrepancy=float(np.linalg.norm(rec["lag_xyz"] - b)),
                common_mask_r=float(raw), common_mask_complete=False, corner_tests=len(test))


def independent_prior(transform, p, inverse=False):
    # Direct evaluation by norm and homogeneous coordinates, separate from
    # the API using cdist. The normalizing center/scale are direction-specific.
    m = np.asarray(transform["transformation_matrix"])
    out = (np.linalg.solve(m[:, :3], (p - m[:, 3]).T).T if not inverse
           else np.c_[p, np.ones(len(p))] @ m.T)
    g = transform["deformation"] if inverse else transform["deformation"]["inverse"]
    u = (p - g["centre"]) / g["scale"]
    d = np.linalg.norm(p[:, None, :] - np.array(g["control_points"]), axis=2) / g["scale"]
    return out + (np.c_[np.ones(len(p)), u] @ g["affine"] - d @ g["weights"])


def parity():
    out = {}
    for name, t in (("official", q.R2), ("atlas", ATLAS)):
        direct = q.prior if name == "official" else lambda p, inverse: evaluate(t, p, inverse)
        for direction, source in ((False, "fixed_landmarks"), (True, "moving_landmarks")):
            x = np.asarray(t[source])
            a = direct(x, inverse=direction)
            b = independent_prior(t, x, direction)
            np.testing.assert_allclose(a, b, atol=1e-8, rtol=0)
            out[name + "_" + ("F_to_D" if direction else "D_to_F")] = float(np.max(abs(a-b)))
    return out


def partition():
    # Includes private geometry only. Returns totals, no addresses.
    info = json.loads((q.HERE / "ALLOCATION.json").read_bytes())
    found = {}
    per_frame = {f: {} for f in ("D", "F")}
    for role in ("eval", "reserve"):
        path = q.HERE / "evidence" / f"{role}_sites.json"
        if sha256(path.read_bytes()).hexdigest() != info[role]["sha256"]:
            raise ValueError("Sealed manifest mismatch")
        rows = json.loads(path.read_bytes())
        found[role] = {}
        for frame in ("D", "F"):
            ix = np.array([r[frame] for r in rows], dtype=int)
            offsets = np.array(list(np.ndindex(3, 3, 3))) - 1
            neighbors = ix[:, None, :] + offsets
            d = neighbors * 64 + 31.5
            if frame == "F":
                d = independent_prior(q.R2, q.f0(d.reshape(-1, 3)), True).reshape(neighbors.shape)
            cubes = np.floor((d + .5) / 256).astype(int)
            roles = q.cube_roles(cubes)
            if not np.all(roles == role) or len(np.unique(ix, axis=0)) != len(rows):
                raise ValueError("Neighborhood check failed")
            per_frame[frame][role] = ix
            found[role][frame + "_verified_blocks"] = len(ix)
    for frame, groups in per_frame.items():
        separation = cKDTree(groups["eval"]).query(groups["reserve"], p=np.inf)[0].min()
        if separation < 2:
            raise ValueError("Evaluation/reserve adjacency failure")
        found[frame + "_eval_reserve_min_block_steps"] = float(separation)
    return found


if __name__ == "__main__":
    report = dict(synthetic=simulation(), numerical=parity(), geometry=partition())
    print(json.dumps(report, indent=2, allow_nan=False))
