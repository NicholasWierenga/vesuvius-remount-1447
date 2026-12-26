"""Independent PHerc. 1447 vertex selection audit using the locked mesh inputs.

No panel.py or scoring.py imports. No CT blocks or fitted candidate are needed.
"""
from __future__ import annotations

import argparse
from hashlib import sha256
from itertools import product
import json
import os
from pathlib import Path
from types import ModuleType
from urllib.parse import urlparse

for key in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ[key] = "2"

import numpy as np
from scipy.spatial.distance import pdist
from scipy.spatial import cKDTree
import tifffile


PINS = {
    "panel": "7dddd319b228cd96dcb20c2a022ea58e7b6327fdf3c912c58fc969e3bc2e1cd5",
    "sites.json": "ab4baaf2f4511ef0ecb99a5ffa8745847d6f8840e408f366837adffa6333be8b",
    "extra.json": "7dbc682937915adffb188bdea8ae76ba0d331a9337ae06237c321b1ad2aefae3",
    "ck.json": "6f2be695c0bb6040f78a21cc8375caaf8f03fde798e24f059a5f96cf36b5b3b1",
    "relink.json": "61508ec3c0fcfc0e8135ed880f6bfd79240de1cce47598251270d8fe87f8c7e4",
    "harm1447.json": "b95155b115e8734f158dc632a8ae637c946c3c74211edc85487aeed587b72e38",
    "harmalign.py": "48972b17aeedac803744a433245c0e727c7f237ed5904912e283b671e79dd81a",
}


def require(ok, description):
    if not ok:
        raise ValueError(description)


def checked(path, name=None):
    contents = path.read_bytes()
    require(sha256(contents).hexdigest() == PINS[name or path.name], f"Unexpected {path.name}")
    return contents


def unit(a):
    return a / np.linalg.norm(a, axis=-1, keepdims=True)


def tps(data, points, reverse=False):
    """Evaluate normalized -r weights directly, including the inverse map."""
    m = np.eye(4)
    m[:3] = data["transformation_matrix"]
    if reverse:
        m = np.linalg.inv(m)
    deformation = data["deformation"]
    require(deformation["kernel"] == "-r", "Unknown control basis")
    if reverse:
        deformation = deformation["inverse"]
    x = (points - deformation["centre"]) / deformation["scale"]
    centers = (np.array(deformation["control_points"]) - deformation["centre"]) / deformation["scale"]
    out = points @ m[:3, :3].T + m[:3, 3]
    out += np.column_stack((np.ones(len(points)), x)) @ np.asarray(deformation["affine"])
    for lo in range(0, len(x), 384):
        sub = x[lo:lo + 384]
        distances = np.linalg.norm(sub[:, np.newaxis, :] - centers, axis=2)
        out[lo:lo + len(sub)] -= distances @ np.asarray(deformation["weights"])
    return out


class Prior:
    def __init__(self, cache):
        self.ck, self.rl = [json.loads(checked(cache / name)) for name in ("ck.json", "relink.json")]
        self.matrix = np.asarray(self.ck["transformation_matrix"])[:, :3]
        require(np.linalg.det(self.matrix) > 0, "Frame handedness changed")
        external = ModuleType("pinned_harmos")
        exec(compile(checked(cache / "harmalign.py"), "pinned_harmos", "exec"), external.__dict__)
        checked(cache / "harm1447.json")
        self.bridge = external.Transform(cache / "harm1447.json")

    def mapped(self, p):
        return tps(self.ck, p), tps(self.rl, p, reverse=True)


def allowed(points, tree):
    return tree.query(np.floor(points / 64), k=1, p=np.inf)[0] > 0


def margin(p, positions):
    """Trilinear support requires the extrema to lie in [start, start + 63]."""
    local = positions - np.floor(p[:, None, :] / 64) * 64
    return np.minimum(local, 63 - local).min(axis=(1, 2))


def corners(p, frame, m, direction, c):
    # The extrema of a rectangular ray bundle are attained at the corners.
    signs = np.array(list(product([-2., 2.], [-2., 2.], [-10., 10.])))
    delta = signs @ frame
    source = p[:, None, :] + delta
    dest = c[:, None, :] + delta @ m.T
    n = 4 * direction[:, None, :]
    return source, np.concatenate((dest - n, dest + n), axis=1)


def recalculate(entry, samples, trees, prior):
    path = samples / urlparse(entry["source_url"]).path.lstrip("/")
    require(path.resolve().is_relative_to(samples.resolve()), "Mesh path escaped the input directory")
    blob = b"".join((path / file).read_bytes() for file in ("meta.json", "x.tif", "y.tif", "z.tif"))
    require(sha256(blob).hexdigest() == entry["source_bundle_sha256"], "Source mesh changed")
    require(not (path / "mask.tif").exists(), "Unexpected mask requires separate handling")
    xyz = np.dstack([tifffile.imread(path / f"{axis}.tif") for axis in "xyz"]).astype(np.float64)
    valid = np.isfinite(xyz).all(axis=-1) & (xyz.min(axis=-1) >= 0)
    full = valid.copy()
    for axis in (0, 1):
        full &= np.roll(valid, 1, axis) & np.roll(valid, -1, axis)
    full[(0, -1), :] = False
    full[:, (0, -1)] = False
    yy, xx = np.nonzero(full)
    p = xyz[yy, xx]
    cube = np.floor(p / 256)
    clearance = np.minimum(p - cube * 256, cube * 256 + 255 - p).min(axis=1)
    eligible = ((cube.sum(axis=1) % 2 == 1) & (clearance >= 16) & allowed(p, trees["old"]))
    y, x, p = yy[eligible], xx[eligible], p[eligible]
    dc = xyz[y, x + 1] - xyz[y, x - 1]
    dr = xyz[y + 1, x] - xyz[y - 1, x]
    # Gram-Schmidt tangents, then inverse-transpose transport for the normal.
    require(np.all(np.linalg.norm(dc, axis=1) > 1e-9), "Degenerate column")
    t = unit(dc)
    row = dr - np.einsum("ij,ij->i", dr, t)[:, None] * t
    require(np.all(np.linalg.norm(row, axis=1) > 1e-9), "Degenerate row")
    u = unit(row)
    n = unit(np.cross(t, u))
    frame = np.stack([t, u, n], axis=1)
    d = unit(n @ np.linalg.inv(prior.matrix))
    signs = np.array(list(product([-2., 2.], [-2., 2.], [-10., 10.])))
    ok = margin(p, p[:, None, :] + signs @ frame) >= 0
    p, y, x, frame, d = (v[ok] for v in (p, y, x, frame, d))
    b = prior.bridge(p)
    c = np.mean(prior.mapped(p), axis=0)
    sa, sc = corners(p, frame, prior.matrix, d, c)
    good = allowed(b, trees["sharp"]) & allowed(c, trees["dec"]) & (margin(c, sc) >= 0)
    # Check the ordering used for the seed before applying the random draw.
    return [(int(y[i]), int(x[i]), p[i], frame[i], b[i], c[i], d[i])
            for i in np.flatnonzero(good)], int(full.sum())


def geometry(repo, samples, cache):
    panel = json.loads(checked(repo / "surface/sites.json", "panel"))
    held = json.loads(checked(repo / "sites.json")) + json.loads(checked(repo / "extra.json"))
    catalog = json.loads((repo / "transferred/manifest.json").read_bytes())
    priors = Prior(cache)
    trees = {s: cKDTree(np.array([r[s] for r in held if s in r])) for s in ("old", "sharp", "dec")}
    groups = {}
    counts = {}
    rng = np.random.default_rng(1447)
    for entry in catalog["meshes"]:
        seg = entry["segment"]
        pool, interior = recalculate(entry, samples, trees, priors)
        require(len(pool) == panel["counts"][seg]["eligible"], "Eligible population mismatch")
        indices = rng.permutation(len(pool))[::-1]
        groups[seg] = iter([pool[i] for i in indices])
        counts[seg] = dict(interior=interior, eligible=len(pool), chosen=0)
    cubes, selected = set(), []
    for turn in range(128):
        for seg, stream in groups.items():
            for row in stream:
                key = tuple(np.floor(row[2] / 256))
                if key not in cubes:
                    cubes.add(key)
                    selected.append((seg, *row))
                    counts[seg]["chosen"] += 1
                    break
    require(len(cubes) == len(selected) == len(panel["rows"]), "Panel count mismatch")
    maxima = {}
    for i, (entry, (seg, y, x, p, frame, b, c, n)) in enumerate(zip(panel["rows"], selected)):
        require((i, seg, y, x) == tuple(entry[k] for k in ("id", "segment", "row", "column")),
                f"Seeded vertex identity mismatch at index {i}")
        for key, val in zip(("source", "col", "ortho", "normal", "sharp", "origin", "direction"),
                            (p, *frame, b, c, n)):
            maxima[key] = max(maxima.get(key, 0.), float(np.max(np.abs(val - entry[key]))))
    require(max(maxima.values()) < 1e-8, "Vertex geometry or orientation mismatch")
    rows = panel["rows"]
    report = dict(points=len(rows), counts=counts, selection_replay_max_abs=maxima, frames={})
    arrays = {k: np.array([r[k] for r in rows]) for k in ("source", "col", "ortho", "normal", "sharp", "origin", "direction")}
    p, c = arrays["source"], arrays["origin"]
    for name, location in (("old", "source"), ("sharp", "sharp"), ("dec", "origin")):
        q = arrays[location]
        blocks = np.floor(q / 64)
        gap = trees[name].query(blocks, k=1, p=np.inf)[0]
        unique = len(np.unique(blocks, axis=0))
        require(np.all(gap >= 1) and unique == len(q), "Unexpected block duplication")
        report["frames"][name] = dict(unique_blocks=unique, minimum_old_plan_gap_blocks=int(min(gap)),
                                      adjacent_to_plan=int((gap == 1).sum()),
                                      closest_pair_voxels=float(pdist(q).min()),
                                      z_range=[float(min(q[:, 2])), float(max(q[:, 2]))])
    f = np.stack([arrays[k] for k in ("col", "ortho", "normal")], axis=1)
    direction = arrays["direction"]
    a, target = corners(p, f, priors.matrix, direction, c)
    sa, sc = margin(p, a), margin(c, target)
    require(min(sa.min(), sc.min()) >= 0, "Incomplete interpolation footprint")
    physical = priors.matrix * (8.139 / 8.640)
    # Projection and axis are slightly different under a general affine.
    mapped_normal = arrays["normal"] @ priors.matrix.T
    projection = np.sum(mapped_normal * direction, axis=1)
    tilt = np.degrees(np.arccos(np.clip((unit(mapped_normal) * direction).sum(axis=1), -1, 1)))
    report.update(odd_source_cubes=len(cubes),
                  source_256_clearance=float(np.minimum(p % 256, 255 - p % 256).min()),
                  A_64_margin=float(sa.min()), C_64_margin=float(sc.min()),
                  min_basis_determinant=float(np.linalg.det(f).min()),
                  physical_linear_singular_values=np.linalg.svd(physical, compute_uv=False).tolist(),
                  nominal_C_per_A=8.640/8.139,
                  projected_C_per_A=[float(projection.min()), float(projection.max())],
                  maximum_normal_vs_ray_angle_degrees=float(tilt.max()))
    return report


def args_parser():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--repo", type=Path, required=True)
    cli.add_argument("--cache", type=Path, required=True)
    cli.add_argument("--samples", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    return cli


if __name__ == "__main__":
    args = args_parser().parse_args()
    results = geometry(args.repo, args.samples, args.cache)
    text = json.dumps(results, indent=2, allow_nan=False) + "\n"
    args.out.write_text(text, encoding="utf8", newline="\n")
    print(text)
