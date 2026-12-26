"""Reconstruct three planned B→C illustrations from local PHerc. 1447 blocks.

No downloads. Run with the scrollphase package importable. Coordinates are
absolute level-zero XYZ voxel centers. Volume arrays use ZYX storage order.
"""
from __future__ import annotations

import argparse
import csv
from decimal import Decimal
from hashlib import sha256
import io
import json
import os
from pathlib import Path
import statistics

for var in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
            "NUMEXPR_NUM_THREADS", "BLIS_NUM_THREADS"):
    os.environ[var] = "1"

import numpy as np
from scipy.ndimage import map_coordinates
import vc_delta3d

from scrollphase.model import PARAMETERS, RECON, REMOUNT, Transfer
from scrollphase.prior import apply_map


HERE = Path(__file__).resolve().parent
SIDE = 25
R = SIDE // 2
PLANES = {"XY": (0, 1), "XZ": (0, 2), "YZ": (1, 2)}
METHODS = ("affine_average", "scrollphase")
PITCH_B, PITCH_C = 8.640, 8.139
PINS = {
    "pherc1447.npz": "a365cd8d197cea88b0f6e28e57b6d4ee916dcb63b812972df32a11f5f98513e1",
    "ck.json": "6f2be695c0bb6040f78a21cc8375caaf8f03fde798e24f059a5f96cf36b5b3b1",
    "relink.json": "61508ec3c0fcfc0e8135ed880f6bfd79240de1cce47598251270d8fe87f8c7e4",
    "relsharp.json": "0c1e5cfb413e819a5002851e073715855adb2bbb974a5bf007be1e885d78f893",
    "sites.json": "ab4baaf2f4511ef0ecb99a5ffa8745847d6f8840e408f366837adffa6333be8b",
    "eval_grid.csv": "fd04970d003cbacaf0fbb399f66369156eb1d35e021e68008446857127ed49e3",
    "eval_errors.csv": "0c4cda95395cb80f9497e5e2cee5ab890154b691368ed5cc008c7240ab138312",
    "eval.jsonl": "a2b1f95a6c73626112c12afd2d0f370c106b9d4c12b51504342ee584e7aec92a",
}


def check(predicate, reason):
    if not predicate:
        raise ValueError(reason)


def pinned(path):
    data = path.read_bytes()
    if path.suffix in (".csv", ".jsonl"):
        data = data.replace(b"\r\n", b"\n")
    check(sha256(data).hexdigest() == PINS[path.name], f"Release input changed: {path.name}")
    return data


def rows(path):
    data = pinned(path).decode("utf8")
    seq = map(json.loads, data.splitlines()) if path.suffix == ".jsonl" else csv.DictReader(io.StringIO(data))
    subset = [r for r in seq if r["source"] == "sharp" and r["split"] == "eval"]
    by_id = {int(r["site_index"]): r for r in subset}
    check(len(by_id) == len(subset) == 336, "Unexpected evaluation size")
    return by_id


def decode_block(cache, name, xyz, expected_hash):
    path = cache / name / "0" / "blocks" / ("_".join(map(str, xyz[::-1])) + ".bin")
    block = np.frombuffer(vc_delta3d.decompress(path.read_bytes(), 64**3), np.uint8).reshape((64,) * 3)
    check(sha256(block).hexdigest() == expected_hash, f"Decoded CT block changed: {path.name}")
    return block


def corr(a, b):
    return float(np.corrcoef(a.ravel(), b.ravel())[0, 1])


class Maps:
    def __init__(self, cache):
        self.sa, self.ck, self.rl = (json.loads(pinned(cache / f"{key}.json"))
                                     for key in ("relsharp", "ck", "relink"))
        check(not self.sa.get("deformation"), "Expected the published B→A affine")
        pinned(PARAMETERS)
        self.direct = Transfer(RECON)
        check(self.direct.old_um == PITCH_B and self.direct.new_um == PITCH_C, "Pitch changed")

    def baseline(self, p):
        a = apply_map(self.sa, p)
        return (apply_map(self.ck, a) + apply_map(self.rl, a, True)) * .5

    def predict(self, p):
        return (self.baseline(p), self.direct.old_to_new(p))

    def center(self, b0, c0):
        # Equivalent to the center in scrollphase.compare.grid_for_site.
        b = b0 + 31.5
        m = (np.asarray(self.ck["transformation_matrix"])[:3, :3] @
             np.asarray(self.sa["transformation_matrix"])[:3, :3])
        mid = b + .5 * np.linalg.solve(m, c0 + 31.5 - self.baseline(b[None, :])[0])
        return np.rint(mid).astype(int)


def points(center, plane):
    if plane == "grid":
        a = np.arange(-R, R + 1, 3)
        return center + np.stack(np.meshgrid(a, a, a, indexing="ij"), axis=-1).reshape(-1, 3)
    x, y = PLANES[plane]
    u, v = np.meshgrid(np.arange(-R, R + 1), np.arange(-R, R + 1))
    p = np.tile(center, (SIDE * SIDE, 1))
    p[:, x] += u.ravel()
    p[:, y] += v.ravel()
    return p


def trilinear_manual(ct, q):
    """Independent check of interpolation values and all positive-weight corners."""
    lower = np.floor(q).astype(int)
    t = q - lower
    values = np.zeros(len(q), dtype=float)
    supported = np.ones(len(q), dtype=bool)
    for bit in np.ndindex(2, 2, 2):
        w = np.prod(np.where(bit, t, 1.0 - t), axis=1)
        xyz = np.minimum(lower + bit, 63)
        c = ct[tuple(xyz[:, ::-1].T)]
        values += w * c
        supported &= (w == 0) | (c > 0)
    return values, supported


class Ineligible(Exception):
    """A planned support check failed. Missing inputs instead stop the replay."""


def section(p, maps, b, c, b0, c0, strict):
    xyz = p - b0
    if np.any((xyz < 0) | (xyz > 63)) or np.any((p < [256, 256, 1750]) | (p > [7999, 7999, 22700])):
        raise Ineligible("source outside block or calibration guard")
    ref = b[tuple(xyz[:, ::-1].T)]
    if np.any(ref == 0):
        raise Ineligible("source mask")
    xyz_c = maps.predict(p)
    values, margins = [ref.astype(np.float64)], []
    delta = 0.0
    for coords in xyz_c:
        q = coords - c0
        if not np.all(np.isfinite(q) & (q >= 0) & (q <= 63)):
            raise Ineligible("destination outside block")
        raw = map_coordinates(c, q[:, ::-1].T, order=1, prefilter=False, output=np.float32)
        manual, support = trilinear_manual(c, q)
        if strict and not support.all():
            raise Ineligible("destination interpolation touches mask")
        delta = max(delta, float(np.max(np.abs(raw - manual))))
        check(delta < 8e-6, "Trilinear interpolation mismatch")
        values.append(raw.astype(np.float64))
        margins.append(float(np.minimum(q, 63 - q).min()))
    metrics = dict(samples=len(p), baseline_r=corr(values[0], values[1]),
                   direct_r=corr(values[0], values[2]), min_distance_from_C_block_edge_voxels=margins,
                   max_interpolation_check_intensity=delta)
    return np.asarray(values), metrics


def read_case(i, args, maps, sites, refs, errors, grid):
    r, site = refs[i], sites[i]
    check(r["status"] == "ok" and r["band"] == site["band"] and site["split"] == "eval" and
          site["sharp"] == r["source_block_xyz"] and site["dec"] == r["target_block_xyz"],
          "Frozen block or split mismatch")
    if grid[i]["status"] != "ok" or not (grid[i]["n_source"] == grid[i]["n_shared"] == "729"):
        raise Ineligible("incomplete common 3D grid")
    b0, c0 = (64 * np.asarray(site[k], dtype=int) for k in ("sharp", "dec"))
    b = decode_block(args.cache, "sharp", site["sharp"], r["source_sha256"])
    c = decode_block(args.cache, "dec", site["dec"], r["target_sha256"])
    mid = maps.center(b0, c0)
    meta = dict(site_index=i, band=site["band"], source_block_xyz=site["sharp"], target_block_xyz=site["dec"],
                source_sha256=r["source_sha256"], target_sha256=r["target_sha256"], center_B_xyz=mid.tolist())
    images = {}
    for plane in (*PLANES, "grid"):
        raw, rec = section(points(mid, plane), maps, b, c, b0, c0, strict=plane != "grid")
        if plane == "grid":
            for metric, method in zip(("baseline_r", "direct_r"), METHODS):
                check(abs(rec[metric] - float(grid[i][method])) < 1e-7, "Frozen grid score mismatch")
        else:
            images[plane] = raw.reshape(3, SIDE, SIDE)
        meta[plane] = rec
    # Check both predictions at the original independent reference point.
    p = np.asarray(r["source_xyz"])[None, :]
    d = np.asarray(r["target_xyz"])
    pred = maps.predict(p)
    distances = [float(np.linalg.norm(q[0] - d)) for q in pred]
    for dist, method in zip(distances, METHODS):
        check(abs(dist - float(errors[i][method])) < 1e-8, "Frozen FFT distance mismatch")
    meta.update(fft_B_xyz=p[0].tolist(), fft_C_xyz=d.tolist(), fft_baseline_voxels=distances[0],
                fft_direct_voxels=distances[1], change_C_voxels=distances[0] - distances[1],
                center_C_predictions_xyz=[q[0].tolist() for q in maps.predict(mid[None, :])])
    return images, meta


def select(args):
    sites = json.loads(pinned(args.sites))
    grid, errors, refs = (rows(args.scores / s) for s in ("eval_grid.csv", "eval_errors.csv", "eval.jsonl"))
    check(set(grid) == set(refs) == set(errors) == {i for i, s in enumerate(sites) if s["split"] == "eval"},
          "Site sets differ")
    # Exact decimal differences preserve the tie between the two middle
    # observations when a group has even size. The lower site ID ranks first.
    change = {i: Decimal(d["affine_average"]) - Decimal(d["scrollphase"]) for i, d in errors.items()
              if d["status"] == "ok"}
    pools = {"Median change": list(change), "Large reduction": [i for i in change if change[i] > 1],
             "Reversal": [i for i in change if change[i] < 0]}
    check(list(map(len, pools.values())) == [319, 12, 32], "Selection cohort changed")
    maps = Maps(args.cache)
    results, records = [], []
    for name, pool in pools.items():
        med = statistics.median(change[i] for i in pool)
        skipped = []
        for i in sorted(pool, key=lambda j: (abs(change[j] - med), j)):
            try:
                images, meta = read_case(i, args, maps, sites, refs, errors, grid)
            except Ineligible as e:
                skipped.append(dict(site_index=i, reason=str(e)))
                continue
            meta.update(group=name, pool_size=len(pool), pool_rank_one_based=len(skipped) + 1,
                        pool_median_C_voxels=float(med), skipped=skipped)
            results.append(images)
            records.append(meta)
            break
        else:
            raise ValueError(f"No eligible site for {name}")
    # Keep the other equidistant central case as a transparent complementary
    # close-up. It passed the same coverage and interpolation checks.
    large = pools["Large reduction"]
    med = statistics.median(change[i] for i in large)
    central = sorted(large, key=lambda j: (abs(change[j] - med), j))[:2]
    check(abs(change[central[0]] - med) == abs(change[central[1]] - med), "Expected a median tie")
    if records[1]["site_index"] == central[0]:
        images, meta = read_case(central[1], args, maps, sites, refs, errors, grid)
        meta.update(group="Other central reduction", pool_size=len(large), pool_rank_one_based=2,
                    pool_median_C_voxels=float(med), skipped=[])
        results.append(images)
        records.append(meta)
    return results, records


def arguments():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cache", type=Path, default=HERE.parent / "data")
    parser.add_argument("--scores", type=Path, default=HERE.parent / "verifications")
    parser.add_argument("--sites", type=Path, default=HERE.parent / "sites.json")
    parser.add_argument("--out", type=Path, default=HERE)
    return parser.parse_args()


if __name__ == "__main__":
    args = arguments()
    images, records = select(args)
    print(json.dumps(records, indent=2))
