"""Local multiscale correlation fits used to calibrate the transfer.

The fixed patch and all sample coordinates are in source-grid voxels. Vectors
and points are XYZ even though input blocks are numpy arrays indexed ZYX.
"""

from __future__ import annotations
import argparse
from concurrent.futures import ThreadPoolExecutor
from functools import lru_cache
from pathlib import Path
import json
import time
import numpy as np
from scipy import ndimage as ndi
from .cohort import ctr, FRAMES, read_triplet
from .prior import get_prior, apply_map, matrix_inverse
from scroll1447.volumes import Volume


def field_starts(cache, rows):
    centers = np.array([ctr(r["old"]) for r in rows])
    old99 = get_prior("ck", cache)
    inv99 = get_prior("relink", cache)
    sharp = get_prior("relsharp", cache)
    fwd = (apply_map(old99, centers) + apply_map(inv99, centers, True)) * 0.5
    sharp_centers = apply_map(sharp, centers, True)
    a = np.asarray(old99["transformation_matrix"])[:, :3]
    a2 = matrix_inverse(inv99["transformation_matrix"])[:, :3]
    jac = (a + a2) * 0.5
    sharpjac = matrix_inverse(sharp["transformation_matrix"])[:, :3]
    return {
        "old_dec": (centers, fwd, jac),
        "sharp_dec": (sharp_centers, fwd, jac @ np.linalg.inv(sharpjac)),
        "old_sharp": (centers, sharp_centers, sharpjac),
    }


@lru_cache(maxsize=64)
def offsets(radius, step):
    v = np.arange(-radius, radius + 1, step, dtype=int)
    return np.array(np.meshgrid(v, v, v, indexing="ij")).reshape(3, -1).T.copy()


def standardize(sample):
    f = np.asarray(sample, dtype=np.float64)
    diff = f - f.mean()
    return diff / max(np.sqrt(diff @ diff / len(f)), 1e-8)


def correlate(a, b):
    if len(a) < 50:
        return np.nan
    return float(standardize(a) @ standardize(b) / len(a))


def prep(vol, sigma):
    d = ndi.gaussian_filter(np.minimum(vol, 200).astype("f4"), sigma)
    return d - ndi.gaussian_filter(d, 2.9)


def fixed_grid(pos0, pos1, jac):
    # Find integer source samples roughly centered in the common field of view.
    mid = np.rint((pos0 + np.linalg.solve(jac, 31.5 - pos1) + 31.5) * 0.5).astype(int)
    dest = pos1 + jac @ (mid - pos0)
    margin = min(
        np.min(31.5 - abs(mid - 31.5)) - 1.2,
        np.min((31.5 - abs(dest - 31.5) - 3) / np.abs(jac).sum(axis=1)),
    )
    return mid, int(min(21, max(0, np.floor(margin))))


def measure(a, b, src_center, dst_center, x0, y0, jac):
    """Return position, match, similarity, and diagnostics. Do not fabricate sparse pairs."""
    x = x0 - (src_center - 31.5)
    y = y0 - (dst_center - 31.5)
    g, rad = fixed_grid(x, y, jac)
    z0 = src_center - 31.5 + g
    local0 = y + jac @ (g - x)
    shift = np.zeros(3)
    result = {
        "xyz": z0.tolist(),
        "prior": (local0 + dst_center - 31.5).tolist(),
        "radius": int(rad),
        "ok": False,
        "cc": 0.0,
    }
    if rad < 9:
        return result
    cc = 0.0
    for sigma, stp, iterations in [(1.4, 2, 6), (0.6, 2, 6)]:
        pts = g + offsets(rad, stp)
        start = local0[:, None] + jac @ (pts - g).T
        ok = a[tuple(pts[:, ::-1].T)] > 0
        if np.sum(ok) < 500:
            return result
        pts = pts[ok]
        start = start[:, ok]
        ref = prep(a, sigma)
        mov = prep(b, sigma)
        ijk = tuple(pts[:, ::-1].T)
        val = ref[ijk].astype("f8")
        if val.std() < 1.0:
            return result
        z = standardize(val)
        # Inverse compositional step. The source gradients are fixed, and
        # independent gain and bias are projected out of the translation fit.
        grad = np.stack([d[ijk] for d in np.gradient(ref)[::-1]], axis=1).astype("f8") / val.std()
        grad -= grad.mean(axis=0)
        grad -= np.outer(z, z @ grad / len(z))
        mat = grad.T @ grad / len(z)
        spectrum = np.linalg.eigvalsh(mat)
        if spectrum[0] < 1e-5:
            return result
        mat += np.eye(3) * np.trace(mat) * 0.002
        solver = np.linalg.solve(mat, grad.T / len(z))
        for _ in range(iterations):
            loc = start + shift[:, None]
            if loc.min() < 0 or loc.max() > 63:
                return result
            interp = ndi.map_coordinates(mov, loc[::-1], order=1, prefilter=False)
            alt = standardize(interp)
            delta = jac @ (solver @ (z - alt))
            shift += delta * (0.84 / max(1.0, float(np.linalg.norm(delta)) * 0.7))
            if np.linalg.norm(delta) < 0.003:
                break
    loc = start + shift[:, None]
    if loc.min() < 0 or loc.max() > 63:
        return result
    alt = standardize(ndi.map_coordinates(mov, loc[::-1], order=1, prefilter=False))
    cc = float(z @ alt / len(z))
    final = local0 + shift + dst_center - 31.5
    result.update(
        {
            "target": final.tolist(),
            "cc": cc,
            "ok": bool(cc >= 0.64 and np.linalg.norm(shift) < 5.0),
            "delta": shift.tolist(),
            "anisotropy": float(spectrum[-1] / spectrum[0]),
        }
    )
    return result


def run(cache, rows, workers, out):
    starts = field_starts(cache, rows)
    vs = [Volume(name, 0, cache) for name in FRAMES]

    def work(item):
        i, r = item
        blocks = dict(zip(FRAMES, read_triplet(vs, r)))
        o = {"row": r}
        for pair, (p, q, J) in starts.items():
            src, dst = pair.split("_")
            o[pair] = measure(blocks[src], blocks[dst], ctr(r[src]), ctr(r[dst]), p[i], q[i], J)
        return o

    t = time.monotonic()
    with ThreadPoolExecutor(workers) as pool, open(out, "w", encoding="utf-8") as stream:
        for i, value in enumerate(pool.map(work, enumerate(rows))):
            stream.write(json.dumps(value, separators=(",", ":"), allow_nan=False) + "\n")
            if i % 60 == 0:
                stream.flush()
                print(f"{i + 1}/{len(rows)}, {time.monotonic() - t:.1f}s", flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("split", choices=("dev", "train"))
    cli.add_argument("--cache", default="data")
    cli.add_argument("--sites", default="sites.json")
    cli.add_argument("--out", required=True)
    cli.add_argument("--workers", type=int, default=4)
    a = cli.parse_args()
    rs = json.loads(Path(a.sites).read_bytes())
    run(a.cache, [r for r in rs if r["split"] == a.split], a.workers, a.out)
