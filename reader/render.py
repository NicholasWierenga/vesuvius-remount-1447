"""Render 28 physically matched layers from each target in Nader's label frame."""

import argparse
import json
import time
from pathlib import Path

import numpy as np
import tifffile
from scipy.ndimage import map_coordinates
from scipy.spatial.distance import cdist
from volumes import SCANS, Volume, need_cubes

# Public vctomo-ink protocol (top, left, height, width).
PANELS = {
    "w058a": (2816, 640, 1568, 1920),
    "w058b": (2816, 2560, 1568, 1920),
    "w060a": (640, 2304, 1408, 1920),
    "w060b": (2560, 1280, 1536, 1920),
}


def lift(mesh, box):
    row, col, h, w = box
    mesh = np.where((mesh > 0).all(-1)[..., None], mesh.astype(float), np.nan)
    r, c = np.mgrid[row : row + h, col : col + w] / 4
    return np.stack(
        [
            map_coordinates(axis, (r, c), order=1, cval=np.nan)
            for axis in mesh.transpose(2, 0, 1)
        ],
        -1,
    )


def relink(x, obj):
    """Inverse of scroll-relink's new-to-old XYZ transform, including its inverse TPS."""
    m = np.linalg.inv(np.vstack([obj["transformation_matrix"], [0, 0, 0, 1]]))
    y = x @ m[:3, :3].T + m[:3, 3]
    if obj.get("deformation"):
        t = obj["deformation"]["inverse"]
        center, scale = np.array(t["centre"]), t["scale"]
        u = (x - center) / scale
        v = (np.array(t["control_points"]) - center) / scale
        y += np.c_[np.ones(len(u)), u] @ np.array(t["affine"]) - cdist(u, v) @ np.array(
            t["weights"]
        )
    return y


def mapped(xyz, fn):
    q = xyz.copy().reshape(-1, 3)
    for pos in range(0, len(q), 16384):
        chunk = q[pos : pos + 16384]
        good = np.isfinite(chunk).all(1)
        if good.any():
            chunk[good] = fn(chunk[good])
    return q.reshape(xyz.shape)


def normals(q):
    n = np.cross(np.gradient(q, axis=0), np.gradient(q, axis=1))
    return n / (np.linalg.norm(n, axis=-1, keepdims=True) + 1e-9)


def sample(vol, q, n, spacing, cells):
    """Read trilinear support in local XYZ boxes. Unsupported pixels become zero."""
    e = vol.edge
    out = np.zeros((28, *q.shape[:2]), np.uint8)
    depths = (np.arange(28) - 13.5) * spacing
    for y in range(0, len(q), 128):
        for x in range(0, q.shape[1], 128):
            s = np.s_[y : y + 128, x : x + 128]
            a, b = q[s][..., ::-1], n[s][..., ::-1]
            valid = np.isfinite(a + b).all(-1)
            if not valid.any():
                continue
            delta = np.abs(b[valid]) * 13.5 * spacing
            start = np.floor((a[valid] - delta).min(0) / e).astype(int)
            stop = np.floor(((a[valid] + delta).max(0) + 1) / e).astype(int) + 1
            if np.prod(stop - start) > 240:
                raise ValueError("Mesh jumps too far in one sampling tile")
            buf = np.zeros((stop - start) * e, np.uint8)
            for ijk in np.ndindex(*(stop - start)):
                key = tuple(start + ijk)
                if key in cells:
                    i, j, k = np.array(ijk) * e
                    buf[i : i + e, j : j + e, k : k + e] = vol.read(key)
            coords = a[valid] + depths[:, None, None] * b[valid] - e * start
            values = map_coordinates(
                buf,
                coords.transpose(2, 0, 1),
                order=1,
                output=np.float64,
                mode="constant",
            )
            out[(slice(None),) + s][:, valid] = np.rint(values).astype(np.uint8)
    return out


TARGETS = {
    "old": "old",
    "vctomo": "vctomo",
    "new99": "new99",
    "phase": "new99",
    "harmos": "vctomo",
    "hybrid": "new99",
}


def harmos_points(folder, panel, q):
    """Default fine point branch at every lifted point, never just coarse vertices."""
    from harmos import Transform

    path = folder / (panel + "-harxyz.npy")
    if path.exists():
        cached = np.load(path, allow_pickle=False)
        if cached.shape != q.shape or not np.array_equal(
            np.isfinite(q), np.isfinite(cached)
        ):
            raise ValueError("Incompatible HARMOS coordinates")
        return cached
    m = Transform(folder / "harm1447.json")
    if not m.fine or m.fine["version"] != 2:
        raise ValueError("Expected full HARMOS fine field")
    v = q.reshape(-1, 3)
    for start in range(0, len(v), 48000):
        sub = v[start : start + 48000]
        ok = np.isfinite(sub).all(-1)
        if ok.any():
            sub[ok] = m.to_new(sub[ok], "point", None)
    tmp = path.with_suffix(".tmp.npy")
    np.save(tmp, q)
    tmp.replace(path)
    return q


def render(folder, panel, variant, workers=6):
    name = folder / f"{panel}-{variant}.npy"
    if name.exists():
        print(name, "already rendered")
        return
    print(time.strftime("%H:%M:%S"), panel, variant, flush=True)
    scan = TARGETS[variant]
    grid = np.stack(
        [tifffile.imread(folder / panel[:4] / "tifxyz" / (a + ".tif")) for a in "xyz"],
        -1,
    )
    q = lift(grid, PANELS[panel])
    if variant in ("harmos", "hybrid"):
        q = harmos_points(folder, panel, q)
    if variant in ("phase", "hybrid"):
        import os

        from scrollphase import model as phase_module

        root = os.getenv("INK_PHASE_ROOT")
        if (
            root
            and Path(phase_module.__file__).resolve()
            != (Path(root) / "scrollphase" / "model.py").resolve()
        ):
            raise ValueError(
                "The imported module did not come from the specified ScrollPhase checkout"
            )
        load_model = phase_module.load_model

        key = "PHerc1447-sharp" if variant == "hybrid" else "PHerc1447"
        model = load_model(key)
        expected = "20261223155235" if variant == "hybrid" else "20250521151220"
        if model.old_id != expected or model.new_id != "20261223111419":
            raise ValueError("ScrollPhase returned an unexpected coordinate frame")
        q = mapped(q, model.old_to_new)
    elif variant in ("vctomo", "new99"):
        t = json.loads(
            (folder / (SCANS[scan][0][:14] + ".json")).read_text(encoding="utf-8-sig")
        )
        q = mapped(q, lambda x: relink(x, t))
    n = normals(q)
    valid = np.isfinite(n + q).all(-1)
    print("XYZ valid", valid.sum(), "of", valid.size, flush=True)
    spacing = 8.64 / SCANS[scan][1]
    vol = Volume(folder, scan)
    cells = need_cubes(q, n, spacing, vol.edge)
    vol.prepare(cells, workers)
    ct = sample(vol, q, n, spacing, set(cells))
    vol.read.cache_clear()
    print(
        time.strftime("%H:%M:%S"), name, ct.shape, ct.mean((1, 2)).round(2), flush=True
    )
    tmp = name.with_suffix(".tmp.npy")
    np.save(tmp, ct)
    tmp.replace(name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("--panels", nargs="+", choices=PANELS, default=list(PANELS))
    parser.add_argument("--scans", nargs="+", choices=TARGETS, default=list(TARGETS))
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    for panel in args.panels:
        for scan in args.scans:
            render(args.data, panel, scan, args.workers)
