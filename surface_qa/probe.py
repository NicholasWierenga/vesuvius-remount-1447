"""Check a real C tifxyz vertex and closest render pixel with the vc_reader CPU kernel.

Offline. Requires an already built, trusted copy of the companion native test kit.
Use --site repeatedly or omit it to use the first planned vertex per mesh.
"""
from __future__ import annotations

import argparse
from hashlib import sha256
import importlib.util
import json
import os
from pathlib import Path

for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[key] = "1"

import numpy as np
from scipy.ndimage import map_coordinates
import tifffile
import vc_delta3d


PANEL = "7dddd319b228cd96dcb20c2a022ea58e7b6327fdf3c912c58fc969e3bc2e1cd5"
VILLA = "54e1f07ad8097953035351f4b1db834ee1d59c99"
ORACLE = "a508ca1e4081c5081a4749dba5a0e12c9f0780393724bc620c67fd3f3880453c"
OFFSETS = np.arange(-4, 5, dtype=np.float32)


def check(ok, message):
    if not ok:
        raise ValueError(message)


def native(kit, library):
    check(json.loads((kit / "sources.json").read_bytes())["revision"] == VILLA, "Wrong upstream revision")
    path = kit / "oracle.py"
    canonical = path.read_bytes().replace(b"\r\n", b"\n").rstrip(b"\n") + b"\n"
    check(sha256(canonical).hexdigest() == ORACLE, "Unexpected adapter")
    os.environ["RAYS_NATIVE_DIR"] = str(library.resolve())
    spec = importlib.util.spec_from_file_location("vc_cpu_adapter", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def nearest_pixel(vertex, stored_length, scale):
    # CLI group zero, scale one. Use the native float32 centering convention.
    s = float(np.float32(scale))
    count = int(np.floor(stored_length / s + .5))
    midpoint = float(np.float32(stored_length / (2 * s)))
    pixel = int(np.floor(vertex / s + (count - 1) / 2 - midpoint + .5))
    check(0 <= pixel < count, "Render pixel outside canvas")
    uv = float(np.float32((midpoint + pixel - (count - 1) / 2) * s))
    check(abs(uv - vertex) <= s * .5 + .0001, "Unexpected raster offset")
    return pixel, uv


def compare_samples(sample, p, n, vol, start):
    raw, integer, inside = sample
    check(inside.all() and np.isfinite(raw).all(), "Incomplete native CT support")
    coords = p[None, ...] + OFFSETS[:, None, None, None] * n[None, ...]
    q = np.moveaxis(coords[..., ::-1] - start, -1, 0)
    check(q.min() >= 0 and q.max() <= 63, "Escaped cached block")
    masked = map_coordinates((vol == 0).astype(float), q, order=1, prefilter=False)
    check(not masked.any(), "A contributing voxel was masked")
    ref = map_coordinates(vol, q, order=1, output=np.float64, prefilter=False)
    d = float(np.max(np.abs(ref - raw)))
    check(d <= 255e-6, f"CPU sampling differed by {d} intensity units")
    np.testing.assert_array_equal(np.rint(raw).astype(np.uint8), integer)
    return dict(maximum_float_difference=d, samples=int(integer.size),
                rounded_differences=int((np.rint(ref) != integer).sum()),
                uint8_vector_sha256=sha256(integer.tobytes()).hexdigest())


def probe(adapter, row, entry, transferred, cache):
    folder = transferred / entry["output"]
    check(folder.resolve().is_relative_to(transferred.resolve()), "Unexpected manifest path")
    meta = json.loads((folder / "meta.json").read_bytes())
    check(meta["volume_id"] == "20261223111419" and meta["coordinate_level"] == 0, "Expected level-zero C")
    check(meta["scrollphase"]["source_id"] == "20250521151220", "Expected a transfer from A")
    check(not (folder / "mask.tif").exists(), "Use the released grids without mask sidecars")
    scale = meta["scale"]
    np.testing.assert_allclose(scale, [.05 * 8.139 / 8.640] * 2, atol=1e-14, rtol=0)
    xyz = np.dstack([tifffile.imread(folder / f"{k}.tif", maxworkers=1) for k in "xyz"])
    check(xyz.dtype == np.float32 and
          sha256(xyz.astype("<f4", copy=False).tobytes()).hexdigest() == entry["output_xyz_sha256"],
          "Unexpected C coordinate grid")
    y, x = row["row"], row["column"]
    exact, normal, _, _ = adapter.points(xyz, [[[x, y]]])
    vertex_ok = bool(np.isfinite(exact).all() and np.isfinite(normal).all())
    if vertex_ok:
        np.testing.assert_array_equal(exact[0, 0], xyz[y, x])
    ix, u = nearest_pixel(x, xyz.shape[1], scale[0])
    iy, v = nearest_pixel(y, xyz.shape[0], scale[1])
    box = (ix, iy, 1, 1)
    p, n = adapter.raster(xyz, scale, box)
    p2, n2, _, _ = adapter.points(xyz, [[[u, v]]])
    np.testing.assert_array_equal(p, p2)
    np.testing.assert_array_equal(n, n2)
    pixel_ok = bool(np.isfinite(p).all() and np.isfinite(n).all())
    zyx = np.floor(np.array(row["origin"])[::-1] / 64).astype(int)
    filename = "_".join(map(str, zyx)) + ".bin"
    payload = (cache / "dec" / "0" / "blocks" / filename).read_bytes()
    vol = np.frombuffer(vc_delta3d.decompress(payload, 64**3), dtype="u1").reshape((64,) * 3)
    start = 64 * zyx
    opts = dict(origin=start, offsets=OFFSETS)
    if vertex_ok:
        at_vertex = adapter.reslice(exact, normal, vol, **opts)
        vertex_result = compare_samples(at_vertex, exact, normal, vol, start)
    else:
        vertex_result = None
    through_surface = adapter.sample(xyz, scale, box, vol, **opts)
    if pixel_ok:
        prepared = adapter.reslice(p, n, vol, **opts)
        for direct, replay in zip(through_surface, prepared, strict=True):
            np.testing.assert_array_equal(direct, replay)
        pixel_result = compare_samples(through_surface, p, n, vol, start)
    else:
        check(not through_surface[2].any() and np.isnan(through_surface[0]).all(),
              "Unsupported native pixel did not return empty support")
        pixel_result = None
    # A complete cross can support a stored-vertex ray even when the
    # renderer's lower-right diagonal is absent. Preserve the unsupported
    # statuses and keep this additional check separate from the native UV.
    extra = None
    if not vertex_ok:
        cross = np.asarray([xyz[y, x], xyz[y, x + 1], xyz[y, x - 1], xyz[y + 1, x], xyz[y - 1, x]])
        check(np.all(np.isfinite(cross) & (cross >= 0)), "Incomplete stored vertex cross")
        vector = np.cross(cross[1] - cross[2], cross[3] - cross[4])
        check(np.linalg.norm(vector) > 0, "Degenerate stored vertex cross")
        stored = cross[0].reshape(1, 1, 3)
        n_stored = (vector / np.linalg.norm(vector)).reshape(1, 1, 3)
        sampled = adapter.reslice(stored, n_stored, vol, **opts)
        extra = compare_samples(sampled, stored, n_stored, vol, start)
    return dict(site=row["id"], segment=row["segment"], vertex_column_row=[x, y],
                nearest_render_pixel_xy=[ix, iy], sampled_grid_uv=[u, v],
                vertex_C_xyz=xyz[y, x].tolist(), render_pixel_C_xyz=p[0, 0].tolist() if pixel_ok else None,
                native_vertex_supported=vertex_ok, nearest_pixel_supported=pixel_ok,
                distance_to_vertex_C_voxels=float(np.linalg.norm((p - xyz[y, x]).astype(float))) if pixel_ok else None,
                block_zyx=zyx.tolist(), decoded_block_sha256=sha256(vol).hexdigest(),
                vertex=vertex_result, render_pixel=pixel_result, stored_cross_only=extra)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--repo", type=Path, required=True, help="Registration checkout")
    cli.add_argument("--cache", type=Path, required=True, help="Existing registration CT cache")
    cli.add_argument("--kit", type=Path, required=True, help="Companion native kit containing oracle.py")
    cli.add_argument("--library", type=Path, required=True, help="Trusted local build directory")
    cli.add_argument("--out", type=Path, help="Optional result JSON without raw profile samples")
    cli.add_argument("--site", type=int, action="append")
    args = cli.parse_args()
    data = (args.repo / "surface/sites.json").read_bytes()
    check(sha256(data).hexdigest() == PANEL, "Wrong panel")
    rows = json.loads(data)["rows"]
    transferred = args.repo / "transferred"
    entries = {r["segment"]: r for r in json.loads((transferred / "manifest.json").read_bytes())["meshes"]}
    if args.site:
        check(all(0 <= k < len(rows) for k in args.site), "Invalid site ID")
        chosen = [rows[k] for k in args.site]
    else:
        chosen = [next(r for r in rows if r["segment"] == s) for s in entries]
    adapter = native(args.kit, args.library)
    report = dict(villa_revision=VILLA, channel="99 keV C", pitch_um=8.139,
                  native_offsets=OFFSETS.astype(int).tolist(), interpolation="bicubic grid, trilinear CT",
                  comparisons=[probe(adapter, r, entries[r["segment"]], transferred, args.cache) for r in chosen])
    blob = json.dumps(report, allow_nan=False, indent=2) + "\n"
    if args.out:
        args.out.write_text(blob, encoding="utf8", newline="\n")
    print(blob)


if __name__ == "__main__":
    main()
