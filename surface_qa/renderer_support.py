"""Check bicubic geometry support at all panel vertices and nearest C raster pixels."""
from __future__ import annotations

from probe import PANEL, VILLA, check, native, nearest_pixel
import argparse
import csv
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import tifffile


def test(repo, adapter, scores):
    panel = (repo / "surface/sites.json").read_bytes()
    check(sha256(panel).hexdigest() == PANEL, "Unexpected mesh panel")
    rows = json.loads(panel)["rows"]
    with (scores / "profiles.csv").open(encoding="utf8", newline="") as f:
        scored = {int(r["id"]): r for r in csv.DictReader(f)}
    transferred = repo / "transferred"
    entries = json.loads((transferred / "manifest.json").read_bytes())["meshes"]
    table = []
    for entry in entries:
        folder = transferred / entry["output"]
        check(folder.resolve().is_relative_to(transferred.resolve()), "Unexpected mesh path")
        scale = json.loads((folder / "meta.json").read_bytes())["scale"]
        xyz = np.dstack([tifffile.imread(folder / f"{k}.tif", maxworkers=1) for k in "xyz"])
        check(sha256(xyz.astype("<f4", copy=False).tobytes()).hexdigest() == entry["output_xyz_sha256"],
              "Wrong XYZ encoding")
        valid = (np.isfinite(xyz) & (xyz >= 0)).all(axis=-1)
        complete = valid[:-1, :-1] & valid[1:, :-1] & valid[:-1, 1:] & valid[1:, 1:]
        group = [r for r in rows if r["segment"] == entry["segment"]]
        q = np.array([[r["column"], r["row"]] for r in group])
        pixels = [[nearest_pixel(x, xyz.shape[1], scale[0]), nearest_pixel(y, xyz.shape[0], scale[1])]
                  for x, y in q]
        uv = np.array([[u[1], v[1]] for u, v in pixels])
        exact, exact_n, _, _ = adapter.points(xyz, q)
        raster, raster_n, _, _ = adapter.points(xyz, uv)
        for i, row in enumerate(group):
            x, y = q[i]
            px, py = pixels[i][0][0], pixels[i][1][0]
            # Verify the actual native raster path, including its center offset.
            p, n = adapter.raster(xyz, scale, (px, py, 1, 1))
            np.testing.assert_array_equal(p[0, 0], raster[i])
            np.testing.assert_array_equal(n[0, 0], raster_n[i])
            uv_ok = bool(np.isfinite(exact[i]).all() and np.isfinite(exact_n[i]).all())
            pixel_ok = bool(np.isfinite(p).all() and np.isfinite(n).all())
            u, v = np.floor(uv[i]).astype(int)
            check(uv_ok == complete[y, x] and pixel_ok == complete[v, u],
                  f"Native geometry disagrees with cell validity at {row['id']}")
            if uv_ok:
                np.testing.assert_array_equal(exact[i], xyz[y, x])
            stats = dict(id=row["id"], status=scored[row["id"]]["status"], native_uv=uv_ok,
                         native_pixel=pixel_ok, pixel_xy=[px, py])
            if stats["status"] == "ok":
                observed = scored[row["id"]]
                applied = float((xyz[y, x].astype(float) - row["origin"]) @ row["direction"])
                stats["stored_shift"] = applied
                stats["rounding_shift"] = abs(applied - float(observed["scrollphase_shift"]))
                stats["stored_discrepancy"] = abs(applied - float(observed["reference"]))
                stats["half_changed"] = ((stats["stored_discrepancy"] > .5) !=
                                          (float(observed["scrollphase_error"]) > .5))
                stats["win_changed"] = ((stats["stored_discrepancy"] < float(observed["average_error"])) !=
                                         (float(observed["scrollphase_error"]) < float(observed["average_error"])))
            if pixel_ok:
                diff = p[0, 0].astype(float) - xyz[y, x]
                stats["distance"] = float(np.linalg.norm(diff))
                stats["normal_component"] = abs(float(diff @ row["direction"]))
            table.append(stats)
    table.sort(key=lambda r: r["id"])
    check([r["id"] for r in table] == list(range(len(rows))), "Incomplete native audit")
    out = {"villa_revision": VILLA, "tested": len(table)}
    for key in ("native_uv", "native_pixel"):
        unsupported = [r["id"] for r in table if not r[key]]
        accepted = [r["id"] for r in table if not r[key] and r["status"] == "ok"]
        out[key] = dict(unsupported_ids=unsupported, unsupported_among_accepted=accepted)
    for key in ("distance", "normal_component", "rounding_shift", "stored_discrepancy"):
        values = [r[key] for r in table if key in r]
        out[key + "_C_voxels"] = dict(n=len(values), median=float(np.median(values)),
                                      p90=float(np.quantile(values, .9)), maximum=max(values))
    out["storage_changed_half_voxel_classification"] = [r["id"] for r in table if r.get("half_changed")]
    out["storage_changed_win"] = [r["id"] for r in table if r.get("win_changed")]
    out["examples"] = [r for r in table if r["id"] in (68, 411)]
    return out


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    for name in ("repo", "kit", "library", "scores", "out"):
        ap.add_argument("--" + name, type=Path, required=True)
    a = ap.parse_args()
    result = test(a.repo, native(a.kit, a.library), a.scores)
    blob = json.dumps(result, indent=2, allow_nan=False) + "\n"
    a.out.write_text(blob, encoding="utf8", newline="\n")
    print(blob)
