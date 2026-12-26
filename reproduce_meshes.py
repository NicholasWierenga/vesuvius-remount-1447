"""Recreate and check the six PHerc. 1447 transfers. No scan data are required.

With scrollphase installed or on PYTHONPATH, use an existing S3 path mirror:

  python reproduce_meshes.py --sources local_mirror --out run

Use --urls to print the 24 exact input URLs. To fetch just those files into
an empty directory and verify their digests, also pass --fetch. Optional
--vc-reader checks the official Python extension if installed.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from urllib.request import urlopen

import numpy as np
import scipy
import tifffile

from scrollphase.model import PARAMETERS, load_model

SOURCE = "20250521151220"
TARGET = "20261223111419"
SHARP = "20261223155235"
BUCKET = "https://vesuvius-challenge-open-data.s3.us-east-1.amazonaws.com/"
PARAM_SHA256 = "a365cd8d197cea88b0f6e28e57b6d4ee916dcb63b812972df32a11f5f98513e1"
FILES = ("meta.json", "x.tif", "y.tif", "z.tif")
# SHA-256 of the original files concatenated in FILES order, without separators.
INPUTS = {
    "20250702235910-auto_grown_20250702235910292": "8fd2a0eed19680d3fe70ef9025ed79dfae4cffd0f5e625106e94ba6394d6d75f",
    "20250703025628-auto_grown_20250703025628283": "f62df510c15b22879d0f7fde7e23c03bf431523a546eb7556a7ab5817336c0e7",
    "20250703034159-auto_grown_20250703034159599": "352520de344c359f62314f0f412409860fd6a6b724ed3ff266b8e0260b647179",
    "20260928183143-w058": "5033b657874b0091e24c8927f8b7b0b227ae3b50440295b7c0b7ddb3b33189fd",
    "20260928183144-w060": "c67b0e4d73667e3a4ce4d7bf0da7b3f3f531d66aacaa0adfbf44ced30578ae69",
    "20260928183145-w062": "0c93e95efcccfc6a198b18bb16aeea996ff9c7f694df4b113adca721a2992394",
}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def source_key(segment):
    return f"PHerc1447/segments/{segment}/mesh/{segment[:14]}-on-{SOURCE}-8.64um.tifxyz"


def target_key(segment):
    return f"meshes/{segment[:14]}-on-{TARGET}-8.139um.tifxyz"


def fetch_files(root):
    root.mkdir(exist_ok=False, parents=True)
    for seg, expected in INPUTS.items():
        directory = root / source_key(seg)
        payloads = []
        for name in FILES:
            with urlopen(BUCKET + source_key(seg) + "/" + name, timeout=60) as response:
                payloads.append(response.read(2_000_001))
        require(
            hashlib.sha256(b"".join(payloads)).hexdigest() == expected, f"Source changed: {seg}"
        )
        directory.mkdir(parents=True)
        for name, payload in zip(FILES, payloads):
            (directory / name).write_bytes(payload)


def read_mesh(path, vc=False):
    meta = json.loads((path / "meta.json").read_text(encoding="utf-8"))
    xyz = np.stack([tifffile.imread(path / name) for name in FILES[1:]], axis=-1)
    require(xyz.ndim == 3 and xyz.dtype == np.float32, f"Invalid XYZ encoding in {path}")
    valid = (np.isfinite(xyz) & (xyz >= 0)).all(axis=-1)
    require(np.all(xyz[~valid] == -1), f"Noncanonical missing values in {path}")
    require(np.array_equal(meta["bbox"], bounds(xyz[valid])), f"Incorrect bounding box in {path}")
    if vc:
        from vc_reader import tifxyz

        surface = tifxyz.read(str(path))
        parsed = tifxyz.read_metadata(str(path))
        require(np.array_equal(surface.xyz, xyz), f"vc_reader vertex mismatch in {path}")
        require(np.array_equal(surface.valid, valid), f"vc_reader validity mismatch in {path}")
        require(np.array_equal(parsed.scale, meta["scale"][::-1]), "vc_reader scale mismatch")
        require(np.array_equal(parsed.bbox, np.ravel(meta["bbox"])), "vc_reader bbox mismatch")
    return xyz, valid, meta


def bounds(points):
    return [points.min(0).tolist(), points.max(0).tolist()]


def in_frame(points, shape):
    return (
        np.isfinite(points).all(1)
        & (points >= 0).all(1)
        & (points <= np.asarray(shape)[::-1] - 1).all(1)
    )


def jacobian(model, points, step=0.5):
    """Columns are derivatives with respect to source X, Y, Z in voxel coordinates."""
    j = np.empty((len(points), 3, 3))
    for k, offset in enumerate(np.eye(3) * step):
        j[:, :, k] = (model.old_to_new(points + offset) - model.old_to_new(points - offset)) / (
            2 * step
        )
    return j


def norm(x):
    return np.linalg.norm(x, axis=-1)


def angle(a, b):
    require((norm(a) > 0).all() and (norm(b) > 0).all(), "Degenerate normal")
    return np.rad2deg(np.arctan2(norm(np.cross(a, b)), (a * b).sum(axis=1)))


def cell_corners(xyz, v):
    return (xyz[:-1, :-1][v], xyz[:-1, 1:][v], xyz[1:, :-1][v], xyz[1:, 1:][v])


def cell_geometry(xyz, v):
    p, u, w, q = cell_corners(xyz.astype(float), v)
    a = np.cross(u - p, q - p)
    b = np.cross(q - p, w - p)
    # These are normals to the bilinear cell at its center, scaled by area.
    return 0.5 * (a + b), (a * b).sum(axis=1) <= 0


def stats(x):
    return dict(zip(("min", "median", "p99", "max"), np.quantile(x, [0, 0.5, 0.99, 1]).tolist()))


def measure(src, dst, info, *, vc=False):
    model = load_model("PHerc1447")
    sharp = load_model("PHerc1447-sharp")
    a, valid, old = read_mesh(src, vc)
    c, mask, new = read_mesh(dst, vc)
    require(np.array_equal(valid, mask), "Missing vertices or grid shape changed")
    require(new["volume_id"] == TARGET and new["coordinate_level"] == 0, "Wrong target frame")
    require(
        new["scrollphase"] == info and info["raster"] == "native", "Missing transfer provenance"
    )
    require(
        np.allclose(new["scale"], np.multiply(old["scale"], 8.139 / 8.640), rtol=1e-12, atol=0),
        "Wrong target UV scale",
    )
    p, q = a[valid].astype(float), c[valid].astype(float)
    b = model.recon.forward(p)
    expected = sharp.old_to_new(b)
    require(np.array_equal(q, expected.astype("f4")), "Stored coordinates differ from composed map")
    for label, xyz, shape in (
        ("source", p, model.old_shape),
        ("intermediate", b, sharp.old_shape),
        ("target", q, model.new_shape),
    ):
        require(in_frame(xyz, shape).all(), f"Vertices outside {label} frame")
    require(
        info["valid"] == len(p) and info["holes"] == int((~valid).sum()), "Vertex count mismatch"
    )
    j = jacobian(model, p)
    j_physical = j * (8.139 / 8.640)
    det = np.linalg.det(j_physical)
    require(np.isfinite(j).all() and (det > 0).all(), "Nonpositive or nonfinite vertex Jacobian")
    sv = np.linalg.svd(j_physical, compute_uv=False)
    complete = valid[:-1, :-1] & valid[1:, :-1] & valid[:-1, 1:] & valid[1:, 1:]
    normal_a, suspect_a = cell_geometry(a, complete)
    normal_c, suspect_c = cell_geometry(c, complete)
    jj = np.empty((*valid.shape, 3, 3))
    jj[valid] = j
    jmid = sum(cell_corners(jj, complete)) / 4.0
    transported = np.linalg.solve(jmid.transpose(0, 2, 1), normal_a[:, :, None])[:, :, 0]
    error_angle = angle(transported, normal_c)
    written = norm(q - expected)
    numeric = norm(model.new_to_old(expected) - p)
    roundtrip = norm(model.new_to_old(q) - p)
    require(written.max() < 0.002 and roundtrip.max() < 0.01, "Unexpected write or inversion error")
    metrics = {
        "complete_cells": int(complete.sum()),
        "outside_source_intermediate_target": [0, 0, 0],
        "source_bbox_xyz": bounds(p),
        "target_bbox_xyz": bounds(q),
        "stored_minus_float64_target_voxels": stats(written),
        "float64_roundtrip_source_voxels": stats(numeric),
        "stored_roundtrip_source_voxels": stats(roundtrip),
        "physical_jacobian_determinant": stats(det),
        "physical_singular_range": [float(sv.min()), float(sv.max())],
        "transported_normal_error_degrees": stats(error_angle),
        "transported_normal_reversals": int((error_angle >= 90).sum()),
        "opposing_triangle_pairs_source": int(suspect_a.sum()),
        "opposing_triangle_pairs_target": int(suspect_c.sum()),
        "new_opposing_triangle_pairs": int((~suspect_a & suspect_c).sum()),
        "native_raster_yx": np.floor(
            np.divide(valid.shape, np.float32(new["scale"][::-1]).astype(float)) + 0.5
        )
        .astype(int)
        .tolist(),
    }
    if vc:
        from vc_reader import tifxyz

        require(
            metrics["native_raster_yx"]
            == [tifxyz.full_extent(n, s) for n, s in zip(valid.shape, new["scale"][::-1])],
            "Raster mismatch",
        )
    return metrics


def run(sources, out, vc):
    require(
        hashlib.sha256(PARAMETERS.read_bytes()).hexdigest() == PARAM_SHA256,
        "Model revision differs",
    )
    require(
        load_model().old_id == SOURCE
        and load_model().new_id == TARGET
        and load_model("PHerc1447-sharp").old_id == SHARP,
        "Wrong model frames",
    )
    for seg, expected in INPUTS.items():
        directory = sources / source_key(seg)
        digest = hashlib.sha256(
            b"".join((directory / name).read_bytes() for name in FILES)
        ).hexdigest()
        require(digest == expected, f"Input differs: {seg}")
    out.mkdir(parents=True, exist_ok=False)
    rows = []
    checksums = []
    for seg, expected in INPUTS.items():
        src, dst = sources / source_key(seg), out / target_key(seg)
        invoke = [
            sys.executable,
            "-B",
            "-m",
            "scrollphase.transfer",
            "mesh",
            "PHerc1447",
            str(src),
            str(dst),
            "--source-id",
            SOURCE,
        ]
        report = json.loads(subprocess.check_output(invoke, text=True))
        checks = measure(src, dst, report, vc=vc)
        rows.append(
            {
                "segment": seg,
                "source_url": BUCKET + source_key(seg) + "/",
                "source_bundle_sha256": expected,
                "output": target_key(seg),
                "valid_vertices": report["valid"],
                "holes": report["holes"],
                "output_xyz_sha256": report["target_xyz_sha256"],
                **checks,
            }
        )
        for file in FILES:
            digest = hashlib.sha256((dst / file).read_bytes()).hexdigest()
            checksums.append(f"{digest}  {target_key(seg)}/{file}\n")
        print(seg, report["valid"], "valid vertices", flush=True)
    manifest = {
        "scroll": "PHerc1447",
        "source_intermediate_target": [SOURCE, SHARP, TARGET],
        "voxel_size_um": [8.64, 8.64, 8.139],
        "parameter_file_sha256": PARAM_SHA256,
        "source_bundle_order": list(FILES),
        "access_date": "2026-12-25",
        "change": "Transferred level-0 XYZ through the two fitted fields. Preserved grid indices and holes. Adjusted UV scale to target native pitch.",
        "limits": "Geometry checks only. Sheet membership, CT alignment accuracy and ink readability are not evaluated here.",
        "data_credit": "Giorgio Angelotti et al., Vesuvius Challenge, CT Scans of Herculaneum Papyri (2026)",
        "data_citation": "https://scrollprize.org/data#how-to-cite",
        "data_license": "https://creativecommons.org/licenses/by-nc/4.0/",
        "vc_reader_python_reopened": vc,
        "versions": {
            "numpy": np.__version__,
            "scipy": scipy.__version__,
            "tifffile": tifffile.__version__,
        },
        "meshes": rows,
    }
    (out / "manifest.json").write_text(
        json.dumps(manifest, indent=2, allow_nan=False) + "\n", encoding="utf-8", newline="\n"
    )
    (out / "SHA256SUMS").write_text("".join(checksums), encoding="utf-8", newline="\n")


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--sources", type=Path, help="Local mirror root containing PHerc1447/segments"
    )
    parser.add_argument("--out", type=Path, help="New output directory")
    parser.add_argument("--urls", action="store_true", help="List exact input URLs and exit")
    parser.add_argument(
        "--fetch", action="store_true", help="Download the six mesh inputs into a new mirror"
    )
    parser.add_argument(
        "--vc-reader", action="store_true", help="Also check the official Python reader"
    )
    args = parser.parse_args()
    if args.urls:
        for seg in INPUTS:
            for name in FILES:
                print(BUCKET + source_key(seg) + "/" + name)
        return
    if args.sources is None or args.out is None:
        parser.error("--sources and --out are required unless using --urls")
    if args.fetch:
        fetch_files(args.sources)
    run(args.sources, args.out, args.vc_reader)


if __name__ == "__main__":
    main()
