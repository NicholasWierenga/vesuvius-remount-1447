"""Extract paired PHerc. 1447 CT stacks at native 116 keV voxel centres."""

from __future__ import annotations

import argparse
import hashlib
from itertools import product
import json
from pathlib import Path
import tempfile

import numpy as np
from scipy.ndimage import map_coordinates
import tifffile

from scrollphase.model import ORIGINAL, PARAMETERS, RECON, load_model
from scroll1447.volumes import ROOT, SCANS, STORE, Volume


# Coarse guardrails from the tissue sampling envelope. This box does not imply
# uniform calibration, or even the presence of papyrus, throughout its interior.
SOURCES = {
    ORIGINAL: ("old", "PHerc1447", (1800, 22783)),
    RECON: ("sharp", "PHerc1447-sharp", (1750, 22700)),
}
XY_LIMITS = (256, 7999)
MAX_SIDE = 128


def _window(volume, lo, hi):
    """Load only the clipped, inclusive ZYX window, padding missing data with zero."""
    side = volume.side
    size = hi - lo + 1
    if np.any(size <= 0) or np.any(size > 2 * MAX_SIDE):
        raise ValueError("Unexpected mapped extent. Check the frame and transform.")
    out = np.zeros(tuple(size), dtype=np.uint8)
    first = np.maximum(lo, 0) // side
    last = np.minimum(hi, np.asarray(volume.shape) - 1) // side
    for idx in product(*(range(a, b + 1) for a, b in zip(first, last))):
        block = volume.read_block(idx)
        if block is None:
            continue
        start = np.asarray(idx) * side
        left = np.maximum(start, lo)
        right = np.minimum(np.minimum(start + side, hi + 1), volume.shape)
        dst = tuple(map(slice, left - lo, right - lo))
        src = tuple(map(slice, left - start, right - start))
        out[dst] = block[src]
    return out


def _resample(volume, xyz):
    """Linear interpolation. Every corner with nonzero weight must be measured."""
    zyx = xyz[:, ::-1]
    inside = np.all((zyx >= 0) & (zyx <= np.asarray(volume.shape) - 1), axis=1)
    signal = np.zeros(len(xyz), dtype=np.float32)
    if inside.any():
        points = zyx[inside]
        lo = np.floor(points.min(0)).astype(int)
        hi = np.ceil(points.max(0)).astype(int)
        data = _window(volume, lo, hi)
        local = (points - lo).T
        values = map_coordinates(data, local, order=1, output=np.float32, prefilter=False)
        missing = map_coordinates(
            data == 0, local, order=1, output=np.float64, cval=1, prefilter=False
        )
        values[missing > 0] = 0
        signal[inside] = values
    return signal


def extract(model, source, remount, origin, shape, *, allow_extrapolation=False):
    """Return ZYX arrays and metadata. Origin and shape are native XYZ triples."""
    origin, shape = np.asarray(origin), np.asarray(shape)
    if any(v.shape != (3,) or v.dtype.kind not in "iu" for v in (origin, shape)):
        raise ValueError("Use integer XYZ triples for origin and shape.")
    if np.any(shape < 1) or np.any(shape > MAX_SIDE):
        raise ValueError(f"Each side must be 1 to {MAX_SIDE} voxels.")
    name, _, zlim = SOURCES[model.old_id]
    if tuple(source.shape) != model.old_shape or tuple(remount.shape) != model.new_shape:
        raise ValueError("Volume shape does not match the level-zero model.")
    if (
        getattr(source, "level", 0) != 0
        or getattr(remount, "level", 0) != 0
        or getattr(source, "name", name) != name
        or getattr(remount, "name", "dec") != "dec"
    ):
        raise ValueError("Wrong frame or pyramid level for this model.")
    extent = np.asarray(source.shape[::-1])
    if np.any(origin >= extent) or np.any(origin <= -shape.astype(int)):
        raise ValueError("Crop does not overlap the source volume.")
    start, size = origin.astype(int), shape.astype(int)
    end = start + size - 1
    bounds = np.array([XY_LIMITS, XY_LIMITS, zlim])
    within = np.all((start >= bounds[:, 0]) & (end <= bounds[:, 1]))
    if not within and not allow_extrapolation:
        raise ValueError(
            "Outside the empirical envelope. Check coordinates or use --allow-extrapolation."
        )

    native = _window(source, start[::-1], end[::-1])
    coords = np.full((native.size, 3), np.nan)
    envelope = np.zeros(native.size, dtype=bool)
    # Bound temporary work arrays even for a 128^3 crop and the angular model.
    for first in range(0, native.size, 32768):
        indices = np.arange(first, min(first + 32768, native.size))
        points = np.column_stack(np.unravel_index(indices, native.shape)[::-1]) + start
        inside = np.all((points >= 0) & (points < extent), axis=1)
        if inside.any():
            coords[indices[inside]] = model.old_to_new(points[inside])
        envelope[indices] = np.all((points >= bounds[:, 0]) & (points <= bounds[:, 1]), axis=1)
    aligned = _resample(remount, coords).reshape(native.shape)
    xyz = coords.reshape(native.shape + (3,))
    envelope = envelope.reshape(native.shape)
    measured = (native > 0) & (aligned > 0)
    accepted = measured & envelope
    center = tuple(size[::-1] // 2)
    if not accepted[center] and not allow_extrapolation:
        raise ValueError("Centre lacks paired support. Choose tissue or use --allow-extrapolation.")
    if not measured.any():
        raise ValueError("No jointly measured samples in this crop.")

    results = {
        "source": native,
        "remount": aligned,
        "source_valid": (native > 0).astype("u1"),
        "remount_valid": (aligned > 0).astype("u1"),
        "paired_valid": accepted.astype("u1"),
    }
    for i, axis in enumerate("xyz"):
        results["remount_" + axis] = xyz[..., i]
    info = {
        "scroll": model.scroll,
        "level": 0,
        "axes": "ZYX",
        "origin_xyz": start.tolist(),
        "shape_xyz": size.tolist(),
        "voxel_size_um": model.old_um,
        "remount_native_voxel_size_um": model.new_um,
        "source_id": model.old_id,
        "remount_id": model.new_id,
        "source_url": STORE + ROOT + SCANS[name] + "/0/",
        "remount_url": STORE + ROOT + SCANS["dec"] + "/0/",
        "source_keV": 116,
        "remount_keV": 99,
        "indexing": "Zero-based voxel centres. source[z,y,x] is origin_xyz + (x,y,z).",
        "remount_xyz": "Three float64 TIFFs in native remount voxels. NaN outside source.",
        "sampling": "Source unchanged. Remount trilinear, all contributing voxels nonzero.",
        "masks": "1 valid, 0 missing. paired_valid also excludes extrapolated positions.",
        "support_note": "Approximate calibration envelope. Data support does not guarantee sheet identity.",
        "support_box_xyz_inclusive": bounds.tolist(),
        "allow_extrapolation": allow_extrapolation,
        "center_xyz": (start + size // 2).tolist(),
        "center_accepted": bool(accepted[center]),
        "jointly_measured": int(measured.sum()),
        "paired_valid": int(accepted.sum()),
    }
    return results, info


def write_crop(destination, arrays, info):
    """Publish finished stacks together, without replacing an existing directory."""
    destination = Path(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    if destination.exists():
        raise FileExistsError(f"Destination already exists: {destination}")
    pitch = info["voxel_size_um"]
    with tempfile.TemporaryDirectory(dir=destination.parent) as temp:
        staging = Path(temp) / "crop"
        staging.mkdir()
        for name, array in arrays.items():
            tifffile.imwrite(
                staging / (name + ".tif"),
                array,
                photometric="minisblack",
                resolution=(10000 / pitch,) * 2,
                resolutionunit="CENTIMETER",
                metadata={
                    "axes": "ZYX",
                    "spacing": pitch,
                    "unit": "um",
                    "origin_xyz": info["origin_xyz"],
                },
            )
        (staging / "metadata.json").write_text(
            json.dumps(info, allow_nan=False, indent=2) + "\n", encoding="utf-8"
        )
        staging.rename(destination)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path, help="New directory for TIFF stacks and metadata")
    parser.add_argument("--source-id", required=True, choices=tuple(SOURCES))
    parser.add_argument("--origin", required=True, nargs=3, type=int, metavar=("X", "Y", "Z"))
    parser.add_argument("--shape", required=True, nargs=3, type=int, metavar=("NX", "NY", "NZ"))
    parser.add_argument("--cache", type=Path, default=Path("data"))
    parser.add_argument(
        "--allow-extrapolation",
        action="store_true",
        help="Inspect beyond calibration or around a rejected centre. Keep masks.",
    )
    args = parser.parse_args(argv)
    name, key, _ = SOURCES[args.source_id]
    try:
        if args.destination.exists():
            raise FileExistsError(f"Destination already exists: {args.destination}")
        if args.cache.resolve().is_relative_to(args.destination.resolve()):
            raise ValueError("Use a cache outside the new output directory.")
        if not all(1 <= side <= MAX_SIDE for side in args.shape):
            raise ValueError(f"Each side must be 1 to {MAX_SIDE} voxels.")
        model = load_model(key)
        arrays, info = extract(
            model,
            Volume(name, 0, args.cache),
            Volume("dec", 0, args.cache),
            args.origin,
            args.shape,
            allow_extrapolation=args.allow_extrapolation,
        )
        info["parameters_sha256"] = hashlib.sha256(PARAMETERS.read_bytes()).hexdigest()
        write_crop(args.destination, arrays, info)
    except (OSError, ValueError, RuntimeError) as error:
        parser.error(str(error))
    print(json.dumps(info, allow_nan=False))


if __name__ == "__main__":
    main()
