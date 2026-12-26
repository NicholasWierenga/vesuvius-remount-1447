"""Transfer native XYZ vertices while preserving the row/column grid of a tifxyz.

On disk scale is [x, y] in samples per full-resolution pixel. The in-memory
vc_reader Metadata reverses this pair. See villa/vc_reader/src/cpp/tifxyz/tifxyz.cpp.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
import re
import tempfile
import uuid

import numpy as np
import tifffile

from .model import Transfer


# PHerc1447 originally distributed these 11 May surfaces in the wrong frame.
# The November debug surface is broken (ScrollPrize/villa#1964). Check both
# the segment ID and normalized little-endian XYZ data to catch renamed copies.
# Hash prefixes are the first 96 bits of SHA-256 after normalizing all holes.
_UNSAFE_1447 = {
    "20250502180708": "e9e1c70389ac08476fa3f1d3",
    "20250502180748": "92805a95252a39e4e463e63e",
    "20250502182142": "d976d247ce6eb8c5244ab96e",
    "20250502182456": "e515f5e7e84262cb5420633a",
    "20250502183138": "9639c63cb3a2267a669d0955",
    "20250502183421": "440955da2aafb8aed65383ad",
    "20250502184201": "d5a2586a7790e5415a7cb427",
    "20250502184658": "db460a5771a481b8832cafdc",
    "20250502184845": "26ce18106cb518d74a24fe60",
    "20250502185519": "82c21faad409b07f96c6f113",
    "20250502205333": "53c3e755f05f7cf784c6fbcf",
    "20251105093211": "5d8e64b91ef507389b12f3db",
}
_ON = re.compile(r"-on-(\d{14})-([0-9]+(?:\.[0-9]+)?)(?:u|µ|μ)m(?:-t\d+)?\.tifxyz$", re.I)


def _check_points(points, shape, label):
    if points.ndim != 2 or points.shape[1] != 3 or not len(points):
        raise ValueError(f"{label} must be a nonempty N×3 array of XYZ coordinates")
    limit = np.asarray(shape, dtype=np.float64)[::-1] - 1
    if limit.shape != (3,) or not np.isfinite(limit).all() or (limit < 0).any():
        raise ValueError(f"Invalid {label} ZYX volume shape")
    valid = (np.isfinite(points) & (points >= 0) & (points <= limit)).all(axis=1)
    if not valid.all():
        i = int(np.flatnonzero(~valid)[0])
        raise ValueError(
            f"{label}: {len(points) - valid.sum()} nonfinite or out-of-bounds points, "
            f"first at index {i} XYZ={points[i].tolist()}, maximum XYZ={limit.tolist()}"
        )


def _check_inverse_face(model, source, mapped, start):
    """Resolve near-face inverse uncertainty with a constrained forward check."""
    limit = np.asarray(model.old_shape[::-1], dtype=np.float64) - 1
    # Signed distance to the nearest face. Use the field's 1e-4 inverse
    # tolerance on BOTH sides. The source coordinates have already passed
    # strict bounds. This tolerance never authorizes a projected result.
    distance = np.minimum(mapped, limit - mapped).min(axis=1)
    rows = np.flatnonzero(np.abs(distance) <= 1e-4)
    if not len(rows):
        return
    target = source[rows]
    trial = np.clip(mapped[rows], 0, limit)
    for _ in range(10):
        step = (target - model.old_to_new(trial)) @ model.remount.inv
        if model.recon is not None:
            step = step @ model.recon.inv
        trial = np.clip(trial + step, 0, limit)
    # If both estimates are strictly inside the array, preserve the original
    # result. A projected or previously exterior point needs a fresh witness.
    check = (distance[rows] <= 0) | ((trial == 0) | (trial == limit)).any(axis=1)
    if not check.any():
        return
    rows, trial = rows[check], trial[check]
    residual = np.linalg.norm(model.old_to_new(trial) - source[rows], axis=1)
    bad = np.flatnonzero(~np.isfinite(residual) | (residual > 1e-8))
    if len(bad):
        raise ValueError(
            f"target: unverified inverse at array boundary, first at index "
            f"{start + rows[bad[0]]}. Forward residual exceeds 1e-8 C voxel."
        )
    mapped[rows] = trial


def transfer_points(model, xyz, *, source_id):
    """Map L0 XYZ point rows in either direction. Reject the batch on any error."""
    if source_id == model.old_id and source_id != model.new_id:
        transform, src, dst = model.old_to_new, model.old_shape, model.new_shape
    elif source_id == model.new_id and source_id != model.old_id:
        transform, src, dst = model.new_to_old, model.new_shape, model.old_shape
    else:
        raise ValueError(f"Expected source ID {model.old_id} or {model.new_id}")
    coords = np.asarray(xyz, dtype=np.float64)
    _check_points(coords, src, "source")
    result = np.empty_like(coords)
    # Limit intermediate deformation and landmark arrays on large surfaces.
    for start in range(0, len(coords), 8192):
        block = coords[start : start + 8192]
        mapped = np.asarray(transform(block.copy(), corrected=True), dtype=np.float64)
        if mapped.shape != block.shape:
            raise ValueError("Transform changed the number or shape of XYZ points")
        if source_id == model.new_id and type(model) is Transfer:
            _check_inverse_face(model, block, mapped, start)
        result[start : start + len(block)] = mapped
    _check_points(result, dst, "target")
    return result


def _unique(pairs):
    result = {}
    for k, v in pairs:
        if k in result:
            raise ValueError(f"Duplicate metadata key {k!r}")
        result[k] = v
    return result


def _positive_number(n):
    return type(n) in (int, float) and math.isfinite(n) and n > 0


def _frame_name(path, expected_id, pitch):
    """A canonical name is binding. An explicitly named directory may omit it."""
    if "-on-" not in path.name.lower():
        return False
    match = _ON.search(path.name)
    if match is None or path.name.lower().count("-on-") != 1:
        raise ValueError(f"Malformed or ambiguous frame in {path.name}")
    if match[1] != expected_id:
        raise ValueError(f"{path.name} names volume {match[1]}, expected {expected_id}")
    if pitch is not None and not math.isclose(float(match[2]), pitch, abs_tol=1e-6):
        raise ValueError(f"Incorrect voxel pitch in {path.name}, expected {pitch:g} µm")
    return True


def _metadata(path, model, source_id):
    meta = json.loads((path / "meta.json").read_text("utf-8"), object_pairs_hook=_unique)
    if (
        not isinstance(meta, dict)
        or meta.get("format") != "tifxyz"
        or meta.get("type", "seg") != "seg"
    ):
        raise ValueError("Expected a tifxyz segment meta.json")
    scale = meta.get("scale")
    if not isinstance(scale, list) or len(scale) != 2 or not all(map(_positive_number, scale)):
        raise ValueError("meta.json scale must be positive finite [x, y]")
    # Nader's labeled PHerc. 1447 flattenings are native in 3D, but have
    # a denser UV grid than the similarly named public catalog meshes.
    if "coordinate_frame" in meta or "area_vx2" in meta:
        expected = (
            "XYZ in native (L0) voxels of the PHerc1447 8.64 um volume; "
            "scale = tifxyz grid density relative to the rendered layers"
        )
        native = "PHerc1447/volumes/20250521151220-8.640um-1.2m-116keV-masked.zarr"
        if not (
            model.scroll == "PHerc1447"
            and model.old_id == "20250521151220"
            and meta.get("uuid") in ("PHerc1447_w058", "PHerc1447_w060")
            and meta.get("coordinate_frame") == expected
            and meta.get("volume") == native
            and meta.get("voxel_size_um") == 8.64
            and meta["scale"] == [0.25, 0.25]
            and _positive_number(meta.get("area_vx2"))
        ):
            raise ValueError("Unsupported coordinate frame in extended mesh metadata")
        meta.pop("coordinate_frame")
        meta.pop("area_vx2")
        meta["volume"] = model.old_id
    # Do not silently reinterpret a lower-resolution grid or an unknown transform.
    frame_keys = {"volume_id", "volume_uuid", "volume", "volumeId", "volumeUUID"}
    allowed = {
        "format",
        "type",
        "scale",
        "uuid",
        "bbox",
        "area",
        "area_cm2",
        "name",
        "description",
        "scroll",
        "voxel_size_um",
        "level",
        "coordinate_level",
        "volume_level",
        "scrollphase",
        "mask",
    } | frame_keys
    if extra := set(meta) - allowed:
        raise ValueError(
            f"Unsupported metadata fields, review frame before transfer: {sorted(extra)}"
        )
    if "scroll" in meta and meta["scroll"] != model.scroll:
        raise ValueError(f"Expected scroll {model.scroll}")
    if "uuid" in meta and not isinstance(meta["uuid"], str):
        raise ValueError("Invalid mesh UUID")
    if "mask" in meta and (meta["mask"] != "mask.tif" or not (path / "mask.tif").is_file()):
        raise ValueError("Missing or unsupported declared mask")
    if any(
        type(meta[k]) is not int or meta[k] != 0
        for k in ("level", "coordinate_level", "volume_level")
        if k in meta
    ):
        raise ValueError("Only level-0 native XYZ coordinates are supported")
    pitch = getattr(model, "old_um", None)
    if "voxel_size_um" in meta and (
        pitch is None
        or not _positive_number(meta["voxel_size_um"])
        or not math.isclose(meta["voxel_size_um"], pitch, abs_tol=1e-6)
    ):
        raise ValueError("Metadata voxel pitch differs from the source volume")
    named = _frame_name(path, model.old_id, pitch)
    ids = [meta[k] for k in frame_keys if k in meta]
    if source_id is not None:
        ids.append(source_id)
    if any(key != model.old_id for key in ids):
        raise ValueError(f"Source ID mismatch, meshes require volume {model.old_id}")
    if not named and not ids:
        raise ValueError("No source frame specified. Supply --source-id for a known level-0 mesh.")
    if "scrollphase" in meta:
        prior = meta["scrollphase"]
        if not isinstance(prior, dict) or prior.get("target_id") != model.old_id:
            raise ValueError("Inconsistent previous transfer metadata")
    return meta


def _plane(path, *, mask=False):
    if not path.is_file():
        raise ValueError(f"Missing mesh file {path.name}")
    with tifffile.TiffFile(path) as tif:
        page = tif.pages[0]
        if (
            len(tif.pages) != 1
            or page.subifds
            or len(page.shape) != 2
            or page.samplesperpixel != 1
            or page.tags.valueof("Orientation", 1) != 1
        ):
            raise ValueError(f"{path.name} must have one top-left scalar YX image")
        dtype = page.dtype
        if mask and dtype.kind not in "bui":
            raise ValueError("Mask must contain integer or boolean pixels")
        if not mask and dtype != np.dtype("float32"):
            raise ValueError(f"{path.name} coordinates must be float32")
        return page.asarray()


def _load_grid(path, meta, model):
    files = {"meta.json", "x.tif", "y.tif", "z.tif", "mask.tif"}
    others = sorted(
        p.name for p in path.iterdir() if p.name not in files and not p.name.startswith(".")
    )
    if others:
        raise ValueError(f"Unrecognized mesh sidecars, review masks and auxiliary data: {others}")
    xyz = np.stack([_plane(path / f"{a}.tif") for a in "xyz"], axis=-1)
    valid = (np.isfinite(xyz) & (xyz >= 0)).all(axis=-1)
    xyz[~valid] = -1
    digest = hashlib.sha256(xyz.astype("<f4", copy=False).tobytes()).hexdigest()
    label = " ".join(
        (
            path.name,
            path.parent.name,
            path.parent.parent.name,
            meta.get("uuid", ""),
            str(meta.get("name", "")),
        )
    )
    if (
        "dbg_gen" in label.lower()
        or digest[:24] in _UNSAFE_1447.values()
        or (model.scroll == "PHerc1447" and any(segment in label for segment in _UNSAFE_1447))
    ):
        raise ValueError(
            "Quarantined mesh: PHerc1447 wrong-frame May segment or broken debug surface"
        )
    invalid = int(valid.size - valid.sum())
    mask_file = path / "mask.tif"
    has_mask = os.path.lexists(mask_file)
    if has_mask:
        mask = _plane(mask_file, mask=True)
        h, w = valid.shape
        mh, mw = mask.shape
        if mh < h or mw < w or mh % h or mw % w:
            raise ValueError("Mask dimensions must be integer multiples of the coordinate grid")
        # vc_reader rejects a vertex if any pixel in its corresponding block is zero.
        valid &= mask.reshape(h, mh // h, w, mw // w).all(axis=(1, 3))
    if not valid.any():
        raise ValueError("No valid source vertices")
    if "bbox" in meta:
        box = np.asarray(meta["bbox"])
        if box.shape != (2, 3) or box.dtype.kind not in "iuf" or not np.isfinite(box).all():
            raise ValueError("Malformed XYZ bounding box")
        # Some valid boxes include masked vertices. Require containment only.
        vertices = xyz[valid]
        if (vertices.min(0) < box[0] - 0.01).any() or (vertices.max(0) > box[1] + 0.01).any():
            raise ValueError("Source bounding box conflicts with grid coordinates")
    return xyz, valid, invalid, has_mask, digest


def transfer_mesh(model, source, destination, *, source_id=None, common_raster=False):
    """Transfer one source tifxyz into a new directory. Return JSON-safe provenance.

    Native raster scales the stored UV sampling by target/source voxel pitch.
    common_raster=True instead retains the source full-resolution raster for labels.
    Neither option resamples the grid or changes the model's native XYZ output.
    """
    src, dst = Path(source), Path(destination)
    if os.path.lexists(dst):
        raise FileExistsError(f"Destination already exists: {dst}")
    if src.resolve() in dst.resolve().parents:
        raise ValueError("Destination must be outside the source mesh")
    _frame_name(dst, model.new_id, getattr(model, "new_um", None))
    meta = _metadata(src, model, source_id)
    ratio = getattr(model, "scale_ratio", None)
    if hasattr(model, "old_um") and hasattr(model, "new_um"):
        physical = model.new_um / model.old_um
        if ratio is None:
            ratio = physical
        if not math.isclose(ratio, physical, rel_tol=1e-6):
            raise ValueError("Model scale ratio conflicts with volume pitches")
    ratio = 1.0 if ratio is None else float(ratio)
    if not _positive_number(ratio):
        raise ValueError("Invalid target/source pitch ratio")
    scale = [x * (1.0 if common_raster else ratio) for x in meta["scale"]]
    if not all(np.finfo(np.float32).tiny <= x <= np.finfo(np.float32).max for x in scale):
        raise ValueError("UV scale outside float32 range")
    xyz, valid, invalid, masked, digest = _load_grid(src, meta, model)
    out = np.full_like(xyz, -1)
    points = transfer_points(model, xyz[valid], source_id=model.old_id).astype(np.float32)
    _check_points(points, model.new_shape, "stored target")
    out[valid] = points
    info = {
        "source_id": model.old_id,
        "target_id": model.new_id,
        "source_mesh": src.name,
        "source_uuid": meta.get("uuid"),
        "source_xyz_sha256": digest,
        "target_xyz_sha256": hashlib.sha256(out.astype("<f4", copy=False).tobytes()).hexdigest(),
        "transform": "old_to_new",
        "corrected": True,
        "level": 0,
        "grid_yx": list(valid.shape),
        "source_scale_xy": meta["scale"],
        "target_scale_xy": scale,
        "raster": "common" if common_raster else "native",
        "target_over_source_pitch": ratio,
        "valid": int(valid.sum()),
        "holes": invalid,
        "masked": int(valid.size - valid.sum()) - invalid,
    }
    out_meta = {
        "format": "tifxyz",
        "type": "seg",
        "volume_id": model.new_id,
        "scroll": model.scroll,
        "coordinate_level": 0,
        "scale": scale,
        "uuid": str(uuid.uuid5(uuid.NAMESPACE_URL, json.dumps(info, sort_keys=True))),
        "bbox": [points.min(0).tolist(), points.max(0).tolist()],
        "scrollphase": info,
    }
    if hasattr(model, "new_um"):
        out_meta["voxel_size_um"] = float(model.new_um)
    if masked:
        out_meta["mask"] = "mask.tif"
    # Stage beside the destination. Leave neither a partial output nor an edited input.
    dst.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dst.parent) as tmp:
        stage = Path(tmp) / "mesh"
        stage.mkdir()
        for i, axis in enumerate("xyz"):
            tifffile.imwrite(stage / f"{axis}.tif", out[..., i], metadata=None)
        if masked:
            tifffile.imwrite(stage / "mask.tif", valid.astype(np.uint8) * 255, metadata=None)
        (stage / "meta.json").write_text(
            json.dumps(out_meta, indent=2, allow_nan=False) + "\n", "utf-8"
        )
        if os.path.lexists(dst):
            raise FileExistsError(f"Destination already exists: {dst}")
        stage.rename(dst)
    return info
