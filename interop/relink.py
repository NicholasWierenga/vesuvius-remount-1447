"""Use the frozen PHerc. 1447 B↔C field in scroll-relink's existing Python API.

The single public constructor returns a real scroll_relink.bend.Bend. Its
backward method is the direction used by scroll_relink.segments.carry.
"""

from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import tempfile

import numpy as np
import tifffile
from scroll_relink import segments
from scroll_relink.bend import Bend, affine_apply
from scrollphase.mesh import _frame_name, _unique
from scrollphase.model import PARAMETERS, RECON as B, REMOUNT as C, SHAPES, Transfer


MODEL_HASH = "a365cd8d197cea88b0f6e28e57b6d4ee916dcb63b812972df32a11f5f98513e1"
CALIBRATION = {
    "train.jsonl": "57a70e263b936cb2b91d2fb510266192ce4eb9aad5065e76e3cf313dab418bd2",
    "dense.jsonl": "2d815025178272dd73a26c6a6daef8040c5c88b9f8093bb62f6e3a5e4dc54d72",
}


@dataclass(frozen=True)
class _Residual:
    field: Transfer
    source: str
    affine: np.ndarray
    calibration: Path | None

    @property
    def points(self):
        # Bend.round_trip requests back.points only. The upstream JSON writer
        # first requests out.points and assumes a different radial basis.
        if self.calibration is None:
            raise TypeError(
                "This cubic field cannot be serialized as a Villa -r spline. "
                "Use for_carry() with the original ScrollPhase coefficients."
            )
        result = []
        key = "xyz" if self.source == B else "target"
        for name, digest in CALIBRATION.items():
            path = self.calibration / name
            data = path.read_bytes().replace(b"\r\n", b"\n")
            if sha256(data).hexdigest() != digest:
                raise ValueError("Unexpected calibration file for Bend.round_trip()")
            for line in data.splitlines():
                pair = json.loads(line)["sharp_dec"]
                if pair["ok"] and pair["cc"] >= 0.64:
                    result.append(pair[key][::-1])
        if len(result) != 4429:
            raise ValueError("Incomplete round-trip controls")
        return np.asarray(result, dtype=float)

    def __call__(self, points):
        q = np.asarray(points, dtype=np.float64)
        if q.ndim != 2 or q.shape[1] != 3:
            raise ValueError("Expected N × 3 level-zero ZYX coordinates")
        holes = np.all(np.isnan(q), axis=1) | np.all(q == -1, axis=1)
        p = q[~holes]
        if not np.isfinite(p).all() or np.any(
            (p < 0) | (p > np.array(SHAPES[self.source]) - 1)
        ):
            raise ValueError(
                f"Invalid or out-of-bounds source coordinates in {self.source}. "
                "Use ZYX and all-NaN or all-minus-one holes."
            )
        destination = C if self.source == B else B
        mapper = self.field.old_to_new if self.source == B else self.field.new_to_old
        out = np.full(q.shape, np.nan)
        if len(p):
            # Bend adds its own affine. Subtract the identical ZYX operation
            # to leave only the displacement, with no fit or reconstruction.
            mapped = mapper(p[:, ::-1])[:, ::-1]
            if not np.isfinite(mapped).all() or np.any(
                (mapped < 0) | (mapped > np.array(SHAPES[destination]) - 1)
            ):
                raise ValueError(
                    f"Mapped point outside {destination}. No coordinates were clipped."
                )
            out[~holes] = mapped - affine_apply(self.affine, p)
        return out


def for_carry(source_id, target_id, *, calibration=None):
    """Return a native Bend for segments.carry(points_zyx, bend).

    source_id and target_id must be the two level-zero volume IDs. The
    optional training-log directory is used only by Bend.round_trip().
    """
    if (source_id, target_id) not in ((B, C), (C, B)):
        raise ValueError(f"Use sharper {B} and remount {C} in opposite roles")
    if sha256(PARAMETERS.read_bytes()).hexdigest() != MODEL_HASH:
        raise ValueError(
            "The adapter was tested with another ScrollPhase parameter file"
        )
    field = Transfer(B)
    # ScrollPhase uses row vectors XYZ. Bend uses a homogeneous column
    # matrix in ZYX, moving (carry target) to fixed (carry source).
    xyz = np.eye(4)
    xyz[:3, :] = field.remount.affine.T
    swap = [2, 1, 0, 3]
    b_to_c = xyz[np.ix_(swap, swap)]
    m = np.linalg.inv(b_to_c) if source_id == B else b_to_c
    m.setflags(write=False)
    cal = (
        Path(calibration)
        if calibration is not None
        else Path(__file__).resolve().parents[1] / "calibration"
    )
    return Bend(
        m,
        _Residual(field, target_id, m, None),
        _Residual(field, source_id, np.linalg.inv(m), cal),
        None,
    )


def carry_metadata(meta, bend):
    """Prepare metadata for segments.write while keeping scroll-relink's common UV scale.

    Call before carry when working with a published mesh. Always verify
    source provenance. Unsupported masks, sidecars and special grids require
    their own handling. Upstream write computes a fresh bbox and UUID.
    """
    if (
        not isinstance(bend, Bend)
        or not isinstance(bend.back, _Residual)
        or not isinstance(bend.out, _Residual)
    ):
        raise TypeError("Use a transform returned by for_carry")
    source, target = bend.back.source, bend.out.source
    if not isinstance(meta, dict):
        raise ValueError("Expected a tifxyz metadata object")
    id_fields = {"volume", "volume_id", "volume_uuid", "volumeId", "volumeUUID"}
    levels = {"coordinate_level", "volume_level", "level"}
    supported = (
        id_fields
        | levels
        | {
            "format",
            "type",
            "uuid",
            "bbox",
            "scale",
            "scroll",
            "voxel_size_um",
            "relinked",
            "scrollphase",
            "name",
            "description",
            "area",
            "area_cm2",
        }
    )
    if any(key not in supported for key in meta):
        raise ValueError(
            "Unexpected metadata. Use a plain mesh without masks or sidecars."
        )
    for key in levels.intersection(meta):
        if type(meta[key]) is not int or meta[key] != 0:
            raise ValueError(f"Expected integer level zero in {key}")
    pitch = Transfer.old_um if source == B else Transfer.new_um
    declared = meta.get("voxel_size_um", pitch)
    if (
        type(declared) not in (float, int)
        or not math.isfinite(declared)
        or not math.isclose(declared, pitch, rel_tol=0, abs_tol=1e-6)
    ):
        raise ValueError(f"Expected source pitch {pitch:g} µm")
    if "uuid" in meta:
        if not isinstance(meta["uuid"], str):
            raise ValueError("Invalid source identifier")
        _frame_name(Path(meta["uuid"]), source, pitch)
    linked = meta.get("relinked", {})
    provenance = meta.get("scrollphase", {})
    if not isinstance(linked, dict) or not isinstance(provenance, dict):
        raise ValueError("Invalid transfer provenance")
    if (
        provenance.get("masked", 0) != 0
        or provenance.get("level", 0) != 0
        or "mask" in provenance
        or "mask" in linked
    ):
        raise ValueError("Expected an unmasked level-zero grid")
    ids = [str(meta[k]) for k in id_fields.intersection(meta)]
    if "relinked" in meta:
        ids.append(str(linked.get("to_volume")))
    if "scrollphase" in meta:
        ids.append(str(provenance.get("target_id")))
    if not ids or any(v != source for v in ids):
        raise ValueError(f"Missing or conflicting source volume ID, expected {source}")
    if (
        meta.get("format") != "tifxyz"
        or meta.get("type", "seg") != "seg"
        or meta.get("coordinate_level", 0) != 0
        or meta.get("scroll", "PHerc1447") != "PHerc1447"
        or "coordinate_frame" in meta
        or "area_vx2" in meta
    ):
        raise ValueError("Expected a plain PHerc. 1447 native-coordinate tifxyz mesh")
    identity = str(meta.get("uuid", "")) + " " + str(linked.get("from", ""))
    if (
        "20250502" in identity
        or "20251105093211" in identity
        or "dbg_gen" in identity.lower()
    ):
        raise ValueError("Excluded May wrong-frame or debug surface")
    raw_scale = meta.get("scale")
    if not isinstance(raw_scale, (list, tuple)) or any(
        type(v) not in (int, float) for v in raw_scale
    ):
        raise ValueError("Expected two numeric raster scale values")
    scale = np.asarray(raw_scale, dtype=float)
    if scale.shape != (2,) or not np.isfinite(scale).all() or np.any(scale <= 0):
        raise ValueError("Invalid tifxyz scale")
    # Rebuild the frame-specific metadata. Keep the former provenance nested
    # so it cannot be mistaken for the destination frame by another reader.
    return dict(
        format="tifxyz",
        type="seg",
        volume_id=target,
        coordinate_level=0,
        scroll="PHerc1447",
        scale=scale.tolist(),
        scrollphase=dict(
            source_id=source,
            target_id=target,
            model_sha256=MODEL_HASH,
            source_uuid=meta.get("uuid"),
            common_raster=True,
            previous_relink=linked or None,
            previous_transfer=provenance or None,
        ),
    )


def carry_mesh(points_zyx, meta, bend, destination):
    """Move a plain interior ZYX grid and publish only a fully checked output directory.

    This accepts arrays already read by the caller. It cannot detect undeclared
    external masks or sidecars. Disallow them before loading the input.
    """
    info = carry_metadata(meta, bend)
    dst = Path(destination)
    pitch = Transfer.old_um if info["volume_id"] == B else Transfer.new_um
    _frame_name(dst, info["volume_id"], pitch)
    if os.path.lexists(dst):
        raise FileExistsError(dst)
    if not dst.name or not dst.parent.is_dir():
        raise ValueError("Choose a new folder below an existing directory")
    arr = np.asarray(points_zyx)
    if (
        arr.ndim != 3
        or arr.shape[-1] != 3
        or min(arr.shape[:2]) == 0
        or arr.dtype.kind not in "iuf"
    ):
        raise ValueError("Expected a nonempty numeric row × column × 3 ZYX grid")
    arr = arr.astype(np.float64, copy=False)
    holes = np.isnan(arr).all(axis=-1) | (arr == -1).all(axis=-1)
    valid = ~holes
    if (
        not valid.any()
        or not np.isfinite(arr[valid]).all()
        or (arr[valid, 0] <= 0).any()
    ):
        raise ValueError(
            "Require at least one source vertex and strictly positive Z on all vertices"
        )
    if "bbox" in meta:
        bounds = np.asarray(meta["bbox"], dtype=float)
        xyz = arr[valid][:, ::-1]
        measured = np.stack([xyz.min(0), xyz.max(0)])
        if (
            bounds.shape != (2, 3)
            or not np.isfinite(bounds).all()
            or not np.allclose(bounds, measured, rtol=0, atol=0.002)
        ):
            raise ValueError("Source bounds conflict with the supplied grid")
    moved = segments.carry(arr, bend)
    if moved.shape != arr.shape or not np.array_equal(
        np.isnan(moved).all(axis=-1), holes
    ):
        raise ValueError("Unexpected mesh shape or holes after transfer")
    positions = moved[valid].astype(np.float32)
    if (
        not np.isfinite(positions).all()
        or (positions[:, 0] <= 0).any()
        or (positions < 0).any()
        or (positions > np.array(SHAPES[info["volume_id"]]) - 1).any()
    ):
        raise ValueError("The destination grid would lose vertices on write")
    with tempfile.TemporaryDirectory(dir=dst.parent, prefix=".carry-") as folder:
        stage = Path(folder) / dst.name
        segments.write(stage, moved, info)
        if {p.name for p in stage.iterdir()} != {
            "meta.json",
            "x.tif",
            "y.tif",
            "z.tif",
        }:
            raise ValueError("Unexpected output inventory")
        saved = json.loads(
            (stage / "meta.json").read_bytes(), object_pairs_hook=_unique
        )
        bbox = [
            positions[:, ::-1].min(axis=0).tolist(),
            positions[:, ::-1].max(axis=0).tolist(),
        ]
        if saved != dict(info, uuid=dst.name, bbox=bbox):
            raise ValueError("Unexpected saved metadata")
        for k, axis in enumerate("zyx"):
            plane = tifffile.imread(stage / (axis + ".tif"))
            if (
                plane.dtype != np.float32
                or plane.shape != holes.shape
                or not np.all(plane[holes] == -1)
                or not np.array_equal(plane[valid], positions[:, k])
            ):
                raise ValueError(f"Inconsistent saved {axis} coordinates")
        if os.path.lexists(dst):
            raise FileExistsError(dst)
        stage.rename(dst)
    return saved
