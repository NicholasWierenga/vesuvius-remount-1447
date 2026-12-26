"""Use the frozen PHerc. 1447 B↔C field in scroll-relink's existing Python API.

The single public constructor returns a real scroll_relink.bend.Bend. Its
backward method is the direction used by scroll_relink.segments.carry.
"""
from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
from scroll_relink.bend import Bend, affine_apply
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
            raise TypeError("This cubic field cannot be serialized as a Villa -r spline. "
                            "Use for_carry() with the original ScrollPhase coefficients.")
        result = []
        key = "xyz" if self.source == B else "target"
        for name, digest in CALIBRATION.items():
            path = self.calibration / name
            data = path.read_bytes().replace(b"\r\n", b"\n")
            if sha256(data).hexdigest() != digest:
                raise ValueError("Unexpected calibration file for Bend.round_trip()")
            for line in data.splitlines():
                pair = json.loads(line)["sharp_dec"]
                if pair["ok"] and pair["cc"] >= .64:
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
        if not np.isfinite(p).all() or np.any((p < 0) | (p > np.array(SHAPES[self.source]) - 1)):
            raise ValueError(f"Invalid or out-of-bounds source coordinates in {self.source}. "
                             "Use ZYX and all-NaN or all-minus-one holes.")
        destination = C if self.source == B else B
        mapper = self.field.old_to_new if self.source == B else self.field.new_to_old
        out = np.full(q.shape, np.nan)
        if len(p):
            # Bend adds its own affine. Subtract the identical ZYX operation
            # to leave only the displacement, with no fit or reconstruction.
            mapped = mapper(p[:, ::-1])[:, ::-1]
            if not np.isfinite(mapped).all() or np.any((mapped < 0) | (mapped > np.array(SHAPES[destination]) - 1)):
                raise ValueError(f"Mapped point outside {destination}. No coordinates were clipped.")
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
        raise ValueError("The adapter was tested with another ScrollPhase parameter file")
    field = Transfer(B)
    # ScrollPhase uses row vectors XYZ. Bend uses a homogeneous column
    # matrix in ZYX, moving (carry target) to fixed (carry source).
    xyz = np.eye(4)
    xyz[:3, :] = field.remount.affine.T
    swap = [2, 1, 0, 3]
    b_to_c = xyz[np.ix_(swap, swap)]
    m = np.linalg.inv(b_to_c) if source_id == B else b_to_c
    m.setflags(write=False)
    cal = Path(calibration) if calibration is not None else Path(__file__).resolve().parents[1] / "calibration"
    return Bend(m, _Residual(field, target_id, m, None),
                _Residual(field, source_id, np.linalg.inv(m), cal), None)


def carry_metadata(meta, bend):
    """Prepare metadata for segments.write while keeping scroll-relink's common UV scale.

    Call before carry when working with a published mesh. Always verify
    source provenance. Unsupported masks, sidecars and special grids require
    their own handling. Upstream write computes a fresh bbox and UUID.
    """
    if not isinstance(bend, Bend) or not isinstance(bend.back, _Residual):
        raise TypeError("Use a transform returned by for_carry")
    source, target = bend.back.source, bend.out.source
    linked = meta.get("relinked", {})
    provenance = meta.get("scrollphase", {})
    ids = [str(v) for v in (meta.get("volume_id"), linked.get("to_volume"),
                            provenance.get("target_id")) if v is not None]
    if not ids or any(v != source for v in ids):
        raise ValueError(f"Missing or conflicting source volume ID, expected {source}")
    if (meta.get("format") != "tifxyz" or meta.get("type", "seg") != "seg"
            or meta.get("coordinate_level", 0) != 0 or meta.get("scroll", "PHerc1447") != "PHerc1447"
            or "coordinate_frame" in meta or "area_vx2" in meta):
        raise ValueError("Expected a plain PHerc. 1447 native-coordinate tifxyz mesh")
    identity = str(meta.get("uuid", "")) + " " + str(linked.get("from", ""))
    if "20250502" in identity or "20251105093211" in identity or "dbg_gen" in identity.lower():
        raise ValueError("Excluded May wrong-frame or debug surface")
    scale = np.asarray(meta.get("scale", []), dtype=float)
    if scale.shape != (2,) or not np.isfinite(scale).all() or np.any(scale <= 0):
        raise ValueError("Invalid tifxyz scale")
    # Rebuild the frame-specific metadata. Keep the former provenance nested
    # so it cannot be mistaken for the destination frame by another reader.
    return dict(format="tifxyz", type="seg", volume_id=target, coordinate_level=0, scroll="PHerc1447",
                scale=scale.tolist(), scrollphase=dict(source_id=source, target_id=target,
                    model_sha256=MODEL_HASH, source_uuid=meta.get("uuid"), common_raster=True,
                    previous_relink=linked or None, previous_transfer=provenance or None))
