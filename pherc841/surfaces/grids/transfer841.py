"""Non-destructive survey D0 -> full-resolution F0 TIFXYZ transfer.

The caller supplies a callable or an object with forward(xyz) on N x 3 XYZ.
This module does not load models, read image volumes or fit transformations.
"""
from __future__ import annotations

from dataclasses import dataclass
from hashlib import sha256
import json
from pathlib import Path

import numpy as np
import tifffile

if __package__:
    from . import grid841 as grid
else:
    import grid841 as grid

SCALE_D = 0.05
SCALE_F = SCALE_D * grid.F_UM / grid.D_UM
REASONS = {
    1: "native D0 hole",
    2: "outside D0 sample centers",
    4: "excluded by supplied source domain",
    8: "outside F0 sample centers",
    16: "outside F2 sample centers",
    32: "center eligibility changed on float32 storage",
}


@dataclass(frozen=True, eq=False)
class Transfer:
    segment: str
    d0: np.ndarray
    f0: np.ndarray
    f0_unrounded: np.ndarray
    d_valid: np.ndarray
    d_in_bounds: np.ndarray
    source_domain: np.ndarray
    mapped: np.ndarray
    f_in_bounds: np.ndarray
    f2_in_bounds: np.ndarray
    support: np.ndarray
    reason: np.ndarray


def _frozen(a):
    a.setflags(write=False)
    return a


def transfer(pair, forward, *, batch=2048, source_domain=None):
    """Keep UV holes and unsupported target coordinates distinct.

    source_domain is an optional bool [row,col] domain for the supplied model.
    If omitted, the caller declares the model applicable at all D0 sample
    centers on the input mesh. Never clip, interpolate or fill missed nodes.
    """
    if not isinstance(batch, int) or isinstance(batch, bool) or not 1 <= batch <= 65536:
        raise ValueError("Expected batch from 1 through 65536")
    apply = getattr(forward, "forward", forward)
    if not callable(apply):
        raise TypeError("Expected a callable or a .forward method")
    d = np.asarray(pair.d0)
    if d.shape != (*grid.GRID_SHAPES[pair.segment], 3) or d.dtype != np.float32:
        raise ValueError("Expected original D0 float32 XYZ")
    valid = grid.valid_xyz(d)
    in_d = grid.in_bounds(d, grid.D0_SHAPE_ZYX)
    if not np.array_equal(valid, pair.d_valid) or not np.array_equal(in_d, pair.d_in_bounds):
        raise ValueError("Source masks do not match D0 coordinates")
    domain = np.ones(valid.shape, dtype=bool) if source_domain is None else np.asarray(source_domain)
    if domain.dtype != bool or domain.shape != valid.shape:
        raise ValueError("source_domain must be a bool mask of the native UV grid")
    mapped = in_d & domain
    xyz = np.full_like(d, -1, dtype=np.float64)
    flat = np.flatnonzero(mapped)
    if len(flat) == 0:
        raise ValueError("No valid source centers in the declared domain")
    for start in range(0, len(flat), batch):
        take = flat[start:start+batch]
        x = d.reshape(-1, 3)[take].astype(np.float64)
        y = np.asarray(apply(x))
        if y.shape != x.shape or y.dtype.kind not in "fiu" or not np.isfinite(y).all():
            raise ValueError("Transform must return finite N x 3 full-resolution F0 XYZ")
        xyz.reshape(-1, 3)[take] = y
    with np.errstate(over="ignore"):
        native = xyz.astype(np.float32)
    if not np.array_equal(grid.valid_xyz(native), mapped):
        raise ValueError("Mapping produced the missing-node sentinel or a float32 overflow")
    def bounds(a):
        return (mapped & grid.in_bounds(a, grid.F0_SHAPE_ZYX),
                mapped & grid.in_bounds(grid.fine_level2(a), grid.F2_SHAPE_ZYX))
    exact_f, exact_f2 = bounds(xyz)
    in_f, in_f2 = bounds(native)
    reason = np.zeros(mapped.shape, np.uint8)
    reason[~valid] |= 1
    reason[valid & ~in_d] |= 2
    reason[in_d & ~domain] |= 4
    reason[mapped & ~(in_f & exact_f)] |= 8
    reason[mapped & ~(in_f2 & exact_f2)] |= 16
    reason[(exact_f != in_f) | (exact_f2 != in_f2)] |= 32
    supported = reason == 0
    return Transfer(pair.segment, *map(_frozen, (d.copy(), native, xyz, valid, in_d, domain.copy(),
                                                  mapped, in_f, in_f2, supported, reason)))


def _bbox(xyz):
    good = grid.valid_xyz(xyz)
    if not good.any():
        raise ValueError("Cannot export a completely empty TIFXYZ")
    points = xyz[good]
    return [points.min(0).tolist(), points.max(0).tolist()]


def read_tifxyz(folder):
    """Read a native coordinate folder with metadata. Return raw XYZ and metadata."""
    folder = Path(folder)
    meta = json.loads((folder/"meta.json").read_text(encoding="utf-8"))
    if meta.get("format") != "tifxyz" or meta.get("type") != "seg":
        raise ValueError("Expected a TIFXYZ surface")
    scale = np.asarray(meta["scale"], dtype=float)
    if scale.shape != (2,) or not np.isfinite(scale).all() or np.any(scale <= 0):
        raise ValueError("Bad TIFXYZ sampling scale")
    arrays = []
    for axis in "xyz":
        with tifffile.TiffFile(folder/(axis+".tif")) as f:
            if len(f.pages) != 1 or f.pages[0].ndim != 2 or f.pages[0].dtype != np.float32:
                raise ValueError("Expected one float32 coordinate plane")
            arrays.append(f.asarray(maxworkers=1))
    xyz = np.stack(arrays, axis=-1)
    if not np.isfinite(xyz).all() or not np.allclose(_bbox(xyz), meta["bbox"], rtol=0, atol=1e-4):
        raise ValueError("Coordinate extent differs from metadata")
    return xyz, meta


def _save_json(path, obj):
    path.write_bytes((json.dumps(obj, indent=2, allow_nan=False)+"\n").encode("utf-8"))


def _save_native(folder, xyz, segment, variant):
    folder.mkdir(exist_ok=False)
    for i,axis in enumerate("xyz"):
        tifffile.imwrite(folder/(axis+".tif"), xyz[..., i], photometric="minisblack", maxworkers=1)
    identity = sha256((segment+"|"+variant).encode() + xyz.astype("<f4", copy=False).tobytes()).hexdigest()
    meta = dict(format="tifxyz", type="seg", uuid="transfer-"+identity[:24],
                bbox=_bbox(xyz), scale=[SCALE_F, SCALE_F])
    _save_json(folder/"meta.json", meta)
    restored, meta_out = read_tifxyz(folder)
    if restored.tobytes() != xyz.tobytes() or meta_out != meta:
        raise ValueError("TIFXYZ readback mismatch")


def write_transfer(result, out, *, transform_id, support_copy=False):
    """Write a new transfer directory, preserving source bytes as coordinate arrays.

    raw.tifxyz retains negative and out-of-FOV F0 coordinates. Optionally write
    supported.tifxyz with every center lacking D0/F0/F2 support set to missing.
    The sidecars disambiguate original holes, excluded nodes and field limits.
    """
    if not isinstance(transform_id, str) or not transform_id.strip():
        raise ValueError("Supply a nonempty transform identifier")
    if support_copy and not result.support.any():
        raise ValueError("Cannot export a completely unsupported companion mesh")
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    _save_native(out/"raw.tifxyz", result.f0, result.segment, "raw")
    if support_copy:
        masked = result.f0.copy()
        masked[~result.support] = -1
        _save_native(out/"supported.tifxyz", masked, result.segment, "supported")
    arrays = {k:v for k,v in vars(result).items() if isinstance(v,np.ndarray)}
    np.savez_compressed(out/"support.npz", **arrays)
    with np.load(out/"support.npz", allow_pickle=False) as side:
        for name,v in arrays.items():
            restored = side[name]
            if restored.shape!=v.shape or restored.dtype!=v.dtype or restored.tobytes()!=v.tobytes():
                raise ValueError(f"Sidecar readback mismatch: {name}")
    report = dict(schema=1, segment=result.segment, transform=transform_id,
                  source=grid.D_ID, target=grid.F_ID, coordinates="native voxel XYZ, [row,col]",
                  source_manifest=grid.MANIFEST_SHA256, source_scale=[SCALE_D]*2,
                  target_scale=[SCALE_F]*2, native_grid_hw=list(result.d_valid.shape),
                  holes=int((~result.d_valid).sum()), mapped=int(result.mapped.sum()),
                  negative_z=int((result.mapped & (result.f0[...,2] < 0)).sum()),
                  outside_f0=int((result.mapped & ~result.f_in_bounds).sum()),
                  outside_f2=int((result.mapped & ~result.f2_in_bounds).sum()),
                  supported=int(result.support.sum()), supported_copy=bool(support_copy),
                  reason_bits=REASONS, reason_counts={str(k): int(((result.reason&k)!=0).sum()) for k in REASONS},
                  sha256={f.relative_to(out).as_posix(): sha256(f.read_bytes()).hexdigest()
                          for f in sorted(out.rglob("*")) if f.is_file()})
    _save_json(out/"transfer.json", report)
    return report

