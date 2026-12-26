"""Optional fail-closed *custom* export for near-R2 PHerc. 841 geometry.

This is a frame/serialization check. It is not an accuracy metric, a choice of
registration model, or part of the benchmark. No image data or weights are read.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import json
from pathlib import Path
import sys

import numpy as np

if __package__:
    from . import deploy, grid841 as grid
    from .transfer841 import transfer, write_transfer
else:
    import deploy
    import grid841 as grid
    from transfer841 import transfer, write_transfer

LIMIT_F2 = 10.0


@dataclass(frozen=True, kw_only=True)
class FrameDeclaration:
    source_id: str
    target_id: str
    source_level: int
    target_level: int
    source_order: str
    target_order: str
    source_units: str
    target_units: str
    source_pitch_um: float
    target_pitch_um: float


class UnsupportedTransform(ValueError):
    """The custom map is unsupported for this particular export contract."""


def _require(condition, message):
    if not condition:
        raise UnsupportedTransform("ABSTAIN: "+message)


def _frames(d):
    _require(isinstance(d, FrameDeclaration), "explicit FrameDeclaration required")
    _require(d.source_id == grid.D_ID and d.target_id == grid.F_ID, "volume ID or direction mismatch")
    for role in ("source", "target"):
        level = getattr(d, role+"_level")
        _require(type(level) is int and level == 0, f"{role} must be full resolution")
        _require(getattr(d, role+"_order") == "XYZ", f"{role} must be XYZ")
        _require(getattr(d, role+"_units") == "voxel", f"{role} must use voxel coordinates")
    _require(d.source_pitch_um == grid.D_UM and d.target_pitch_um == grid.F_UM,
             "declared isotropic voxel pitch mismatch")


def _shift(actual, expected, label):
    """Median Euclidean shift in F2 pixels. Input arrays are full-resolution F0."""
    delta = np.linalg.norm(actual - expected, axis=1)/4.
    median = float(np.median(delta))
    _require(np.isfinite(delta).all() and median <= LIMIT_F2,
             f"{label} median shift {median:.6g} exceeds {LIMIT_F2:g} F2 pixels or is nonfinite")
    return median


def _orientation(actual, expected):
    """Check a 3D point cloud against independent axis order and handedness constraints."""
    a = actual - actual.mean(0)
    b = expected - expected.mean(0)
    cross = b.T @ a
    _require(np.isfinite(cross).all() and np.linalg.matrix_rank(cross)==3,
             "landmark map collapsed or lost numerical rank")
    _require(np.linalg.slogdet(cross)[0] > 0, "landmark map reverses handedness")
    _require(np.all(np.diag(cross)>0), "landmark map has a nonpositive corresponding axis")
    cosine = np.diag(cross)/(np.linalg.norm(a,axis=0)*np.linalg.norm(b,axis=0))
    _require(np.isfinite(cosine).all(), "undefined axis orientation")
    return cosine.tolist()


def _landmarks(forward, helper, batch):
    d = np.asarray(helper.FIT_D, dtype=np.float64)
    f = np.asarray(helper.FIT_F, dtype=np.float64)
    _require(d.shape==f.shape==(330,3) and np.isfinite(d).all() and np.isfinite(f).all(),
             "expected 330 finite public D0 and F0 landmark pairs")
    y = np.empty_like(d)
    for start in range(0,len(d),batch):
        take = slice(start,start+batch)
        q = np.asarray(forward(d[take].copy()))
        _require(q.shape==d[take].shape and q.dtype.kind in "fiu" and grid.valid_xyz(q).all(),
                 "landmark mapping must return finite N x 3 F0 XYZ")
        y[take] = q
    _require(np.max(np.abs(y))<=np.finfo(np.float32).max,
             "landmarks outside float32 representation")
    cosine = _orientation(y,f)
    return dict(count=330, axis_cosines=cosine,
                median_to_paired_f2=_shift(y,f,"public landmark pairs"),
                median_to_r2_f2=_shift(y,helper.prior(d),"landmark R2"))


def _stencils(ref, xyz, mask):
    """Compare central differences on the original mesh, never across UV holes."""
    for axis in (0,1):
        shared = mask[1:] & mask[:-1] if axis==0 else mask[:,1:] & mask[:,:-1]
        edges = np.diff(xyz,axis=axis)[shared]
        _require(not (edges==0).all(axis=1).any(), "collapsed stored UV edge")
    r,c = np.nonzero(mask[1:-1,1:-1] & mask[2:,1:-1] & mask[:-2,1:-1]
                     & mask[1:-1,:-2] & mask[1:-1,2:])
    r, c = r+1, c+1
    _require(len(r)>0, "no complete original central stencil to check")

    def normals(x):
        u = x[r,c+1] - x[r,c-1]
        v = x[r+1,c] - x[r-1,c]
        n = np.cross(u,v)
        norm = np.linalg.norm(n,axis=1)
        _require(np.isfinite(norm).all() and (norm>0).all(), "collapsed or nonfinite surface normals")
        return n/norm[:,None]

    cos = np.einsum("ij,ij->i",normals(ref),normals(xyz))
    _require(np.isfinite(cos).all() and (cos>0).all(),
             "surface normal reversed or perpendicular to the R2 orientation")
    return dict(complete_stencils=len(r), minimum_normal_cosine=float(cos.min()))


def _surface(result, prior):
    active = result.mapped
    _require(result.support.any(), "no supported grid center")
    ref = np.full(result.d0.shape, -1., dtype=np.float64)
    ref[active] = prior(result.d0[active].astype(np.float64))
    stored = result.f0.astype(np.float64)
    checks = _stencils(ref,stored,active)
    checks.update(
        mapped=int(active.sum()), supported=int(result.support.sum()),
        median_to_r2_f2=_shift(result.f0_unrounded[active],ref[active],"unrounded grid"),
        stored_median_to_r2_f2=_shift(stored[active],ref[active],"stored grid"))
    return checks


def checked_export(segment, out, *, model, model_id, declaration, cache, helper_dir,
                   batch=2048, source_domain=None):
    """Check then serialize the same mapped arrays. No model file is opened.

    The caller declares this model valid on all 330 D0 fit landmarks and every
    selected survey vertex. source_domain optionally restricts the UV grid.
    An omitted domain means all original in-field survey vertices.
    """
    _frames(declaration)
    _require(type(batch) is int and 1<=batch<=65536, "invalid batch size")
    _require(callable(getattr(model,"forward",None)), "expected an object with forward(xyz)")
    _require(isinstance(model_id,str) and model_id.strip(), "missing model identifier")
    out = Path(out)
    if out.exists() or out.is_symlink():
        raise FileExistsError(f"Choose a new output directory: {out}")
    source = deploy.load_survey(segment,cache)
    prior,_ = deploy.reference_transform("full-r2",helper_dir)
    helper = sys.modules["pair841"]
    try:
        with np.errstate(over="raise",invalid="raise",divide="raise"):
            landmarks = _landmarks(model.forward,helper,batch)
            result = transfer(source,model.forward,batch=batch,source_domain=source_domain)
            surface = _surface(result,prior)
    except UnsupportedTransform:
        raise
    except (ValueError,TypeError,ArithmeticError,np.linalg.LinAlgError) as e:
        raise UnsupportedTransform(f"ABSTAIN: coordinate check failed: {e}") from e

    # Serialize the already-checked arrays; do not invoke model.forward again.
    report = write_transfer(result,out,transform_id="caller-supplied "+model_id.strip(),
                            support_copy=True)
    check = dict(scope="near-R2 serialization plausibility only", declaration=asdict(declaration),
                 reference_sha256=deploy.R2_HASH, landmark_role="public fit points, not holdout",
                 limit_f2_pixels=LIMIT_F2, limit_um=grid.F2_UM*LIMIT_F2, landmarks=landmarks,
                 surface=surface, raw_sha256=report["sha256"])
    (out/"plausibility.json").write_bytes((json.dumps(check,indent=2,allow_nan=False)+"\n").encode())
    return report,check

