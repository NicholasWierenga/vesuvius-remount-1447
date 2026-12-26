"""Apply two caller-supplied coordinate maps to one fixed D0 section per site.

Inputs are in-memory arrays only. No block reader, transform loader or fit is used.
"""
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import map_coordinates

if __package__:
    from .section_view import (D_SHAPE, F0_SHAPE, F2_SHAPE, R2_SHA256, Section,
                               _check, _inside, d_grid, f2, render)
else:
    from section_view import (D_SHAPE, F0_SHAPE, F2_SHAPE, R2_SHA256, Section,
                              _check, _inside, d_grid, f2, render)


def _block_index(value, lens):
    v = np.asarray(value)
    _check(v.shape == (3,) and v.dtype.kind in "iu" and (v >= 0).all()
           and (v < (np.array(lens)+63)//64).all(), "Expected in-volume XYZ block indices")
    return v.astype(np.int64)


def _sample(block, address, positions, lens, supported=None):
    """Trilinear interpolation only where all nonzero weights are in this block."""
    a = np.asarray(block)
    _check(a.shape == (64,64,64) and a.dtype == np.uint8, "Expected 64³ uint8 ZYX blocks")
    local = positions - 64*address
    keep = _inside(local,(64,64,64)) & _inside(positions,lens)
    if supported is not None:
        keep &= supported
    data = np.full(positions.shape[:2],np.nan)
    if keep.any():
        indices_zyx = local[keep][:,::-1].T
        data[keep] = map_coordinates(a,indices_zyx,order=1,mode="constant",
                                     cval=np.nan,output=np.float64,prefilter=False)
    # Interpolating a constant native 255 can produce 255 + 2 ULP.
    # Correct only floating-point overshoot of a known convex bound. Genuine
    # out-of-range values remain errors. Figure path only, not the scorer.
    eps = 8 * np.spacing(255.)
    data[(data > 255) & (data <= 255 + eps)] = 255.
    data[(data < 0) & (data >= -eps)] = 0.
    return data,keep


def _mapped(mapping, xyz):
    # Isolate callables so an in-place edit cannot affect the other method.
    pos = xyz.reshape(-1,3).copy()
    result = np.asarray(mapping(pos),dtype=np.float64)
    _check(result.shape == pos.shape,"Coordinate callable must return N×3 F0 XYZ")
    return result.reshape(xyz.shape).copy()


def _prepare(record, fn, official):
    d = _block_index(record["D"],D_SHAPE)
    f = _block_index(record["F"],F2_SHAPE)
    xyz = d_grid(record["d_xyz"], record["u"], record["n"], shape=(33,41))
    survey,dm = _sample(record["d_block"],d,xyz,D_SHAPE)
    # Both maps see all survey grid positions. Neither supplies or fetches imagery.
    r2xyz = _mapped(official,xyz)
    altxyz = _mapped(fn,xyz)
    # F support is independently displayed. Comparisons use the three-way intersection.
    def fine(points):
        return _sample(record["f_block"],f,f2(points),F2_SHAPE,_inside(points,F0_SHAPE))

    baseline,rm = fine(r2xyz)
    candidate,cm = fine(altxyz)
    shared = dm & rm & cm
    row = Section(str(record["id"]),record["role"],survey,baseline,candidate,
                  r2xyz,altxyz,xyz,dm,rm,cm)
    meta = dict(id=row.name,role=row.role,D=d.tolist(),F=f.tolist(),
                d_xyz=xyz[16,20].tolist(),u=np.asarray(record["u"]).tolist(),
                n=np.asarray(record["n"]).tolist(), valid_d=int(dm.sum()),
                valid_r2=int(rm.sum()),valid_candidate=int(cm.sum()),
                shared=int(shared.sum()),shared_centerline=int(shared[:,20].sum()),
                center_supported=bool(shared[16,20]))
    return row,meta


def render_panel(records,target,name="atlas",*,fn,official,source="full_r2",reference_sha256=None):
    """Render one to five ordered sites without choosing or dropping any examples.

    Both coordinate callables map N×3 D0 XYZ to N×3 absolute F0 XYZ. The required
    comparator uses the complete nonlinear inverse of the official R2 transform.
    The caller is responsible for role checks before supplying any native arrays.
    """
    target = Path(target)
    if target.exists() or target.is_symlink():
        raise FileExistsError(target)
    _check(source in ("phantom","full_r2"),"Unsupported source")
    _check(reference_sha256 == (R2_SHA256 if source == "full_r2" else None),
           "Provide the actual nonlinear R2 file digest or use predeclared synthetic mode")
    records = list(records)
    _check(1 <= len(records) <= 5,"Supply one to five sites per panel")
    _check(callable(fn) and callable(official),"Both coordinate maps are required")
    prepared = [_prepare(rec,fn,official) for rec in records]
    manifest = render([entry[0] for entry in prepared],target,source=source,
                      reference_sha256=reference_sha256,candidate_name=name,site_panel=True)
    manifest.update(sites=[entry[1] for entry in prepared], block_shape_zyx=[64,64,64],
                    D="20250821151531 L0", F="20260319124803 L2",
                    sampling="Trilinear, same assigned blocks only. Common profile mask.",
                    roles_verified_by_renderer=False)
    with (target/"panel.json").open("x",encoding="utf8") as f:
        json.dump(manifest,f,indent=2,allow_nan=False)
    return manifest
