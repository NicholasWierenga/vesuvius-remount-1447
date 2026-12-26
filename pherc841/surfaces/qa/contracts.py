"""Small scalar QA oracles. These intentionally perform no acquisition or reads."""
from itertools import product
from math import ceil, floor
import numpy as np


D0_XYZ=(7703,7703,19400)
F0_XYZ=(30469,30469,15121)
F2_XYZ=(7618,7618,3781)


def f2(f0_xyz):
    return (np.asarray(f0_xyz,np.float64)+.5)/4-.5


def f0(f2_xyz):
    return 4*np.asarray(f2_xyz,np.float64)+1.5


def in_box(point,shape_xyz):
    v=np.asarray(point)
    return bool(v.shape==(3,) and np.isfinite(v).all() and
                (v>=0).all() and (v<=(np.asarray(shape_xyz)-1)).all())


def check_uv(d0,original_valid,template_f0,actual_f0,output_valid,expected_transform,
             atol=0.):
    """Validate unchanged UV indices and hole values against a fixed template.

    d0 and template_f0 have shape (V,U,3) and XYZ component order.
    original_valid is predetermined geometry eligibility for writes. It must
    not be recalculated from any result. Negative Z is not a hole by itself.
    expected_transform maps an N by 3 array of D0 XYZ points to F0 XYZ.
    """
    assert d0.ndim==3 and d0.shape[-1]==3
    assert d0.shape==template_f0.shape==actual_f0.shape
    assert actual_f0.dtype.kind=='f'
    assert original_valid.shape==d0.shape[:2] and original_valid.dtype==bool
    assert output_valid.dtype==bool
    np.testing.assert_array_equal(output_valid,original_valid,err_msg='changed UV validity')
    protected=~original_valid
    np.testing.assert_array_equal(actual_f0[protected],template_f0[protected],
                                  err_msg='protected UV modified')
    points=d0[original_valid].astype(np.float64)
    expected=np.asarray(expected_transform(points))
    assert np.isfinite(expected).all() and expected.shape==points.shape
    # Match the documented storage precision only after running the map.
    np.testing.assert_allclose(actual_f0[original_valid],expected.astype(actual_f0.dtype),
                               rtol=0,atol=atol,err_msg='coordinate or UV changed')
    signed=actual_f0[original_valid]
    return dict(assigned=len(signed),protected=int(protected.sum()),
                signed_negative_z=int((signed[:,2]<0).sum()),
                native_in_bounds=sum(in_box(p,F0_XYZ) for p in signed),
                f2_in_bounds=sum(in_box(f2(p),F2_XYZ) for p in signed))


def taps(sample):
    """Exact nonzero-weight trilinear XYZ voxel taps, up to eight per point."""
    if len(sample)!=3 or not np.isfinite(sample).all():
        raise ValueError('nonfinite, missing or non-XYZ sampling position')
    return set(product(*[(floor(x),) if floor(x)==ceil(x) else (floor(x),ceil(x))
                         for x in sample]))


def footprint(frame,xyz,roles,exclusions=(),radius=160,full_blocks=True):
    """Test supplied D0 or F2 sample centers, including every profile offset.

    roles is an artificial or externally supplied map of (frame,XYZ block)
    to role. A missing role explicitly fails. Exclusions use this frame's
    voxel units. These optional checks illustrate how the footprint can exceed the center.
    """
    if frame not in ('D','F'):
        raise ValueError('D0 or F2 expected')
    shape=D0_XYZ if frame=='D' else F2_XYZ
    covered=set()
    for q in xyz:
        covered.update(taps(q))
    if not covered:
        raise ValueError('empty footprint')
    blocks={tuple(x//64 for x in t) for t in covered}
    reasons=set()
    if any(not in_box(t,shape) for t in covered):
        reasons.add('array bounds')
    if frame=='F' and any(not in_box(f0(t),F0_XYZ) for t in covered):
        reasons.add('F0 center bounds')
    if full_blocks and any(any(i<0 or 64*(i+1)>n for i,n in zip(b,shape)) for b in blocks):
        reasons.add('partial block')
    if any(roles.get((frame,b))!='surface' for b in blocks):
        reasons.add('role')
    if any(max(abs(c-d) for c,d in zip(t,p))<=radius for t in covered for p in exclusions):
        reasons.add('excluded tap')
    return covered,blocks,reasons


def trilinear(volume,point):
    """ZYX indexing and unmasked zero values, for synthetic arrays only."""
    total=0.
    for i,j,k in taps(point):
        if not in_box((i,j,k),volume.shape[::-1]):
            raise ValueError('invalid voxel')
        coeff=np.prod(1-np.abs(np.array([i,j,k])-point))
        total+=float(volume[k,j,i])*float(coeff)
    return total


def paired_audit(source_eligible,support,deltas,group):
    """Keep source counts, method support and paired support separate.

    group identifies preassigned independent reporting units. All vertex
    differences within each unit are averaged before any cross-unit summary.
    """
    source=np.asarray(source_eligible,bool)
    values=np.asarray(deltas,float)
    strata=np.asarray(group)
    assert source.ndim==1 and source.shape==values.shape==strata.shape
    common=source.copy()
    out={'initial':len(source),'source_eligible':int(source.sum()),'method_support':{}}
    for method,mask in support.items():
        mask=np.asarray(mask,bool)
        assert mask.shape==source.shape
        common&=mask
        out['method_support'][method]=int((source&mask).sum())
    assert np.isfinite(values[common]).all(), 'silent loss of a paired score'
    units=[values[common&(strata==g)].mean() for g in np.unique(strata[common])]
    out.update(paired=int(common.sum()),lost=int((source&~common).sum()),
               groups=len(units),mean_group_delta=float(np.mean(units)) if units else None)
    return out
