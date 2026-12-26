"""Synthetic-only raw correlation and shared-support regression tests."""
import json
from types import SimpleNamespace

import numpy as np
import pytest
from scipy.ndimage import map_coordinates

from grid_score841 import score_pair, summarize_pairs, _trilinear

ZERO = (0,0,0)
INDEX = (2,3,4)


def f0(points):
    return points * 4 + 1.5


def texture():
    z,y,x=np.indices((64,64,64),dtype="i4")
    return (1+(x*3 + y*9 + z*13 + x*z*2)%190).astype("u1")


def methods(**other):
    return {"r2": (f0, np.eye(3)), **other}


def at_grid(vol):
    q=np.arange(20,45,3)
    return vol[np.ix_(q,q,q)].ravel().astype(float)


def test_identity_and_negative_correlation():
    a=texture()
    for f,expected in ((a,1.),(255-a,-1.)):
        r=score_pair(INDEX,INDEX,a,f,methods(test=SimpleNamespace(forward=f0)))
        for kind in ("primary","positive_corners"):
            assert r[kind]["n"]==729 and r[kind]["ok"]
            assert r[kind]["r"]["test"]==pytest.approx(expected,abs=1e-14)
            assert r[kind]["delta_vs_r2"]["test"]==0.


def test_rotated_overlap_midpoint_absolute_xyz_and_zyx_array():
    d_origin=np.asarray(INDEX)*64
    f_idx=[7,9,11]
    f_origin=np.asarray(f_idx)*64
    dc,fc=d_origin+31.5,f_origin+31.5
    orientation=np.array([[0,-1,0],[1,0,0],[0,0,1.]])
    adjustment=np.array([8.,4.,-6.])
    calls=[]
    def prior(x):
        calls.append(x.copy())
        return f0((x-dc-adjustment)@orientation.T+fc)
    z,y,x=np.indices((64,64,64))
    # Under this affine, local destination xyz = (67-yD, xD-8, zD+6).
    dx,dy,dz=y+8,67-x,z-6
    data=texture()
    fine=np.zeros_like(data)
    here=(dx<64)&(dy<64)&(dz>=0)
    fine[here]=data[dz[here],dy[here],dx[here]]
    r=score_pair(INDEX,f_idx,data,fine,{"r2":prior},linear_d_to_f2=orientation)
    assert r["primary"]["n"]==729 and r["primary"]["r"]["r2"]==pytest.approx(1.)
    np.testing.assert_array_equal(calls[0],dc[None,:])
    np.testing.assert_array_equal(calls[1].mean(0),d_origin+[36,34,28])
    for j in range(3):
        np.testing.assert_array_equal(np.diff(np.unique(calls[1][:,j])),np.full(8,3))


def test_raw_zero_retained_and_strict_positive_shared():
    a=texture()
    f=a.copy()
    f[20,20,20]=0
    f[20,20,24]=0
    fit=lambda p:f0(p+[.5,0,0])
    r=score_pair(ZERO,ZERO,a,f,methods(fit=fit))
    assert r["primary"]["n"]==729
    assert r["positive_corners"]["n"]==727
    assert r["f_zero_stencils"]=={"r2":1,"fit":2}
    raw=np.corrcoef(at_grid(a),at_grid(f))[0,1]
    assert r["primary"]["r"]["r2"]==pytest.approx(raw)
    assert r["positive_corners"]["r"]["r2"]==pytest.approx(1.)
    kept=at_grid(a)
    y=.5*(at_grid(f)+at_grid(np.roll(f,-1,axis=2)))
    assert r["primary"]["r"]["fit"]==pytest.approx(np.corrcoef(kept,y)[0,1])


def test_source_must_be_positive():
    a=texture()
    a[20,20,20]=0
    out=score_pair(ZERO,ZERO,a,texture(),methods())
    assert out["d_positive"]==728 and out["primary"]["n"]==728
    assert out["primary"]["r"]["r2"]==pytest.approx(1.)


def test_intersection_all_methods_exact_outer_face_and_nonfinite():
    a=texture()
    ok=score_pair(ZERO,ZERO,a,a,methods(edge=lambda p:f0(p+[19,0,0])))
    assert ok["primary"]["n"]==729
    def bad(p):
        q=f0(p)
        q[4]=np.nan
        return q
    models=methods(upper=lambda p:f0(p+[19.001,0,0]),
                   lower=lambda p:f0(p+[-21,0,0]),bad=bad)
    result=score_pair(ZERO,ZERO,a,a,models)
    assert result["f_in_bounds"]==dict(r2=729,upper=648,lower=648,bad=728)
    assert result["f_nonfinite"]["bad"]==1
    assert result["primary"]["n"]==567
    reversed_models=dict(reversed(list(models.items())))
    assert score_pair(ZERO,ZERO,a,a,reversed_models)==result
    assert result["primary"]["r"]["bad"]==pytest.approx(1.)


def test_fractional_against_independent_scipy():
    rng=np.random.default_rng(841)
    f=texture()
    pts=np.vstack((rng.uniform(0,63,(137,3)),[[63.,63.,63.],[0.,0.,0.],[.125,62.5,63.]]))
    v,positive=_trilinear(f,pts)
    scipy_vals=map_coordinates(f.astype(float),pts[:,::-1].T,order=1,mode="constant",cval=-123.)
    np.testing.assert_allclose(v,scipy_vals,rtol=0,atol=1e-12)
    assert positive.all()
    f[62,63,63]=0
    v,positive=_trilinear(f,np.array([[63.,63.,63.],[63.,63.,62.999]]))
    assert positive.tolist()==[True,False]


def test_support_and_variance_exact_thresholds():
    q=np.arange(20,45,3)
    pts=np.array(np.meshgrid(q,q,q,indexing="ij")).reshape(3,-1)
    a=np.zeros((64,64,64),dtype="u1")
    a[tuple(pts[:,:100])]=np.tile([1,5],50)
    good=score_pair(ZERO,ZERO,a,a,methods())
    assert good["primary"]["std_d"]==2 and good["primary"]["n"]==100 and good["primary"]["ok"]
    a[tuple(pts[:,99])]=0
    bad=score_pair(ZERO,ZERO,a,a,methods())
    assert bad["status"]=="below_100" and bad["primary"]["n"]==99
    assert not bad["primary"]["r"]
    flat=np.full_like(a,42)
    r=score_pair(ZERO,ZERO,texture(),flat,methods())
    assert r["primary"]["reasons"]==["low_std_F:r2"]
    floor=score_pair(ZERO,ZERO,flat,texture(),methods())
    assert floor["status"]=="low_std_D"
    absent=score_pair(ZERO,ZERO,texture(),np.zeros_like(a),methods())
    assert absent["primary"]["n"]==729 and not absent["primary"]["ok"]
    assert absent["positive_corners"]["n"]==0


def test_missing_nonmatches_and_pairwise_summary():
    raw=texture()
    fit=lambda p:f0(p+[.25,0,0])
    pair=methods(fit=fit)
    good=score_pair(ZERO,ZERO,raw,raw,pair)
    bad=score_pair(ZERO,ZERO,np.zeros_like(raw),raw,pair)
    empty=score_pair(ZERO,ZERO,None,None,pair)
    assert bad["status"]=="no_positive_D"
    assert empty["primary"]["reasons"]==["missing_D","missing_F"]
    report=summarize_pairs([good,bad,empty])
    assert report["attempted"]==3 and report["primary"]["eligible"]==1
    assert report["primary"]["scores"]["fit"]["losses"]==1
    assert report["primary"]["all_reasons"]=={"no_positive_D":1,"missing_D":1,"missing_F":1}
    with pytest.raises(ValueError):
        summarize_pairs([good,score_pair(ZERO,ZERO,raw,raw,methods())])
    json.dumps([good,bad,empty,report],allow_nan=False)


def test_bad_contracts_and_no_overlap():
    a=texture()
    for models in ({"fit":f0}, {"r2":f0}, {"r2":(f0,np.zeros((3,3)))},
                   methods(bad=lambda p:p[:,:2])):
        with pytest.raises(ValueError):
            score_pair(ZERO,ZERO,a,a,models)
    with pytest.raises(ValueError):
        score_pair(ZERO,ZERO,a[:63],a,methods())
    with pytest.raises(ValueError):
        score_pair((-1,0,0),ZERO,a,a,methods())
    assert score_pair(ZERO,(10,0,0),a,a,methods())["status"]=="no_D_overlap"
    missing=methods(outside=lambda p:f0(p+[100.,0,0]))
    assert score_pair(ZERO,ZERO,a,a,missing)["status"]=="no_common_F"
    bad_prior=methods()
    bad_prior["r2"]=(lambda p:np.full_like(p,np.nan),np.eye(3))
    assert score_pair(ZERO,ZERO,a,a,bad_prior)["status"]=="nonfinite_R2_center"
