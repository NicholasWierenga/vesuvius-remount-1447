"""Regression tests for synthetic D0 fields. No scan, role, or prior dependencies."""
import json
import numpy as np
import pytest
from scipy.spatial import cKDTree

from . import field841 as f


def cloud(n=200, seed=841):
    rng=np.random.default_rng(seed)
    x=rng.uniform([-950.,250.,1200.],[950.,2100.,3200.],(n,3))
    dx=x-np.array([0.,1175.,2200.])
    d=np.array([.21,-.15,.48])+dx@np.array([[.0004,0.,.0003],[-.0002,.0005,0.],[0.,-.0001,.0007]])
    return x,d


def test_sparse_spline_is_native_basis():
    rng=np.random.default_rng(9)
    x=rng.uniform(-8.,8.,(92,3))
    x=np.vstack((x, [[-8.,0.,0.],[8.,-8.,4.]]))
    B,o,shape=f._design(x,2.)
    assert B.shape==(94,int(np.prod(shape)))
    assert np.allclose(np.asarray(B.sum(axis=1)).ravel(),1.)
    grid=rng.normal(size=shape)
    assert np.allclose(B@grid.ravel(),f._interp(grid,x/2.-o),rtol=0,atol=2.e-14)


@pytest.mark.parametrize("method",f.METHODS)
def test_round_trip_and_reload(method,tmp_path):
    x,d=cloud()
    points=np.vstack([cloud(500,842)[0], [[1.e4,0.,1.e3],[-1.e4,2.,1.e3]]])
    fit=f.fit(x,d,method=method)
    assert np.allclose(fit.inverse(fit.forward(points)),points,atol=1.e-8,rtol=0)
    assert np.allclose(fit.forward(fit.inverse(points)),points,atol=1.e-8,rtol=0)
    p=tmp_path/"field.json"
    fit.save(p)
    with pytest.raises(FileExistsError):
        fit.save(p)
    for m in (f.load(p),f.load(json.loads(json.dumps(fit.to_dict(),allow_nan=False)))):
        assert np.array_equal(fit.predict(points),m.predict(points))
        assert np.array_equal(fit.forward(points[-2:]),points[-2:])
        assert m.predict(points[:0]).shape==(0,3)
    assert not fit.diagnostics["disabled"] if method!="none" else fit.diagnostics["disabled"]


@pytest.mark.parametrize("method",f.METHODS[1:])
def test_accepted_filter_and_weight_rescaling(method):
    x,d=cloud(52)
    rng=np.random.default_rng(13)
    w=rng.uniform(.4,1.,len(x))
    ref=f.fit(x,d,weights=w,method=method)
    pad=np.array([[np.nan]*3,[1.e8]*3,[np.inf]*3])
    m=f.fit(np.vstack((x,pad)),np.vstack((d,pad)),np.r_[w*2,0.,1.,np.nan],
            np.r_[np.ones(len(x),bool),True,False,False],method=method)
    assert m.diagnostics["accepted_rows"]==len(x)
    assert np.array_equal(ref.predict(x),m.predict(x))
    assert m.diagnostics["excluded_rows"]==3


@pytest.mark.parametrize("method",f.METHODS)
def test_all_abstain_and_duplicates(method):
    x,d=cloud(3)
    for points,displacements,weights in ((x[:0],d[:0],None),(x,d,np.zeros(3)),
                                         (np.repeat(x[:1],8,axis=0),np.repeat(d[:1],8,axis=0),None)):
        m=f.fit(points,displacements,weights=weights,method=method)
        assert m.diagnostics["disabled"]
        assert np.array_equal(f.load(m.to_dict()).forward(x),x)


def test_translation_and_affine_through_corruption():
    x,d=cloud(250)
    center=np.array([0.,1175.,2200.])
    pts=center+(x-center)*.35
    y=np.tile([1.25,-.5,.125],(len(x),1))
    y[:50]+=70.
    m=f.fit(x,y,method="translation")
    assert np.allclose(m.predict(pts),y[-1],atol=1.e-8)
    tmp=d.copy()
    tmp[:50]+=70.
    w=np.ones(len(x)); w[:50]=.15
    a=f.fit(x,tmp,weights=w,method="affine",huber=.25,iterations=9)
    expected=np.array([.21,-.15,.48])*.65+d*.35
    assert np.max(np.linalg.norm(a.predict(pts)-expected,axis=1))<.025


@pytest.mark.parametrize("method",f.METHODS[1:])
def test_smooth_contractive_and_compact(method):
    rng=np.random.default_rng(808)
    x=rng.uniform(-35.,35.,(64,3))
    d=rng.normal(size=x.shape)*20
    m=f.fit(x,d,method=method,spacing=17.,radius=51.,max_shift=11.,max_gradient=.13)
    p=rng.uniform(-90.,90.,(2000,3))
    offsets,weight=m.predict(p,True)
    assert weight.max()>.5 and weight.min()==0
    assert np.max(np.linalg.norm(offsets,axis=1))<=m.cap+1.e-12
    assert m.diagnostics["lipschitz_bound"]<=.13+1.e-12
    beyond=cKDTree(x).query(p,k=[3],workers=1)[0].ravel()>=51.
    assert beyond.sum()>500
    assert not np.any(weight[beyond])
    assert not np.any(offsets[beyond])
    step=1.e-4
    grad=np.stack([(m.predict(p+h)-m.predict(p-h))/(2*step) for h in np.eye(3)*step],axis=2)
    assert np.linalg.svd(grad,compute_uv=False)[:,0].max()<=m.diagnostics["lipschitz_bound"]+1.e-7
    assert (np.linalg.det(np.eye(3)+grad)>0.).all()
    assert np.allclose(m.inverse(m.forward(p)),p,rtol=0,atol=1.e-8)


def test_coplanar_finite_and_bad_arguments():
    x,d=cloud(35)
    x[:,1]=900
    m=f.fit(x,d,method="affine")
    assert np.isfinite(m.predict(x)).all()
    for opts in ({"method":"bad"},{"spacing":-1.},{"weights":-np.ones(len(x))},
                 {"regularization":0},{"max_gradient":1.},{"iterations":0},{"min_neighbors":0}):
        with pytest.raises(ValueError):
            f.fit(x,d,**opts)
    with pytest.raises(ValueError):
        f.fit(x[1:],d)
    with pytest.raises(ValueError):
        f.fit(x,d,accepted=np.ones(len(x),int))
    with pytest.raises(ValueError):
        f.fit(x,d+np.nan)
    with pytest.raises(ValueError):
        m.predict(np.ones(3))
    with pytest.raises(ValueError):
        f.load({"format":"wrong"})
