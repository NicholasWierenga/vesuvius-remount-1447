"""Independent checks of the anisotropic comparator, using generated data only."""
import json

import numpy as np
import pytest
from scipy.interpolate import RBFInterpolator

from . import field841
from . import rbf841 as r


def synthetic():
    rng=np.random.default_rng(206)
    x=rng.uniform(1800.,3400.,(90,3))
    d=.04*np.sin(x/400.)+.002*rng.normal(size=x.shape)
    cc=rng.uniform(.65,.99,len(x))
    return x,d,cc


def test_cross_acquisition_equations_and_mirror_lattice(tmp_path):
    x,d,cc=synthetic()
    accepted=cc>.68
    weights=.5+cc
    weights[:5]=0
    use=accepted & (weights>0)
    m=r.fit(x,d,weights,accepted,cc=cc)
    assert m.diagnostics["accepted_rows"]==int(use.sum())
    x,d,cc=x[use],d[use],cc[use]
    # Build the alternate fit to absolute target coordinates, independently
    # of the D0 correction's residual formulation.
    target=x+d
    A=np.linalg.lstsq(np.c_[x,np.ones(len(x))],target,rcond=None)[0]
    anisotropic=np.array([.001,.001,.002])
    fn=RBFInterpolator((x-x.mean(0))*anisotropic,target-(x@A[:3]+A[3]),
                       smoothing=.15*np.clip((.9/cc)**4,.8,4.),kernel="thin_plate_spline",degree=1)
    knots=np.rint(x/r.STEP)*r.STEP
    expected=(knots@A[:3]+A[3]-knots)+fn((knots-x.mean(0))*anisotropic)
    found,s=m.predict(knots,return_support=True)
    assert np.allclose(found,s[:,None]*expected,atol=5.e-7,rtol=0)
    assert m.diagnostics["variation_scale"]==1.
    assert np.array_equal(s,field841.fit(x,d,method="translation").predict(knots,True)[1])
    assert np.max(np.abs(m.inverse(m.forward(x))-x))<1.e-8
    assert np.max(np.abs(m.forward(m.inverse(x))-x))<1.e-8
    assert np.array_equal(m.forward(x+1e5),x+1e5)
    dest=tmp_path/"rbf.json"
    m.save(dest)
    for loaded in [r.load(dest),r.load(json.loads(json.dumps(m.to_dict())))]:
        assert np.array_equal(loaded.predict(knots),found)


def test_fallback_and_options():
    x,d,cc=synthetic()
    x[:,1]=610.
    m=r.fit(x,d,cc=cc)
    assert m.diagnostics["disabled"]
    assert np.array_equal(m.forward(x),x)
    assert np.array_equal(r.load(m.to_dict()).forward(x),x)
    assert r.fit(x[:0],d[:0],cc=cc[:0]).predict(x).shape==x.shape
    for opts in (dict(cc=cc[:-1]),dict(cc=-cc),dict(smoothing=0),dict(zscale=0),
                 dict(weights=np.full(len(x),np.inf)),dict(robust_huber=-1)):
        with pytest.raises(ValueError):
            r.fit(x,d,**opts)
    with pytest.raises(ValueError):
        r.load({"format":field841.VERSION})


def test_anisotropic_adjustment_and_robust_sensitivity():
    x,d,cc=synthetic()
    d[0]=10
    d[1]=np.nan
    cc[1]=np.nan
    ok=np.ones(len(x),bool)
    ok[1]=False
    arm=r.fit(x,d,accepted=ok,cc=cc,zscale=1.,smoothing=.6,robust_huber=.2)
    assert arm.diagnostics["accepted_rows"]==len(x)-1
    assert np.isfinite(arm.predict(x)).all()
    assert arm.diagnostics["lipschitz_bound"]<=.25+1e-12
    assert np.max(np.linalg.norm(arm.predict(x),axis=1))<=8.
    assert np.max(np.abs(arm.inverse(arm.forward(x))-x))<1.e-8
