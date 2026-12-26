"""Small synthetic checks of the public Matérn implementation and its D0 projection."""
import json
import numpy as np
import pytest
from scipy.spatial import cKDTree

import kernel841
from field.field841 import load


PARAMS = dict(length=768., zscale=.5, nugget=.5, power=8, kind="matern")


@pytest.fixture(scope="module")
def synthetic():
    rng = np.random.default_rng(841728)
    x = rng.uniform([-1160.,500.,3800.], [1160.,2650.,5600.], size=(84,3))
    x[1] = x[0]  # positive noise variance must handle an exact duplicate
    x[3] = x[2] + np.array([1.e-8,0.,0.])
    d = np.column_stack((.4*np.sin(x[:,0]/510.), .35*np.cos(x[:,1]/460.),
                         .2*np.sin(x[:,2]/340.))) + rng.normal(0.,.2,size=x.shape)
    cc = rng.uniform(.63,.98,len(x))
    q = rng.uniform(x.min(0), x.max(0), size=(2048,3))
    exterior = rng.uniform(x.min(0)-1800., x.max(0)+1800., size=(4096,3))
    return x, d, cc, q, exterior


@pytest.fixture(scope="module")
def lattice(synthetic):
    x,d,cc,_,_ = synthetic
    return kernel841.discretize(x,d,cc,step=160.,radius=1280.,cap=3.,**PARAMS)


def reference_kernel(p,q):
    # Independent anisotropic distance convention in XYZ units.
    scaled = (p[:,None,:]-q[None,:,:]) / np.array([768.,768.,1536.])
    h = np.sqrt(3.*np.sum(scaled**2,axis=2))
    return (1.+h)*np.exp(-h)


def test_positive_variance_and_anisotropic_predictions(synthetic):
    x,d,cc,q,_ = synthetic
    matrix = reference_kernel(x,x) + np.diag(.5*np.clip((.90/cc)**8,.25,8.))
    assert np.linalg.eigvalsh(matrix)[0] >= .125-1.e-12
    assert np.linalg.cond(matrix) < 100.
    oracle = np.linalg.solve(matrix,d)
    f = kernel841.krige(x,d,cc,**PARAMS)
    for points in (x,q):
        np.testing.assert_allclose(f(points), reference_kernel(points,x)@oracle,
                                   rtol=0.,atol=2.e-12)
    assert f(q[:0]).shape == (0,3)


def test_one_robust_pass_matches_explicit_leave_one_out(synthetic):
    x,d,cc,q,_ = synthetic
    d = d.copy()
    d[10] += np.array([5.,-4.,3.])
    noise = .5*np.clip((.90/cc)**8,.25,8.)
    K = reference_kernel(x,x)
    C = K + np.diag(noise)
    loo = np.zeros_like(d)
    for i in range(len(x)):
        use = np.arange(len(x)) != i
        loo[i] = d[i] - K[i,use] @ np.linalg.solve(C[np.ix_(use,use)],d[use])
    e = np.linalg.norm(loo,axis=1)
    inflation = np.maximum(1.,e/(2.5*np.median(e)+1.e-6))**2
    assert inflation[10]>20.
    oracle = np.linalg.solve(K+np.diag(noise*inflation),d)
    f = kernel841.krige(x,d,cc,robust=1,**PARAMS)
    np.testing.assert_allclose(f(q[:64]), reference_kernel(q[:64],x)@oracle,
                               rtol=0.,atol=5.e-12)


def test_lattice_160_vs_continuous(synthetic,lattice):
    x,d,cc,q,ext = synthetic
    f = kernel841.krige(x,d,cc,**PARAMS)
    assert lattice.spacing == 160.
    assert lattice.diagnostics["variation_scale"] == 1.
    assert lattice.diagnostics["effective_cap"] == 3.
    for a,limits in [(x,(.0006,.0016,.0030)),(q,(.0001,.0004,.0025)),(ext,(.00001,.0002,.0025))]:
        value,s = lattice.predict(a,return_support=True)
        raw = f(a)
        # Isolate only interpolation error. This fixture never reaches the cap.
        assert np.linalg.norm(raw,axis=1).max() < .75*lattice.cap
        active = s>0
        assert active.any()
        err = np.linalg.norm(value-raw*s[:,None],axis=1)
        assert (np.quantile(err[active],[.5,.9,1.]) < limits).all()


def test_padding_and_spline_boundary_fallback(synthetic,lattice):
    x,d,cc,q,ext = synthetic
    f = kernel841.krige(x,d,cc,**PARAMS)
    # The mirror prefilter needs no mirror reads here: even the furthest
    # possibly supported point is three or more knots inside the lattice.
    high = np.asarray(lattice.coeff.shape[:3])-1
    lower = (x.min(0)-lattice.radius)/lattice.spacing - lattice.origin
    upper = (x.max(0)+lattice.radius)/lattice.spacing - lattice.origin
    assert np.all(lower>=3.-1.e-12) and np.all(high-upper>=3.-1.e-12)
    idx = np.rint(q/lattice.spacing-lattice.origin)
    knots = (idx+lattice.origin)*lattice.spacing
    value,s = lattice.predict(knots,True)
    np.testing.assert_allclose(value,f(knots)*s[:,None],rtol=0.,atol=2.e-12)
    pts = np.vstack((ext, lattice.origin*lattice.spacing,
                     (lattice.origin+high)*lattice.spacing))
    beyond = cKDTree(np.unique(x,axis=0)).query(pts,k=[3],workers=1)[0][:,0]>=lattice.radius
    assert beyond.sum()>2000
    res,s = lattice.predict(pts,True)
    assert not np.any(s[beyond]) and not np.any(res[beyond])
    restored = load(json.loads(json.dumps(lattice.to_dict(),allow_nan=False)))
    np.testing.assert_array_equal(restored.predict(pts),res)
    np.testing.assert_allclose(restored.inverse(restored.forward(pts)),pts,atol=1.e-8,rtol=0.)


def test_reject_bad_coordinates_confidence_and_scales(synthetic):
    x,d,cc,_,_ = synthetic
    for input_x,input_d,input_cc in ((x+np.nan,d,cc),(x,d+np.inf,cc),(x,d,cc+np.nan),
                                      (x,d,np.zeros_like(cc)),(x,d,cc[:-1]),(x,d[:-1],cc)):
        with pytest.raises(ValueError):
            kernel841.krige(input_x,input_d,input_cc,**PARAMS)
    for update in ({"nugget":0.},{"length":-1.},{"zscale":0.},{"robust":5}):
        with pytest.raises(ValueError):
            kernel841.krige(x,d,cc,**{**PARAMS,**update})


def test_input_validation_before_cholesky(synthetic,monkeypatch):
    x,d,cc,_,_ = synthetic
    def disallow(*args,**kwargs):
        raise AssertionError("Invalid options reached the linear solver")
    monkeypatch.setattr(kernel841,"cho_factor",disallow)
    for field in ("length","nugget","zscale","power"):
        for value in (np.nan,np.inf,-np.inf):
            with pytest.raises(ValueError):
                kernel841.krige(x,d,cc,**{**PARAMS,field:value})
    for field in ("step","radius","cap"):
        for value in (np.nan,np.inf,0.,-1.):
            with pytest.raises(ValueError):
                kernel841.discretize(x,d,cc,**{**PARAMS,field:value})
    with pytest.raises(ValueError):
        kernel841.krige(x[:0],d[:0],cc[:0])
    with pytest.raises(ValueError):
        kernel841.krige(x,d,cc,robust=1.5)
