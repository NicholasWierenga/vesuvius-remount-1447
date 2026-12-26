"""Closed-form and synthetic-array unit checks. No image or model files."""
import numpy as np
import pytest

from . import profile_check as pf
from .synthetic import D_CENTER, F_CENTER, RATIO, ROT, U, V, N, map_full, exact, synth_case


def test_full_map_and_spacing():
    calls=[]
    def curved(x):
        calls.append(x.copy())
        out=map_full(x)
        out[:,0]+=.014*((x-D_CENTER)@N)**2
        return out
    d,f,n=pf.grids(D_CENTER,U,V,N,curved)
    assert len(calls)==1 and calls[0].shape==(297,3)
    assert d.shape==(33,9,3) and f.shape==(49,33,9,3)
    np.testing.assert_allclose(d[16,4],D_CENTER)
    np.testing.assert_allclose(d[18,4]-d[16,4],N)
    np.testing.assert_allclose(d[16,5]-d[16,4],2*U)
    np.testing.assert_allclose(d[16,7]-d[16,4],2*V)
    np.testing.assert_allclose(f[24,16,4],F_CENTER)
    np.testing.assert_allclose(n,ROT@N,atol=1e-12)
    expected=(curved(d.reshape(-1,3)).reshape(d.shape)-1.5)/4
    np.testing.assert_allclose(f[24],expected)
    np.testing.assert_allclose(f[0],expected-12*n)
    np.testing.assert_allclose(f[-1],expected+12*n)
    np.testing.assert_allclose(f[25,0,8]-f[24,0,8],.5*n)


def test_map_normal_signed_even_if_basis_is_left_handed():
    d0,f0,n0=pf.grids(D_CENTER,U,V,N,map_full)
    d1,f1,n1=pf.grids(D_CENTER,U,V,-N,map_full)
    np.testing.assert_allclose(n1,-n0)
    np.testing.assert_allclose(d1,d0[::-1])
    np.testing.assert_allclose(f1,f0[::-1,::-1])
    assert np.isclose(np.linalg.norm(f0[24,18,4]-f0[24,16,4])*pf.F2_UM,pf.D_UM)


def test_scalar_interpolation_in_zyx_and_missing_support():
    z,y,x=np.indices((4,5,6))
    image=(x+8*y+48*z).astype(np.uint8)
    pixels=np.array([[1.25,2.,.5],[5,4,3],[0,0,0],[-1,0,0],[6,0,0],[np.nan,2,2]])
    origin=np.array([13,2,31])
    values=pf.sample(image,pixels+origin,origin)
    np.testing.assert_allclose(values[:3],[41.25,181,0])
    assert np.isnan(values[3:]).all()
    lo,hi=pf.support_bounds(pixels[:1]+origin)
    np.testing.assert_array_equal(lo,[14,4,31])
    np.testing.assert_array_equal(hi,[15,4,32])
    valid=np.ones_like(image,bool)
    valid[1,2,2]=False
    mask=pf.sample(image,pixels,valid=valid)
    assert np.isnan(mask[0])
    data=image.astype(float)
    data[1,2,2]=np.nan
    assert np.isnan(pf.sample(data,pixels[:1])[0])
    assert pf.sample(data,[1.,2.,1.])==65


@pytest.mark.parametrize("lag",[-1.75,-.75,0.,.75,1.75])
def test_resampled_signed_displacement(lag):
    d,f,n=synth_case(lag,gain=.55,noise=4.)
    r=pf.score(d,f)
    assert r["status"]=="ok" and abs(r["lag_f2"]-lag)<.10
    assert np.isclose(r["lag_um"],r["lag_f2"]*9.612)
    assert pf.center_score(d,f[24])["center_r"]==r["center_r"]
    assert r["peak_r"]>=r["center_r"]


def test_invalid_geometry():
    with pytest.raises(ValueError):
        pf.grids(D_CENTER,U,U,N,map_full)
    with pytest.raises(ValueError):
        pf.grids(D_CENTER,U,V,N,lambda x:np.zeros_like(x))
    with pytest.raises(ValueError):
        pf.score(np.zeros((33,9)),np.zeros((47,33,9)))


def test_static_score_kept_when_search_unavailable():
    d,f=exact(.75)
    baseline=pf.score(d,f)
    f[1,1,1]=np.nan
    r=pf.score(d,f)
    assert r["status"]=="missing_search" and r["lag_f2"] is None
    assert r["center_r"]==baseline["center_r"]
    f[24,1,1]=np.nan
    r=pf.score(d,f)
    assert r["center_status"]=="missing_center" and r["center_r"] is None


def test_polarity_and_contrast():
    d,f=exact(0.)
    a=pf.score(d,2*f+np.arange(9))
    b=pf.score(d,255-f)
    assert a["center_r"]==pytest.approx(1.)
    assert b["center_r"]==pytest.approx(-1.)
    assert b["status"]=="nonpositive_center" and b["lag_f2"] is None
    assert pf.score(d,f*.01)["status"]=="target_contrast"
    assert pf.score(d*0,f)["status"]=="source_contrast"


def test_local_agreement_and_multipeak():
    d,f=exact(0.)
    f[:,:,6:]=exact(2.5)[1][:,:,6:]
    assert pf.score(d,f)["status"]=="ray_disagreement"
    for period in (6.,8.,10.,12.):
        r=pf.score(*exact(period,period))
        assert r["center_r"]>.999 and r["lag_f2"] is None
        assert r["status"] in ("ambiguous","boundary")


def test_finite_search_cannot_identify_a_sheet():
    r=pf.score(*exact(20.,20.))
    # Deliberate falsification: a nominal pass for an identical, distant repeat.
    assert r["status"]=="ok" and abs(r["lag_f2"])<.01


def test_far_and_boundary_peaks():
    d,f=exact(0.)
    # Nonnegative center, stronger competing copy well outside the tolerated shift.
    f[24]=.5*d+.5*np.roll(d,2,axis=0)
    f[32]=d
    r=pf.score(d,f)
    assert r["status"]=="outside_local" and r["peak_grid_f2"]==4 and r["lag_f2"] is None
    f[32]=np.roll(d,2,axis=0)
    f[-1]=d
    assert pf.score(d,f)["status"]=="boundary"
