"""Synthetic trilinear support and shared-boundary falsification checks."""
from itertools import product
import math
import numpy as np
import pytest
from . import positive as ps
from .mask_control import run
from . import profile_check as pc
from .synthetic import D_CENTER,U,V,N,map_full,volume_pair


def exact_oracle(volume, point):
    """Explicit axis weights. Integer positions have one strictly positive tap."""
    x,y,z=point
    if any(not (math.isfinite(i) and 0<=i<=n-1) for i,n in zip(point,volume.shape[::-1])):
        return ps.OUTSIDE
    axes=[]
    for i in (z,y,x):
        lower=math.floor(i)
        fraction=i-lower
        axes.append([(j,w) for j,w in ((lower,1-fraction),(lower+1,fraction)) if w>0])
    values=[volume[tuple(q[0] for q in coords)] for coords in product(*axes)]
    if not all(map(math.isfinite,values)):
        return ps.NONFINITE
    return ps.POSITIVE if min(values)>0 else ps.NONPOSITIVE


def test_positive_profiles_and_texture():
    d,f,_=pc.grids(D_CENTER,U,V,N,map_full)
    a,b=volume_pair(1.25,gain=.55,noise=4.)
    assert ps.all_positive(a,d) is True
    assert ps.all_positive(b,f[24]) is True
    assert ps.all_positive(b,f) is True
    pos=np.moveaxis(np.mgrid[3:12,5:22,2:19],0,-1)+.25
    assert ps.tap_status(a,pos).shape==(9,17,17) and ps.all_positive(a,pos)
    a[19,22,12]=0
    assert not ps.all_positive(a,pos)


def test_interpolated_positive_can_contain_zero():
    vol=np.full((3,4,5),12,np.uint8)
    vol[1,1,1]=0
    q=[.5,.5,.5]
    assert pc.sample(vol,q)==10.5
    assert ps.tap_status(vol,q)==ps.NONPOSITIVE
    assert not ps.all_positive(vol,q)
    assert ps.all_positive(vol,[.5,.5,0.])
    # A tiny but positive weight must not be rounded away by threshold logic.
    tiny=np.nextafter(0.,1.)
    assert not ps.all_positive(vol,[tiny,tiny,tiny])


def test_edge_integer_coordinates_and_empty_queries():
    a=np.zeros((3,4,7),np.uint8)
    a[-1,-1,-1]=1
    a[0,0,0]=1
    assert ps.all_positive(a,[[6,3,2],[0,0,0]])
    assert not ps.all_positive(a,np.empty((0,3)))
    assert ps.tap_status(a,[6,3,np.nextafter(2.,0.)])==ps.NONPOSITIVE
    assert ps.tap_status(a,[np.nextafter(6.,9.),3,2])==ps.OUTSIDE
    assert ps.tap_status(a,[0,0,np.nextafter(0.,-1.)])==ps.OUTSIDE
    assert ps.tap_status(a,[np.nan,1,1])==ps.OUTSIDE


def test_nonfinite_and_negative_taps():
    a=np.ones((3,4,7),float)
    a[1,1,1]=-1.
    a[2,1,1]=np.nan
    assert ps.tap_status(a,[1,1,1])==ps.NONPOSITIVE
    assert ps.tap_status(a,[1,1,1.1])==ps.NONFINITE
    assert ps.all_positive(a,[1,0,1.5])


def test_native_offsets_and_zyx_chirality():
    a=np.ones((4,5,6),np.uint8)
    a[3,2,1]=0
    q=np.array([[1,2,3],[3,2,1],[1.01,2.2,2.7],[1,2,2]])
    origin=np.array([1340,1890,16580])
    out=ps.tap_status(a,q+origin,origin)
    np.testing.assert_array_equal(out,[ps.NONPOSITIVE,ps.POSITIVE,ps.NONPOSITIVE,ps.POSITIVE])


def test_mixed_oracle():
    rng=np.random.default_rng(84164)
    vol=rng.choice([0.,1.,2.,3.,-1.,np.nan],size=(6,8,9),p=[.12,.2,.29,.32,.04,.03])
    pts=rng.uniform([-.05,-.05,-.05],[8.05,7.05,5.05],size=(30,50,3))
    pts[0:10]=np.rint(pts[:10])
    pts[10:20,:,2]=np.rint(pts[10:20,:,2])
    actual=ps.tap_status(vol,pts)
    expected=np.asarray([exact_oracle(vol,q) for q in pts.reshape(-1,3)]).reshape(30,50)
    np.testing.assert_array_equal(actual,expected)


def test_undetected_slab_beyond_center():
    v=np.ones((64,)*3,np.uint8)
    _,target,_=pc.grids([32]*3,*np.eye(3),lambda xyz:4*xyz+1.5)
    v[17,:,:]=0
    assert ps.all_positive(v,target[24])
    assert not ps.all_positive(v,target)
    assert not ps.all_positive(np.zeros_like(v),target)


def test_boundary_confound():
    result=run()
    assert result["mask_edge"]["status"]=="ok"
    assert result["mask_edge"]["center_r"]>.999
    assert result["mask_edge"]["lag_f2"]==0.
    for key in ("D","F_center","F_search"):
        assert result[key]["nonpositive"]>0 and not result[key]["passing"]
        assert result[key]["outside"]==0
    assert result["positive_unmasked"]
    assert result["constant_unmasked"]["status"]=="source_contrast"


def test_input_rejection():
    with pytest.raises(ValueError):
        ps.all_positive(np.ones((2,2)),[0,0,0])
    with pytest.raises(ValueError):
        ps.all_positive(np.ones((2,2,2)),[0,0,0],[np.inf,1,1])
    with pytest.raises(ValueError):
        ps.all_positive(np.ones((2,2,2)),[0,0])


def test_slab_and_positive_pedestal_controls():
    from .adhoc_positive_qa import controls
    rows = {r["case"]: r for r in controls()}
    assert rows["zero_slab"]["strict_lag"] == "support"
    assert rows["positive_edge"]["strict_lag"] == "ok"
    assert rows["hop_8"]["strict_lag"] == "ambiguous"
    assert rows["hop_20"]["strict_lag"] == "ok"
