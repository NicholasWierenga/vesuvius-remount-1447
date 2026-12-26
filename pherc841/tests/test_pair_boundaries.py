"""Independent tiny categorical boundary cases. No model parameters or image input."""
from types import SimpleNamespace

import numpy as np
import pytest

from nonlinear_labels import pull_labels
from fast_labels import pull_fitted
from paired_labels841 import F0_SHAPE, iter_pairs, pull_pair


class Affine:
    """Small positive-scale map on XYZ, with an exact zero prior curvature bound."""
    control = np.empty((0, 3))

    def __init__(self, bias, divisor=1.):
        self.bias = np.asarray(bias, dtype=float)
        self.divisor = float(divisor)
        self._f_to_d = self

    def __call__(self, xyz):
        return np.asarray(xyz, dtype=float)/self.divisor + self.bias

    inverse = __call__

    def interval_norm(self, gaps):
        return 0.


class Pair(Affine):
    def __init__(self, off, alt, divisor=1.):
        super().__init__(alt, divisor)
        self.prior = Affine(off, divisor)
        # The only difference is a constant, so the candidate curvature is also zero.
        self.field = SimpleNamespace(coeff=np.zeros((3,3,3,3)), support=np.zeros((3,3,3)),
                                     spacing=160., step=100., shrink=1., cap=3.)


@pytest.mark.parametrize("direct", (True, False))
@pytest.mark.parametrize("read_limit", (1, 128))
def test_independent_crop_mask_sentinel_and_background(direct, read_limit):
    base = np.array([105., 98., 130.])  # XYZ survey coordinate, synthetic
    crop = np.ma.array([0,-9,99,4,0,0,7],mask=[0,0,1,0,0,0,0],dtype=np.int16).reshape(1,1,-1)
    result = pull_pair(crop, Pair(base-[1,0,0],base), (0,0,0), (1,1,9),
                       source_origin_zyx=base[::-1].astype(int),ignore_value=-9,
                       read_limit=read_limit,direct=direct)
    for field, expected in (
        ("official", [0,0,0,0,4,0,0,7,0]),
        ("candidate",[0,0,0,4,0,0,7,0,0]),
        ("official_valid", [0,1,0,0,1,1,1,1,0]),
        ("candidate_valid",[1,0,0,1,1,1,1,0,0]),
        ("common", [0,0,0,0,1,1,1,0,0]),
        ("changed",[0,0,0,0,1,0,1,0,0])):
        np.testing.assert_array_equal(getattr(result,field).ravel(),expected)
    assert result.stats["common"]==3 and result.stats["changed_on_common"]==2
    assert result.stats["official_valid"]==result.stats["candidate_valid"]==5


@pytest.mark.parametrize("direct", (True,False))
@pytest.mark.parametrize("dtype", (np.bool_,np.uint8,np.int16))
def test_ignore_zero_optional(direct,dtype):
    a=np.array([0,1,0,0,1],dtype=dtype).reshape(1,1,5)
    m=Pair([0,0,0],[1,0,0])
    opts=dict(source_origin_zyx=(0,0,0),direct=direct)
    all_values=pull_pair(a,m,(0,0,0),(1,1,5),**opts)
    ignore_zeros=pull_pair(a,m,(0,0,0),(1,1,5),ignore_value=0,**opts)
    assert all_values.common.sum()==4 and all_values.changed.sum()==3
    assert not ignore_zeros.common.any() and not ignore_zeros.changed.any()
    np.testing.assert_array_equal(ignore_zeros.candidate_valid.ravel(),[1,0,0,1,0])
    np.testing.assert_array_equal(ignore_zeros.official_valid.ravel(),[0,1,0,0,1])


@pytest.mark.parametrize("axis",(0,1,2))
@pytest.mark.parametrize("direct",(True,False))
def test_half_open_native_crop(axis,direct):
    shape=np.ones(3,dtype=int)
    shape[axis]=3
    shape_out=shape.copy();shape_out[axis]+=1
    source=np.array([0,7,9],np.uint8).reshape(tuple(shape))
    offset=np.zeros(3)
    offset[2-axis]=-.5
    result=pull_pair(source,Pair(offset,offset+np.eye(3)[2-axis]),(0,0,0),shape_out,
                     source_origin_zyx=(0,0,0),direct=direct)
    np.testing.assert_array_equal(result.official_valid.ravel(),[1,1,1,0])
    np.testing.assert_array_equal(result.candidate_valid.ravel(),[1,1,0,0])
    np.testing.assert_array_equal(result.official.ravel(),[0,7,9,0])
    np.testing.assert_array_equal(result.changed.ravel(),[1,1,0,0])


def test_f2_padded_last_row_and_tiled_union():
    # F2 last Z center with full F0 support is index 3779.
    a=np.arange(16,dtype="uint16").reshape(4,2,2)
    bias=np.array([-.375,-.375,-3778.375])
    m=Pair(bias,bias,divisor=4.)
    opts=dict(level=2,source_origin_zyx=(0,0,0))
    r=pull_pair(a,m,(3778,0,0),(4,2,2),**opts)
    assert r.common[:2].all() and not r.common[2:].any()
    assert not r.changed.any()
    for region,t in iter_pairs(a,m,(3778,0,0),(4,2,2),tile_zyx=(2,2,1),**opts):
        for name in ("official","candidate","official_valid","candidate_valid","common","changed"):
            np.testing.assert_array_equal(getattr(t,name),getattr(r,name)[region])


@pytest.mark.parametrize("path",("paired_direct","paired_bounded","single_direct","single_fast"))
def test_immediate_predecessor_of_half(path):
    # This float is strictly below 1/2, but adding 1/2 and rounding to
    # float64 produces 1.0. The one-voxel crop must still admit index 0.
    below=np.nextafter(.5,0.)
    a=np.zeros((1,1,1),dtype=np.uint8)
    m=Pair([below]*3,[below]*3)
    if path.startswith("paired"):
        out=pull_pair(a,m,(0,0,0),(1,1,1),source_origin_zyx=(0,0,0),direct=path=="paired_direct")
        assert out.common.item() and not out.changed.item()
        assert out.official.item()==out.candidate.item()==0
    else:
        p=(a,m,(0,0,0),(1,1,1))
        labels=(pull_labels(*p,image_shape0_zyx=F0_SHAPE) if path=="single_direct"
                else pull_fitted(*p,image_shape0_zyx=F0_SHAPE)[0])
        assert labels.valid.item() and labels.labels.item()==0


@pytest.mark.parametrize("direct", (True, False))
def test_sparse_zarr_explicit_unknown_vs_stored_background(direct):
    zarr=pytest.importorskip("zarr")
    with zarr.config.set({"async.concurrency":1,"threading.max_workers":1}):
        a=zarr.create_array(store=zarr.storage.MemoryStore(),shape=(1,1,6),
                            chunks=(1,1,2),dtype="u1",fill_value=255)
        a[0,0,:2]=[0,5]
        a[0,0,4:]=[2,0]
        args=(a,Pair([0,0,0],[1,0,0]),(0,0,0),(1,1,6))
        opts=dict(source_origin_zyx=(0,0,0),direct=direct)
        for sentinel in (None,0):
            with pytest.raises(zarr.errors.ChunkNotFoundError):
                pull_pair(*args,ignore_value=sentinel,**opts)
        out=pull_pair(*args,ignore_value=255,**opts)
    np.testing.assert_array_equal(out.official_valid.ravel(),[1,1,0,0,1,1])
    np.testing.assert_array_equal(out.candidate_valid.ravel(),[1,0,0,1,1,0])
    np.testing.assert_array_equal(out.common.ravel(),[1,0,0,0,1,0])
    np.testing.assert_array_equal(out.changed.ravel(),[1,0,0,0,1,0])
    assert out.official[0,0,0]==out.candidate[0,0,4]==0
