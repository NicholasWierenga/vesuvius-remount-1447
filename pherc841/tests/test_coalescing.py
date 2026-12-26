"""Independent synthetic coalescing checks for the paired transfer."""
from __future__ import annotations

import math
import json
from types import SimpleNamespace

import numpy as np
import pytest

from paired_labels841 import D0_SHAPE, iter_pairs, pull_pair


class StrictSparse:
    """Log unpadded ZYX slices. Never materialize a real source or the whole volume."""
    def __init__(self,limit,*,dtype="u4",shape=D0_SHAPE,virtual=False,masked=False):
        self.dtype=np.dtype(dtype)
        self.shape=shape
        self.limit=limit
        self.virtual=virtual
        self.masked=masked
        self.calls=[]

    def __array__(self,*args,**kwargs):
        raise AssertionError("Whole source was materialized")

    def __getitem__(self,box):
        assert isinstance(box,tuple) and len(box)==3
        assert all(isinstance(s,slice) and s.step is None and 0<=s.start<s.stop<=n
                   for n,s in zip(self.shape,box))
        dims=tuple(s.stop-s.start for s in box)
        volume=math.prod(dims)
        assert 0<volume<=self.limit
        self.calls.append((tuple((s.start,s.stop) for s in box),volume))
        if self.virtual:
            return np.broadcast_to(np.array(7,dtype=self.dtype),dims)
        assert volume<=65536
        z,y,x=np.ogrid[box]
        data=((x+100*y+10000*z)%251).astype(self.dtype)
        if self.masked:
            return np.ma.array(data,mask=(data==2))
        return data

    def verify(self,result):
        info=result.stats
        assert info["source_reads"]==len(self.calls)
        assert info["source_voxels"]==sum(n for box,n in self.calls)
        for tag in ('official','candidate'):
            values=getattr(result,tag)
            valid=getattr(result,tag+'_valid')
            assert tuple(values.shape)==tuple(info['shape_zyx'])
            assert values.dtype==self.dtype and valid.dtype==bool
            assert info[tag+'_valid']==int(valid.sum())
        assert info['common']==int(result.common.sum()) and info['changed_on_common']==int(result.changed.sum())
        assert json.loads(json.dumps(info,allow_nan=False))==info


def model(shift):
    return SimpleNamespace(prior=SimpleNamespace(inverse=lambda p:p),inverse=lambda p:p+shift)


@pytest.mark.parametrize("limit,calls,total",[(1,5,5),(2,2,4),(3,1,3)])
def test_duplicate_voxel_across_median(limit,calls,total):
    labels=StrictSparse(limit)
    result=pull_pair(labels,model(0),(0,0,0),(1,1,3),read_limit=limit,direct=True)
    labels.verify(result)
    assert (len(labels.calls),result.stats['source_voxels'])==(calls,total)
    assert result.common.all() and not result.changed.any()
    assert result.official.ravel().tolist()==[0,1,2]


@pytest.mark.parametrize("limit,side,calls,volume",[
    (2**21,128,1,2**21),(2**21,129,2,2),(2**24,256,1,2**24),(2**24,257,2,2)])
def test_read_limit_cliff_without_allocating_dataset(limit,side,calls,volume):
    labels=StrictSparse(limit,dtype="u8",virtual=True)
    result=pull_pair(labels,model(side-1),(0,0,0),(1,1,1),read_limit=limit,direct=True)
    labels.verify(result)
    assert (result.stats['source_reads'],result.stats['source_voxels'])==(calls,volume)
    assert result.official.item()==result.candidate.item()==7


@pytest.mark.parametrize("size,limit,expected",[(8,1,1024),(64,32768,16),(64,2**21,2)])
def test_max_patch_and_widely_separated_lattices(size,limit,expected):
    labels=StrictSparse(limit,virtual=True)
    result=pull_pair(labels,model((7100,7100,19000)),(0,0,0),(size,)*3,read_limit=limit,direct=True)
    labels.verify(result)
    assert result.common.all() and result.stats['source_reads']==expected
    assert result.stats['source_voxels']==2*size**3


def test_clipped_different_validity_and_ignored_classes():
    labels=StrictSparse(3,shape=(1,1,4),masked=True)
    r=pull_pair(labels,model((1,0,0)),(0,0,-1),(1,1,6),source_origin_zyx=(0,0,0),
                ignore_value=3,read_limit=3,direct=True)
    labels.verify(r)
    assert r.official_valid.ravel().tolist()==[False,True,True,False,False,False]
    assert r.candidate_valid.ravel().tolist()==[False,True,False,False,False,False]
    assert r.changed.sum()==1 and r.official.ravel()[1]==0


def test_single_tile_limit_is_not_shared_across_tiles():
    labels=StrictSparse(8)
    pairs=list(iter_pairs(labels,model(0),(0,0,0),(1,1,8),tile_zyx=(1,1,4),read_limit=8,direct=True))
    assert len(labels.calls)==len(pairs)==2
    assert all(p.stats['source_reads']==1 for _,p in pairs)


@pytest.mark.parametrize("limit",[0,-1,2**24+1])
def test_limit_rejected_before_any_read(limit):
    labels=StrictSparse(1)
    with pytest.raises(ValueError):pull_pair(labels,model(0),(0,0,0),(1,1,1),read_limit=limit,direct=True)
    assert not labels.calls


def test_fully_outside_needs_no_reads():
    labels=StrictSparse(1)
    r=pull_pair(labels,model(0),(-2,-2,-2),(1,1,1),read_limit=1,direct=True)
    labels.verify(r)
    assert not r.common.any() and not labels.calls


@pytest.mark.parametrize("defect",["short","dtype"])
def test_return_shape_and_type_checked(defect):
    class Broken(StrictSparse):
        def __getitem__(self,box):
            arr=super().__getitem__(box)
            return arr[:-1] if defect=="short" else arr.astype('f8')
    with pytest.raises(ValueError,match="short or type"):
        pull_pair(Broken(8),model(0),(0,0,0),(2,2,2),direct=True)


@pytest.mark.parametrize("shape,origin,level",[
    ((0,1,1),None,0),((65,64,64),None,0),((1,1,1),(-1,0,0),0),
    ((1,1,1),(1,0,0),0),((1,1,1),None,1)])
def test_shape_origin_level_before_any_read(shape,origin,level):
    labels=StrictSparse(1)
    with pytest.raises(ValueError):
        pull_pair(labels,model(0),(0,0,0),shape,source_origin_zyx=origin,level=level,direct=True)
    assert not labels.calls



class SyntheticTransform:
    control=np.zeros((1,3))
    def __call__(self,xyz):return xyz+.5
    def interval_norm(self,gap):return 0.


class BoundedModel:
    field=SimpleNamespace(coeff=np.zeros((2,2,2,3)),support=np.ones((2,2,2)),cap=1.,
                          shrink=1.,spacing=160.,step=160.)
    prior=SimpleNamespace(_f_to_d=SyntheticTransform(),inverse=lambda p:p+.5)
    def inverse(self,xyz):return xyz+np.array([32.5,2.5,3.5])


@pytest.mark.parametrize("level",[0,2])
def test_bounded_and_direct_agree_at_border_cases(level):
    m=BoundedModel()
    results=[]
    for direct in [False,True]:
        reader=StrictSparse(31)
        rec=pull_pair(reader,m,(2,3,4),(3,4,5),level=level,direct=direct,read_limit=31)
        reader.verify(rec)
        assert rec.stats['mode']==('direct' if direct else 'bounded')
        results.append(rec)
    a,b=results
    for name in ('official','candidate','official_valid','candidate_valid','changed'):
        np.testing.assert_array_equal(getattr(a,name),getattr(b,name))


def test_f2_outer_partial_bin_is_not_a_valid_center():
    reader=StrictSparse(40)
    fixed=lambda pts: np.zeros_like(pts)
    m=SimpleNamespace(prior=SimpleNamespace(inverse=fixed),inverse=fixed)
    r=pull_pair(reader,m,(3779,0,0),(2,1,1),level=2,read_limit=40)
    reader.verify(r)
    assert r.common.ravel().tolist()==[True,False]


def test_u64_masked_values_and_valid_zero():
    source=StrictSparse(3,dtype='u8')
    r=pull_pair(source,model(0),(0,0,0),(1,1,3),ignore_value=2,direct=True,read_limit=3)
    source.verify(r)
    assert r.common.ravel().tolist()==[True,True,False]
    assert r.official.ravel().tolist()==[0,1,0]
