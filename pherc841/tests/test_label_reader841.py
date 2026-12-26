"""Synthetic label-reader regressions, including required unknown-vs-zero semantics.

Install next to nonlinear_labels.py or put the consumer package on PYTHONPATH.
No model file, CT, registration metadata, labels or data server are required.
"""
from __future__ import annotations

import numpy as np
import pytest
from nonlinear_labels import pull_labels, iter_label_tiles


class Identity:
    def inverse(self, xyz):
        return xyz.copy()


def pull(source, **kwargs):
    return pull_labels(source, Identity(), (0,0,0), source.shape,
                       image_shape0_zyx=source.shape, **kwargs)


def test_fully_masked_source_is_not_background_or_foreground():
    source = np.ma.array(np.full((3,3,3), 17, dtype="u1"), mask=True)
    result = pull(source, batch=5, read_limit=4)
    assert not result.valid.any()
    assert not result.has_foreground()
    assert not result.has_foreground([0,17])
    assert not result.labels.any()


@pytest.mark.parametrize("ignore", [None, 9, 0])
def test_mixed_class_zero_ignore_and_missing_in_repeated_tiles(ignore):
    raw = np.array([[[0, 0, 9, 9, 305, 305]]], "u2")
    mask = np.array([[[0, 1, 0, 1, 0, 1]]], bool)
    source = np.ma.array(raw,mask=mask)
    expected = ~mask
    if ignore is not None:
        expected &= raw!=ignore
    values=np.where(expected,raw,0).astype(raw.dtype)
    actual=pull(source,ignore_value=ignore,batch=3,read_limit=2)
    np.testing.assert_array_equal(actual.valid,expected)
    np.testing.assert_array_equal(actual.labels,values)
    assert actual.has_foreground([0]) == (ignore!=0)
    assert actual.has_foreground([9]) == (ignore!=9)
    assert actual.has_foreground([305])
    called,seen=np.zeros_like(raw),np.zeros(raw.shape,bool)
    for dest,patch,info in iter_label_tiles(source,Identity(),(0,0,0),source.shape,
                                            image_shape0_zyx=source.shape,tile_zyx=(1,1,2),
                                            ignore_value=ignore,read_limit=1):
        assert info is None
        called[dest]=patch.labels
        seen[dest]=patch.valid
    np.testing.assert_array_equal(called, values)
    np.testing.assert_array_equal(seen, expected)


def test_unmasked_array_class_zero_is_genuine():
    for source in [np.zeros((2,3,4),"u1"),np.ma.array(np.zeros((2,3,4),"u1"),mask=False)]:
        out=pull(source)
        assert out.valid.all() and out.has_foreground([0]) and not out.has_foreground()


def test_nonfinite_mapping_and_half_voxel_ties():
    class Map:
        def inverse(self, xyz):
            abscissa=np.array([-.50001,-.5,.49999,.5,1.5,2.49999,2.5,np.nan])
            return np.column_stack((abscissa[xyz[:,0].astype(int)],xyz[:,1],xyz[:,2]))
    ids=np.array([[[0,7,11]]],"i2")
    got=pull_labels(ids,Map(),(0,0,0),(1,1,8),image_shape0_zyx=(1,1,8),ignore_value=7)
    np.testing.assert_array_equal(got.valid.ravel(),[0,1,1,0,1,1,0,0])
    np.testing.assert_array_equal(got.labels.ravel(),[0,0,0,0,11,11,0,0])


def test_nearest_uses_full_level_two_center_and_xyz_order():
    class Record:
        def __init__(self):
            self.input=None
        def inverse(self,xyz):
            self.input=xyz.copy()
            return xyz
    model=Record()
    labels=np.zeros((20,20,20),"u2")
    labels[6,10,14]=701
    r=pull_labels(labels,model,(1,2,3),(1,1,1),image_shape0_zyx=labels.shape,level=2)
    np.testing.assert_array_equal(model.input,[[13.5,9.5,5.5]])
    assert r.valid.item() and r.labels.item()==701


def test_incomplete_reader_fails_closed():
    class Missing:
        shape=(3,3,3)
        dtype=np.dtype("u1")
        def __getitem__(self,key):
            raise FileNotFoundError("Toy categorical source is missing")
    with pytest.raises(FileNotFoundError):
        pull(Missing())


def test_reader_with_wrong_shape_is_rejected():
    class Short:
        shape=(3,3,3)
        dtype=np.dtype("u1")
        def __getitem__(self,key):
            return np.zeros((1,1,1),"u1")
    with pytest.raises(ValueError):
        pull(Short())
