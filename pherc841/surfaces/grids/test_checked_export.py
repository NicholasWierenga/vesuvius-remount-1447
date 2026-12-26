"""Tests for optional near-R2 custom serialization. No downloads or trial models."""
from dataclasses import replace
import json
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

if __package__:
    from . import checked_export as checked
    from . import grid841 as grid
    from . import deploy
    from ._offline_test import helpers as _helpers
    from .transfer841 import read_tifxyz
else:
    import checked_export as checked
    import grid841 as grid
    import deploy
    from _offline_test import helpers as _helpers
    from transfer841 import read_tifxyz


FRAME = checked.FrameDeclaration(
    source_id="20250821151531", target_id="20260319124803",
    source_level=0, target_level=0, source_order="XYZ", target_order="XYZ",
    source_units="voxel", target_units="voxel", source_pitch_um=9.366, target_pitch_um=2.403,
)


@pytest.fixture(scope="module")
def references():
    cache = grid.configured_cache()
    folder = _helpers()
    if cache is None or not (cache / "D0.zarray").exists():
        pytest.skip("Requires a verified offline geometry cache and trusted shared helpers")
    deploy.reference_transform("atlas-297",folder)
    import pair841 as r
    import controls841 as c
    maps={
        "full-r2":r.prior,
        "atlas-297":lambda x:c.evaluate(c.ATLAS,x),
        "r2-affine":lambda x:r.prior(x,affine=True),
        "yuichi-affine":lambda x:c.evaluate(c.YUICHI,x),
        "hagh-affine":lambda x:c.evaluate(c.HAGH,x),
    }
    return cache,folder,maps


@pytest.mark.parametrize("replacements",[
    {"source_id":grid.F_ID,"target_id":grid.D_ID},
    {"target_level":2}, {"source_level":True}, {"target_pitch_um":9.612},
    {"target_order":"ZYX"}, {"source_order":"Y X Z"}, {"target_units":"micrometer"},
])
def test_mislabeled_frame_before_model_call(tmp_path,replacements):
    def not_called(x):
        raise AssertionError("Model should not be invoked")
    out=tmp_path/"unused"
    with pytest.raises(checked.UnsupportedTransform,match="ABSTAIN"):
        checked.checked_export(grid.SEGMENTS[0],out,model=SimpleNamespace(forward=not_called),
                               model_id="bad-frame",declaration=replace(FRAME,**replacements),
                               cache=tmp_path,helper_dir=tmp_path)
    assert not out.exists()


def test_median_boundary():
    x=np.zeros((330,3))
    y=x.copy()
    y[:,1]=40
    assert checked._shift(y,x,"test")==10
    y[:,1]+=1.e-8
    with pytest.raises(checked.UnsupportedTransform,match="median shift"):
        checked._shift(y,x,"test")


def test_orientation():
    x=np.array([[0.,1,0],[1,0,0],[0,0,1],[0,0,0]])
    assert np.allclose(checked._orientation(x,x),1)
    for y in (x[:,[1,0,2]],x*[1,-1,-1],x[:,[2,0,1]],np.zeros_like(x)):
        with pytest.raises(checked.UnsupportedTransform):
            checked._orientation(y,x)


@pytest.mark.parametrize("segment",grid.SEGMENTS)
def test_five_public_transforms(references,tmp_path,segment):
    cache,helpers,maps=references
    survey=deploy.load_survey(segment,cache)
    for tag,forward in maps.items():
        calls=[]
        def wrapped(points):
            calls.append(len(points))
            return forward(points)
        out=tmp_path/tag
        report,check=checked.checked_export(segment,out,model=SimpleNamespace(forward=wrapped),
                       model_id=tag, declaration=FRAME, cache=cache,helper_dir=helpers,batch=1536)
        assert check["landmarks"]["count"]==330 and max(calls)<=1536
        assert sum(calls)==330+survey.d_valid.sum()
        assert check["surface"]["minimum_normal_cosine"]>0
        assert check["surface"]["mapped"]==survey.d_valid.sum()
        assert report["supported"]>0
        assert json.loads((out/"plausibility.json").read_text())==check
        raw,_=read_tifxyz(out/"raw.tifxyz")
        supported,_=read_tifxyz(out/"supported.tifxyz")
        assert np.array_equal(grid.valid_xyz(raw),survey.d_valid)
        below=survey.d_valid & (raw[...,2]<0)
        assert below.sum()==report["negative_z"]
        assert (supported[below]==-1).all()
        assert np.array_equal(raw[survey.d_valid],forward(survey.d0[survey.d_valid].astype(float)).astype(np.float32))
        with np.load(out/"support.npz",allow_pickle=False) as side:
            assert np.array_equal(side["d0"],survey.d0)
            assert np.all(side["mapped"][below])


@pytest.mark.parametrize("scenario",["bad-shape","nan","reverse-r2","reverse-atlas","yxz-in",
    "zyx-in","yxz-out","zyx-out","level2","collapse","zero-support","landmarks-only",
    "grid-only","grid-yxz","grid-collapse","local-fold","all-invalid-domain"])
def test_abstention(references,tmp_path,scenario):
    cache,helpers,maps=references
    import pair841 as r
    import controls841 as c
    def wrong(points):
        is_landmarks=len(points)==330 and np.array_equal(points,r.FIT_D)
        y=r.prior(points)
        if scenario=="bad-shape": return y[:,:2]
        if scenario=="nan":
            y[0,0]=np.nan
            return y
        if scenario=="reverse-r2": return r.prior(points,inverse=True)
        if scenario=="reverse-atlas": return c.evaluate(c.ATLAS,points,inverse=True)
        if scenario=="yxz-in": return r.prior(points[:,[1,0,2]])
        if scenario=="zyx-in": return r.prior(points[:,::-1])
        if scenario=="yxz-out": return y[:,[1,0,2]]
        if scenario=="zyx-out": return y[:,::-1]
        if scenario=="level2": return (y+.5)/4-.5
        if scenario=="collapse": return np.broadcast_to([13000.,9000.,4000.],y.shape)
        if scenario=="zero-support" and not is_landmarks: return y-[0,0,20000.]
        if scenario=="landmarks-only" and is_landmarks: return y+[400,0,0]
        if scenario=="grid-only" and not is_landmarks: return y+[400,0,0]
        if scenario=="grid-yxz" and not is_landmarks: return y[:,[1,0,2]]
        if scenario=="grid-collapse" and not is_landmarks: return np.ones_like(y)*1234.
        if scenario=="local-fold" and not is_landmarks:
            y[500:525]=y[500:525][::-1]
        return y

    out=tmp_path/"must-not-exist"
    domain=None
    if scenario=="all-invalid-domain":
        domain=np.zeros(grid.GRID_SHAPES[grid.SEGMENTS[0]],bool)
    with pytest.raises(checked.UnsupportedTransform,match="ABSTAIN"):
        checked.checked_export(grid.SEGMENTS[0],out,model=SimpleNamespace(forward=wrong),model_id="fault",
                               declaration=FRAME,cache=cache,helper_dir=helpers,source_domain=domain)
    assert not out.exists()

