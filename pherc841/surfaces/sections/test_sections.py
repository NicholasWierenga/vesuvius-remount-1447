"""Synthetic inputs only. No images, metadata or data readers are imported from a project."""
import csv
from dataclasses import replace
import json

import numpy as np
from PIL import Image
import pytest

from .phantom import phantoms
from .section_view import D_PITCH, _paint, _validate, d_grid, f2, render


def test_frames_and_physical_spacing():
    p=d_grid([77.25,81.75,52.625],[.8,.6,0],[0,0,1])
    assert p.shape==(33,41,3)
    np.testing.assert_allclose(p[16,20],[77.25,81.75,52.625])
    np.testing.assert_allclose(p[16,40]-p[16,0],[32,24,0])
    np.testing.assert_allclose(p[32,20]-p[0,20],[0,0,32])
    np.testing.assert_allclose(f2([1.5,5.5,9.5]),[0,1,2])
    np.testing.assert_allclose(f2([0,0,0]),[-.375]*3)
    with pytest.raises(ValueError,match="unit"):
        d_grid([1,2,3],[1,0,0],[1,0,0])
    with pytest.raises(ValueError,match="odd"):
        d_grid([1,2,3],[1,0,0],[0,1,0],(32,41))


def test_display_orientation_masks_and_no_clipping():
    rows = phantoms()
    shape = (33,41)
    checked = [_validate(s,shape) for s in rows]
    fig = _paint(rows,checked,shape,True)
    fig.canvas.draw()
    renderer=fig.canvas.get_renderer()
    for i,(s,(_,masks,common,_)) in enumerate(zip(rows,checked)):
        axes=fig.axes[4*i:4*(i+1)]
        span=D_PITCH*np.array([-20.5,20.5,-16.5,16.5])
        y_top=[]
        for j,ax in enumerate(axes):
            y_top.append(ax.transData.transform((0,10*D_PITCH))[1])
            assert ax.transData.transform((0,D_PITCH))[1] > ax.transData.transform((0,0))[1]
            bounds=ax.get_tightbbox(renderer)
            assert bounds.x0>=0 and bounds.y0>=0 and bounds.x1<=fig.bbox.width and bounds.y1<=fig.bbox.height
            if j==3:
                profile = ax.lines[:3]
                for curve,a in zip(profile,(s.survey,s.r2,s.candidate)):
                    expect=np.where(common[:,20],a[:,20],np.nan)
                    np.testing.assert_allclose(curve.get_xdata(),expect,equal_nan=True)
                    np.testing.assert_allclose(curve.get_ydata(),np.arange(-16,17)*D_PITCH)
            else:
                image=ax.images[0]
                assert image.origin=="lower"
                assert image.get_clim()==(0,255) and image.get_interpolation()=="nearest"
                np.testing.assert_allclose(image.get_extent(),span)
                data=image.get_array()
                np.testing.assert_array_equal(np.ma.getmaskarray(data),~masks[j])
                assert data.shape==shape
                np.testing.assert_allclose(data.compressed(),[s.survey,s.r2,s.candidate][j][masks[j]])
        assert np.ptp(y_top)<1e-7
    for t in fig.texts:
        box=t.get_window_extent(renderer)
        assert min(box.x0,box.y0)>=0 and box.x1<=fig.bbox.width and box.y1<=fig.bbox.height
    for i,a in enumerate(fig.texts):
        for b in fig.texts[i+1:]:
            assert not a.get_window_extent(renderer).overlaps(b.get_window_extent(renderer))
    fig.clear()


def test_export_and_control_polarity(tmp_path):
    rows=phantoms()
    out=tmp_path/"proof"
    manifest=render(rows,out,source="phantom")
    assert json.loads((out/"sections.json").read_text()) == manifest
    assert [r["common"] for r in manifest["rows"]]==[1320,1353,974]
    assert [r["profile_common"] for r in manifest["rows"]]==[33,33,24]
    with Image.open(out/"sections.png") as im:
        assert im.size[0]>=1900 and im.size[1]>=1500
        im.verify()
    # Correlations here are properties of the synthetic stress fixtures only.
    for index,s in enumerate(rows):
        valid=s.survey_valid & s.r2_valid & s.candidate_valid
        corr=np.corrcoef(s.survey[valid],s.candidate[valid])[0,1]
        assert corr<-.8 if index==2 else corr>.8
    with (out/"samples.csv").open() as f:
        samples=list(csv.DictReader(f))
    assert len(samples)==4059
    for r,s in enumerate(rows):
        for (i,j),rec in zip(np.ndindex((33,41)),samples[r*1353:(r+1)*1353]):
            assert float(rec["normal_um"])==(i-16)*D_PITCH
            assert float(rec["tangent_um"])==(j-20)*D_PITCH
            for prefix,xyz in [("r2",s.r2_xyz),("candidate",s.candidate_xyz)]:
                pos=np.array([float(rec[f"{prefix}_f0_{axis}"]) for axis in "xyz"])
                down=np.array([float(rec[f"{prefix}_f2_{axis}"]) for axis in "xyz"])
                assert np.array_equal(pos,xyz[i,j])
                assert np.allclose(down*4+1.5,pos,rtol=0,atol=1e-10)
            for key,mask in [("d",s.survey_valid),("r2",s.r2_valid),("candidate",s.candidate_valid)]:
                assert int(rec[key+"_valid"]) == int(mask[i,j])
                assert (rec[key]!="") == mask[i,j]
    with pytest.raises(FileExistsError):
        render(rows,out,source="phantom")


def test_reject_unsupported_and_keep_valid_zero(tmp_path):
    a,b,c=phantoms()
    f=np.ones_like(a.survey_valid)
    invalid=[replace(a,r2_valid=f),replace(a,candidate_xyz=a.candidate_xyz[:,:-1]),
             replace(a,d_xyz=a.d_xyz[...,::-1]*2),
             replace(a,survey=np.full_like(a.survey,255.01)),
             replace(a,survey=np.full_like(a.survey,-.01)),
             replace(a,survey_valid=a.survey_valid.astype(np.uint8))]
    for section in invalid:
        with pytest.raises(ValueError):
            render([section,b],tmp_path/"bad",source="phantom")
    assert not (tmp_path/"bad").exists()
    with pytest.raises(ValueError):
        render([a],tmp_path/"bad",source="phantom")
    with pytest.raises(ValueError):
        render([a,b],tmp_path/"bad",source="full_r2")
    with pytest.raises(ValueError):
        render([a,b],tmp_path/"bad",source="affine")
    zeros=replace(b,candidate=np.zeros_like(b.survey))
    arrays,valid,common,_=_validate(zeros,(33,41))
    assert common.all() and valid[2].all() and not arrays[2].any()
    missing=replace(b,candidate_valid=np.zeros_like(b.survey_valid))
    assert not _validate(missing,(33,41))[2].any()
